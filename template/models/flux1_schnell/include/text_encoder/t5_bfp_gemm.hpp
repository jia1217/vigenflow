#pragma once
#include "runtime/npu_utils.hpp"
#include "ops/typedef.hpp"
#include "ops/bfp16_pack.hpp"
#include "ops/bias_rtp.hpp"  // shared by both T5 designs
#include "worker/lora_bfp_merge.hpp"
#include "text_encoder/t5_clip_lib.hpp"

#include <array>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <bit>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// T5-XXL linears (q/k/v/o, wi_0/wi_1, wo; no bias) on the m64 design: the BFP16 bias GEMM
// with m_size = 64, so one M chunk is 4 x 64 = 256 rows = T5's 256 tokens (or the m128r2 design, see
// T5GemmDesign). Same B layout as the
// other BFP16 GEMMs; A uses 64-row slabs. The bias RTP is patched to zeros once.
//   Within the artifact directory: xclbins/mm_bias_m64.xclbin, insts/mm_bias_m64_M<M>_K<K>_N<N>.txt
// B comes pre-packed from <stem>_BFP.bin files (`make weights` downloads them) once use_bfp_weights() is called; otherwise it is packed from bf16 per call.
// Each shape has two B buffers: while one GEMM runs, a loader thread reads that shape's next weight
// into the other, so the read overlaps the NPU run and the CPU attention/norm work in between.
// preload_bfp_weights() instead gives every weight its own B BO (4.9 GB), filled in forward order by
// several reader threads; linear() only waits for its weight's BO, and later prompts read nothing.

// Drop a weight file's page-cache copy once it is on a resident BO. The resident preloads (T5 4.9 GB,
// modulation 3.5 GB) otherwise hold every byte twice (pinned BO + cache); with 8.5 GB unmovable,
// kcompactd (proactive compaction) then ran at ~100% through the text stage and slowed its CPU ops ~3x.
inline void drop_file_cache(const std::filesystem::path& file) {
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

// Which mm_bias build runs the T5 GEMMs. Both split one 256-row M chunk over the core rows:
//   m64    : m_size 64  x 4 core rows (32 cores)
//   m128r2 : m_size 128 x 2 core rows (16 cores)
// Artifact-relative paths: xclbins/mm_bias_<name>.xclbin, insts/mm_bias_<name>_M<M>_K<K>_N<N>.txt.
struct T5GemmDesign {
    std::string name;
    size_t rows_per_slab;  // = m_size: A is packed in slabs of this many rows
    size_t core_rows;      // bias RTP placeholders per AIE column
};
// NPU runs of the mm_bias GEMMs (T5BfpGemm, ModBfpGemm) are serialized. Each run takes its bias from
// RTPs written by its own instruction stream; with T5 (zero bias) and worker_mm (modulation bias)
// running side by side, the T5 output varied from run to run (txt cos 0.9941-0.9954), and matched
// every time once the runs could not overlap.
inline std::mutex& mm_bias_run_mutex() {
    static std::mutex m;
    return m;
}

inline const T5GemmDesign kT5DesignM64{"m64", 64, 4};
inline const T5GemmDesign kT5DesignM128R2{"m128r2", 128, 2};
constexpr size_t kT5RowsPerSlab = 64;  // m64's slab rows (tests)

// W [N, K] bf16 (out, in) -> the packed B bytes of the mm_bias GEMM. Same bytes as
// floatToBfp16 + shuffleMatrixForBfp16ebs8(K, N, 64, N) + pack_b_weights_by_aie_column(K, N),
// written directly: destination block (col, n_group, k_tile, n < 128, s < 8) holds W row
// 16*(R/16) + ((8*(R%16) + s) & 15), k block 8*k_tile + ((8*(R%16) + s) >> 4), R = n_group*1024 + col*128 + n.
inline void pack_b_bfp16_mm_bias(const uint16_t* W, size_t K, size_t N, uint8_t* dst) {
    constexpr size_t kCols = 8, kTileN = 128, kTileK = 64, kBlk = 9;
    if (K % kTileK || N % (kCols * kTileN)) throw std::invalid_argument("pack_b_bfp16_mm_bias: bad dimensions");
    const size_t k_blocks = K / 8, k_tiles = K / kTileK, n_groups = N / (kCols * kTileN);
    std::vector<uint8_t> rows(N * k_blocks * kBlk);  // row-major [N][K/8] blocks
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < N; ++r) {
        uint8_t* out = rows.data() + r * k_blocks * kBlk;
        for (size_t k = 0; k < K; k += 16)
            bfp16ebs8_store2(bfp16_load_bf16(W + r * K + k), out + (k / 8) * kBlk, out + (k / 8 + 1) * kBlk);
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t col = 0; col < kCols; ++col)
        for (size_t g = 0; g < n_groups; ++g)
            for (size_t kt = 0; kt < k_tiles; ++kt) {
                uint8_t* d = dst + (((col * n_groups + g) * k_tiles + kt) * kTileN * 8) * kBlk;
                for (size_t n = 0; n < kTileN; ++n) {
                    const size_t R = g * kCols * kTileN + col * kTileN + n, base = (R / 16) * 16, rr = R % 16;
                    for (size_t s = 0; s < 8; ++s, d += kBlk) {
                        const size_t c = 8 * rr + s;
                        std::memcpy(d, rows.data() + ((base + (c & 15)) * k_blocks + kt * 8 + (c >> 4)) * kBlk, kBlk);
                    }
                }
            }
}

// The 7 linears of each T5 block: bf16 weight [N, K] (out, in) and its converted file stem.
struct T5LinearWeight {
    const uint16_t* W;
    std::string stem;  // e.g. block_0_layer_0_SelfAttention_q_weight -> <stem>_BFP.bin
    size_t K, N;
};

inline std::vector<T5LinearWeight> t5_linear_weights(const te::T5Weights& w) {
    constexpr size_t D = te::T5Weights::kD, FF = te::T5Weights::kFF;
    std::vector<T5LinearWeight> out;
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const auto& L = w.layers[l];
        const std::string p = "block_" + std::to_string(l) + "_layer_";
        out.push_back({L.q.data(), p + "0_SelfAttention_q_weight", D, D});
        out.push_back({L.k.data(), p + "0_SelfAttention_k_weight", D, D});
        out.push_back({L.v.data(), p + "0_SelfAttention_v_weight", D, D});
        out.push_back({L.o.data(), p + "0_SelfAttention_o_weight", D, D});
        out.push_back({L.wi_0.data(), p + "1_DenseReluDense_wi_0_weight", D, FF});
        out.push_back({L.wi_1.data(), p + "1_DenseReluDense_wi_1_weight", D, FF});
        out.push_back({L.wo.data(), p + "1_DenseReluDense_wo_weight", FF, D});
    }
    return out;
}

inline std::filesystem::path t5_bfp_weight_file(const std::filesystem::path& dir, const std::string& stem) {
    return dir / (stem + "_BFP.bin");
}

// A weight source: the bf16 W [N, K] (out, in) and, when converted (tools/convert_t5_bfp.cpp),
// its packed file, which is read instead of packing W.
struct T5WeightSource {
    const uint16_t* W = nullptr;
    const std::filesystem::path* file = nullptr;
    buffer<uint8_t>* resident = nullptr;  // preloaded and synced B BO: used as is, no slot load
};

class T5BfpGemm {
public:
    using Source = T5WeightSource;

    T5BfpGemm(npu_manager& manager, size_t M, size_t K, size_t N, const std::filesystem::path& artifacts = "../all_npu_files/flux1_schnell",
              const T5GemmDesign& design = kT5DesignM64, bool isolate_runs = false)
        : M_(M), K_(K), N_(N), slab_rows_(design.rows_per_slab) {
        if (!M || M % 256 || !K || K % 512 || !N || N % 1024 || N > 12288)
            throw std::invalid_argument("unsupported T5 BFP GEMM shape");
        const std::string name = "mm_bias_" + design.name + "_M" + std::to_string(M) + "_K" + std::to_string(K) +
                                 "_N" + std::to_string(N);
        const auto instructions = artifacts / "insts" / (name + ".txt");
        if (!std::filesystem::is_regular_file(instructions))
            throw std::runtime_error("missing " + instructions.string() + "; see step 3 of README.md");
        npu_app_desc desc;
        desc.xclbin_name = (artifacts / "xclbins" / ("mm_bias_" + design.name + ".xclbin")).string();
        desc.app_name = name;
        app_ = manager.create_app(desc);
        // Resident pipelines revisit T5 after other kernels have used the device.
        // Isolate its execution context to avoid intermittent stale device state;
        // A/B/C and instruction BOs (including every weight) are still reused.
        app_.fresh_context_per_run = isolate_runs;
        app_.instr_seq->from_file(instructions.string());
        BiasRtpPatcher(*app_.instr_seq, N, design.core_rows).patch(std::vector<uint16_t>(N, 0));
        A_ = app_.create_bo_buffer<uint8_t>(M * K / 8 * 9, 3);
        for (auto& slot : B_) slot.bo = app_.create_bo_buffer<uint8_t>(K * N / 8 * 9, 4);
        C_ = app_.create_bo_buffer<dtype_out>(M * N, 5);
        std::memset(A_.data(), 0, A_.size());
    }

    ~T5BfpGemm() {
        if (prefetch_.valid()) prefetch_.wait();  // the loader writes a B BO owned by this object
    }

    struct Times {
        double pack_a = 0, pack_b = 0, sync = 0, npu = 0, out = 0;
        double prefetch = 0;  // B loads done on the loader thread, overlapped with NPU/CPU work
        int calls = 0, prefetch_hits = 0, resident_hits = 0;
        double linear() const { return pack_a + pack_b + sync + npu + out; }
        void reset() { *this = {}; }
    } times;

    // y = x W^T (+ b) for the first T rows. x [T, K], y [T, N].
    // next: the weight this shape runs next; it is loaded into the other B buffer on a loader
    // thread while this call (and the CPU work up to the next call) runs.
    void linear(const uint16_t* x, size_t T, Source w, const uint16_t* bias, size_t in, size_t out, uint16_t* y,
                Source next = {}) {
        if (!T || T > M_ || in != K_ || out != N_ || !w.W) throw std::invalid_argument("T5 BFP linear size mismatch");
        const auto t0 = clock::now();
        if (T < rows_) std::memset(A_.data(), 0, A_.size());  // rows past T must be zero, not stale
        rows_ = T;
        pack_bf16_rows_bfp16(reinterpret_cast<const dtype_out*>(x), T, K_, A_.data(), K_, 0, slab_rows_);
        const auto t1 = clock::now();
        if (w.resident) {
            const auto t2 = clock::now();
            A_.sync_to_device();
            const auto t3 = clock::now();
            {
                std::lock_guard<std::mutex> lock(mm_bias_run_mutex());
                app_(A_, *w.resident, C_);
            }
            ++times.resident_hits;
            finish(y, T, bias, t0, t1, t2, t3);
            return;
        }
        if (prefetch_.valid()) times.prefetch += prefetch_.get();  // exposed only if it is still loading
        int cur = B_[0].W == w.W ? 0 : B_[1].W == w.W ? 1 : -1;
        if (cur < 0) {
            cur = 0;
            load(B_[cur], w);
        } else {
            ++times.prefetch_hits;
        }
        if (next.W && next.W != w.W && B_[1 - cur].W != next.W) {
            Slot& other = B_[1 - cur];
            other.W = nullptr;  // set by load() once complete; only read after prefetch_.get()
            prefetch_ = std::async(std::launch::async, [this, &other, next] {
                const auto p0 = clock::now();
                load(other, next);
                return std::chrono::duration<double, std::milli>(clock::now() - p0).count();
            });
        }
        const auto t2 = clock::now();
        A_.sync_to_device();
        const auto t3 = clock::now();
        {
            std::lock_guard<std::mutex> lock(mm_bias_run_mutex());
            app_(A_, B_[cur].bo, C_);
        }
        finish(y, T, bias, t0, t1, t2, t3);
    }

    buffer<uint8_t> create_b() { return app_.create_bo_buffer<uint8_t>(K_ * N_ / 8 * 9, 4); }
    size_t b_bytes() const { return K_ * N_ / 8 * 9; }

    void print_times(std::ostream& os, const char* label) const {
        os << std::fixed << std::setprecision(3) << "  " << std::left << std::setw(26) << label << std::right
           << " n=" << std::setw(3) << times.calls << "  NPU " << std::setw(9) << times.npu << " ms  ("
           << std::setw(7) << (times.calls ? times.npu / times.calls : 0) << " ms/call)  packA " << std::setw(8)
           << times.pack_a << "  B wait " << std::setw(8) << times.pack_b << "  sync " << std::setw(8) << times.sync
           << "  out " << std::setw(7) << times.out << "  linear " << std::setw(9) << times.linear() << " ms  | ";
        if (times.resident_hits) os << "B resident " << times.resident_hits << "/" << times.calls << "\n";
        else
            os << "B prefetched " << times.prefetch_hits << "/" << times.calls << " (" << times.prefetch
               << " ms on loader)\n";
    }

private:
    struct Slot {
        buffer<uint8_t> bo;
        const uint16_t* W = nullptr;  // weight held and synced (T5 weights are mmapped, pointers are stable)
    };

    using clock = std::chrono::steady_clock;

    // After the NPU run: C sync, copy (+ bias) to y, and the per-call times.
    void finish(uint16_t* y, size_t T, const uint16_t* bias, clock::time_point t0, clock::time_point t1,
                clock::time_point t2, clock::time_point t3) {
        const auto t4 = clock::now();
        if (T < M_) C_.sync_from_device(T * N_ * sizeof(dtype_out));
        else C_.sync_from_device();
        const auto t5 = clock::now();
        if (!bias) {
            std::memcpy(y, C_.data(), T * N_ * sizeof(uint16_t));
        } else {
            for (size_t i = 0; i < T; ++i)
                for (size_t j = 0; j < N_; ++j)
                    y[i * N_ + j] = std::bit_cast<uint16_t>(
                        std::bfloat16_t(float(C_[i * N_ + j]) + float(std::bit_cast<std::bfloat16_t>(bias[j]))));
        }
        const auto t6 = clock::now();
        auto ms = [](clock::time_point a, clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        times.pack_a += ms(t0, t1);
        times.pack_b += ms(t1, t2);  // waiting for / loading B on this thread
        times.sync += ms(t2, t3) + ms(t4, t5);
        times.npu += ms(t3, t4);
        times.out += ms(t5, t6);
        ++times.calls;
    }

    void load(Slot& slot, Source w) {
        slot.W = nullptr;
        if (w.file) {
            read_b(*w.file, slot.bo);
            if (lora_) lora_->merge(*w.file, slot.bo.data(), K_, N_);
        } else {
            if (lora_ && lora_->touches(lora_bfp::Component::t5))
                throw std::runtime_error("a T5 LoRA needs the converted text_encoder_2_BFP files");
            pack_b_bfp16_mm_bias(w.W, K_, N_, slot.bo.data());
        }
        slot.bo.sync_to_device();
        slot.W = w.W;
    }

public:
    // Merge this LoRA into every weight read from its converted file.
    void set_lora(lora_bfp::Lora* lora) { lora_ = lora; }

    static void read_b(const std::filesystem::path& file, buffer<uint8_t>& dst) {
        std::ifstream f(file, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streamoff(dst.size()))
            throw std::runtime_error("missing or incorrectly sized T5 BFP weight: " + file.string());
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(dst.data()), std::streamsize(dst.size())))
            throw std::runtime_error("failed to read T5 BFP weight: " + file.string());
    }

private:
    lora_bfp::Lora* lora_ = nullptr;
    size_t M_, K_, N_, slab_rows_;
    size_t rows_ = 0;
    npu_app app_;
    buffer<uint8_t> A_;
    std::array<Slot, 2> B_;
    buffer<dtype_out> C_;
    std::future<double> prefetch_;  // loads the other slot; get() before touching either slot
};

// The three T5-XXL GEMM shapes at T = 256 (D 4096, FF 10240).
struct T5BfpGemms {
    T5BfpGemm attn;  // q/k/v/o  256 x 4096 x 4096
    T5BfpGemm wi;    // wi_0/wi_1 256 x 4096 x 10240
    T5BfpGemm wo;    // wo       256 x 10240 x 4096

    T5BfpGemms(npu_manager& manager, const std::filesystem::path& artifacts = "../all_npu_files/flux1_schnell",
               const T5GemmDesign& design = kT5DesignM64, bool isolate_runs = false)
        : attn(manager, 256, 4096, 4096, artifacts, design, isolate_runs),
          wi(manager, 256, 4096, 10240, artifacts, design, isolate_runs),
          wo(manager, 256, 10240, 4096, artifacts, design, isolate_runs) {}

    ~T5BfpGemms() { release_resident(); }

    // Read B from the converted files in dir (text_encoder_2_BFP) instead of packing the bf16 weights,
    // and learn the call order (t5_linear_weights) so each shape prefetches its next weight.
    void use_bfp_weights(const te::T5Weights& w, const std::filesystem::path& dir) {
        auto order = t5_linear_weights(w);
        std::vector<std::filesystem::path> files;
        for (const auto& lw : order) {
            auto file = t5_bfp_weight_file(dir, lw.stem);
            if (!std::filesystem::is_regular_file(file) || std::filesystem::file_size(file) != lw.K * lw.N / 8 * 9)
                throw std::runtime_error("missing or incorrectly sized " + file.string() + "; run make weights");
            files.push_back(std::move(file));
        }
        index_.clear();
        for (size_t i = 0; i < order.size(); ++i) index_.emplace(order[i].W, i);
        order_ = std::move(order);
        files_ = std::move(files);
    }

    // Resident mode: use_bfp_weights, then one B BO per weight (4.9 GB for T5-XXL), read and synced by
    // `readers` threads in forward call order. Returns at once; linear() waits only for its own weight,
    // so the encoder starts on block 0 while later blocks are still being read. The BOs stay until
    // release_resident(), so later prompts read nothing.
    // Merge this LoRA into every T5 weight as it is read; `threads` OpenMP threads per weight on the
    // preload readers.
    void set_lora(lora_bfp::Lora* lora, int threads) {
        for (auto* g : {&attn, &wi, &wo}) g->set_lora(lora);
        lora_ = lora;
        lora_threads_ = threads;
    }

    void preload_bfp_weights(const te::T5Weights& w, const std::filesystem::path& dir, int readers = 4) {
        release_resident();
        use_bfp_weights(w, dir);
        resident_ = std::vector<Resident>(order_.size());
        next_load_ = 0;
        stop_ = false;
        for (int r = 0; r < std::max(readers, 1); ++r)
            readers_.emplace_back([this] {
                for (size_t i; !stop_ && (i = next_load_++) < order_.size();) {
                    Resident& res = resident_[i];
                    try {
                        T5BfpGemm& g = gemm(order_[i].K, order_[i].N);
                        buffer<uint8_t> bo;
                        {
                            std::lock_guard<std::mutex> lock(create_mu_);  // BO allocation serialized
                            bo = g.create_b();
                        }
                        T5BfpGemm::read_b(files_[i], bo);
                        if (lora_) lora_->merge(files_[i], bo.data(), order_[i].K, order_[i].N, 0, lora_threads_);
                        drop_file_cache(files_[i]);
                        bo.sync_to_device();
                        res.bo = std::move(bo);
                    } catch (...) {
                        res.error = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lock(ready_mu_);
                        res.ready = true;
                    }
                    ready_cv_.notify_all();
                }
            });
    }

    // Blocks until every preloaded weight is on its BO.
    void wait_resident() {
        for (auto& t : readers_) t.join();
        readers_.clear();
    }

    // Stops the preload readers and frees the resident BOs (back to per-shape double buffering).
    void release_resident() {
        stop_ = true;
        for (auto& t : readers_) t.join();
        readers_.clear();
        resident_.clear();
    }

    void linear(const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias, size_t in, size_t out,
                uint16_t* y) {
        T5BfpGemm::Source cur{W}, next;
        if (const auto it = index_.find(W); it != index_.end() && !resident_.empty()) {
            Resident& res = resident_[it->second];
            const auto t0 = std::chrono::steady_clock::now();
            {
                std::unique_lock<std::mutex> lock(ready_mu_);
                ready_cv_.wait(lock, [&] { return res.ready; });
            }
            if (res.error) std::rethrow_exception(res.error);
            gemm(in, out).times.pack_b +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cur.resident = &res.bo;
        } else if (it != index_.end()) {
            const size_t i = it->second;
            cur.file = &files_[i];
            // Next weight of the same shape in forward order; wraps to block 0 for the next prompt.
            for (size_t d = 1; d < order_.size(); ++d) {
                const size_t j = (i + d) % order_.size();
                if (order_[j].K == in && order_[j].N == out) {
                    next = {order_[j].W, &files_[j]};
                    break;
                }
            }
        }
        gemm(in, out).linear(x, T, cur, bias, in, out, y, next);
    }

    void reset_times() {
        attn.times.reset();
        wi.times.reset();
        wo.times.reset();
    }

    void print_times(std::ostream& os, const std::string& title) const {
        os << "==== " << title << " ====\n";
        attn.print_times(os, "q/k/v/o 256x4096x4096");
        wi.print_times(os, "wi_0/1  256x4096x10240");
        wo.print_times(os, "wo      256x10240x4096");
        os << "  (B = "
           << (files_.empty()        ? "packed from bf16 per call"
               : resident_.empty()   ? "converted BFP files, double-buffered prefetch"
                                     : "converted BFP files, resident (one BO per weight; B wait = waiting for the preload)")
           << ")\n";
        os << std::fixed << std::setprecision(3) << "  TOTAL NPU " << attn.times.npu + wi.times.npu + wo.times.npu
           << " ms (" << attn.times.calls + wi.times.calls + wo.times.calls << " GEMMs), linear "
           << attn.times.linear() + wi.times.linear() + wo.times.linear() << " ms\n";
    }

private:
    T5BfpGemm& gemm(size_t in, size_t out) {
        if (in == 4096 && out == 4096) return attn;
        if (in == 4096 && out == 10240) return wi;
        if (in == 10240 && out == 4096) return wo;
        throw std::invalid_argument("T5 BFP: unexpected linear " + std::to_string(in) + "x" + std::to_string(out));
    }

    struct Resident {
        buffer<uint8_t> bo;
        bool ready = false;  // guarded by ready_mu_
        std::exception_ptr error;
    };

    std::vector<T5LinearWeight> order_;         // forward call order
    std::vector<std::filesystem::path> files_;  // converted file of order_[i]
    std::unordered_map<const uint16_t*, size_t> index_;
    std::vector<Resident> resident_;  // per order_ entry, filled by readers_ (preload_bfp_weights)
    std::vector<std::thread> readers_;
    std::atomic<size_t> next_load_{0};
    std::atomic<bool> stop_{false};
    std::mutex create_mu_, ready_mu_;
    std::condition_variable ready_cv_;
    lora_bfp::Lora* lora_ = nullptr;
    int lora_threads_ = 0;
};
