#pragma once
#include "text_encoder/t5_bfp_gemm.hpp"  // T5GemmDesign, BiasRtpPatcher, pack_bf16_rows_bfp16
#include "worker/lora_bfp_merge.hpp"

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <thread>
#include <utility>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// FLUX.1 modulation linears (SiLU(vec) [steps, 3072] -> shift/scale/gate) on a BFP16 mm_bias GEMM with
// fused bias (RTP), reading the pre-converted transformer_BFP/<name>_weight_BFP.bin files. A holds one
// row per sampling step (rows past them are zero), so one run gives every step.
//
// The bias RTP holds N <= 12288, so an N = 18432 weight runs as two 9216-wide parts. A part is read
// straight out of the packed file: per AIE column (8), B stores its 1024-row groups contiguously
// (pack_b_bfp16_mm_bias), so part p of column c is groups [p * n_part / 1024, ...) of that column.
//   Artifact-relative instructions: insts/mm_bias_<design>_M<M>_K<K>_N<N>.txt
//
// Two B slots (0, 1) double-buffer file reads against the runs. preload_mod_parts() instead reads every
// part once, in setup, into its own resident slot (resident_slot()), so a prompt reads no weight files.
class ModBfpGemm {
public:
    ModBfpGemm(npu_manager& manager, size_t N, const std::filesystem::path& artifacts, const T5GemmDesign& design,
               size_t M = 256, size_t K = 3072)
        : M_(M), K_(K), N_(N), design_(design) {
        if (M % 256 || K % 512 || N % 1024 || N > 12288) throw std::invalid_argument("unsupported modulation GEMM shape");
        const std::string name = "mm_bias_" + design.name + "_M" + std::to_string(M) + "_K" + std::to_string(K) +
                                 "_N" + std::to_string(N);
        const auto instructions = artifacts / "insts" / (name + ".txt");
        if (!std::filesystem::is_regular_file(instructions))
            throw std::runtime_error("missing " + instructions.string() + "; see step 3 of README.md");
        npu_app_desc desc;
        desc.xclbin_name = (artifacts / "xclbins" / ("mm_bias_" + design.name + ".xclbin")).string();
        desc.app_name = name;
        app_ = manager.create_app(desc);
        app_.instr_seq->from_file(instructions.string());
        bias_ = std::make_unique<BiasRtpPatcher>(*app_.instr_seq, N, design.core_rows);
        A_ = app_.create_bo_buffer<uint8_t>(M * K / 8 * 9, 3);
        for (auto& b : B_) b = app_.create_bo_buffer<uint8_t>(K * N / 8 * 9, 4);
        C_ = app_.create_bo_buffer<dtype_out>(M * N, 5);
    }

    size_t N() const { return N_; }

    // Merge this LoRA into every part as it is read, with `threads` OpenMP threads per part
    // (preload_mod_parts reads parts on several threads at once).
    void set_lora(lora_bfp::Lora* lora, int threads) {
        lora_ = lora;
        lora_threads_ = threads;
    }

    // rows x [K] bf16 inputs (one per step) -> A, synced once for every later run.
    void set_input(const std::vector<const dtype_out*>& rows) {
        if (rows.empty() || rows.size() > M_) throw std::invalid_argument("modulation GEMM: bad row count");
        std::vector<dtype_out> x(rows.size() * K_);
        for (size_t r = 0; r < rows.size(); ++r) std::memcpy(x.data() + r * K_, rows[r], K_ * sizeof(dtype_out));
        std::memset(A_.data(), 0, A_.size());
        pack_bf16_rows_bfp16(x.data(), rows.size(), K_, A_.data(), K_, 0, design_.rows_per_slab);
        A_.sync_to_device();
        rows_ = rows.size();
    }

    // Columns [part * N, (part + 1) * N) of a packed [file_N, K] weight file into B slot `slot`, synced.
    // Safe on a loader thread while the other slot runs.
    void load_b(int slot, const std::filesystem::path& file, size_t file_N, size_t part) {
        read_part(b_slot(slot), file, file_N, part);
    }

    // Resident slot: a B BO of its own holding (file, part), read + synced now. Thread-safe (several
    // readers fill different parts); the returned slot number is what resident_slot() finds later.
    int add_resident(const std::filesystem::path& file, size_t file_N, size_t part) {
        std::unique_ptr<buffer<uint8_t>> bo;
        {
            std::lock_guard<std::mutex> lock(resident_mu_);
            bo = std::make_unique<buffer<uint8_t>>(app_.create_bo_buffer<uint8_t>(K_ * N_ / 8 * 9, 4));
        }
        read_part(*bo, file, file_N, part);
        drop_file_cache(file);  // see t5_bfp_gemm.hpp
        std::lock_guard<std::mutex> lock(resident_mu_);
        resident_.push_back(std::move(bo));
        const int slot = int(2 + resident_.size() - 1);
        resident_index_[{file.string(), part}] = slot;
        return slot;
    }
    // Slot preloaded with (file, part), or -1.
    int resident_slot(const std::filesystem::path& file, size_t part) const {
        std::lock_guard<std::mutex> lock(resident_mu_);
        const auto it = resident_index_.find({file.string(), part});
        return it == resident_index_.end() ? -1 : it->second;
    }
    size_t resident_bytes() const {
        std::lock_guard<std::mutex> lock(resident_mu_);
        return resident_.size() * K_ * N_ / 8 * 9;
    }
    void release_resident() {
        std::lock_guard<std::mutex> lock(resident_mu_);
        resident_index_.clear();
        resident_.clear();
    }

private:
    buffer<uint8_t>& b_slot(int slot) {
        if (slot < 2) return B_[slot];
        std::lock_guard<std::mutex> lock(resident_mu_);
        return *resident_.at(size_t(slot - 2));
    }

    void read_part(buffer<uint8_t>& bo, const std::filesystem::path& file, size_t file_N, size_t part) {
        constexpr size_t kCols = 8, kGroupN = 1024;
        const size_t group_bytes = K_ / 8 * 128 * 9;  // one AIE column's share of a 1024-row group
        const size_t file_groups = file_N / kGroupN, part_groups = N_ / kGroupN;
        if (file_N % N_ || (part + 1) * N_ > file_N) throw std::invalid_argument("modulation GEMM: bad weight part");
        std::ifstream f(file, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streamoff(K_ * file_N / 8 * 9))
            throw std::runtime_error("missing or incorrectly sized BFP weight: " + file.string());
        uint8_t* dst = bo.data();
        for (size_t c = 0; c < kCols; ++c) {
            f.seekg(std::streamoff((c * file_groups + part * part_groups) * group_bytes));
            if (!f.read(reinterpret_cast<char*>(dst + c * part_groups * group_bytes),
                        std::streamsize(part_groups * group_bytes)))
                throw std::runtime_error("failed to read BFP weight: " + file.string());
        }
        // The part is a packed [N_, K_] matrix of its own: rows [part * N_, ...) of the file.
        if (lora_) lora_->merge(file, dst, K_, N_, part * N_, lora_threads_);
        bo.sync_to_device();
    }

public:

    // C = A B_slot + bias (N_ bf16 bits); returns the row-major [rows, N] result (rows = set_input's).
    const dtype_out* run(int slot, const uint16_t* bias) {
        std::vector<uint16_t> b(bias, bias + N_);
        {
            std::lock_guard<std::mutex> lock(mm_bias_run_mutex());  // see t5_bfp_gemm.hpp
            bias_->patch(b);
            app_(A_, b_slot(slot), C_);
        }
        C_.sync_from_device(rows_ * N_ * sizeof(dtype_out));
        return C_.data();
    }

private:
    size_t M_, K_, N_, rows_ = 0;
    T5GemmDesign design_;
    npu_app app_;
    std::unique_ptr<BiasRtpPatcher> bias_;
    buffer<uint8_t> A_;
    std::array<buffer<uint8_t>, 2> B_;
    buffer<dtype_out> C_;
    mutable std::mutex resident_mu_;
    std::vector<std::unique_ptr<buffer<uint8_t>>> resident_;  // slot 2 + i
    std::map<std::pair<std::string, size_t>, int> resident_index_;
    lora_bfp::Lora* lora_ = nullptr;
    int lora_threads_ = 0;
};

// One weight part for a modulation GEMM: columns [part * g->N(), ...) of a [file_N, 3072] file.
struct ModPart {
    ModBfpGemm* g;
    std::filesystem::path file;
    size_t file_N, part;
};

// Every FLUX.1 modulation part, in worker_mm's run order: per double block the context then the image
// norm1 linear (18432 -> two 9216 parts), per single block its norm linear (9216), then norm_out (6144).
inline std::vector<ModPart> flux_mod_parts(ModBfpGemm& g9216, ModBfpGemm& g6144, const std::filesystem::path& dir,
                                           int double_blocks, int single_blocks) {
    std::vector<ModPart> parts;
    auto add = [&](ModBfpGemm& g, const std::string& name, size_t file_N) {
        for (size_t part = 0; part < file_N / g.N(); ++part)
            parts.push_back({&g, dir / (name + "_weight_BFP.bin"), file_N, part});
    };
    for (int i = 0; i < double_blocks; ++i) {
        const std::string b = "transformer_blocks_" + std::to_string(i);
        add(g9216, b + "_norm1_context_linear", 3072 * 6);
        add(g9216, b + "_norm1_linear", 3072 * 6);
    }
    for (int i = 0; i < single_blocks; ++i)
        add(g9216, "single_transformer_blocks_" + std::to_string(i) + "_norm_linear", 3072 * 3);
    add(g6144, "norm_out_linear", 3072 * 2);
    return parts;
}

// Reads every part into its own resident slot with `readers` threads (in order, so the first blocks'
// parts land first). Returns the threads; join them before the modulation runs.
inline std::vector<std::thread> preload_mod_parts(const std::vector<ModPart>& parts, int readers = 4) {
    auto next = std::make_shared<std::atomic<size_t>>(0);
    std::vector<std::thread> threads;
    for (int r = 0; r < std::max(readers, 1); ++r)
        threads.emplace_back([&parts, next] {
            for (size_t i; (i = (*next)++) < parts.size();) {
                // A part that fails here stays non-resident: worker_mm then reads it itself and reports it.
                try {
                    parts[i].g->add_resident(parts[i].file, parts[i].file_N, parts[i].part);
                } catch (...) {
                }
            }
        });
    return threads;
}
