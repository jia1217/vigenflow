#pragma once
#include "runtime/instructions/runtime_rows.hpp"
#include "ops/typedef.hpp"
#include "runtime/npu_utils.hpp"
#include "ops/op_profile.hpp"
#include "ops/bfp16_pack.hpp"
#include "ops/bias_rtp.hpp"
#include "worker/lora_bfp_merge.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>

// Keep one NPU command in flight while doing independent host work on this thread.
// cpu_work must not touch this run's BOs or submit another NPU command. Drain the
// command even if host work throws, before its buffers can be reused or destroyed.
// NPU profile time is submission + exposed wait, excluding the host-work interval;
// it is not device execution time. CPU/SYNC callbacks retain their own timings.
template <typename Run,typename CpuWork>
inline void run_denoising_npu(Run run, OpProfile* profile, const std::string& name,
                              CpuWork&& cpu_work) {
    using clock = std::chrono::steady_clock;
    const auto begin = clock::now();
    run.start();
    const auto cpu_begin = clock::now();
    try {
        std::forward<CpuWork>(cpu_work)();
    } catch (...) {
        run.wait();
        throw;
    }
    const auto cpu_end = clock::now();
    const auto status = run.wait();
    const auto end = clock::now();
    if (profile)
        profile->add(OpKind::NPU, name,
                     std::chrono::duration<double, std::milli>((cpu_begin - begin) + (end - cpu_end)).count());
    if (status != ERT_CMD_STATE_COMPLETED)
        throw std::runtime_error("denoising NPU failed: " + name);
}

// One set of device buffers per shape, reused by all transformer layers.
class DenoisingBfpGemm {
public:
    // double_buffer_output alternates two C BOs so the CPU op that consumes one run's result can be
    // handed to the next run() as cpu_work. It costs a second M*N*2 byte BO, so enable it only where
    // a caller actually overlaps (the Q/K/V projections), not on the wide MLP shapes.
    //
    // banks > 1: that many independent A/C buffer pairs sharing this instance's instructions and
    // preloaded weights, addressed by the bank arguments below - e.g. the two 2048-row halves of the
    // image MLP, so one half's CPU post-op can run while the other half is on the NPU.
    DenoisingBfpGemm(npu_manager& manager, size_t M, size_t K, size_t N,
                    const std::filesystem::path& artifacts = "../all_npu_files/flux1_schnell", bool double_buffer_output = false,
                    size_t banks = 1)
        : M_(M), K_(K), N_(N), c_double_(double_buffer_output), banks_(banks) {
        if (!banks || (banks > 1 && double_buffer_output))
            throw std::invalid_argument("denoising BFP GEMM: banks and double_buffer_output are exclusive");
        if (!M || M % 512 || !K || K % 512 || !N || N % 1024 || N > 12288)
            throw std::invalid_argument("unsupported denoising BFP GEMM shape");
        const std::string name = "mm_bias_M" + std::to_string(M) + "_K" +
                                std::to_string(K) + "_N" + std::to_string(N);
        // A source compiled for M>=1024 carries the two DMA slots that runtime M needs.
        const size_t source_m = (K==12288 ? 4096 : 4608);
        const auto instructions = artifacts / "insts" / ("mm_bias_M"+std::to_string(source_m)+"_K"+std::to_string(K)+"_N"+std::to_string(N)+".txt");
        if (!std::filesystem::is_regular_file(instructions))
            throw std::runtime_error("missing " + instructions.string() + "; see step 3 of README.md");
        npu_app_desc desc;
        desc.xclbin_name = (artifacts / "xclbins/mm_bias.xclbin").string();
        desc.app_name = name;
        app_ = manager.create_app(desc);
        app_.instr_seq->from_words(runtime_rows::Template(instructions.string(),source_m,K,N).build(M));
        bias_ = std::make_unique<BiasRtpPatcher>(*app_.instr_seq, N);
        act_ = std::make_unique<ActRtpPatcher>(*app_.instr_seq);
        act_->set(MmAct::None);
        b_bytes_ = K * N / 8 * 9;
        A_.resize(banks);
        input_rows_.assign(banks, 0);
        for (auto& a : A_) {
            a = app_.create_bo_buffer<uint8_t>(M * K / 8 * 9, 3);
            std::memset(a.data(), 0, a.size());  // rows past the real tokens stay zero
        }
        C_.resize(c_double_ ? 2 : banks);
        for (auto& c : C_) c = app_.create_bo_buffer<dtype_out>(M * N, 5);
    }

    // Activation fused after the GEMM + bias (config RTP, patched into this instance's instructions;
    // stays until changed). GELU here replaces the CPU GELU before the MLP down projection.
    void set_act(MmAct act) { act_->set(act); }
    MmAct act() const { return act_->current(); }

    // Record every run() step into `profile`; the NPU run is bucketed per instance under `label`.
    void profile_into(OpProfile& profile, const std::string& label) {
        profile_ = &profile;
        npu_op_ = "gemm " + label + " M" + std::to_string(M_) + " K" + std::to_string(K_) + " N" + std::to_string(N_);
    }

    // Packed BFP16 A in the kernel's layout, for CPU ops that write their result straight into
    // it (bfp16_pack.hpp, denoising_fused.hpp) instead of into a bf16 buffer packed afterwards.
    uint8_t* input_bfp(size_t bank = 0) { return A_.at(bank).data(); }

    // Rows [0, rows) of input_bfp() are written: send A to the NPU. One input can serve several runs.
    // Only the live rows are synced: the packed A layout is 128-row slabs (a_bfp_geom::s_slab), so a
    // row count that is a multiple of 128 is a contiguous byte prefix. The first call still syncs the
    // whole buffer, which is what pushes the constructor's zeros for the rows past the real tokens;
    // a later shrink syncs far enough to cover the rows zero_bfp16_rows just cleared.
    void input_ready(size_t rows, size_t bank = 0) {
        if (!rows || rows > M_) throw std::invalid_argument("denoising BFP GEMM row count out of range");
        auto& A = A_.at(bank);
        size_t& input_rows = input_rows_[bank];
        const bool first = input_rows == 0;
        if (rows < input_rows) zero_bfp16_rows(A.data(), rows, input_rows, K_);
        const size_t sync_rows = std::max(rows, input_rows);
        input_rows = rows;
        const bool partial = !first && sync_rows < M_ && sync_rows % a_bfp_geom::kRowsPerSlab == 0;
        timed(OpKind::SYNC, "gemm A sync_to_device", [&] {
            if (partial) A.sync_to_device(sync_rows * K_ / 8 * 9);
            else A.sync_to_device();
        });
    }

    // Pack an existing bf16 [rows, K] matrix into A and send it.
    void set_input(const dtype_out* input, size_t rows) {
        if (!rows || rows > M_) throw std::invalid_argument("denoising BFP GEMM row count out of range");
        timed(OpKind::CPU, "gemm A pack bfp16", [&] { pack_bf16_rows_bfp16(input, rows, K_, A_[0].data(), K_); });
        input_ready(rows);
    }

    // Read a BFP16 weight file into its own B buffer and sync it to the NPU once; run() then uses that
    // buffer instead of reading the file. Returns the bytes loaded, or 0 when the buffer can't be
    // allocated, in which case run() keeps reading that weight from disk.
    size_t preload_weight(const std::filesystem::path& weight, OpProfile* profile = nullptr) {
        if (preloaded_.count(weight.string())) return 0;
        auto bo = std::make_unique<buffer<uint8_t>>();
        try {
            *bo = app_.create_bo_buffer<uint8_t>(b_bytes_, 4);
        } catch (const std::exception& e) {
            std::cerr << "denoising BFP GEMM: cannot preload " << weight << " (" << e.what()
                      << "); reading it per run\n";
            return 0;
        }
        auto time_in = [&](OpKind kind, const char* name, auto&& op) {
            if (profile) profile->time(kind, name, op);
            else op();
        };
        time_in(OpKind::IO, "weight preload read", [&] { read_weight(weight, *bo); });
        time_in(OpKind::SYNC, "weight preload sync_to_device", [&] { bo->sync_to_device(); });
        const size_t n = bo->size();
        preloaded_.emplace(weight.string(), std::move(bo));
        return n;
    }

    void require_resident_weights() { require_resident_ = true; }

    void release_preloaded_weights() { preloaded_.clear(); }

    // Merge this LoRA into every weight as it is read (preload_weight and the per-run read alike).
    void set_lora(lora_bfp::Lora* lora) { lora_ = lora; }

    // Run on the current input with this layer's weight and bias. The [rows, N] bf16 result stays
    // in output() until the next run.
    void run(size_t rows, const std::filesystem::path& weight, const std::vector<uint16_t>& bias) {
        run(rows, weight, bias, [] {});
    }

    // Same result, with independent CPU work between NPU submission and wait.
    // Without double_buffer_output, output() is unavailable to cpu_work: the NPU is writing that same
    // buffer. With it, output() inside cpu_work still names the *previous* run's result (out_ only
    // advances once this run has landed), which is what lets a projection's post-op overlap the next
    // projection. Two buffers are enough for the q/k/v chain: v overwrites q's, which is already spent.
    template <typename CpuWork>
    void run(size_t rows, const std::filesystem::path& weight, const std::vector<uint16_t>& bias,
             CpuWork&& cpu_work) {
        run_bank(0, rows, weight, bias, std::forward<CpuWork>(cpu_work));
    }

    // run() on bank `bank`'s input, into bank `bank`'s output (output(bank)). The other banks' outputs
    // stay readable from cpu_work.
    template <typename CpuWork>
    void run_bank(size_t bank, size_t rows, const std::filesystem::path& weight, const std::vector<uint16_t>& bias,
                  CpuWork&& cpu_work) {
        if (bank >= banks_ || !rows || rows != input_rows_[bank] || bias.size() != N_)
            throw std::invalid_argument("denoising BFP GEMM run without a matching input, or bias size mismatch");
        buffer<uint8_t>* B = nullptr;
        if (const auto it = preloaded_.find(weight.string()); it != preloaded_.end()) {
            B = it->second.get();
        } else {
            if (require_resident_) throw std::runtime_error("Could not keep weight loaded: " + weight.string());
            if (B_.size() == 0) B_ = app_.create_bo_buffer<uint8_t>(b_bytes_, 4);
            timed(OpKind::IO, "gemm B weight read", [&] { read_weight(weight, B_); });
            timed(OpKind::SYNC, "gemm B sync_to_device", [&] { B_.sync_to_device(); });
            B = &B_;
        }
        timed(OpKind::SYNC, "gemm bias RTP patch+sync", [&] { bias_->patch(bias); });
        const size_t c_index = banks_ > 1 ? bank : c_write_;
        buffer<dtype_out>& C = C_[c_index];
        run_denoising_npu(app_.create_run(A_[bank], *B, C), profile_, npu_op_, std::forward<CpuWork>(cpu_work));
        // C is row-major [M, N]; only rows [0, rows) are ever read back.
        timed(OpKind::SYNC, "gemm C sync_from_device", [&] {
            if (rows < M_) C.sync_from_device(rows * N_ * sizeof(dtype_out));
            else C.sync_from_device();
        });
        c_read_ = c_index;
        if (c_double_) c_write_ ^= 1;
    }

    // The [rows, N] bf16 result of the most recent completed run().
    const dtype_out* output() const { return C_[c_read_].data(); }
    // The result of bank `bank`'s most recent run_bank().
    const dtype_out* output(size_t bank) const { return C_.at(bank).data(); }

    // bf16 in, bf16 out: pack, run and copy the [rows, N] result.
    void run(const buffer<dtype_out>& input, size_t rows,
             const std::filesystem::path& weight, const std::vector<uint16_t>& bias,
             buffer<dtype_out>& output) {
        if (!rows || rows > M_ || input.size() < rows * K_ || output.size() < rows * N_ || bias.size() != N_)
            throw std::invalid_argument("denoising BFP GEMM input/output/bias size mismatch");
        set_input(input.data(), rows);
        run(rows, weight, bias);
        timed(OpKind::CPU, "gemm C copy out", [&] { std::memcpy(output.data(), this->output(), rows * N_ * sizeof(dtype_out)); });
    }

private:
    void read_weight(const std::filesystem::path& weight, buffer<uint8_t>& dst) const {
        std::ifstream f(weight, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streamoff(dst.size()))
            throw std::runtime_error("missing or incorrectly sized BFP weight: " + weight.string());
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(dst.data()), std::streamsize(dst.size())))
            throw std::runtime_error("failed to read BFP weight: " + weight.string());
        if (lora_) lora_->merge(weight, dst.data(), K_, N_);
    }

    template <typename F>
    void timed(OpKind kind, const std::string& name, F&& op) {
        if (profile_) profile_->time(kind, name, std::forward<F>(op));
        else std::forward<F>(op)();
    }

    size_t M_, K_, N_;
    size_t b_bytes_ = 0;
    npu_app app_;
    std::unique_ptr<BiasRtpPatcher> bias_;
    std::unique_ptr<ActRtpPatcher> act_;
    std::vector<buffer<uint8_t>> A_;  // one per bank
    bool require_resident_ = false;
    buffer<uint8_t> B_;  // only allocated if a weight was not preloaded
    std::vector<buffer<dtype_out>> C_;  // one per bank, or two when c_double_
    size_t c_write_ = 0, c_read_ = 0;
    bool c_double_ = false;
    size_t banks_ = 1;
    std::vector<size_t> input_rows_;  // per bank: rows of A written since construction (the rest are zero)
    std::unordered_map<std::string, std::unique_ptr<buffer<uint8_t>>> preloaded_;
    OpProfile* profile_ = nullptr;
    std::string npu_op_ = "gemm";
    lora_bfp::Lora* lora_ = nullptr;
};
