#pragma once
#include "ops/bfp16_pack.hpp"
#include "worker/lora_bfp_merge.hpp"
#include "runtime/npu_utils.hpp"
#include "text_encoder/t5_clip_lib.hpp"
#include "ops/typedef.hpp"

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// CLIP-L linears on the NK256 BFP16 GEMM. Kernel has no fused bias (add on the host).
// Graph: M multiple of 512, K of 256, N of 1024. CLIP tokens 77 are packed into M=512
// (logical pad 80, then zeros); N=768 is padded to 1024.
//
// A: AVX BFP of the real T rows into the mt_k=256 / 128-row-slab layout (same k64
//    order as pack_a_activations_bfp16). Rows past T stay the constructor's zeros.
// B: already packed in the <stem>_BFP.bin files (`make weights` downloads them). use_bfp_weights() maps those files onto BOs; linear()
//    never packs B.

inline void pack_a_rows_nk256(const uint16_t* x, size_t T, size_t K, uint8_t* dst) {
    const a_bfp_geom geom(K);
    for (size_t r = 0; r < T; ++r)
        for (size_t c = 0; c < K; c += 16)
            bfp16ebs8_store2(bfp16_load_bf16(x + r * K + c), dst + geom.byte_off(r, c),
                             dst + geom.byte_off(r, c + 8));
}

inline void shuffle_bfp16_ebs8_along_k(size_t K, size_t N, const uint8_t* in, uint8_t* out) {
    const size_t width = K * 9 / 8;
    const size_t tile_w = 64 * 9 / 8;
    constexpr size_t sub_w = 9, sub_h = 16;
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t tileX = 0; tileX < ptrdiff_t(width); tileX += ptrdiff_t(tile_w)) {
        size_t idx = 0;
        for (size_t sy = 0; sy < N; sy += sub_h) {
            for (size_t sx = 0; sx < tile_w; sx += sub_w) {
                for (size_t i = 0; i < sub_h; ++i) {
                    std::memcpy(out + (idx / tile_w) * width + size_t(tileX) + (idx % tile_w),
                                in + (sy + i) * width + size_t(tileX) + sx, sub_w);
                    idx += sub_w;
                }
            }
        }
    }
}

inline void pack_b_weights_by_aie_column_nk(const uint8_t* weights, uint8_t* packed, size_t K, size_t N,
                                            size_t tile_k = 64, size_t tile_n = 128, size_t aie_cols = 8) {
    constexpr size_t bfp_block_bytes = 9;
    const size_t k_blocks = K / 8;
    const size_t k_blocks_per_tile = tile_k / 8;
    const size_t n_groups = N / (tile_n * aie_cols);
    const size_t k_tiles = K / tile_k;
    const size_t blocks_per_col = N * k_blocks / aie_cols;
    const size_t bytes_per_k_tile = k_blocks_per_tile * bfp_block_bytes;
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t col = 0; col < ptrdiff_t(aie_cols); ++col) {
        size_t dst_block = size_t(col) * blocks_per_col;
        for (size_t n_group = 0; n_group < n_groups; ++n_group) {
            for (size_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                for (size_t n = 0; n < tile_n; ++n) {
                    const size_t src_block = size_t(col) * tile_n * k_blocks +
                                             n_group * aie_cols * tile_n * k_blocks +
                                             k_tile * k_blocks_per_tile + n * k_blocks;
                    std::memcpy(packed + dst_block * bfp_block_bytes,
                                weights + src_block * bfp_block_bytes, bytes_per_k_tile);
                    dst_block += k_blocks_per_tile;
                }
            }
        }
    }
}

inline std::vector<uint8_t> pack_b_from_u16_nk256(const uint16_t* W, size_t out, size_t K, size_t N) {
    const size_t nbytes = N * K / 8 * 9;
    std::vector<uint8_t> bfp(nbytes, 0);
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t n = 0; n < ptrdiff_t(out); ++n)
        for (size_t k = 0; k < K; k += 16)
            bfp16ebs8_store2(bfp16_load_bf16(W + size_t(n) * K + k),
                             bfp.data() + (size_t(n) * K + k) / 8 * 9,
                             bfp.data() + (size_t(n) * K + k + 8) / 8 * 9);
    std::vector<uint8_t> shuffled(nbytes);
    shuffle_bfp16_ebs8_along_k(K, N, bfp.data(), shuffled.data());
    std::vector<uint8_t> packed(nbytes);
    pack_b_weights_by_aie_column_nk(shuffled.data(), packed.data(), K, N);
    return packed;
}

// One CLIP-L linear: bf16 W [N_real, K] (out, in). N_pad is the NK_256 N (768 -> 1024).
struct ClipLinearWeight {
    const uint16_t* W;
    std::string stem;
    size_t K, N_real, N_pad;
};

inline std::vector<ClipLinearWeight> clip_linear_weights(const te::ClipTextWeights& w) {
    constexpr size_t D = te::ClipTextWeights::kD, FF = te::ClipTextWeights::kFF;
    std::vector<ClipLinearWeight> out;
    out.reserve(w.layers.size() * 6);
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const auto& L = w.layers[l];
        const std::string p = "encoder_layers_" + std::to_string(l) + "_";
        out.push_back({L.q_w.data(), p + "self_attn_q_proj_weight", D, D, 1024});
        out.push_back({L.k_w.data(), p + "self_attn_k_proj_weight", D, D, 1024});
        out.push_back({L.v_w.data(), p + "self_attn_v_proj_weight", D, D, 1024});
        out.push_back({L.o_w.data(), p + "self_attn_out_proj_weight", D, D, 1024});
        out.push_back({L.fc1_w.data(), p + "mlp_fc1_weight", D, FF, FF});
        out.push_back({L.fc2_w.data(), p + "mlp_fc2_weight", FF, D, 1024});
    }
    return out;
}

inline std::filesystem::path clip_bfp_weight_file(const std::filesystem::path& dir, const std::string& stem) {
    return dir / (stem + "_BFP.bin");
}

inline size_t clip_bfp_bytes(size_t K, size_t N_pad) { return K * N_pad / 8 * 9; }

class ClipNk256Gemm {
public:
    ClipNk256Gemm(npu_manager& manager, size_t M, size_t K, size_t N,
                  const std::filesystem::path& artifacts = "../all_npu_files/flux1_schnell")
        : M_(M), K_(K), N_(N) {
        if (!M || M % 512 || !K || K % 256 || !N || N % 1024)
            throw std::invalid_argument("unsupported CLIP NK_256 GEMM shape");
        const std::string name = "mm_nk256_M" + std::to_string(M) + "_K" +
                                 std::to_string(K) + "_N" + std::to_string(N);
        const auto instructions = artifacts / "insts" / (name + ".txt");
        if (!std::filesystem::is_regular_file(instructions))
            throw std::runtime_error("missing " + instructions.string() +
                                     "; see step 3 of README.md");
        npu_app_desc desc;
        desc.xclbin_name = (artifacts / "xclbins/mm_nk256.xclbin").string();
        desc.app_name = name;
        app_ = manager.create_app(desc);
        app_.instr_seq->from_file(instructions.string());
        A_ = app_.create_bo_buffer<uint8_t>(M * K / 8 * 9, 3);
        C_ = app_.create_bo_buffer<dtype_out>(M * N, 5);
        std::memset(A_.data(), 0, A_.size());
        a_slab_bytes_ = 128 * K / 8 * 9;
        b_bytes_ = K * N / 8 * 9;
    }

    struct Times {
        double pack_a = 0, pack_b = 0, sync = 0, npu = 0, bias = 0;
        int calls = 0;
        double linear() const { return pack_a + pack_b + sync + npu + bias; }
        void reset() { *this = {}; }
    } times;

    // Load a pre-packed B file (tools/convert_clip_bfp.cpp) onto a BO. No runtime pack.
    void load_packed(const uint16_t* W, const std::filesystem::path& file) {
        if (!W || preloaded_.count(W)) return;
        std::ifstream f(file, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streamoff(b_bytes_))
            throw std::runtime_error("missing or incorrectly sized CLIP BFP weight: " + file.string() +
                                     "; run make weights");
        auto bo = std::make_unique<buffer<uint8_t>>(app_.create_bo_buffer<uint8_t>(b_bytes_, 4));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(bo->data()), std::streamsize(b_bytes_)))
            throw std::runtime_error("failed to read CLIP BFP weight: " + file.string());
        if (lora_) lora_->merge(file, bo->data(), K_, N_);
        bo->sync_to_device();
        preloaded_.emplace(W, std::move(bo));
    }

    // y = x W^T + b for the first T rows. W is [out, in] bf16; in must equal K_,
    // out <= N_ (768 padded to 1024, 3072 unpadded). B must already be load_packed().
    void linear(const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias,
                size_t in, size_t out, uint16_t* y) {
        if (!T || T > M_ || in != K_ || !out || out > N_ || (bias && !out))
            throw std::invalid_argument("CLIP NK_256 linear size mismatch");
        const auto it = preloaded_.find(W);
        if (it == preloaded_.end())
            throw std::runtime_error("CLIP NK_256: weight not loaded; call use_bfp_weights() first");
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        pack_a_rows_nk256(x, T, K_, A_.data());
        const auto t1 = clock::now();
        if (!a_device_ready_) {
            A_.sync_to_device();
            a_device_ready_ = true;
        } else {
            A_.sync_to_device(a_slab_bytes_);
        }
        const auto t2 = clock::now();
        app_(A_, *it->second, C_);
        const auto t3 = clock::now();
        C_.sync_from_device(T * N_ * sizeof(dtype_out));
        const auto t4 = clock::now();
        add_bias_crop(T, out, bias, y);
        const auto t5 = clock::now();
        auto ms = [](clock::time_point a, clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        times.pack_a += ms(t0, t1);
        times.sync += ms(t1, t2) + ms(t3, t4);
        times.npu += ms(t2, t3);
        times.bias += ms(t4, t5);
        ++times.calls;
    }

    const char* label() const {
        if (K_ == 768 && N_ == 1024) return "qkvo 512x768x1024";
        if (K_ == 768 && N_ == 3072) return "fc1  512x768x3072";
        if (K_ == 3072 && N_ == 1024) return "fc2  512x3072x1024";
        return "gemm";
    }

    void print_times(std::ostream& os) const {
        os << std::fixed << std::setprecision(3)
           << "  " << std::left << std::setw(22) << label() << std::right
           << " n=" << std::setw(2) << times.calls
           << "  NPU " << std::setw(7) << times.npu << " ms"
           << "  (" << std::setw(6) << (times.calls ? times.npu / times.calls : 0) << " ms/call)"
           << "  packA " << std::setw(7) << times.pack_a
           << "  packB " << std::setw(7) << times.pack_b
           << "  sync " << std::setw(7) << times.sync
           << "  bias " << std::setw(6) << times.bias
           << "  linear " << std::setw(7) << times.linear() << " ms\n";
    }

private:
    void add_bias_crop(size_t T, size_t out, const uint16_t* bias, uint16_t* y) const {
        for (size_t i = 0; i < T; ++i) {
            const auto* crow = reinterpret_cast<const uint16_t*>(C_.data() + i * N_);
            uint16_t* yrow = y + i * out;
            size_t j = 0;
            for (; j + 16 <= out; j += 16) {
                __m512 acc = bfp16_load_bf16(crow + j);
                if (bias) acc = _mm512_add_ps(acc, bfp16_load_bf16(bias + j));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(yrow + j),
                                    (__m256i)_mm512_cvtneps_pbh(acc));
            }
            for (; j < out; ++j) {
                float acc = float(C_[i * N_ + j]);
                if (bias) acc += float(std::bit_cast<std::bfloat16_t>(bias[j]));
                yrow[j] = std::bit_cast<uint16_t>(std::bfloat16_t(acc));
            }
        }
    }

    size_t M_, K_, N_;
    size_t a_slab_bytes_ = 0, b_bytes_ = 0;
    bool a_device_ready_ = false;
    lora_bfp::Lora* lora_ = nullptr;
public:
    // Merge this LoRA into every weight load_packed() reads.
    void set_lora(lora_bfp::Lora* lora) { lora_ = lora; }
private:
    npu_app app_;
    buffer<uint8_t> A_;
    buffer<dtype_out> C_;
    std::unordered_map<const uint16_t*, std::unique_ptr<buffer<uint8_t>>> preloaded_;
};

struct ClipNk256Gemms {
    ClipNk256Gemm qkvo;  // [77, 768] x [768, 768]  -> NPU 512 x 768 x 1024
    ClipNk256Gemm fc1;   // [77, 768] x [768, 3072] -> NPU 512 x 768 x 3072
    ClipNk256Gemm fc2;   // [77, 3072] x [3072, 768] -> NPU 512 x 3072 x 1024

    ClipNk256Gemms(npu_manager& manager, const std::filesystem::path& artifacts = "../all_npu_files/flux1_schnell")
        : qkvo(manager, 512, 768, 1024, artifacts),
          fc1(manager, 512, 768, 3072, artifacts),
          fc2(manager, 512, 3072, 1024, artifacts) {}

    void linear(const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias,
                size_t in, size_t out, uint16_t* y) {
        if (in == 768 && out == 768) qkvo.linear(x, T, W, bias, in, out, y);
        else if (in == 768 && out == 3072) fc1.linear(x, T, W, bias, in, out, y);
        else if (in == 3072 && out == 768) fc2.linear(x, T, W, bias, in, out, y);
        else throw std::invalid_argument("CLIP NK_256: unexpected linear " +
                                         std::to_string(in) + "x" + std::to_string(out));
    }

    void set_lora(lora_bfp::Lora* lora) {
        for (auto* g : {&qkvo, &fc1, &fc2}) g->set_lora(lora);
    }

    void use_bfp_weights(const te::ClipTextWeights& w, const std::filesystem::path& dir) {
        for (const auto& lw : clip_linear_weights(w)) {
            const auto file = clip_bfp_weight_file(dir, lw.stem);
            const size_t n = clip_bfp_bytes(lw.K, lw.N_pad);
            if (!std::filesystem::is_regular_file(file) || std::filesystem::file_size(file) != n)
                throw std::runtime_error("missing or incorrectly sized " + file.string() +
                                         "; run make weights");
            if (lw.K == 768 && lw.N_pad == 1024) qkvo.load_packed(lw.W, file);
            else if (lw.K == 768 && lw.N_pad == 3072) fc1.load_packed(lw.W, file);
            else if (lw.K == 3072 && lw.N_pad == 1024) fc2.load_packed(lw.W, file);
            else throw std::invalid_argument("CLIP NK_256: unexpected packed shape");
        }
    }

    void reset_times() {
        qkvo.times.reset();
        fc1.times.reset();
        fc2.times.reset();
    }

    void print_times(std::ostream& os, const std::string& title) const {
        os << "==== " << title << " ====\n";
        qkvo.print_times(os);
        fc1.print_times(os);
        fc2.print_times(os);
        const double npu = qkvo.times.npu + fc1.times.npu + fc2.times.npu;
        const double linear = qkvo.times.linear() + fc1.times.linear() + fc2.times.linear();
        const int n = qkvo.times.calls + fc1.times.calls + fc2.times.calls;
        os << std::fixed << std::setprecision(3)
           << "  TOTAL NPU kernel          " << npu << " ms  (" << n << " GEMMs)\n"
           << "  TOTAL linear (pack+sync+NPU+bias) " << linear << " ms\n";
    }
};
