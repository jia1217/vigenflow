#pragma once

// LoRA merged straight into the packed BFP16 GEMM weights, in place, as they are read.
//
// A LoRA adds s * B A to a linear's weight W [N, K] (B [N, r], A [r, K], s = --lora_scale * alpha / r).
// Here W exists only as BFP16 (v8bfp16ebs8: one shared exponent + eight int8 mantissas) in the
// mm_bias device layout written by pack_b_bfp16_mm_bias (t5_bfp_gemm.hpp). Every 8-value block is
// decoded (exactly), the delta added in float, and the block encoded again: shared exponent = the
// largest float exponent of the 8 new values, mantissas rounded to nearest even. The converter
// floored the base values; flooring again would add a second -0.5 step bias to every merged
// weight. The base values are already on the grid, so each weight moves by its delta rounded to
// whole steps of its block.
//
// Layout (pack_b_bfp16_mm_bias): per AIE column (8), per 1024-row group, per 64-wide K tile, 128
// chunks of 72 bytes. Chunk nn of (col, group, tile) holds 8 blocks, one per row
// group*1024 + col*128 + 16*(nn/16) + 8*(nn%2) + s (s = 0..7), all for K block 8*tile + (nn%16)/2.
// So 16 consecutive chunks cover one 16-row x 64-K tile, which is the unit of work below.
//
// Files: safetensors with plain LoRA modules (A [r, K], B [N, r], optional alpha; BF16, F16 or F32)
// in diffusers/PEFT, kohya or ComfyUI naming (see Lora). Each module maps to one or more diffusers
// weights (FLUX.1's fused qkv / linear1 split by rows); the diffusers name with dots as underscores
// is the weight file stem: <weight dir>/<stem>_weight_BFP.bin. Z-Image keeps its adaLN linears in
// bf16 (denoising/bf16_parts/<stem>_weight_bf16_u16.bin, [K, N] row-major); those merge there
// instead. All pieces landing on one weight are merged in one pass, ranks stacked, so each weight is
// rounded once.
//
// LoKr (LyCORIS; AI-Toolkit writes it too): <module>.lokr_w1 [a, c] and .lokr_w2 [p, q], either one
// possibly stored as .lokr_wX_a @ .lokr_wX_b. The delta kron(w1, w2) [a p, c q] is full rank, so it
// is not stacked into B A; each 16 x 64 tile adds it directly before the blocks are encoded again.
// Scale: --lora_scale, times alpha / rank only when a factor is decomposed (LyCORIS, ComfyUI).
// Tucker LoKr (lokr_t2, convolutions) is not supported.
//
// LoHa (LyCORIS): <module>.hada_w1_a [N, d] @ .hada_w1_b [d, K] times, element by element,
// .hada_w2_a @ .hada_w2_b; scale --lora_scale * alpha / d (1 without alpha, as ComfyUI). Full
// differences (LyCORIS "full"): <module>.diff [N, K], scale --lora_scale. Both are full rank and are
// added per tile like LoKr. Bias and norm differences (.diff_b, 1-D .diff) are skipped and counted
// in summary(); Tucker LoHa (hada_t1/t2) and DoRA (dora_scale) are not supported.

#include <immintrin.h>
#include <omp.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lora_bfp {

// ---- one block pair: decode, add, encode -------------------------------------------------------
//
// Encoding picks the smallest shared exponent at which all 8 rounded mantissas fit in [-128, 127]:
// the largest float exponent of the block minus one first (only a value of exactly -128 steps
// fits there, which the flooring converter produces), then that exponent, then one more (a value
// rounded up to 128). So a zero delta leaves every value as it was.
//
// Rounding::nearest rounds to nearest even. Rounding::stochastic (experimental) rounds down or up
// with probability given by the fraction, from a hash of the block's position, so the result is
// reproducible: a delta smaller than half a step then still moves its weight with a probability
// proportional to its size, and survives on average instead of vanishing.

enum class Rounding { nearest, stochastic };

// 32-bit integer hash (lowbias32).
inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// Uniform [0, 1) for each of 16 lanes: hash of seed + lane.
inline __m512 dither16(uint32_t seed) {
    __m512i x = _mm512_add_epi32(_mm512_set1_epi32(int(seed)), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));
    x = _mm512_mullo_epi32(x, _mm512_set1_epi32(int(0x7feb352dU)));
    x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 15));
    x = _mm512_mullo_epi32(x, _mm512_set1_epi32(int(0x846ca68bU)));
    x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(x, 8)), _mm512_set1_ps(1.0f / 16777216.0f));
}

// Rare blocks whose exponent is too small for the bit tricks below (zero or near-denormal values).
// `seed` is the lane-0 dither seed, as in merge_block_pair.
inline void merge_block_scalar(uint8_t* blk, const float* d, Rounding rounding, uint32_t seed) {
    double v[8];
    for (int i = 0; i < 8; ++i)
        v[i] = std::ldexp(double(int8_t(blk[1 + i])), int(blk[0]) - 133) + double(d[i]);
    int e = 0;
    for (int i = 0; i < 8; ++i) {
        const float f = float(v[i]);
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        e = std::max<int>(e, (bits >> 23) & 0xFF);
    }
    for (e = std::max(e - 1, 0);; ++e) {
        int q[8];
        bool fits = true;
        for (int i = 0; i < 8; ++i) {
            const double x = std::ldexp(v[i], 133 - e);
            q[i] = int(rounding == Rounding::nearest ? std::rint(x)
                                                    : std::floor(x + double(hash32(seed + uint32_t(i)) >> 8) / 16777216.0));
            fits &= q[i] >= -128 && q[i] <= 127;
        }
        if (!fits) continue;
        blk[0] = uint8_t(e);
        for (int i = 0; i < 8; ++i) blk[1 + i] = uint8_t(int8_t(q[i]));
        return;
    }
}

// Blocks b0 and b1 (9 bytes each) += d0[0..8), d1[0..8). Lanes 0-7 are b0, 8-15 are b1.
template <Rounding R>
inline void merge_block_pair(uint8_t* b0, uint8_t* b1, const float* d0, const float* d1, uint32_t seed) {
    const int e0 = b0[0], e1 = b1[0];
    if (e0 < 7 || e1 < 7) {
        merge_block_scalar(b0, d0, R, seed);
        merge_block_scalar(b1, d1, R, seed + 8);
        return;
    }
    uint64_t m0, m1;
    std::memcpy(&m0, b0 + 1, 8);
    std::memcpy(&m1, b1 + 1, 8);
    // Decode: mantissa * 2^(e - 133), exact.
    const __m512i e_dec = _mm512_mask_blend_epi32(__mmask16(0xFF00), _mm512_set1_epi32(e0 - 6), _mm512_set1_epi32(e1 - 6));
    __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x(int64_t(m1), int64_t(m0)))),
                             _mm512_castsi512_ps(_mm512_slli_epi32(e_dec, 23)));
    v = _mm512_add_ps(v, _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(d0)), _mm256_loadu_ps(d1), 1));

    // Largest float exponent per 8 lanes (as bfp16ebs8_store2): 128-bit lane swap, then 64, then 32.
    const __m512i exp = _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(v), 23), _mm512_set1_epi32(0xFF));
    __m512i mx = _mm512_max_epi32(exp, _mm512_shuffle_i32x4(exp, exp, _MM_SHUFFLE(2, 3, 0, 1)));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_CDAB));
    if (_mm512_cmplt_epi32_mask(mx, _mm512_set1_epi32(8))) {
        merge_block_scalar(b0, d0, R, seed);
        merge_block_scalar(b1, d1, R, seed + 8);
        return;
    }
    __m512 u = _mm512_setzero_ps();
    if constexpr (R == Rounding::stochastic) u = dither16(seed);
    auto quantize = [&](__m512i e) {
        // x = v * 2^(133 - e), exact
        const __m512 x = _mm512_mul_ps(v, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(260), e), 23)));
        if constexpr (R == Rounding::nearest)
            return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        else
            return _mm512_roundscale_ps(_mm512_add_ps(x, u), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    };
    const __m512i one = _mm512_set1_epi32(1);
    __m512i e = _mm512_sub_epi32(mx, one);
    __m512 q = quantize(e);
    for (int attempt = 0; attempt < 2; ++attempt) {
        const __mmask16 bad = _mm512_cmp_ps_mask(q, _mm512_set1_ps(127.0f), _CMP_GT_OQ) |
                              _mm512_cmp_ps_mask(q, _mm512_set1_ps(-128.0f), _CMP_LT_OQ);
        if (!bad) break;
        const __mmask16 redo = __mmask16(((bad & 0x00FF) ? 0x00FF : 0) | ((bad & 0xFF00) ? 0xFF00 : 0));
        e = _mm512_mask_add_epi32(e, redo, e, one);
        q = _mm512_mask_mov_ps(q, redo, quantize(e));
    }
    const __m128i bytes = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(q));
    b0[0] = uint8_t(_mm512_cvtsi512_si32(e));
    b1[0] = uint8_t(_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(e, 2)));
    const uint64_t q0 = uint64_t(_mm_cvtsi128_si64(bytes)), q1 = uint64_t(_mm_extract_epi64(bytes, 1));
    std::memcpy(b0 + 1, &q0, 8);
    std::memcpy(b1 + 1, &q1, 8);
}

// ---- packed matrix merge -----------------------------------------------------------------------

// Adds nothing: plain LoRA merges.
struct NoDense {
    void operator()(size_t, size_t, size_t, float (*)[64]) const {}
};

// packed: a [N, K] weight in the mm_bias layout. A: [r, K] float. B: [rows, r] float, already
// scaled; row i of B is row i of this matrix, rows >= `rows` get no delta (their bytes stay as they
// are). `seed` makes the stochastic dither differ between matrices. dense(row_first, live, k0, d)
// adds further terms (LoKr, LoHa, full differences) to d[i][j] for rows row_first + i (i < live),
// K columns k0 + j.
template <Rounding R, class Dense = NoDense>
inline void merge_packed_impl(uint8_t* packed, size_t K, size_t N, const float* A, const float* B, size_t rows,
                              size_t r, int threads, uint32_t seed, const Dense& dense = {}) {
    const size_t k_tiles = K / 64, n_groups = N / 1024;
    const size_t tiles = 8 * n_groups * k_tiles * 8;  // (col, group, k tile, 16-row group)
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (size_t item = 0; item < tiles; ++item) {
        const size_t g16 = item % 8, unit = item / 8;
        const size_t t = unit % k_tiles, col_group = unit / k_tiles;
        const size_t group = col_group % n_groups, col = col_group / n_groups;
        const size_t row_first = group * 1024 + col * 128 + g16 * 16;
        if (row_first >= rows) continue;
        const size_t live = std::min<size_t>(16, rows - row_first);

        // delta [16, 64] for rows row_first.., K columns 64 t..
        alignas(64) float d[16][64];
        for (size_t i = 0; i < 16; i += 2) {
            __m512 acc[2][4];
            for (auto& a : acc)
                for (auto& x : a) x = _mm512_setzero_ps();
            if (i < live) {
                const float* b0 = B + (row_first + i) * r;
                const float* b1 = i + 1 < live ? b0 + r : nullptr;
                for (size_t q = 0; q < r; ++q) {
                    const float* a = A + q * K + t * 64;
                    const __m512 w0 = _mm512_set1_ps(b0[q]), w1 = _mm512_set1_ps(b1 ? b1[q] : 0.0f);
                    for (int j = 0; j < 4; ++j) {
                        const __m512 aj = _mm512_loadu_ps(a + 16 * j);
                        acc[0][j] = _mm512_fmadd_ps(w0, aj, acc[0][j]);
                        acc[1][j] = _mm512_fmadd_ps(w1, aj, acc[1][j]);
                    }
                }
            }
            for (int j = 0; j < 4; ++j) {
                _mm512_store_ps(&d[i][16 * j], acc[0][j]);
                _mm512_store_ps(&d[i + 1][16 * j], acc[1][j]);
            }
        }
        dense(row_first, live, t * 64, d);

        uint8_t* chunks = packed + (unit * 128 + g16 * 16) * 72;
        for (size_t c = 0; c < 16; ++c) {  // chunk: rows 8 (c % 2) + s, K block c / 2
            const size_t h = c % 2, kb = c / 2;
            uint8_t* chunk = chunks + c * 72;
            const uint32_t chunk_seed = hash32(seed ^ uint32_t((unit * 128 + g16 * 16 + c) * 64));
            for (size_t s = 0; s < 8; s += 2) {
                const size_t i = 8 * h + s;
                if (i >= live) break;
                if (i + 1 < live) {
                    merge_block_pair<R>(chunk + 9 * s, chunk + 9 * (s + 1), &d[i][8 * kb], &d[i + 1][8 * kb],
                                        chunk_seed + uint32_t(8 * s));
                } else {
                    merge_block_scalar(chunk + 9 * s, &d[i][8 * kb], R, chunk_seed + uint32_t(8 * s));
                }
            }
        }
    }
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void merge_packed(uint8_t* packed, size_t K, size_t N, const float* A, const float* B, size_t rows, size_t r,
                         int threads, Rounding rounding = Rounding::nearest, uint32_t seed = 0) {
    if (K % 64 || N % 1024 || !r) throw std::invalid_argument("lora merge: unsupported packed shape");
    if (rounding == Rounding::nearest)
        merge_packed_impl<Rounding::nearest>(packed, K, N, A, B, rows, r, threads, seed);
    else
        merge_packed_impl<Rounding::stochastic>(packed, K, N, A, B, rows, r, threads, seed);
}

// The same with `dense` adding terms per tile (see merge_packed_impl); r may be 0.
template <class Dense>
inline void merge_packed_dense(uint8_t* packed, size_t K, size_t N, const float* A, const float* B, size_t rows,
                               size_t r, int threads, Rounding rounding, uint32_t seed, const Dense& dense) {
    if (K % 64 || N % 1024) throw std::invalid_argument("lora merge: unsupported packed shape");
    if (rounding == Rounding::nearest)
        merge_packed_impl<Rounding::nearest>(packed, K, N, A, B, rows, r, threads, seed, dense);
    else
        merge_packed_impl<Rounding::stochastic>(packed, K, N, A, B, rows, r, threads, seed, dense);
}

// ---- LoRA file --------------------------------------------------------------------------------

enum class Dtype { BF16, F16, F32 };

inline float to_float(const uint8_t* base, Dtype dt, size_t i) {
    switch (dt) {
    case Dtype::BF16: {
        uint16_t h;
        std::memcpy(&h, base + 2 * i, 2);
        const uint32_t u = uint32_t(h) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    case Dtype::F16: {
        uint16_t h;
        std::memcpy(&h, base + 2 * i, 2);
        return _cvtsh_ss(h);
    }
    case Dtype::F32: {
        float f;
        std::memcpy(&f, base + 4 * i, 4);
        return f;
    }
    }
    return 0.0f;
}

// Where part of a FLUX.1 module (original / kohya naming) lands among the diffusers weights:
// rows [src_row, src_row + rows) of its B add to rows [dst_row, dst_row + rows) of `target`.
struct FluxPiece {
    std::string target;  // diffusers module name, e.g. transformer_blocks.3.attn.to_q
    size_t src_row, dst_row, rows;
};

// Original FLUX.1 module ("double_blocks.3.img_attn.qkv" or "double_blocks_3_img_attn_qkv") ->
// its diffusers pieces. h is the hidden size (3072), n_out the module's output rows. Fused layers
// split by rows as diffusers' converter does: qkv -> q, k, v; single linear1 -> q, k, v, mlp; the
// final adaLN modulation stores (shift, scale) where diffusers stores (scale, shift). Returns an
// empty list for a name it does not know.
inline std::vector<FluxPiece> flux_original_pieces(std::string name, size_t h, size_t n_out) {
    std::replace(name.begin(), name.end(), '.', '_');
    auto starts = [&](const std::string& p) { return name.rfind(p, 0) == 0; };
    auto whole = [&](const std::string& t) { return std::vector<FluxPiece>{{t, 0, 0, n_out}}; };
    for (const std::string kind : {"double_blocks_", "single_blocks_"}) {
        if (!starts(kind)) continue;
        const size_t p = name.find('_', kind.size());
        if (p == std::string::npos) return {};
        const std::string idx = name.substr(kind.size(), p - kind.size()), part = name.substr(p + 1);
        if (idx.empty() || idx.find_first_not_of("0123456789") != std::string::npos) return {};
        if (kind == "double_blocks_") {
            const std::string b = "transformer_blocks." + idx + ".";
            if (part == "img_attn_qkv" || part == "txt_attn_qkv") {
                const bool img = part[0] == 'i';
                const char* q = img ? "attn.to_q" : "attn.add_q_proj";
                const char* k = img ? "attn.to_k" : "attn.add_k_proj";
                const char* v = img ? "attn.to_v" : "attn.add_v_proj";
                if (n_out != 3 * h) return {};
                return {{b + q, 0, 0, h}, {b + k, h, 0, h}, {b + v, 2 * h, 0, h}};
            }
            if (part == "img_attn_proj") return whole(b + "attn.to_out.0");
            if (part == "txt_attn_proj") return whole(b + "attn.to_add_out");
            if (part == "img_mlp_0") return whole(b + "ff.net.0.proj");
            if (part == "img_mlp_2") return whole(b + "ff.net.2");
            if (part == "txt_mlp_0") return whole(b + "ff_context.net.0.proj");
            if (part == "txt_mlp_2") return whole(b + "ff_context.net.2");
            if (part == "img_mod_lin") return whole(b + "norm1.linear");
            if (part == "txt_mod_lin") return whole(b + "norm1_context.linear");
            return {};
        }
        const std::string b = "single_transformer_blocks." + idx + ".";
        if (part == "linear1") {
            if (n_out <= 3 * h) return {};
            return {{b + "attn.to_q", 0, 0, h}, {b + "attn.to_k", h, 0, h}, {b + "attn.to_v", 2 * h, 0, h},
                    {b + "proj_mlp", 3 * h, 0, n_out - 3 * h}};
        }
        if (part == "linear2") return whole(b + "proj_out");
        if (part == "modulation_lin") return whole(b + "norm.linear");
        return {};
    }
    if (name == "final_layer_adaLN_modulation_1" && n_out % 2 == 0)
        return {{"norm_out.linear", n_out / 2, 0, n_out / 2}, {"norm_out.linear", 0, n_out / 2, n_out / 2}};
    return {};
}

// Which packed weight layout a LoRA's module names belong to. The BFP16 block merge is the same for all;
// only the name map and K/N padding differ.
enum class Arch { flux1, flux2, zimage };

inline const char* arch_name(Arch arch) {
    switch (arch) {
    case Arch::flux1: return "FLUX.1";
    case Arch::flux2: return "FLUX.2";
    case Arch::zimage: return "Z-Image";
    }
    return "model";
}

inline size_t ceil_multiple(size_t value, size_t multiple) { return (value + multiple - 1) / multiple * multiple; }

// Packed GEMM dims. Z-Image rounds K up to 512 and N up to 1024; the LoRA
// update covers the real rows and columns, and the padding stays zero.
inline void packed_kn(Arch arch, size_t logical_k, size_t logical_n, size_t& K, size_t& N) {
    K = logical_k;
    N = logical_n;
    if (arch == Arch::zimage) {
        K = ceil_multiple(logical_k, 512);
        N = ceil_multiple(logical_n, 1024);
    }
}

inline bool ends_with_name(const std::string& name, const std::string& dotted) {
    std::string underscored = dotted;
    std::replace(underscored.begin(), underscored.end(), '.', '_');
    auto tail = [&](const std::string& suffix) {
        return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    return name == dotted || name == underscored || tail("." + dotted) || tail("_" + underscored);
}

inline std::string without_name(const std::string& name, const std::string& dotted) {
    std::string underscored = dotted;
    std::replace(underscored.begin(), underscored.end(), '.', '_');
    if (name.size() >= dotted.size() && name.compare(name.size() - dotted.size(), dotted.size(), dotted) == 0)
        return name.substr(0, name.size() - dotted.size());
    if (name.size() >= underscored.size() &&
        name.compare(name.size() - underscored.size(), underscored.size(), underscored) == 0)
        return name.substr(0, name.size() - underscored.size());
    return name;
}

// FLUX.2 single blocks train one to_qkv_mlp_proj: [q, k, v, mlp], attention square in K.
// This host multiplies Q, K and V from their own files and the MLP from to_qkv_mlp_proj, which
// holds only the rows after those three slices.
inline std::vector<FluxPiece> flux2_pieces(const std::string& name, size_t K, size_t n_out) {
    // A double block's fused qkv from the original naming (flux2_from_original): q, k, v rows.
    for (const bool text : {false, true}) {
        const char* fused = text ? "attn.add_qkv" : "attn.to_qkv";
        if (!ends_with_name(name, fused)) continue;
        if (K == 0 || n_out != 3 * K) return {};
        const std::string prefix = without_name(name, fused);
        return {{prefix + (text ? "attn.add_q_proj" : "attn.to_q"), 0, 0, K},
                {prefix + (text ? "attn.add_k_proj" : "attn.to_k"), K, 0, K},
                {prefix + (text ? "attn.add_v_proj" : "attn.to_v"), 2 * K, 0, K}};
    }
    if (ends_with_name(name, "attn.to_qkv_mlp_proj")) {
        if (K == 0 || n_out <= 3 * K) return {};
        const std::string prefix = without_name(name, "attn.to_qkv_mlp_proj");
        return {{prefix + "attn.to_q", 0, 0, K},
                {prefix + "attn.to_k", K, 0, K},
                {prefix + "attn.to_v", 2 * K, 0, K},
                {prefix + "attn.to_qkv_mlp_proj", 3 * K, 0, n_out - 3 * K}};
    }
    return {{name, 0, 0, n_out}};
}

// Original FLUX.2 module (ComfyUI "double_blocks.3.img_attn.qkv", kohya "double_blocks_3_img_attn_qkv") ->
// its diffusers name, or "" for a name it does not know. A double block's qkv becomes attn.to_qkv or
// attn.add_qkv, which flux2_pieces splits; single linear1 is attn.to_qkv_mlp_proj.
inline std::string flux2_from_original(std::string name) {
    std::replace(name.begin(), name.end(), '.', '_');
    for (const std::string kind : {"double_blocks_", "single_blocks_"}) {
        if (name.rfind(kind, 0) != 0) continue;
        const size_t p = name.find('_', kind.size());
        if (p == std::string::npos) return "";
        const std::string idx = name.substr(kind.size(), p - kind.size()), part = name.substr(p + 1);
        if (idx.empty() || idx.find_first_not_of("0123456789") != std::string::npos) return "";
        if (kind == "single_blocks_") {
            const std::string b = "single_transformer_blocks." + idx + ".";
            if (part == "linear1") return b + "attn.to_qkv_mlp_proj";
            if (part == "linear2") return b + "attn.to_out";
            return "";
        }
        const std::string b = "transformer_blocks." + idx + ".";
        if (part == "img_attn_qkv") return b + "attn.to_qkv";
        if (part == "txt_attn_qkv") return b + "attn.add_qkv";
        if (part == "img_attn_proj") return b + "attn.to_out.0";
        if (part == "txt_attn_proj") return b + "attn.to_add_out";
        if (part == "img_mlp_0") return b + "ff.linear_in";
        if (part == "img_mlp_2") return b + "ff.linear_out";
        if (part == "txt_mlp_0") return b + "ff_context.linear_in";
        if (part == "txt_mlp_2") return b + "ff_context.linear_out";
        return "";
    }
    if (name == "img_in") return "x_embedder";
    if (name == "txt_in") return "context_embedder";
    if (name == "final_layer_linear") return "proj_out";
    if (name == "double_stream_modulation_img_lin") return "double_stream_modulation_img.linear";
    if (name == "double_stream_modulation_txt_lin") return "double_stream_modulation_txt.linear";
    if (name == "single_stream_modulation_lin") return "single_stream_modulation.linear";
    return "";
}

// Packed as bf16 on this host, so a LoRA on them is counted and skipped.
inline bool flux2_kept_in_bf16(const std::string& name) {
    if (name == "x_embedder" || name == "context_embedder" || name == "proj_out") return true;
    return ends_with_name(name, "double_stream_modulation_img.linear") ||
           ends_with_name(name, "double_stream_modulation_txt.linear") ||
           ends_with_name(name, "single_stream_modulation.linear");
}

// Which weight set a target belongs to.
enum class Component { transformer, clip, t5 };

// Text-encoder module -> its weight file stem in this host's naming, or false. Works on any of
// lora_te1_text_model_encoder_layers_3_self_attn_q_proj (kohya CLIP-L),
// lora_te3_encoder_block_3_layer_0_SelfAttention_q (kohya T5, sd-scripts' FLUX prefix),
// text_encoder.text_model.encoder.layers.3.self_attn.q_proj / text_encoder_2.encoder.block.3...
// (diffusers) and text_encoders.clip_l.transformer.text_model... (ComfyUI):
//   CLIP-L  encoder_layers_<i>_{self_attn_{q,k,v,out}_proj, mlp_fc1, mlp_fc2}
//   T5      block_<i>_layer_0_SelfAttention_{q,k,v,o}, block_<i>_layer_1_DenseReluDense_{wi_0,wi_1,wo}
inline bool text_encoder_target(std::string name, Component& component, std::string& stem) {
    std::replace(name.begin(), name.end(), '.', '_');
    auto tail_after = [&](const std::string& marker, std::string& tail) {
        const size_t p = name.find(marker);
        if (p == std::string::npos) return false;
        tail = name.substr(p + marker.size());
        return true;
    };
    auto split_index = [](const std::string& tail, std::string& idx, std::string& rest) {
        const size_t p = tail.find('_');
        if (p == std::string::npos || p == 0) return false;
        idx = tail.substr(0, p);
        rest = tail.substr(p + 1);
        return idx.find_first_not_of("0123456789") == std::string::npos;
    };
    std::string tail, idx, rest;
    if (tail_after("text_model_encoder_layers_", tail) && split_index(tail, idx, rest)) {
        for (const char* part : {"self_attn_q_proj", "self_attn_k_proj", "self_attn_v_proj", "self_attn_out_proj",
                                 "mlp_fc1", "mlp_fc2"})
            if (rest == part) {
                component = Component::clip;
                stem = "encoder_layers_" + idx + "_" + rest;
                return true;
            }
        return false;
    }
    if (tail_after("encoder_block_", tail) && split_index(tail, idx, rest)) {
        for (const char* part : {"layer_0_SelfAttention_q", "layer_0_SelfAttention_k", "layer_0_SelfAttention_v",
                                 "layer_0_SelfAttention_o", "layer_1_DenseReluDense_wi_0", "layer_1_DenseReluDense_wi_1",
                                 "layer_1_DenseReluDense_wo"})
            if (rest == part) {
                component = Component::t5;
                stem = "block_" + idx + "_" + rest;
                return true;
            }
    }
    return false;
}

// Weight folders the LoRA can merge into: <dir>/<stem>_weight_BFP.bin. An empty folder means that
// part of a LoRA is skipped (and counted).
struct WeightDirs {
    std::filesystem::path transformer, clip, t5;
};

// One LoRA file to merge, at its strength; `name` labels it in messages (empty: the file name).
struct LoraSpec {
    std::filesystem::path file;
    float scale = 1.0f;
    std::string name;
};

class Lora {
public:
    // Reads the safetensors header and checks every module against its weight file in the
    // weight folders. Throws with a readable message on anything unsupported.
    //
    // Key formats (A = lora_A / lora_down [r, K], B = lora_B / lora_up [N, r], optional .alpha,
    // without it alpha = r):
    //   diffusers / PEFT  transformer.transformer_blocks.3.attn.to_q.lora_A.weight
    //                     (also prefixed base_model.model., or lycoris_ / lora_transformer_ with underscores;
    //                     PEFT keys with one adapter name, .lora_A.default.weight, as DiffSynth saves them)
    //   kohya             lora_unet_double_blocks_3_img_attn_qkv.lora_down.weight
    //   ComfyUI           diffusion_model.double_blocks.3.img_attn.qkv.lora_A.weight
    //   LoKr              any of these module names with .lokr_w1 / .lokr_w2 (see the file comment)
    //   LoHa, full diff   any of these module names with .hada_w1_a/_b, .hada_w2_a/_b or .diff
    // Text-encoder modules (lora_te*, text_encoder*) go to CLIP-L and T5 (text_encoder_target);
    // without a folder for them, or for a text-encoder layer this host does not have, they are skipped
    // and counted in summary().
    //
    // Several LoRAs can be merged at once: every module of every file adds its change, and each
    // weight is merged (and rounded) once with all of them stacked.
    Lora(const std::filesystem::path& file, float user_scale, const std::filesystem::path& transformer_dir,
         Rounding rounding = Rounding::nearest, Arch arch = Arch::flux1)
        : Lora(std::vector<LoraSpec>{{file, user_scale, {}}}, WeightDirs{transformer_dir, {}, {}}, rounding, arch) {}

    Lora(const std::filesystem::path& file, float user_scale, const WeightDirs& dirs,
         Rounding rounding = Rounding::nearest, Arch arch = Arch::flux1)
        : Lora(std::vector<LoraSpec>{{file, user_scale, {}}}, dirs, rounding, arch) {}

    Lora(const std::vector<LoraSpec>& specs, const WeightDirs& dirs, Rounding rounding = Rounding::nearest,
         Arch arch = Arch::flux1)
        : rounding_(rounding), dirs_(dirs), arch_(arch) {
        for (const LoraSpec& spec : specs) add_file(spec);
    }

    ~Lora() {
        for (const auto& [p, n] : maps_) ::munmap(const_cast<uint8_t*>(p), n);
    }
    Lora(const Lora&) = delete;
    Lora& operator=(const Lora&) = delete;

private:
    void add_file(const LoraSpec& spec) {
        const std::filesystem::path& file = spec.file;
        FileInfo info;
        info.label = spec.name.empty() ? file.filename().string() : spec.name + " (" + file.filename().string() + ")";
        info.scale = spec.scale;
        const int fd = ::open(file.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open LoRA file " + file.string());
        struct stat st {};
        ::fstat(fd, &st);
        const size_t size = size_t(st.st_size);
        void* p = size ? ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map LoRA file " + file.string());
        const uint8_t* map = static_cast<const uint8_t*>(p);
        maps_.push_back({map, size});

        uint64_t header_bytes = 0;
        if (size < 8) throw std::runtime_error("not a safetensors file: " + file.string());
        std::memcpy(&header_bytes, map, 8);
        if (8 + header_bytes > size) throw std::runtime_error("bad safetensors header: " + file.string());
        nlohmann::json header;
        try {
            header = nlohmann::json::parse(map + 8, map + 8 + header_bytes);
        } catch (const std::exception&) {
            throw std::runtime_error("not a safetensors file: " + file.string());
        }
        const uint8_t* data = map + 8 + header_bytes;

        std::unordered_map<std::string, Tensor> a, b, alpha, w1, w2, w1a, w1b, w2a, w2b, h1a, h1b, h2a, h2b, diff;
        std::vector<std::string> order;  // modules in file order
        std::string adapter;             // PEFT adapter name kept in the keys, if any
        std::string first_bias;          // bias / norm differences, skipped
        size_t skipped_bias = 0;
        for (const auto& [key, entry] : header.items()) {
            if (key == "__metadata__") continue;
            std::string name = key;
            // PEFT files that keep the adapter name (DiffSynth / ModelScope): <module>.lora_A.default.weight.
            for (const char* part : {".lora_A.", ".lora_B."}) {
                const size_t p = name.rfind(part), end = name.size() >= 7 ? name.size() - 7 : 0;
                if (p == std::string::npos || p + 8 >= end || name.compare(end, 7, ".weight") != 0) continue;
                const std::string a_name = name.substr(p + 8, end - p - 8);
                if (a_name.find('.') != std::string::npos) continue;
                if (!adapter.empty() && adapter != a_name)
                    throw std::runtime_error("LoRA file " + file.filename().string() + " holds several PEFT adapters (" +
                                             adapter + ", " + a_name + "); save one adapter per file");
                adapter = a_name;
                name = name.substr(0, p + 7) + ".weight";
            }
            Tensor tensor;
            auto* dst = &a;
            if (strip_suffix(name, ".lora_A.weight") || strip_suffix(name, ".lora_down.weight")) dst = &a;
            else if (strip_suffix(name, ".lora_B.weight") || strip_suffix(name, ".lora_up.weight")) dst = &b;
            else if (strip_suffix(name, ".alpha")) dst = &alpha;
            else if (strip_suffix(name, ".lokr_w1")) dst = &w1;
            else if (strip_suffix(name, ".lokr_w2")) dst = &w2;
            else if (strip_suffix(name, ".lokr_w1_a")) dst = &w1a;
            else if (strip_suffix(name, ".lokr_w1_b")) dst = &w1b;
            else if (strip_suffix(name, ".lokr_w2_a")) dst = &w2a;
            else if (strip_suffix(name, ".lokr_w2_b")) dst = &w2b;
            else if (strip_suffix(name, ".hada_w1_a")) dst = &h1a;
            else if (strip_suffix(name, ".hada_w1_b")) dst = &h1b;
            else if (strip_suffix(name, ".hada_w2_a")) dst = &h2a;
            else if (strip_suffix(name, ".hada_w2_b")) dst = &h2b;
            else if (strip_suffix(name, ".diff")) dst = &diff;
            else if (strip_suffix(name, ".diff_b")) dst = nullptr;
            else if (key.find("dora_scale") != std::string::npos || key.find("hada_") != std::string::npos ||
                     key.find("lokr_") != std::string::npos || key.find("oft_") != std::string::npos)
                throw std::runtime_error("unsupported LoRA key \"" + key + "\" (DoRA, OFT and Tucker LoKr / LoHa "
                                         "(lokr_t2, hada_t1/t2) are not supported; LoRA, LoKr, LoHa and full diffs only)");
            else
                throw std::runtime_error("unsupported LoRA key \"" + key + "\" (expected <module>.lora_A/lora_B.weight, "
                                         "<module>.lora_down/lora_up.weight, <module>.lokr_w1/lokr_w2, "
                                         "<module>.hada_w1_a/... or <module>.diff)");
            const auto shape = entry.at("shape").get<std::vector<size_t>>();
            if (!dst || (dst == &diff && shape.size() < 2)) {  // bias or norm difference
                if (skipped_bias++ == 0) first_bias = key;
                continue;
            }
            const std::string dt = entry.at("dtype");
            tensor.dt = dt == "BF16" ? Dtype::BF16 : dt == "F16" ? Dtype::F16 : dt == "F32" ? Dtype::F32 :
                        throw std::runtime_error("LoRA tensor " + key + ": unsupported dtype " + dt);
            tensor.shape = shape;
            const auto offsets = entry.at("data_offsets").get<std::vector<size_t>>();
            if (offsets.size() != 2 || data + offsets[1] > map + size)
                throw std::runtime_error("LoRA tensor " + key + ": bad data offsets");
            tensor.p = data + offsets[0];
            if (dst != &alpha) order.push_back(name);
            (*dst)[name] = tensor;
        }
        std::sort(order.begin(), order.end());
        order.erase(std::unique(order.begin(), order.end()), order.end());

        std::string formats;
        for (const std::string& name : order) {
            auto src = std::make_unique<Source>();
            src->name = name;
            const auto al = alpha.find(name);
            size_t n_out = 0;  // rows of the module's delta
            const bool has_lokr = w1.count(name) || w2.count(name) || w1a.count(name) || w1b.count(name) ||
                                  w2a.count(name) || w2b.count(name);
            const bool has_loha = h1a.count(name) || h1b.count(name) || h2a.count(name) || h2b.count(name);
            if (int(a.count(name) || b.count(name)) + int(has_lokr) + int(has_loha) + int(diff.count(name) > 0) > 1)
                throw std::runtime_error("LoRA module " + name + " mixes LoRA, LoKr, LoHa or diff tensors");
            if (has_loha) {
                // LoHa: delta = (w1_a @ w1_b) * (w2_a @ w2_b), element by element.
                const auto t1a = h1a.find(name), t1b = h1b.find(name), t2a = h2a.find(name), t2b = h2b.find(name);
                if (t1a == h1a.end() || t1b == h1b.end() || t2a == h2a.end() || t2b == h2b.end())
                    throw std::runtime_error("LoHa module " + name + " lacks one of hada_w1_a/b, hada_w2_a/b");
                const auto& s1a = t1a->second.shape;
                const auto& s1b = t1b->second.shape;
                const auto& s2a = t2a->second.shape;
                const auto& s2b = t2b->second.shape;
                if (s1a.size() != 2 || s1b.size() != 2 || s2a.size() != 2 || s2b.size() != 2 || s1a[1] != s1b[0] ||
                    s2a[1] != s2b[0] || s1a[0] != s2a[0] || s1b[1] != s2b[1] || !s1b[0] || !s2b[0])
                    throw std::runtime_error("LoHa module " + name + ": hada_w1/hada_w2 shapes do not match");
                src->w1.left = t1a->second, src->w1.right = t1b->second;
                src->w2.left = t2a->second, src->w2.right = t2b->second;
                src->w1.rows = src->w2.rows = s1a[0], src->w1.cols = src->w2.cols = s1b[1];
                src->w1.dim = s1b[0], src->w2.dim = s2b[0];
                src->scale = spec.scale * (al != alpha.end() ? to_float(al->second.p, al->second.dt, 0) / float(s1b[0])
                                                              : 1.0f);
                src->kind = Kind::loha;
                src->k_logical = s1b[1];
                n_out = s1a[0];
            } else if (diff.count(name)) {
                const Tensor& d = diff.at(name);
                if (d.shape.size() != 2)
                    throw std::runtime_error("diff module " + name + ": only linear [N, K] differences are supported");
                src->diff = d;
                src->scale = spec.scale;
                src->kind = Kind::full;
                src->k_logical = d.shape[1];
                n_out = d.shape[0];
            } else if (has_lokr) {
                // LoKr: delta = kron(w1, w2), each factor stored whole or as left @ right.
                auto factor = [&](const char* label, const std::unordered_map<std::string, Tensor>& whole,
                                  const std::unordered_map<std::string, Tensor>& left,
                                  const std::unordered_map<std::string, Tensor>& right, LokrFactor& f) {
                    const auto w = whole.find(name), l = left.find(name), r = right.find(name);
                    if (w != whole.end() && w->second.shape.size() == 2) {
                        f.whole = w->second;
                        f.rows = f.whole.shape[0], f.cols = f.whole.shape[1];
                    } else if (w == whole.end() && l != left.end() && r != right.end() && l->second.shape.size() == 2 &&
                               r->second.shape.size() == 2 && l->second.shape[1] == r->second.shape[0] &&
                               l->second.shape[1]) {
                        f.left = l->second, f.right = r->second;
                        f.rows = f.left.shape[0], f.cols = f.right.shape[1], f.dim = f.left.shape[1];
                    } else {
                        throw std::runtime_error("LoKr module " + name + ": " + label + " is not a matrix or a " +
                                                 label + "_a @ " + label + "_b pair");
                    }
                };
                factor("lokr_w1", w1, w1a, w1b, src->w1);
                factor("lokr_w2", w2, w2a, w2b, src->w2);
                // As LyCORIS and ComfyUI: alpha / dim only when a factor is decomposed (w2's rank if both
                // are), else 1. AI-Toolkit writes alpha = 1e10 with two whole factors.
                const size_t dim = src->w2.dim ? src->w2.dim : src->w1.dim;
                src->scale = spec.scale * (al != alpha.end() && dim ? to_float(al->second.p, al->second.dt, 0) / float(dim)
                                                                    : 1.0f);
                src->kind = Kind::lokr;
                src->k_logical = src->w1.cols * src->w2.cols;
                n_out = src->w1.rows * src->w2.rows;
            } else {
                const auto ta = a.find(name), tb = b.find(name);
                if (ta == a.end() || tb == b.end())
                    throw std::runtime_error("LoRA module " + name + " has only one of lora_A/lora_down and lora_B/lora_up");
                const Tensor& A = ta->second;
                const Tensor& B = tb->second;
                if (A.shape.size() != 2 || B.shape.size() != 2 || A.shape[0] != B.shape[1])
                    throw std::runtime_error("LoRA module " + name + ": A/B shapes do not match");
                src->A = A;
                src->B = B;
                src->r = A.shape[0];
                src->k_logical = A.shape[1];
                const float alpha_v = al == alpha.end() ? float(src->r) : to_float(al->second.p, al->second.dt, 0);
                src->scale = spec.scale * alpha_v / float(src->r);
                n_out = B.shape[0];
            }
            Component component = Component::transformer;
            std::string te_stem;
            if (is_text_encoder(name)) {
                if (!text_encoder_target(name, component, te_stem)) {
                    if (info.skipped_unknown++ == 0) info.first_unknown = name;
                    continue;
                }
                if ((component == Component::clip ? dirs_.clip : dirs_.t5).empty()) {
                    ++info.skipped_te;
                    continue;
                }
            }
            // Which diffusers weights this module adds to. FLUX.1 kohya/Comfy names still split
            // through flux_original_pieces; the other architectures map their own module names.
            std::vector<FluxPiece> pieces;
            const char* format = "diffusers";
            std::string n = name;
            if (component != Component::transformer) {
                pieces = {{te_stem, 0, 0, n_out}};
                format = name.rfind("lora_te", 0) == 0 ? "kohya" : name.rfind("text_encoders", 0) == 0 ? "ComfyUI" : "diffusers";
            } else if (strip_prefix(n, "lora_unet_")) {
                format = "kohya";
            } else if (strip_prefix(n, "diffusion_model.")) {
                format = "ComfyUI";
            } else {
                strip_prefix(n, "transformer.") || strip_prefix(n, "base_model.model.") || strip_prefix(n, "lycoris_") ||
                    strip_prefix(n, "lora_transformer_");
                format = "diffusers";
            }
            bool unknown_original = false;
            if (component == Component::transformer && arch_ == Arch::flux2 && std::string(format) != "diffusers") {
                const std::string mapped = flux2_from_original(n);
                unknown_original = mapped.empty();
                if (!unknown_original) n = mapped;
            }
            if (component == Component::transformer && arch_ == Arch::flux2 && flux2_kept_in_bf16(n)) {
                if (info.skipped_bf16++ == 0) info.first_bf16 = n;
                continue;
            }
            if (component == Component::transformer) {
                if (arch_ == Arch::flux2) {
                    if (!unknown_original) pieces = flux2_pieces(n, src->k_logical, n_out);
                }
                else if (arch_ == Arch::zimage) pieces = {{n, 0, 0, n_out}};
                else if (std::string(format) != "diffusers") pieces = flux_original_pieces(n, src->k_logical, n_out);
                else pieces = {{n, 0, 0, n_out}};
            }
            if (pieces.empty())
                throw std::runtime_error(file.filename().string() + ": LoRA module " + name + " [" +
                                         std::to_string(n_out) + ", " + std::to_string(src->k_logical) +
                                         "]: not a " + arch_name(arch_) + " transformer linear this host knows");
            const char* kinds[] = {"", " LoKr", " LoHa", " diff"};
            const std::string label = std::string(format) + kinds[int(src->kind)];
            if (formats.find(label) == std::string::npos) formats += (formats.empty() ? "" : "+") + label;

            for (const FluxPiece& piece : pieces) {
                size_t packed_k = src->k_logical, packed_n = piece.rows;
                if (component == Component::transformer) packed_kn(arch_, src->k_logical, piece.rows, packed_k, packed_n);
                std::string stem = piece.target;
                std::replace(stem.begin(), stem.end(), '.', '_');
                const auto& dir = component == Component::clip ? dirs_.clip : component == Component::t5 ? dirs_.t5
                                                                                                         : dirs_.transformer;
                auto weight = dir / (stem + "_weight_BFP.bin");
                // Z-Image runs adaLN as a bf16 GEMM, so that linear has no packed file. The bf16
                // tensor is [K, N], the transpose of the LoRA's B @ A (merge_bf16).
                bool plain_bf16 = false;
                if (component == Component::transformer && arch_ == Arch::zimage && !std::filesystem::exists(weight)) {
                    const auto bf16 = dir.parent_path() / "denoising" / "bf16_parts" / (stem + "_weight_bf16_u16.bin");
                    if (std::filesystem::exists(bf16)) {
                        if (src->kind != Kind::lora)
                            throw std::runtime_error("LoRA module " + name + ": bf16 weights take plain LoRA only");
                        weight = bf16;
                        plain_bf16 = true;
                        packed_k = src->k_logical;
                        packed_n = piece.rows;
                    }
                }
                Target*& t = by_path_[key(weight)];
                if (!t) {
                    targets_.push_back(std::make_unique<Target>());
                    t = targets_.back().get();
                    t->stem = stem;
                    t->file = weight;
                    t->component = component;
                    t->K = packed_k;
                    t->plain_bf16 = plain_bf16;
                    std::error_code ec;
                    const auto bytes = std::filesystem::file_size(weight, ec);
                    if (ec)
                        throw std::runtime_error("LoRA module " + name + ": no BFP16 weight " +
                                                 (dir / (stem + "_weight_BFP.bin")).string() +
                                                 " (only BFP16 linears of the transformer, CLIP-L and T5 take a LoRA here)");
                    if (plain_bf16) {
                        const size_t row_bytes = t->K * 2;
                        if (!t->K || bytes % row_bytes)
                            throw std::runtime_error("LoRA module " + name + ": K " + std::to_string(t->K) +
                                                     " does not fit " + weight.string());
                        t->file_rows = bytes / row_bytes;
                    } else {
                        const size_t row_bytes = t->K / 8 * 9;
                        if (t->K % 64 || bytes % row_bytes || (bytes / row_bytes) % 1024)
                            throw std::runtime_error("LoRA module " + name + ": K " + std::to_string(t->K) +
                                                     " does not fit " + weight.string());
                        t->file_rows = bytes / row_bytes;
                    }
                    if (packed_n > t->file_rows)
                        throw std::runtime_error("LoRA module " + name + " does not fit weight " + stem);
                }
                if (t->K != packed_k || piece.dst_row + piece.rows > t->file_rows)
                    throw std::runtime_error("LoRA module " + name + " does not fit weight " + stem);
                t->pieces.push_back({src.get(), piece.src_row, piece.dst_row, piece.rows});
                t->rows_needed = std::max(t->rows_needed, piece.dst_row + piece.rows);
                t->rank += src->r;
                if (std::find(info.targets.begin(), info.targets.end(), t) == info.targets.end()) info.targets.push_back(t);
            }
            info.rank = std::max(info.rank, src->r);
            ++info.modules;
            sources_.push_back(std::move(src));
        }
        if (!info.modules) throw std::runtime_error("no LoRA modules this host can merge in " + file.string());
        info.format = formats;
        info.skipped_bias = skipped_bias;
        info.first_bias = first_bias;
        files_.push_back(std::move(info));
    }

public:

    // Merge into the packed [N, K] weight just read from weight_file, which holds rows
    // [row0, row0 + N) of that file. No-op for a weight the LoRA does not touch.
    void merge(const std::filesystem::path& weight_file, uint8_t* packed, size_t K, size_t N, size_t row0 = 0,
               int threads = 0) {
        const auto it = by_path_.find(key(weight_file));
        if (it == by_path_.end()) return;
        Target& t = *it->second;
        if (t.K != K) throw std::runtime_error("LoRA for " + t.stem + ": K " + std::to_string(t.K) +
                                               " but the weight is read with K " + std::to_string(K));
        if (row0 >= t.rows_needed) return;
        const Busy busy(*this);
        const size_t rows = std::min(N, t.rows_needed - row0);
        std::vector<float> A, B;
        stack(t, row0, rows, A, B);
        const Dense dense = dense_terms(t, row0, rows);  // LoKr / LoHa / diff pieces on these rows, added tile by tile
        uint32_t seed = 2166136261U;  // FNV-1a of the stem, then the first row: a dither per matrix
        for (const char ch : t.stem) seed = (seed ^ uint8_t(ch)) * 16777619U;
        seed = hash32(seed ^ uint32_t(row0));
        const int th = threads > 0 ? threads : omp_get_max_threads();
        if (dense.empty() && t.rank) {
            merge_packed(packed, K, N, A.data(), B.data(), rows, t.rank, th, rounding_, seed);
        } else if (!dense.empty()) {
            merge_packed_dense(packed, K, N, A.data(), B.data(), rows, t.rank, th, rounding_, seed,
                               [&](size_t first, size_t live, size_t k0, float (*d)[64]) {
                for (size_t i = 0; i < live; ++i) dense.add(row0 + first + i, k0, k0 + 64, d[i]);
            });
        }
        t.rows_merged += rows;
    }

    // Add the LoRA to a bf16 weight stored as [K, N] (row-major), the transpose of B @ A. No-op for a file the
    // LoRA does not touch.
    void merge_bf16(const std::filesystem::path& weight_file, uint16_t* weight, size_t N, size_t K, int threads = 0) {
        const auto it = by_path_.find(key(weight_file));
        if (it == by_path_.end()) return;
        Target& t = *it->second;
        if (!t.plain_bf16)
            throw std::runtime_error("LoRA for " + t.stem + " is a packed BFP16 weight");
        if (t.K != K || N < t.rows_needed)
            throw std::runtime_error("LoRA for " + t.stem + ": bf16 weight is " + std::to_string(N) + "x" +
                                     std::to_string(K) + ", the LoRA expects " + std::to_string(t.rows_needed) + "x" +
                                     std::to_string(t.K));
        const Busy busy(*this);
        std::vector<float> A, B;
        const size_t rows = t.rows_needed, r = t.rank;
        stack(t, 0, rows, A, B);
        const int th = threads > 0 ? threads : omp_get_max_threads();
        const float* Ad = A.data();
        std::vector<float> Bt(r * rows);  // [r, rows], so that one row of the weight reads B in order
        for (size_t n = 0; n < rows; ++n)
            for (size_t q = 0; q < r; ++q) Bt[q * rows + n] = B[n * r + q];
        #pragma omp parallel for num_threads(th) schedule(static)
        for (size_t k = 0; k < K; ++k) {
            uint16_t* dst = weight + k * N;
            std::vector<float> delta(rows, 0.0f);
            for (size_t q = 0; q < r; ++q) {
                const float a = Ad[q * K + k];
                const float* b = Bt.data() + q * rows;
                for (size_t n = 0; n < rows; ++n) delta[n] += a * b[n];
            }
            for (size_t n = 0; n < rows; ++n) {
                float base;
                const uint32_t bits = uint32_t(dst[n]) << 16;
                std::memcpy(&base, &bits, 4);
                dst[n] = f32_to_bf16_rne(base + delta[n]);
            }
        }
        t.rows_merged += rows;
    }

    // One line per file (plus notes on skipped modules).
    std::string summary() const {
        std::ostringstream s;
        for (const FileInfo& f : files_) {
            size_t weights[3] = {0, 0, 0};
            for (const Target* t : f.targets) ++weights[int(t->component)];
            if (s.tellp() > 0) s << "\n";
            s << "LoRA = " << f.label << " (" << f.format << ", " << f.modules << " modules -> " << weights[0]
              << " transformer";
            if (weights[1]) s << " + " << weights[1] << " CLIP-L";
            if (weights[2]) s << " + " << weights[2] << " T5";
            size_t bf16_weights = 0;
            for (const Target* t : f.targets) bf16_weights += t->plain_bf16;
            s << " weights";
            if (f.rank) s << ", rank " << f.rank;
            s << ", scale " << f.scale
              << (rounding_ == Rounding::stochastic ? ", stochastic rounding" : "");
            if (bf16_weights) s << ", " << bf16_weights << " bf16";
            s << ")";
            if (f.skipped_te) s << "\nLoRA: skipped " << f.skipped_te << " text-encoder modules (no weight folder given for them)";
            if (f.skipped_unknown)
                s << "\nLoRA: skipped " << f.skipped_unknown << " text-encoder modules this host does not run (e.g. "
                  << f.first_unknown << ")";
            if (f.skipped_bf16)
                s << "\nLoRA: skipped " << f.skipped_bf16 << " modules this host keeps in bf16 (e.g. " << f.first_bf16
                  << ")";
            if (f.skipped_bias)
                s << "\nLoRA: skipped " << f.skipped_bias << " bias / norm differences (e.g. " << f.first_bias << ")";
        }
        return s.str();
    }

    // How many weights have had all their rows merged, and the merge time: wall-clock time during
    // which at least one merge was running (hosts merge several weights at once while they read).
    std::string applied_summary() const {
        size_t done = 0;
        for (const auto& t : targets_) done += t->rows_merged >= t->rows_needed;
        std::ostringstream s;
        s << "LoRA merged into " << done << "/" << targets_.size() << " weights in " << std::fixed
          << std::setprecision(1) << double(merge_ns_.load()) / 1e9 << " s";
        return s.str();
    }

    // True once every targeted weight has been passed to merge(). Call this after the host has
    // finished reading weights, so a LoRA aimed at a file this run never loads is not silent.
    bool fully_applied() const {
        for (const auto& t : targets_)
            if (t->rows_merged < t->rows_needed) return false;
        return true;
    }
    void require_applied() const {
        for (const auto& t : targets_) {
            if (t->rows_merged < t->rows_needed)
                throw std::runtime_error(applied_summary() + "\nLoRA weight not loaded: " + t->stem);
        }
        std::cout << applied_summary() << "\n";
    }
    // As require_applied(), but weights whose stem starts with unused_prefix may stay unloaded: parts of
    // the model this run does not execute (FLUX.3 text-to-image never runs the image_cond blocks). They
    // are reported as unused.
    void require_applied(const std::string& unused_prefix, const std::string& why) const {
        size_t unused = 0;
        for (const auto& t : targets_) {
            if (t->rows_merged >= t->rows_needed) continue;
            if (!unused_prefix.empty() && t->stem.rfind(unused_prefix, 0) == 0 && t->rows_merged == 0) {
                ++unused;
                continue;
            }
            throw std::runtime_error(applied_summary() + "\nLoRA weight not loaded: " + t->stem);
        }
        std::cout << applied_summary();
        if (unused) std::cout << " (" << unused << " unused: " << why << ")";
        std::cout << "\n";
    }

    size_t modules() const { return sources_.size(); }
    bool touches(Component c) const {
        for (const auto& t : targets_)
            if (t->component == c) return true;
        return false;
    }

    // Weight files the LoRA touches, sorted.
    std::vector<std::filesystem::path> weight_files() const {
        std::vector<std::filesystem::path> f;
        for (const auto& t : targets_) f.push_back(t->file);
        std::sort(f.begin(), f.end());
        return f;
    }
    // Stems of the transformer weights it touches, sorted.
    std::vector<std::string> stems() const {
        std::vector<std::string> s;
        for (const auto& t : targets_)
            if (t->component == Component::transformer) s.push_back(t->stem);
        std::sort(s.begin(), s.end());
        return s;
    }

    // The A [r, K] and scaled B [N, r] merged into one weight, all its pieces stacked along r
    // (tests/check_lora_merge.cpp). N is the last row the LoRA changes + 1.
    bool factors(const std::string& stem, std::vector<float>& A, std::vector<float>& B, size_t& r, size_t& K,
                 size_t& N) const {
        return factors(dirs_.transformer / (stem + "_weight_BFP.bin"), A, B, r, K, N);
    }
    bool factors(const std::filesystem::path& weight_file, std::vector<float>& A, std::vector<float>& B, size_t& r,
                 size_t& K, size_t& N) const {
        const auto it = by_path_.find(key(weight_file));
        if (it == by_path_.end()) return false;
        const Target& t = *it->second;
        r = t.rank, K = t.K, N = t.rows_needed;
        stack(t, 0, N, A, B);
        return true;
    }

private:
    struct Tensor {
        const uint8_t* p = nullptr;
        Dtype dt = Dtype::BF16;
        std::vector<size_t> shape;
    };
    struct LokrFactor {  // [rows, cols]: whole, or left [rows, dim] @ right [dim, cols]
        Tensor whole, left, right;
        size_t rows = 0, cols = 0, dim = 0;
        std::vector<float> values() const {
            std::vector<float> v(rows * cols, 0.0f);
            if (!dim) {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < rows * cols; ++i) v[i] = to_float(whole.p, whole.dt, i);
                return v;
            }
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < rows; ++i)
                for (size_t q = 0; q < dim; ++q) {
                    const float l = to_float(left.p, left.dt, i * dim + q);
                    for (size_t j = 0; j < cols; ++j) v[i * cols + j] += l * to_float(right.p, right.dt, q * cols + j);
                }
            return v;
        }
    };
    // lora: scale * B A. lokr: scale * kron(w1, w2). loha: scale * (w1.left w1.right) * (w2.left w2.right),
    // element by element. full: scale * diff.
    enum class Kind { lora, lokr, loha, full };
    struct Source {  // one LoRA module as stored in the file
        std::string name;
        Tensor A, B, diff;
        size_t r = 0, k_logical = 0;
        float scale = 1.0f;
        Kind kind = Kind::lora;
        LokrFactor w1, w2;
    };
    struct Piece {  // rows [src_row, src_row + rows) of a source's B, adding to rows [dst_row, ...) of a weight
        const Source* src;
        size_t src_row, dst_row, rows;
    };
    // A LoKr piece's factors as float, for weight rows [dst_row, dst_row + rows):
    // scale * kron(w1, w2)[i p + u][j q + v] = scale * w1[i][j] * w2[u][v].
    struct Kron {
        std::vector<float> w1, w2;
        size_t c1, p, q, k, src_row, dst_row, rows;
        float scale;
        // out[c - k0] += delta of weight row `row`, column c, for c in [k0, k1); k1 <= k.
        void add(size_t row, size_t k0, size_t k1, float* out) const {
            const size_t s = src_row + (row - dst_row);
            const float* w1row = w1.data() + s / p * c1;
            const float* w2row = w2.data() + s % p * q;
            for (size_t c = k0; c < k1;) {
                const size_t j = c / q, end = std::min(k1, (j + 1) * q);
                const float f = scale * w1row[j];
                for (; c < end; ++c) out[c - k0] += f * w2row[c - j * q];
            }
        }
    };
    // A LoHa piece for weight rows [dst_row, dst_row + rows): scale * (a1 b1) * (a2 b2), element by
    // element. a1 [rows, d1] and a2 [rows, d2] hold the piece's rows; b1 [d1, k], b2 [d2, k].
    struct Hada {
        std::vector<float> a1, b1, a2, b2;
        size_t d1, d2, k, dst_row, rows;
        float scale;
        void add(size_t row, size_t k0, size_t k1, float* out) const {
            const float* r1 = a1.data() + (row - dst_row) * d1;
            const float* r2 = a2.data() + (row - dst_row) * d2;
            for (size_t c0 = k0; c0 < k1; c0 += 64) {
                const size_t w = std::min<size_t>(64, k1 - c0);
                float s1[64] = {}, s2[64] = {};
                for (size_t q = 0; q < d1; ++q)
                    for (size_t c = 0; c < w; ++c) s1[c] += r1[q] * b1[q * k + c0 + c];
                for (size_t q = 0; q < d2; ++q)
                    for (size_t c = 0; c < w; ++c) s2[c] += r2[q] * b2[q * k + c0 + c];
                for (size_t c = 0; c < w; ++c) out[c0 - k0 + c] += scale * s1[c] * s2[c];
            }
        }
    };
    // A full-difference piece: scale * rows [src_row, src_row + rows) of diff [.., k] onto weight rows
    // [dst_row, dst_row + rows), read straight from the mapped file.
    struct Full {
        Tensor diff;
        size_t k, src_row, dst_row, rows;
        float scale;
        void add(size_t row, size_t k0, size_t k1, float* out) const {
            const size_t base = (src_row + row - dst_row) * k;
            for (size_t c = k0; c < k1; ++c) out[c - k0] += scale * to_float(diff.p, diff.dt, base + c);
        }
    };
    // The full-rank pieces of one weight (LoKr, LoHa, diff).
    struct Dense {
        std::vector<Kron> kron;
        std::vector<Hada> hada;
        std::vector<Full> full;
        bool empty() const { return kron.empty() && hada.empty() && full.empty(); }
        // out[c - k0] += their delta of weight row `row`, columns [k0, k1) clipped to each piece's K.
        void add(size_t row, size_t k0, size_t k1, float* out) const {
            auto each = [&](const auto& terms) {
                for (const auto& m : terms)
                    if (row >= m.dst_row && row < m.dst_row + m.rows && k0 < m.k) m.add(row, k0, std::min(k1, m.k), out);
            };
            each(kron);
            each(hada);
            each(full);
        }
    };
    struct Target {  // one weight file
        std::string stem;
        std::filesystem::path file;
        Component component = Component::transformer;
        bool plain_bf16 = false;
        size_t K = 0, file_rows = 0, rows_needed = 0, rank = 0;
        std::vector<Piece> pieces;
        std::atomic<size_t> rows_merged{0};
    };

    // The LoKr / LoHa / diff pieces of `t` that touch weight rows [row0, row0 + rows).
    Dense dense_terms(const Target& t, size_t row0, size_t rows) const {
        Dense dense;
        for (const Piece& p : t.pieces) {
            const Source& s = *p.src;
            if (s.kind == Kind::lora || p.dst_row >= row0 + rows || p.dst_row + p.rows <= row0) continue;
            if (s.kind == Kind::lokr) {
                dense.kron.push_back({s.w1.values(), s.w2.values(), s.w1.cols, s.w2.rows, s.w2.cols, s.k_logical,
                                      p.src_row, p.dst_row, p.rows, s.scale});
            } else if (s.kind == Kind::loha) {
                const size_t d1 = s.w1.dim, d2 = s.w2.dim, k = s.k_logical;
                dense.hada.push_back({floats(s.w1.left, p.src_row * d1, p.rows * d1), floats(s.w1.right, 0, d1 * k),
                                      floats(s.w2.left, p.src_row * d2, p.rows * d2), floats(s.w2.right, 0, d2 * k),
                                      d1, d2, k, p.dst_row, p.rows, s.scale});
            } else {
                dense.full.push_back({s.diff, s.k_logical, p.src_row, p.dst_row, p.rows, s.scale});
            }
        }
        return dense;
    }
    static std::vector<float> floats(const Tensor& t, size_t first, size_t count) {
        std::vector<float> v(count);
        for (size_t i = 0; i < count; ++i) v[i] = to_float(t.p, t.dt, first + i);
        return v;
    }

    // A [rank, K] = the pieces' A stacked; B [rows, rank] for weight rows [row0, row0 + rows): each
    // piece fills its own rank columns on the rows it covers, zero elsewhere.
    void stack(const Target& t, size_t row0, size_t rows, std::vector<float>& A, std::vector<float>& B) const {
        A.assign(t.rank * t.K, 0.0f);
        B.assign(rows * t.rank, 0.0f);
        size_t col = 0;
        for (const Piece& p : t.pieces) {
            const Source& s = *p.src;
            if (s.k_logical > t.K) throw std::runtime_error(t.file.string() + ": LoRA K exceeds the packed weight");
            for (size_t q = 0; q < s.r; ++q)
                for (size_t k = 0; k < s.k_logical; ++k)
                    A[(col + q) * t.K + k] = to_float(s.A.p, s.A.dt, q * s.k_logical + k);
            const size_t lo = std::max(row0, p.dst_row), hi = std::min(row0 + rows, p.dst_row + p.rows);
            for (size_t row = lo; row < hi; ++row) {
                const size_t src_row = p.src_row + (row - p.dst_row);
                for (size_t j = 0; j < s.r; ++j)
                    B[(row - row0) * t.rank + col + j] = to_float(s.B.p, s.B.dt, src_row * s.r + j) * s.scale;
            }
            col += s.r;
        }
    }

    // Weight files are looked up by their resolved path, so the same file is found however the
    // host spelled the folder.
    static std::string key(const std::filesystem::path& p) {
        std::error_code ec;
        const auto c = std::filesystem::weakly_canonical(p, ec);
        return (ec ? p : c).string();
    }

    static bool is_text_encoder(const std::string& name) {
        return name.rfind("lora_te", 0) == 0 || name.rfind("text_encoder", 0) == 0 || name.rfind("te_", 0) == 0;
    }
    static bool strip_prefix(std::string& s, const std::string& prefix) {
        if (s.rfind(prefix, 0) != 0) return false;
        s.erase(0, prefix.size());
        return true;
    }
    static bool strip_suffix(std::string& s, const std::string& suffix) {
        if (s.size() < suffix.size() || s.compare(s.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
        s.resize(s.size() - suffix.size());
        return true;
    }

    struct FileInfo {  // for summary()
        std::string label, format, first_unknown, first_bf16, first_bias;
        float scale = 1.0f;
        size_t modules = 0, rank = 0, skipped_te = 0, skipped_unknown = 0, skipped_bf16 = 0, skipped_bias = 0;
        std::vector<const Target*> targets;
    };

    Rounding rounding_;
    WeightDirs dirs_;
    Arch arch_ = Arch::flux1;
    std::vector<std::pair<const uint8_t*, size_t>> maps_;  // mmapped LoRA files
    std::vector<FileInfo> files_;
    std::vector<std::unique_ptr<Source>> sources_;
    std::vector<std::unique_ptr<Target>> targets_;
    std::unordered_map<std::string, Target*> by_path_;
    std::atomic<int64_t> merge_ns_{0};  // wall-clock time with at least one merge running
    std::mutex busy_mutex_;
    int merging_ = 0;                   // merge calls running now
    std::chrono::steady_clock::time_point busy_since_;

    // Lives for one merge call; the time from the first of overlapping calls starting to the last
    // one ending goes into merge_ns_ once.
    struct Busy {
        Lora& lora;
        explicit Busy(Lora& l) : lora(l) {
            const std::lock_guard<std::mutex> lock(lora.busy_mutex_);
            if (lora.merging_++ == 0) lora.busy_since_ = std::chrono::steady_clock::now();
        }
        ~Busy() {
            const std::lock_guard<std::mutex> lock(lora.busy_mutex_);
            if (--lora.merging_ == 0)
                lora.merge_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                                       lora.busy_since_).count();
        }
    };
};

}  // namespace lora_bfp
