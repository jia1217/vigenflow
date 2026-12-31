#pragma once
// Fused CPU operations for the denoising loop.
//
// Each op writes its result where the next consumer reads it: straight into the packed
// BFP16 A of the GEMM (DenoisingBfpGemm::input_bfp) or into the attention Q / KV BOs. That
// replaces bf16 scratch buffers, the float copy + scalar pack_a_activations_bfp16, the
// concat copy and the KV interleave. Every op keeps the rounding of the sequence it
// replaces, so its bytes are identical:
//   layernorm / scale_shift  round bf16 with the scalar RNE bit formula
//   GELU / gate / RoPE       round with _mm512_cvtneps_pbh
//   RMSNorm                  truncates (rmsnorm_scale_row_bf16_avx512 is reused as is)
//   BFP16                    bfp16ebs8_store2 == helper.h floatToBfp16(block 8)
//
// Needs layernorm.hpp, rms_norm.hpp, apply_rope.hpp and gelu.hpp included first, as denoiser.cpp does.

#include <immintrin.h>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ops/bfp16_pack.hpp"
#include "denoiser/attn_bfp_pack.hpp"

// Scalar float_to_bfloat16 (x + lsb + 0x7FFF) >> 16 on 16 lanes, returned as the rounded float.
static inline __m512 fused_round_bf16_rne(__m512 v) {
    __m512i bits = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    bits = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(int(0xFFFF0000u))));
}

// _mm512_cvtneps_pbh rounding, returned as the rounded float.
static inline __m512 fused_round_bf16_cvtne(__m512 v) {
    const __m256i b16 = (__m256i)_mm512_cvtneps_pbh(v);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16));
}

// layernorm_bf16_avx512_noaffine + scale_shift_bf16_avx512 (y = norm * (scale + 1) + shift) + pack,
// into one or two GEMM inputs of width H.
// One row of layernorm_modulate_pack_bfp16.
inline void layernorm_modulate_pack_row(const uint16_t* row, size_t r, size_t H, const uint16_t* scale_bits,
                                        const uint16_t* shift_bits, const a_bfp_geom& geom, uint8_t* dst,
                                        uint8_t* dst2, float eps) {
    __m512 vsum = _mm512_setzero_ps();
    for (size_t i = 0; i + 15 < H; i += 16) vsum = _mm512_add_ps(vsum, load_bf16_to_fp32(row + i));
    float mean = _mm512_reduce_add_ps(vsum);
    mean /= float(H);
    const __m512 vmean = _mm512_set1_ps(mean);

    __m512 vsq = _mm512_setzero_ps();
    for (size_t i = 0; i + 15 < H; i += 16) {
        const __m512 d = _mm512_sub_ps(load_bf16_to_fp32(row + i), vmean);
        vsq = _mm512_fmadd_ps(d, d, vsq);
    }
    float var = _mm512_reduce_add_ps(vsq);
    var /= float(H);
    const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(var + eps));

    for (size_t i = 0; i + 15 < H; i += 16) {
        const __m512 norm = fused_round_bf16_rne(_mm512_mul_ps(_mm512_sub_ps(load_bf16_to_fp32(row + i), vmean), vinv));
        const __m512 s1 = _mm512_add_ps(load_bf16_to_fp32(scale_bits + i), _mm512_set1_ps(1.0f));
        const __m512 y = fused_round_bf16_rne(_mm512_fmadd_ps(norm, s1, load_bf16_to_fp32(shift_bits + i)));
        const size_t o0 = geom.byte_off(r, i), o1 = geom.byte_off(r, i + 8);
        bfp16ebs8_store2(y, dst + o0, dst + o1);
        if (dst2) bfp16ebs8_store2(y, dst2 + o0, dst2 + o1);
    }
}

inline void layernorm_modulate_pack_bfp16(const dtype_out* src, size_t rows, size_t H, const dtype_out* scale,
                                          const dtype_out* shift, uint8_t* dst, uint8_t* dst2 = nullptr,
                                          float eps = 1e-6f) {
    const a_bfp_geom geom(H);
    const auto* src_bits = reinterpret_cast<const uint16_t*>(src);
    const auto* scale_bits = reinterpret_cast<const uint16_t*>(scale);
    const auto* shift_bits = reinterpret_cast<const uint16_t*>(shift);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r)
        layernorm_modulate_pack_row(src_bits + r * H, r, H, scale_bits, shift_bits, geom, dst, dst2, eps);
}

// apply_add_gate_avx512 (out = data * gate + add; out may alias add) and then the next block's
// layernorm_modulate_pack_bfp16 on out, row by row while the row is still in cache: one pass over
// the [rows, H] state instead of two. Byte-identical to the two separate calls.
inline void gate_residual_layernorm_modulate_pack_bfp16(const dtype_out* data, const dtype_out* gate,
                                                        const dtype_out* add, dtype_out* out, size_t rows, size_t H,
                                                        const dtype_out* scale, const dtype_out* shift, uint8_t* dst,
                                                        uint8_t* dst2 = nullptr, float eps = 1e-6f) {
    const a_bfp_geom geom(H);
    const auto* data_bits = reinterpret_cast<const uint16_t*>(data);
    const auto* gate_bits = reinterpret_cast<const uint16_t*>(gate);
    const auto* add_bits = reinterpret_cast<const uint16_t*>(add);
    auto* out_bits = reinterpret_cast<uint16_t*>(out);
    const auto* scale_bits = reinterpret_cast<const uint16_t*>(scale);
    const auto* shift_bits = reinterpret_cast<const uint16_t*>(shift);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const size_t base = r * H;
        for (size_t j = 0; j + 16 <= H; j += 16) {
            const __m512 d = load_bf16_to_fp32(data_bits + base + j);
            const __m512 g = load_bf16_to_fp32(gate_bits + j);
            const __m512 a = load_bf16_to_fp32(add_bits + base + j);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_bits + base + j),
                                (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(d, g, a)));
        }
        layernorm_modulate_pack_row(out_bits + base, r, H, scale_bits, shift_bits, geom, dst, dst2, eps);
    }
}

// process_gelu_parallel + pack: GELU of bf16 [rows, width] into packed A columns [k_offset, k_offset + width).
inline void gelu_pack_bfp16(const dtype_out* src, size_t rows, size_t width, uint8_t* dst, size_t K,
                            size_t k_offset = 0) {
    const a_bfp_geom geom(K);
    const auto* bits = reinterpret_cast<const uint16_t*>(src);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < width; c += 16)
            bfp16ebs8_store2(fused_round_bf16_cvtne(fast_gelu_avx512(load_bf16_to_fp32(bits + r * width + c))),
                             dst + geom.byte_off(r, k_offset + c), dst + geom.byte_off(r, k_offset + c + 8));
}

// RMSNorm (BF16 truncation) -> RoPE (BF16 RNE) -> packed attention Q or K.
// Keep the intermediate rounding while eliminating the full BF16 Q/K tensors.
// Tokens [t0, t0 + rows) may be either MMDiT stream or the complete DiT input.
inline void rmsnorm_rope_pack_attention(const dtype_out* src, size_t rows, size_t t0, const uint16_t* gamma16,
                                        const float* pos_c_all, const float* pos_s_all, uint8_t* dst, bool kv,
                                        size_t attention_tokens, int H = 24, int D = 128) {
    assert(D == 128 && attention_tokens % 64 == 0 && t0 % 64 == 0);
    assert(t0 + rows <= attention_tokens);
    const size_t row_cols = size_t(H) * D;
    const size_t tile_bytes = size_t(D) / 8 * 9, row_bytes = H * tile_bytes;
    const size_t block_bytes = 64 * tile_bytes, kv_blocks = attention_tokens / 32;
    float gamma[256];
    convert_bf16_to_f32_avx2(gamma16, gamma, D);
    const auto* src_bits = reinterpret_cast<const uint16_t*>(src);
    const __m512 sign_even = _mm512_castsi512_ps(_mm512_maskz_set1_epi32(0x5555, 0x80000000u));
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const size_t t = t0 + r;
        const float* c_row = pos_c_all + t * D;
        const float* s_row = pos_s_all + t * D;
        alignas(64) uint16_t normed[256];
        alignas(32) dtype_out rotated[16];
        for (int h = 0; h < H; ++h) {
            rmsnorm_scale_row_bf16_avx512(src_bits + r * row_cols + size_t(h) * D, gamma, normed, D);
            uint8_t* base = kv
                ? dst + (size_t(h) * kv_blocks + 2 * (t / 64)) * block_bytes
                      + ((t % 64) / 16) * 16 * tile_bytes + (t % 16) * 9
                : dst + (t / 16) * 16 * row_bytes + size_t(h) * tile_bytes + (t % 16) * 9;
            const size_t pitch = kv ? tile_bytes : row_bytes;
            for (int d = 0; d + 16 <= D; d += 16) {
                const __m512 v_q = bf16_load16_to_f32(reinterpret_cast<const dtype_in*>(normed + d));
                const __m512 v_c = _mm512_loadu_ps(c_row + d);
                const __m512 v_s = _mm512_loadu_ps(s_row + d);
                const __m512 term2 = _mm512_xor_ps(_mm512_mul_ps(v_s, _mm512_permute_ps(v_q, 0b10110001)), sign_even);
                f32_store16_to_bf16_rne(rotated, _mm512_fmadd_ps(v_c, v_q, term2));
                bfp16ebs8_store2(bf16_load16_to_f32(rotated), base + size_t(d / 8) * pitch,
                                  base + size_t(d / 8 + 1) * pitch);
            }
        }
    }
}

// Pack V straight from GEMM output into the odd, transposed KV blocks. K blocks
// and the other stream's tokens are untouched. Reuse the existing 16x8 packer.
inline void pack_v_into_attention(const dtype_out* v, size_t rows, size_t t0, uint8_t* kv_bfp,
                                   size_t attention_tokens, int H = 24, int D = 128) {
    assert(D == 128 && attention_tokens % 64 == 0 && t0 % 64 == 0);
    assert(t0 + rows <= attention_tokens);
    const size_t stride = size_t(H) * D, tile_bytes = size_t(D) / 8 * 9;
    const size_t block_bytes = 64 * tile_bytes, kv_blocks = attention_tokens / 32;
    #pragma omp parallel for schedule(static)
    for (size_t task = 0; task < (rows+63) / 64 * H; ++task) {
        const size_t pair = task / H, h = task % H;
        const dtype_out* src = v + pair * 64 * stride + h * D;
        uint8_t* dst = kv_bfp + (h * kv_blocks + 2 * (t0 / 64 + pair) + 1) * block_bytes;
        for (size_t b = 0; b < 8; ++b) {
            for (int g = 0; g < D / 16; ++g) {
                __m512 values[8];
                for (int e = 0; e < 8; ++e)
                    values[e] = pair*64+b*8+e<rows ? bf16_load16_to_f32(src + (b * 8 + e) * stride + g * 16) : _mm512_setzero_ps();
                bfp16ebs8_store16x8(values, dst + (size_t(g) * 8 + b) * tile_bytes);
            }
        }
    }
}
