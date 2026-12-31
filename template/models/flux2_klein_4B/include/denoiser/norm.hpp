#pragma once
// Layer norm with scale and shift, and the gated residuals. The inputs of the GEMMs are written in
// their packed layout (Geom: atb::ABlocks), and the outputs are read from it one row at a time.
//
//   layernorm_scale_shift_and_pack   out = LayerNorm(src) * (1 + scale) + shift
//   add_gate_rows_from_c             out = add + gate * C
//   add_gate_ln_from_c               both in one pass: the residual, then the input of the next GEMM
#include <cassert>
#include <cmath>
#include <vector>
#include "denoiser/atb_layout.hpp"
#include "ops/bfp16.hpp"

using namespace atb;

template <class Geom>
inline void layernorm_scale_shift_and_pack(
    const dtype_out* src,
    uint8_t* bfp_dst,
    const dtype_out* scale,
    const dtype_out* shift,
    size_t B,
    size_t H,
    const Geom& geom,
    float eps = 1e-6f)
{
    // A whole number of 16-wide chunks per row; each emits two BFP blocks.
    assert(H % 16 == 0 && "packed BFP emit needs H to be a multiple of 16");

    const auto* src_bits    = reinterpret_cast<const uint16_t*>(src);
    const auto* scale_bits  = reinterpret_cast<const uint16_t*>(scale);
    const auto* shift_bits  = reinterpret_cast<const uint16_t*>(shift);

    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < B; ++b) {
        const size_t off = b * H;
        const uint16_t* row = src_bits + off;

        __m512 vsum = _mm512_setzero_ps();
        for (size_t i = 0; i + 15 < H; i += 16)
            vsum = _mm512_add_ps(vsum, load_bf16_to_fp32(row + i));
        const float mean = _mm512_reduce_add_ps(vsum) / static_cast<float>(H);
        const __m512 vmean = _mm512_set1_ps(mean);

        __m512 vsq = _mm512_setzero_ps();
        for (size_t i = 0; i + 15 < H; i += 16) {
            const __m512 d = _mm512_sub_ps(load_bf16_to_fp32(row + i), vmean);
            vsq = _mm512_fmadd_ps(d, d, vsq);
        }
        const float var = _mm512_reduce_add_ps(vsq) / static_cast<float>(H);
        const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(var + eps));
        const __m512 vone = _mm512_set1_ps(1.0f);

        for (size_t i = 0; i + 15 < H; i += 16) {
            const __m512 x = load_bf16_to_fp32(row + i);
            const __m512 normalized = roundtrip_fp32_through_bf16(
                _mm512_mul_ps(_mm512_sub_ps(x, vmean), vinv));
            const __m512 result = _mm512_fmadd_ps(
                normalized,
                _mm512_add_ps(load_bf16_to_fp32(scale_bits + i), vone),
                load_bf16_to_fp32(shift_bits + i));

            alignas(64) uint16_t rounded_bits[16];
            f32_to_bf16_rn_16(rounded_bits, result);
            const __m512 rounded = load_bf16_to_fp32(rounded_bits);
            const size_t o0 = geom.byte_off(b, i), o1 = geom.byte_off(b, i + 8);
            bfp16ebs8_store2(rounded, bfp_dst + o0, bfp_dst + o1);
        }
    }
}

inline void add_gate_rows_from_c(const uint8_t* packed, size_t pad_m,
                               const dtype_out* gate, const dtype_out* add, dtype_out* out,
                               size_t rows, size_t n, size_t row_begin) {
    #pragma omp parallel
    {
        std::vector<uint16_t> decoded(n);
        #pragma omp for schedule(static)
        for (size_t i = row_begin; i < rows; ++i) {
            decode_c_bfp16_row_bf16(packed, pad_m, n, i, 192, 96, decoded.data());
            const dtype_out* data = reinterpret_cast<const dtype_out*>(decoded.data());
            const size_t base = i * n;
            for (size_t j = 0; j + 16 <= n; j += 16) {
                __m256i data_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + j));
                __m256i gate_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + j));
                __m256i add_bf16  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add + base + j));
                __m512 data_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(data_bf16), 16));
                __m512 gate_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(gate_bf16), 16));
                __m512 add_f32  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(add_bf16), 16));
                __m512 result_f32 = _mm512_fmadd_ps(data_f32, gate_f32, add_f32);
                __m256bh result_bf16 = _mm512_cvtneps_pbh(result_f32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + base + j), (__m256i)result_bf16);
            }
        }
    }
}

template <class Geom>
inline void add_gate_ln_from_c(const uint8_t* packed, size_t pad_m,
                             const dtype_out* gate,
                             const dtype_out* add,
                             dtype_out* residual,
                             uint8_t* bfp_dst,
                             const dtype_out* scale,
                             const dtype_out* shift,
                             size_t B, size_t H, const Geom& geom, float eps, size_t row_begin) {
    const auto* gate_bits = reinterpret_cast<const uint16_t*>(gate);
    const auto* add_bits = reinterpret_cast<const uint16_t*>(add);
    auto* residual_bits = reinterpret_cast<uint16_t*>(residual);
    const auto* scale_bits = reinterpret_cast<const uint16_t*>(scale);
    const auto* shift_bits = reinterpret_cast<const uint16_t*>(shift);
    #pragma omp parallel
    {
        std::vector<uint16_t> decoded(H);
        #pragma omp for schedule(static)
        for (size_t b = row_begin; b < B; ++b) {
            decode_c_bfp16_row_bf16(packed, pad_m, H, b, 192, 96, decoded.data());
            const uint16_t* data_bits = decoded.data();
            const size_t off = b * H;
            __m512 vsum = _mm512_setzero_ps();
            for (size_t i = 0; i + 15 < H; i += 16) {
                const __m512 gated = _mm512_fmadd_ps(
                    load_bf16_to_fp32(data_bits + i),
                    load_bf16_to_fp32(gate_bits + i),
                    load_bf16_to_fp32(add_bits + off + i));
                f32_to_bf16_rn_16(residual_bits + off + i, gated);
                vsum = _mm512_add_ps(vsum, roundtrip_fp32_through_bf16(gated));
            }
            const float mean = _mm512_reduce_add_ps(vsum) / static_cast<float>(H);
            const __m512 vmean = _mm512_set1_ps(mean);
            __m512 vsq = _mm512_setzero_ps();
            for (size_t i = 0; i + 15 < H; i += 16) {
                const __m512 d = _mm512_sub_ps(
                    load_bf16_to_fp32(residual_bits + off + i), vmean);
                vsq = _mm512_fmadd_ps(d, d, vsq);
            }
            const float var = _mm512_reduce_add_ps(vsq) / static_cast<float>(H);
            const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(var + eps));
            const __m512 vone = _mm512_set1_ps(1.0f);
            for (size_t i = 0; i + 15 < H; i += 16) {
                const __m512 normalized = roundtrip_fp32_through_bf16(
                    _mm512_mul_ps(
                        _mm512_sub_ps(
                            load_bf16_to_fp32(residual_bits + off + i), vmean),
                        vinv));
                const __m512 result = _mm512_fmadd_ps(
                    normalized,
                    _mm512_add_ps(load_bf16_to_fp32(scale_bits + i), vone),
                    load_bf16_to_fp32(shift_bits + i));
                alignas(64) uint16_t rounded_bits[16];
                f32_to_bf16_rn_16(rounded_bits, result);
                bfp16ebs8_store2(
                    load_bf16_to_fp32(rounded_bits),
                    bfp_dst + geom.byte_off(b, i),
                    bfp_dst + geom.byte_off(b, i + 8));
            }
        }
    }
}

// The final layer: BF16 in and out.
inline void layernorm_bf16_avx512_noaffine(
    const dtype_out* src,   // [B*H] bf16 storage
    dtype_out*       dst,   // [B*H] bf16 storage
    size_t B, size_t H, float eps = 1e-6f)
{
    // Use only the u16 views for all memory access to avoid aliasing UB
    const uint16_t* src_bits = reinterpret_cast<const uint16_t*>(src);
    uint16_t*       dst_bits = reinterpret_cast<uint16_t*>(dst);

    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < B; ++b) {
        size_t off = b * H;
        const uint16_t* row = src_bits + off;

        // mean
        __m512 vsum = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 15 < H; i += 16)
            vsum = _mm512_add_ps(vsum, load_bf16_to_fp32(row + i));
        float mean = _mm512_reduce_add_ps(vsum);
        for (; i < H; ++i) mean += bfloat16_to_float(row[i]);
        mean /= float(H);
        __m512 vmean = _mm512_set1_ps(mean);

        // variance
        __m512 vsq = _mm512_setzero_ps();
        i = 0;
        for (; i + 15 < H; i += 16) {
            __m512 x = load_bf16_to_fp32(row + i);
            __m512 d = _mm512_sub_ps(x, vmean);
            vsq = _mm512_fmadd_ps(d, d, vsq);
        }
        float var = _mm512_reduce_add_ps(vsq);
        for (; i < H; ++i) { float d = bfloat16_to_float(row[i]) - mean; var += d*d; }
        var /= float(H);
        float invstd = 1.0f / std::sqrt(var + eps);
        __m512 vinv = _mm512_set1_ps(invstd);

        // normalize & store
        i = 0;
        for (; i + 15 < H; i += 16) {
            __m512 x = load_bf16_to_fp32(row + i);
            __m512 y = _mm512_mul_ps(_mm512_sub_ps(x, vmean), vinv);
            f32_to_bf16_rn_16(dst_bits + off + i, y);
        }
        for (; i < H; ++i) {
            float x = bfloat16_to_float(row[i]);
            dst_bits[off + i] = float_to_bfloat16((x - mean) * invstd);
        }
    }
}

inline void scale_shift_bf16_avx512(
    const dtype_out* M_ptr,
          dtype_out* out_ptr,
    const dtype_out* sc_ptr,
    const dtype_out* sh_ptr,
    const size_t    rows
) {
    const size_t ROWS = rows;
    constexpr size_t COLS = 3072;
    constexpr size_t VL   = 16;

    // raw 16-bit views for AVX512
    auto const *M_bits = reinterpret_cast<const uint16_t*>(M_ptr);
    auto       *O_bits = reinterpret_cast<      uint16_t*>(out_ptr);
    auto const *S_bits = reinterpret_cast<const uint16_t*>(sc_ptr);
    auto const *T_bits = reinterpret_cast<const uint16_t*>(sh_ptr);
    for (size_t i = 0; i < ROWS; ++i) {
        size_t base = i * COLS;
        for (size_t j = 0; j < COLS; j += 16) {
          __m512 m   = load_bf16_to_fp32(M_bits + base + j);
          __m512 s   = load_bf16_to_fp32(S_bits         + j);
          __m512 b   = load_bf16_to_fp32(T_bits         + j);

          // (1) add the “+1” term to the scale
          __m512 one = _mm512_set1_ps(1.0f);
          __m512 s1  = _mm512_add_ps(s, one);

          // (2) Do y = (1+scale)*M + shift
          __m512 y   = _mm512_fmadd_ps(m, s1, b);

          f32_to_bf16_rn_16(O_bits + base + j, y);
        }
      }
}
