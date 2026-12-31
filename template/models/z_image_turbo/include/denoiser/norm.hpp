#pragma once
// RMSNorm with a scale, the residuals, and the normalization of the final layer. The inputs of the
// GEMMs are written in their packed layout.
//
//   rmsnorm_scale_pack   A = RMSNorm(x) * scale
//   residual_norm_pack   x += RMSNorm(C) * gate, then A = RMSNorm(x) * scale, in one pass
//   add_rmsnorm          x += RMSNorm(C) * gate
//   layernorm_scale      out = LayerNorm(x) * scale
//
// x has 3840 columns. The GEMMs take 4096, so the last 256 columns of A stay zero and those of C
// are not read. mul_and_store_bf16_avx2 cuts values off to BF16, as the released worker does.
#include <cmath>
#include <vector>
#include "ops/bfp16.hpp"

inline constexpr size_t HIDDEN = 3840, GEMM_WIDTH = 4096;

inline void convert_bf16_to_f32_avx2(const dtype_out* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const __m256i bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16)));
    }
}

// Not inlined: with -ffast-math a known n turns the division into a multiplication, which changes the
// last bits, and the cut to BF16 below makes that visible in the image.
[[gnu::noinline, gnu::noclone]] inline void rmsnorm_avx2(float* row, size_t n, float eps = 1e-6f) {
    __m256 sum = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(row + i);
        sum = _mm256_fmadd_ps(v, v, sum);
    }
    float part[8];
    _mm256_storeu_ps(part, sum);
    const float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    const __m256 inverse = _mm256_set1_ps(1.f / std::sqrt(total / float(n) + eps));
    for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(row + i, _mm256_mul_ps(_mm256_loadu_ps(row + i), inverse));
}

// out = row * scale. Both the input and the product are cut off to BF16.
inline void mul_and_store_bf16_avx2(const float* row, const float* scale, dtype_out* out, size_t n) {
    const __m256i high = _mm256_set1_epi32(int(0xffff0000));
    for (size_t i = 0; i < n; i += 8) {
        const __m256 v = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(row + i)), high));
        const __m256i product = _mm256_castps_si256(_mm256_mul_ps(v, _mm256_loadu_ps(scale + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm256_cvtepi32_epi16(_mm256_srli_epi32(product, 16)));
    }
}

inline void pack_row(const dtype_out* row, uint8_t* a, size_t t, size_t n, const a_bfp_geom& geom) {
    for (size_t k = 0; k < n; k += 16)
        bfp16ebs8_store2(bf16_load16_to_f32(row + k), a + geom.byte_off(t, k), a + geom.byte_off(t, k + 8));
}

// Row t of A = RMSNorm(x) * scale.
inline void rmsnorm_scale_pack_row(const dtype_out* x, const float* scale, uint8_t* a, size_t t, const a_bfp_geom& geom) {
    alignas(64) float row[HIDDEN];
    alignas(64) dtype_out scaled[HIDDEN];
    convert_bf16_to_f32_avx2(x, row, HIDDEN);
    rmsnorm_avx2(row, HIDDEN);
    mul_and_store_bf16_avx2(row, scale, scaled, HIDDEN);
    pack_row(scaled, a, t, HIDDEN, geom);
}

inline void rmsnorm_scale_pack(const dtype_out* x, const float* scale, uint8_t* a, size_t rows) {
    const a_bfp_geom geom(GEMM_WIDTH);
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t) rmsnorm_scale_pack_row(x + t * HIDDEN, scale, a, t, geom);
}

inline void residual_norm_pack(const dtype_out* c, const float* gate, dtype_out* x, const float* scale, uint8_t* a, size_t rows) {
    const a_bfp_geom geom(GEMM_WIDTH);
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t) {
        alignas(64) float row[HIDDEN];
        alignas(64) dtype_out change[HIDDEN];
        dtype_out* state = x + t * HIDDEN;
        convert_bf16_to_f32_avx2(c + t * GEMM_WIDTH, row, HIDDEN);
        rmsnorm_avx2(row, HIDDEN);
        mul_and_store_bf16_avx2(row, gate, change, HIDDEN);
        for (size_t i = 0; i < HIDDEN; i += 16)
            f32_to_bf16_rn_16(reinterpret_cast<uint16_t*>(state + i),
                              _mm512_add_ps(bf16_load16_to_f32(change + i), bf16_load16_to_f32(state + i)));
        rmsnorm_scale_pack_row(state, scale, a, t, geom);
    }
}

inline void add_rmsnorm(const dtype_out* c, const float* gate, dtype_out* x, size_t rows) {
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t) {
        const dtype_out* row = c + t * GEMM_WIDTH;
        dtype_out* state = x + t * HIDDEN;
        __m512 sum = _mm512_setzero_ps();
        for (size_t i = 0; i < HIDDEN; i += 16) {
            const __m512 v = bf16_load16_to_f32(row + i);
            sum = _mm512_fmadd_ps(v, v, sum);
        }
        const __m512 inverse = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(sum) / float(HIDDEN) + 1e-6f));
        for (size_t i = 0; i < HIDDEN; i += 16) {
            const __m512 change = _mm512_mul_ps(_mm512_mul_ps(bf16_load16_to_f32(row + i), inverse), _mm512_loadu_ps(gate + i));
            f32_to_bf16_rn_16(reinterpret_cast<uint16_t*>(state + i), _mm512_add_ps(change, bf16_load16_to_f32(state + i)));
        }
    }
}

// -ffast-math may split a sum over several registers, and how depends on the surrounding code. The
// attribute keeps the order written here, so that the image does not change with it.
__attribute__((optimize("no-associative-math")))
inline void layernorm_scale(const dtype_out* x, const dtype_out* scale, dtype_out* out, size_t rows) {
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t) {
        const dtype_out* row = x + t * HIDDEN;
        __m512 sum = _mm512_setzero_ps();
        for (size_t i = 0; i < HIDDEN; i += 16) sum = _mm512_add_ps(sum, bf16_load16_to_f32(row + i));
        const __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(sum) / float(HIDDEN));
        __m512 squares = _mm512_setzero_ps();
        for (size_t i = 0; i < HIDDEN; i += 16) {
            const __m512 d = _mm512_sub_ps(bf16_load16_to_f32(row + i), mean);
            squares = _mm512_fmadd_ps(d, d, squares);
        }
        const __m512 inverse = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(squares) / float(HIDDEN) + 1e-6f));
        for (size_t i = 0; i < HIDDEN; i += 16) {
            const __m512 normed = roundtrip_fp32_through_bf16(_mm512_mul_ps(_mm512_sub_ps(bf16_load16_to_f32(row + i), mean), inverse));
            f32_to_bf16_rn_16(reinterpret_cast<uint16_t*>(out + t * HIDDEN + i), _mm512_mul_ps(normed, bf16_load16_to_f32(scale + i)));
        }
    }
}
