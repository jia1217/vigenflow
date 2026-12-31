#pragma once
// Timestep embedding and the SiLU between the modulation layers.
#include <cmath>
#include <cstdlib>
#include <immintrin.h>
#include "ops/typedef.hpp"

inline void timestep_embedding(
    const float *t,
    int          N,
    int          dim,
    float       *out,
    float        max_period,
    float        time_factor
) {
    int half = dim / 2;
    float log_max = std::log(max_period);

    // 1) Precompute freq table
    float *freq = (float*)std::malloc(sizeof(float) * half);
    for (int j = 0; j < half; ++j) {
        freq[j] = std::exp(-log_max * (j / float(half)));
    }

    // 2) Compute embeddings in parallel over batch
    #pragma omp parallel for if(N > 256)
    for (int i = 0; i < N; ++i) {
        float ti = t[i] * time_factor;
        float *row = out + i * dim;
        for (int j = 0; j < half; ++j) {
            float angle = ti * freq[j];
            row[j]         = std::cos(angle);
        }
        // second half = sines
        for (int j = 0; j < half; ++j) {
            float angle = ti * freq[j];
            row[j + half] = std::sin(angle);
        }
        if (dim & 1) {
            row[dim - 1] = 0.0f;
        }
    }

    std::free(freq);
}

inline __m512 exp512_ps_approx(__m512 x) {
    // clamp
    const __m512 max_x = _mm512_set1_ps(+80.0f);
    const __m512 min_x = _mm512_set1_ps(-80.0f);
    x = _mm512_max_ps(min_x, _mm512_min_ps(max_x, x));

    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2   = _mm512_set1_ps(0.6931471805599453f);

    // fx = x * (1/ln2)
    __m512 fx = _mm512_mul_ps(x, log2e);
    // round down for integer exponent
    __m512i ix = _mm512_cvttps_epi32(fx);
    // build 2^n via bit-twiddling: (ix + 127) << 23
    __m512i e_i = _mm512_slli_epi32(_mm512_add_epi32(ix, _mm512_set1_epi32(127)), 23);
    __m512  exp_n = _mm512_castsi512_ps(e_i);

    // fractional remainder f = x – ix*ln2
    __m512 f = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(ix), ln2, x);

    // 5-term minimax on f∈[0,1]:
    const __m512 c5 = _mm512_set1_ps(1.0f/120.0f);
    const __m512 c4 = _mm512_set1_ps(1.0f/24.0f);
    const __m512 c3 = _mm512_set1_ps(1.0f/6.0f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c1 = _mm512_set1_ps(1.0f);

    __m512 p = _mm512_fmadd_ps(c5, f, c4);
    p = _mm512_fmadd_ps(p,  f, c3);
    p = _mm512_fmadd_ps(p,  f, c2);
    p = _mm512_fmadd_ps(p,  f, c1);
    p = _mm512_fmadd_ps(p,  f, _mm512_set1_ps(1.0f));

    return _mm512_mul_ps(exp_n, p);
}

// Pointer core: supports writing into a sub-range of an A BO (e.g. after pad).
// Same vector path as the previous swish_avx512_bf16_hwc: OpenMP, masked
// remainder, hardware bf16 <-> f32 converts, approximated exp.
inline void silu_bf16_avx512_noexp(
    const uint16_t* src_bits,
          uint16_t* dst_bits,
    size_t          N  // total bf16 elements
) {
    const int size = static_cast<int>(N);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < size; i += 16) {
        const __mmask16 mask =
            (i + 16 <= size)
                ? static_cast<__mmask16>(0xFFFF)
                : static_cast<__mmask16>((1 << (size - i)) - 1);

        const __m256i bf_vec =
            _mm256_maskz_loadu_epi16(mask, src_bits + i);
        const __m512 x = _mm512_cvtpbh_ps((__m256bh)bf_vec);

        const __m512 neg = _mm512_sub_ps(_mm512_setzero_ps(), x);
        const __m512 e = exp512_ps_approx(neg);
        const __m512 sig = _mm512_div_ps(
            _mm512_set1_ps(1.0f),
            _mm512_add_ps(e, _mm512_set1_ps(1.0f)));
        const __m512 y = _mm512_mul_ps(x, sig);

        const __m256bh y_bf16 = _mm512_cvtneps_pbh(y);
        _mm256_mask_storeu_epi16(dst_bits + i, mask, (__m256i)y_bf16);
    }
}

inline void silu_bf16_avx512_noexp(
    const buffer<dtype_in> &src_buf,
          buffer<dtype_out> &dst_buf,
    size_t                N        // total dtype_in elements
) {
    silu_bf16_avx512_noexp(
        reinterpret_cast<const uint16_t*>(src_buf.data()),
        reinterpret_cast<uint16_t*>(dst_buf.data()),
        N);
}
