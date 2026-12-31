#ifndef SILU_HPP
#define SILU_HPP

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include "ops/layernorm.hpp"
// ——— 3) Approximated exp(x) in [-88,88] via 2^(x/ln2) split + 5-term poly ———
static inline __m512 exp512_ps_approx(__m512 x) {
    // clamp
    const __m512 max_x = _mm512_set1_ps(+88.0f);
    const __m512 min_x = _mm512_set1_ps(-88.0f);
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

// ——— 4) Vectorized SiLU: y = x * σ(x), σ(x)=1/(1+e^{-x}) ———
static inline void silu_bf16_avx512_noexp(
    const buffer<__bf16> &src_buf,
          buffer<__bf16> &dst_buf,
    size_t                N        // total __bf16 elements
) {
    auto const *src_bits = reinterpret_cast<const uint16_t*>(src_buf.data());
          auto *dst_bits = reinterpret_cast<      uint16_t*>(dst_buf.data());

    size_t i = 0;
    // AVX-512 main loop: 16 lanes per iteration
    for (; i + 15 < N; i += 16) {
        // unpack BFloat16 → FP32
        __m512 x   = load_bf16_to_fp32(src_bits + i);

        // sigmoid: 1/(1+exp(−x))
        __m512 neg = _mm512_sub_ps(_mm512_setzero_ps(), x);
        __m512 e   = exp512_ps_approx(neg);
        __m512 sig = _mm512_div_ps(_mm512_set1_ps(1.0f),
                                   _mm512_add_ps(e, _mm512_set1_ps(1.0f)));

        // SiLU = x * sigmoid(x)
        __m512 y   = _mm512_mul_ps(x, sig);

        // repack FP32 → BFloat16
        store_fp32_to_bf16(dst_bits + i, y);
    }

    // scalar tail
    for (; i < N; ++i) {
        // unpack
        uint32_t u; memcpy(&u, &src_bits[i],4);
        float    xv; memcpy(&xv, &u,4);

        float sv = xv/(1.0f + std::exp(-xv));   // scalar SiLU

        uint32_t ru; memcpy(&ru, &sv,4);
        dst_bits[i] = uint16_t(ru >> 16);
    }
}
#endif