#pragma once
// 16-wide BFP16-ebs8 store used when packing attention V.

#include <immintrin.h>

#include <cstdint>
#include <cstring>

static inline void bfp16ebs8_store16x8(const __m512 v[8], uint8_t* dst) {
    __m512i xs[8], ex[8];
    __m512i mx = _mm512_setzero_si512();
    for (int e = 0; e < 8; ++e) {
        xs[e] = _mm512_castps_si512(v[e]);
        ex[e] = _mm512_and_si512(_mm512_srli_epi32(xs[e], 23), _mm512_set1_epi32(0xFF));
        mx = _mm512_max_epi32(mx, ex[e]);
    }

    alignas(16) uint8_t shared_exp[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(shared_exp), _mm512_cvtepi32_epi8(mx));

    __m128i m[8];
    for (int e = 0; e < 8; ++e) {
        __m512i man = _mm512_and_si512(xs[e], _mm512_set1_epi32(0x007FFFFF));
        man = _mm512_mask_or_epi32(man, _mm512_test_epi32_mask(ex[e], ex[e]), man, _mm512_set1_epi32(0x00800000));
        const __mmask16 neg = _mm512_movepi32_mask(xs[e]);
        man = _mm512_mask_sub_epi32(man, neg, _mm512_setzero_si512(), man);

        __m512i v8 = _mm512_srli_epi32(man, 17);
        v8 = _mm512_srai_epi32(_mm512_slli_epi32(v8, 24), 24);
        const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(mx, ex[e]), _mm512_set1_epi32(31));
        v8 = _mm512_srav_epi32(v8, sh);
        m[e] = _mm512_cvtepi32_epi8(v8);
    }

    __m128i t[8], u[8], w[8];
    for (int k = 0; k < 4; ++k) {
        t[2 * k] = _mm_unpacklo_epi8(m[2 * k], m[2 * k + 1]);
        t[2 * k + 1] = _mm_unpackhi_epi8(m[2 * k], m[2 * k + 1]);
    }
    u[0] = _mm_unpacklo_epi16(t[0], t[2]);
    u[1] = _mm_unpackhi_epi16(t[0], t[2]);
    u[2] = _mm_unpacklo_epi16(t[1], t[3]);
    u[3] = _mm_unpackhi_epi16(t[1], t[3]);
    u[4] = _mm_unpacklo_epi16(t[4], t[6]);
    u[5] = _mm_unpackhi_epi16(t[4], t[6]);
    u[6] = _mm_unpacklo_epi16(t[5], t[7]);
    u[7] = _mm_unpackhi_epi16(t[5], t[7]);
    for (int k = 0; k < 4; ++k) {
        w[2 * k] = _mm_unpacklo_epi32(u[k], u[k + 4]);
        w[2 * k + 1] = _mm_unpackhi_epi32(u[k], u[k + 4]);
    }

    for (int k = 0; k < 8; ++k) {
        const int64_t lo = _mm_cvtsi128_si64(w[k]);
        const int64_t hi = _mm_extract_epi64(w[k], 1);
        dst[(2 * k) * 9] = shared_exp[2 * k];
        std::memcpy(dst + (2 * k) * 9 + 1, &lo, 8);
        dst[(2 * k + 1) * 9] = shared_exp[2 * k + 1];
        std::memcpy(dst + (2 * k + 1) * 9 + 1, &hi, 8);
    }
}
