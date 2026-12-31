#ifndef RMS_NORM_HPP
#define RMS_NORM_HPP

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstddef>

static inline float  bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    return *reinterpret_cast<float*>(&u);
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = *reinterpret_cast<uint32_t*>(&f);
    return uint16_t(u >> 16);
}

inline void convert_bf16_to_f32_avx2(const uint16_t *src16,
                              float        *dst32,
                              size_t        N)
{
    size_t i = 0;
    for (; i + 8 <= N; i += 8) {
        __m128i u16 = _mm_loadu_si128((__m128i const*)(src16 + i));
        __m256i u32 = _mm256_cvtepu16_epi32(u16);
        u32 = _mm256_slli_epi32(u32, 16);
        __m256 f32 = _mm256_castsi256_ps(u32);
        _mm256_storeu_ps(dst32 + i, f32);
    }
    for (; i < N; ++i) {
        dst32[i] = bf16_to_f32(src16[i]);
    }
}

static inline __m256 bf16x8_to_f32(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p)), 16));
}

static inline __m512 bf16x16_to_f32(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

static inline void rmsnorm_scale_row_bf16_avx512(
    const uint16_t* __restrict src,
    const float*    __restrict scale_f32,
    uint16_t*       __restrict dst,
    int D, float eps = 1e-6f)
{
    __m256 sum = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        const __m256 v = bf16x8_to_f32(src + d);
        sum = _mm256_fmadd_ps(v, v, sum);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, sum);
    float acc = tmp[0]+tmp[1]+tmp[2]+tmp[3]
              +tmp[4]+tmp[5]+tmp[6]+tmp[7];
    for (; d < D; ++d) {
        const float v = bf16_to_f32(src[d]);
        acc += v*v;
    }

    const float inv = 1.f / std::sqrt(acc / D + eps);

    const __m512  invv    = _mm512_set1_ps(inv);
    const __m512i bf_keep = _mm512_set1_epi32((int)0xFFFF0000u);

    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const __m512 n = _mm512_mul_ps(bf16x16_to_f32(src + i), invv);
        const __m512 n_bf = _mm512_castsi512_ps(
            _mm512_and_si512(_mm512_castps_si512(n), bf_keep));
        const __m512 prod = _mm512_mul_ps(n_bf, _mm512_loadu_ps(scale_f32 + i));
        _mm256_storeu_si256((__m256i*)(dst + i),
            _mm512_cvtepi32_epi16(
                _mm512_srli_epi32(_mm512_castps_si512(prod), 16)));
    }
    for (; i < D; ++i) {
        const float n    = bf16_to_f32(src[i]) * inv;
        const float n_bf = bf16_to_f32(f32_to_bf16(n));
        dst[i] = f32_to_bf16(n_bf * scale_f32[i]);
    }
}

#endif
