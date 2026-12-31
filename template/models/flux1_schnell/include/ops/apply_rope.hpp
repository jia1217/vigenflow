#ifndef APPLY_ROPE_HPP
#define APPLY_ROPE_HPP

#include <immintrin.h>
#include "ops/typedef.hpp"
#include <cstddef>

static inline __m512 bf16_load16_to_f32(const dtype_in* p) {
    __m256i u16 = _mm256_loadu_si256((const __m256i*)p);
    __m512i u32 = _mm512_cvtepu16_epi32(u16);
    u32 = _mm512_slli_epi32(u32, 16);
    return _mm512_castsi512_ps(u32);
}

static inline void f32_store16_to_bf16_rne(dtype_out* p, __m512 v) {
#if defined(__AVX512BF16__)
    __m256bh b16 = _mm512_cvtneps_pbh(v);
    _mm256_storeu_si256((__m256i*)p, (__m256i)b16);
#else
    __m512i x   = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(x,16), _mm512_set1_epi32(1));
    __m512i t   = _mm512_add_epi32(x, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    __m512i y   = _mm512_srli_epi32(t, 16);
    __m256i lo  = _mm512_extracti64x4_epi64(y, 0);
    __m256i hi  = _mm512_extracti64x4_epi64(y, 1);
    __m256i pk  = _mm256_packus_epi32(lo, hi);
    _mm256_storeu_si256((__m256i*)p, pk);
#endif
}

inline void build_pos_cs_from_pos_all(
  const buffer<float> &pos_all,
  buffer<float>       &pos_c_all,
  buffer<float>       &pos_s_all,
  int L, int D)
{
  const size_t pos_stride = 2u * (size_t)D;

  if (pos_c_all.size() < (size_t)L * (size_t)D)
      pos_c_all.resize((size_t)L * (size_t)D);
  if (pos_s_all.size() < (size_t)L * (size_t)D)
      pos_s_all.resize((size_t)L * (size_t)D);

  for (int t = 0; t < L; ++t) {
      const float *pos_ptr = pos_all.data() + (size_t)t * pos_stride;
      float *c_row = pos_c_all.data() + (size_t)t * D;
      float *s_row = pos_s_all.data() + (size_t)t * D;

      const int n_pairs = D / 2;

      for (int pair = 0; pair < n_pairs; ++pair) {
          const size_t m = (size_t)pair * 4;
          float c = pos_ptr[m + 0];
          float s = pos_ptr[m + 2];

          const int d0 = pair * 2;
          const int d1 = d0 + 1;

          c_row[d0] = c;
          c_row[d1] = c;
          s_row[d0] = s;
          s_row[d1] = s;
      }
  }
}

#endif
