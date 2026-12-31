#pragma once
// BF16 vectors: conversion to and from FP32, copy, multiply, add, and the Euler update.
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include "ops/typedef.hpp"

inline uint16_t float_to_bfloat16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  // round-to-nearest-even
  uint32_t r = ((x >> 16) & 1u) + 0x7FFFu;
  return (uint16_t)((x + r) >> 16);
}

inline float bfloat16_to_float(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline __m512 load_bf16_to_fp32(const uint16_t* p) {
  // load 16×u16, widen to 16×u32, shift into f32 exponent bits, reinterpret as f32
  __m256i u16 = _mm256_loadu_si256((const __m256i*)p);
  __m512i u32 = _mm512_cvtepu16_epi32(u16);   // AVX-512BW
  u32 = _mm512_slli_epi32(u32, 16);
  return _mm512_castsi512_ps(u32);
}

inline __m512 bf16_load16_to_f32(const dtype_in* p) {
  __m256i u16 = _mm256_loadu_si256((const __m256i*)p);   // 16x u16
  __m512i u32 = _mm512_cvtepu16_epi32(u16);              // 16x u32
  u32 = _mm512_slli_epi32(u32, 16);
  return _mm512_castsi512_ps(u32);
}

inline void f32_store16_to_bf16_rne(dtype_out* p, __m512 v) {
    __m256bh b16 = _mm512_cvtneps_pbh(v);
    _mm256_storeu_si256((__m256i*)p, (__m256i)b16);
}

// The integer form of the same rounding (it keeps subnormal values, which the instruction flushes).
inline void f32_to_bf16_rn_16(uint16_t* out16, __m512 x) {
    __m512i u = _mm512_castps_si512(x);
    __m512i lsb  = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    u = _mm512_add_epi32(u, bias);
    __m512i hi = _mm512_srli_epi32(u, 16);                       // bf16 bits in low 16
    __m256i pack16 = _mm512_cvtepi32_epi16(hi);                  // pack 16x u16
    _mm256_storeu_si256((__m256i*)out16, pack16);
}

inline void copy_bf16_to_bf16_avx512(const dtype_in* src,
     dtype_in* dst,
     size_t count) {
    const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(src);
    uint16_t*       dst_u16 = reinterpret_cast<uint16_t*>(dst);

    size_t i = 0;
    const size_t V = 32;
    for (; i + V <= count; i += V) {
    __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_u16 + i));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_u16 + i), v);
    }
    if (i < count) {
    std::memcpy(dst_u16 + i, src_u16 + i, (count - i) * sizeof(uint16_t));
    }
}

inline void bf16_mul_avx512(uint16_t* out, const uint16_t* a, const uint16_t* b, size_t n) {
    constexpr size_t VEC = 16;
    size_t i = 0;
    for (; i + VEC <= n; i += VEC) {
        __m512 va = load_bf16_to_fp32(a + i);
        __m512 vb = load_bf16_to_fp32(b + i);
        __m512 vc = _mm512_mul_ps(va, vb);
        _mm256_storeu_si256((__m256i*)(out + i), (__m256i)_mm512_cvtneps_pbh(vc));
    }
    // tail (rare for your sizes)
    for (; i < n; ++i) {
        uint32_t fa = (uint32_t)a[i] << 16;
        uint32_t fb = (uint32_t)b[i] << 16;
        float aa = *reinterpret_cast<float*>(&fa);
        float bb = *reinterpret_cast<float*>(&fb);
        float cc = aa * bb;

        uint32_t bits = *reinterpret_cast<uint32_t*>(&cc);
        uint32_t lsb  = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        out[i] = (uint16_t)(bits >> 16);
    }
}

// Row-wise add with optional pitches:
//   a: [rows, a_pitch]  (use leading cols)
//   b: [rows, b_pitch]  (use leading cols)
//   out: [rows, cols]
// Typical: dense A (pitch=cols) + NPU C with N-pad (b_pitch > cols).
inline void add_avx512_bf16_pitched(
    const dtype_out* __restrict input_a,
    const dtype_out* __restrict input_b,
    dtype_out* __restrict output,
    std::size_t rows,
    std::size_t cols,
    std::size_t a_pitch,
    std::size_t b_pitch) {
    if (input_a == nullptr || input_b == nullptr || output == nullptr ||
        rows == 0 || cols == 0 || a_pitch < cols || b_pitch < cols) {
        return;
    }
    #pragma omp parallel for schedule(static)
    for (std::size_t r = 0; r < rows; ++r) {
        const dtype_out* __restrict a = input_a + r * a_pitch;
        const dtype_out* __restrict b = input_b + r * b_pitch;
        dtype_out* __restrict o = output + r * cols;
        std::size_t j = 0;
        for (; j + 16 <= cols; j += 16) {
            const __m256i a_raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(a + j));
            const __m256i b_raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(b + j));
            const __m512 a_vec = _mm512_cvtpbh_ps((__m256bh)a_raw);
            const __m512 b_vec = _mm512_cvtpbh_ps((__m256bh)b_raw);
            const __m512 sum_vec = _mm512_add_ps(a_vec, b_vec);
            const __m256bh res_bf16 = _mm512_cvtneps_pbh(sum_vec);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(o + j), (__m256i)res_bf16);
        }
        for (; j < cols; ++j) {
            const float af = static_cast<float>(a[j]);
            const float bf = static_cast<float>(b[j]);
            o[j] = static_cast<dtype_out>(af + bf);
        }
    }
}

// ---------- Raw-pointer kernel (BF16 stored as u16) ----------
inline void bf16_axpy_into_u16(
        uint16_t*       dst,     // base + (t_prev - t_curr) * x
        const uint16_t* base,
        const uint16_t* x,
        float t_prev, float t_curr,
        size_t N)                // element count
{
    const float  delta  = t_prev - t_curr;
    const __m512 vdelta = _mm512_set1_ps(delta);

    const size_t vecN = N & ~size_t(15);
    size_t i = 0;

    // Vector body
    for (; i < vecN; i += 16) {
        __m512 base_ps = load_bf16_to_fp32(base + i);
        __m512 x_ps    = load_bf16_to_fp32(x + i);

        __m512 out_ps  = _mm512_fmadd_ps(vdelta, x_ps, base_ps); // base + delta*x
        f32_to_bf16_rn_16(dst + i, out_ps);
    }

    // Scalar tail
    for (; i < N; ++i) {
        uint32_t b = uint32_t(base[i]) << 16;
        uint32_t v = uint32_t(x[i])    << 16;
        float fb, fx;
        std::memcpy(&fb, &b, 4);
        std::memcpy(&fx, &v, 4);
        float fr = fb + delta * fx;

        uint32_t bits; std::memcpy(&bits, &fr, 4);
        bits += ((bits >> 16) & 1u) + 0x7FFFu;     // RNE -> BF16
        dst[i] = uint16_t(bits >> 16);
    }
}

// ---------- Buffer overload for buffer<std::bfloat16_t> ----------
template <class Buffer>
inline void bf16_axpy_into(Buffer& update_img,
                           const Buffer& denoise_noise,
                           const Buffer& all_fc_out,
                           float t_prev, float t_curr)
{
    static_assert(sizeof(dtype_in)==2, "BF16 must be 16 bits");
    const size_t N   = update_img.size(); // ELEMENTS (ensure your buffer returns elements)
    auto* dst  = reinterpret_cast<uint16_t*>(update_img.data());
    auto* base = reinterpret_cast<const uint16_t*>(denoise_noise.data());
    auto* x    = reinterpret_cast<const uint16_t*>(all_fc_out.data());
    bf16_axpy_into_u16(dst, base, x, t_prev, t_curr, N);
}
