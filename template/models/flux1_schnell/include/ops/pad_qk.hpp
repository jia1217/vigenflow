#ifndef HEAD_QK_HPP
#define HEAD_QK_HPP

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdfloat>
#include "ops/typedef.hpp"
#include "runtime/buffer.hpp"

inline void copy_u16_to_bf16_avx512(const uint16_t* __restrict src,
    dtype_out* __restrict dst, size_t n)
{
    size_t i = 0;
    const size_t aligned = n - n % 32;
    for (; i < aligned; i += 32) {
        __m512i v = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, v);
    }
    for (; i < n; ++i) dst[i] = std::bit_cast<dtype_out>(src[i]);
}

inline void copy_bf16_avx512(const dtype_out* __restrict src,
    dtype_out* __restrict dst, size_t n) {
size_t i=0;
for (; i+32<=n; i+=32) {
__m512i v = _mm512_loadu_si512((const void*)(src+i));
_mm512_storeu_si512((void*)(dst+i), v);
}
if (i<n) std::memcpy(dst+i, src+i, (n-i)*sizeof(dtype_out));
}

static inline __m512 load16_bf16_to_f32(const std::bfloat16_t* src) {
__m256i u16  = _mm256_loadu_si256((const __m256i*)src);
__m512i u32  = _mm512_cvtepu16_epi32(u16);
u32          = _mm512_slli_epi32(u32, 16);
return _mm512_castsi512_ps(u32);
}

static inline void store16_f32_as_bf16(std::bfloat16_t* dst, __m512 v) {
__m512i x  = _mm512_castps_si512(v);
__m512i lsb = _mm512_srli_epi32(x, 16);
__m512i rnd = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF),
                            _mm512_and_si512(lsb, _mm512_set1_epi32(1)));
x = _mm512_add_epi32(x, rnd);
x = _mm512_srli_epi32(x, 16);
__m256i u16 = _mm512_cvtusepi32_epi16(x);
_mm256_storeu_si256((__m256i*)dst, u16);
}

static inline void load_bias64_f32(const std::bfloat16_t* bias,
                            __m512& b0, __m512& b1,
                            __m512& b2, __m512& b3) {
b0 = load16_bf16_to_f32(bias +  0);
b1 = load16_bf16_to_f32(bias + 16);
b2 = load16_bf16_to_f32(bias + 32);
b3 = load16_bf16_to_f32(bias + 48);
}

inline void concat_2d_bf16(
    const buffer<dtype_out> &a,
    const buffer<dtype_out> &b,
          buffer<dtype_out> &out,
    int rows_a,
    int rows_b,
    int D)
{
    const size_t elems_a = (size_t)rows_a * (size_t)D;
    const size_t elems_b = (size_t)rows_b * (size_t)D;

    out.resize(elems_a + elems_b);

    dtype_out *out_ptr = out.data();
    std::memcpy(out_ptr, a.data(), elems_a * sizeof(dtype_out));
    std::memcpy(out_ptr + elems_a, b.data(), elems_b * sizeof(dtype_out));
}

static inline __m512 bf16_load32_to_f32(const dtype_out* p) {
    __m512i u16x32 = _mm512_loadu_si512((const __m512i*)p);
    __m256i lo16   = _mm512_castsi512_si256(u16x32);
    __m256i hi16   = _mm512_extracti64x4_epi64(u16x32, 1);
    __m512i lo32   = _mm512_cvtepu16_epi32(lo16);
    __m512i hi32   = _mm512_cvtepu16_epi32(hi16);
    lo32           = _mm512_slli_epi32(lo32, 16);
    hi32           = _mm512_slli_epi32(hi32, 16);
    return _mm512_castsi512_ps(lo32);
}

static inline __m512 bf16_load32_hi_to_f32(const dtype_out* p) {
    __m512i u16x32 = _mm512_loadu_si512((const __m512i*)p);
    __m256i hi16   = _mm512_extracti64x4_epi64(u16x32, 1);
    __m512i hi32   = _mm512_cvtepu16_epi32(hi16);
    hi32           = _mm512_slli_epi32(hi32, 16);
    return _mm512_castsi512_ps(hi32);
}

static inline __m256i f32_to_bf16_rne_pack16(__m512 f32) {
#ifdef __AVX512BF16__
    __m256bh bh = _mm512_cvtneps_pbh(f32);
    return std::bit_cast<__m256i>(bh);
#else
    __m512i u   = _mm512_castps_si512(f32);
    __m512i lsb = _mm512_srli_epi32(u, 16);
    lsb         = _mm512_and_si512(lsb, _mm512_set1_epi32(1));
    __m512i add = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    u           = _mm512_add_epi32(u, add);
    u           = _mm512_srli_epi32(u, 16);
    return _mm512_cvtepi32_epi16(u);
#endif
}

inline void add_bias_rows_bf16_avx512(
    const dtype_out* __restrict C_out_2,
    const dtype_out* __restrict bias_txt_v,
    dtype_out*       __restrict txt_v_out_bias,
    int M, int N)
{
    for (int i = 0; i < M; ++i) {
        size_t base = (size_t)i * (size_t)N;

        int j = 0;
        for (; j + 32 <= N; j += 32) {
            __m512 c_lo = bf16_load32_to_f32(C_out_2 + base + j);
            __m512 b_lo = bf16_load32_to_f32(bias_txt_v + j);
            __m512 c_hi = bf16_load32_hi_to_f32(C_out_2 + base + j);
            __m512 b_hi = bf16_load32_hi_to_f32(bias_txt_v + j);

            __m512 y_lo = _mm512_add_ps(c_lo, b_lo);
            __m512 y_hi = _mm512_add_ps(c_hi, b_hi);

            __m256i y0 = f32_to_bf16_rne_pack16(y_lo);
            __m256i y1 = f32_to_bf16_rne_pack16(y_hi);
            _mm256_storeu_si256((__m256i*)(txt_v_out_bias + base + j), y0);
            _mm256_storeu_si256((__m256i*)(txt_v_out_bias + base + j + 16), y1);
        }

        for (; j < N; ++j) {
            uint32_t uiC = (uint32_t)std::bit_cast<uint16_t>(C_out_2[base + j]) << 16;
            uint32_t uiB = (uint32_t)std::bit_cast<uint16_t>(bias_txt_v[j]) << 16;
            float y = std::bit_cast<float>(uiC) + std::bit_cast<float>(uiB);
#ifdef __AVX512BF16__
            txt_v_out_bias[base + j] = (dtype_out)y;
#else
            uint32_t ui = std::bit_cast<uint32_t>(y);
            ui += 0x7FFF + ((ui >> 16) & 1);
            txt_v_out_bias[base + j] = std::bit_cast<dtype_out>((uint16_t)(ui >> 16));
#endif
        }
    }
}

inline void add_bias_final_bf16_avx512(const std::bfloat16_t* __restrict C_out_4,
                        const std::bfloat16_t* __restrict bias_img2,
                        std::bfloat16_t*       __restrict all_fc_out,
                        int rows, int row_stride) {
__m512 b0, b1, b2, b3;
load_bias64_f32(bias_img2, b0, b1, b2, b3);

for (int i = 0; i < rows; ++i) {
 const std::bfloat16_t* src = C_out_4    + (size_t)i * row_stride;
 std::bfloat16_t*       dst = all_fc_out + (size_t)i * 64;

 _mm_prefetch((const char*)(src + row_stride), _MM_HINT_T0);

 __m512 x0 = load16_bf16_to_f32(src +  0);
 __m512 x1 = load16_bf16_to_f32(src + 16);
 __m512 x2 = load16_bf16_to_f32(src + 32);
 __m512 x3 = load16_bf16_to_f32(src + 48);

 x0 = _mm512_add_ps(x0, b0);
 x1 = _mm512_add_ps(x1, b1);
 x2 = _mm512_add_ps(x2, b2);
 x3 = _mm512_add_ps(x3, b3);

 store16_f32_as_bf16(dst +  0, x0);
 store16_f32_as_bf16(dst + 16, x1);
 store16_f32_as_bf16(dst + 32, x2);
 store16_f32_as_bf16(dst + 48, x3);
}
}

static inline __m512 bf16bits_to_ps(__m256i u16v) {
    __m512i u32v = _mm512_cvtepu16_epi32(u16v);
    u32v = _mm512_slli_epi32(u32v, 16);
    return _mm512_castsi512_ps(u32v);
}
static inline __m256i ps_to_bf16bits(__m512 ps) {
    __m512i x   = _mm512_castps_si512(ps);
    __m512i rnd = _mm512_set1_epi32(0x00007FFF);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(x,16), _mm512_set1_epi32(1));
    x = _mm512_add_epi32(x, _mm512_add_epi32(rnd, lsb));
    x = _mm512_srli_epi32(x, 16);
    return _mm512_cvtusepi32_epi16(x);
}

static inline void bf16_axpy_into_u16(
        uint16_t*       dst,
        const uint16_t* base,
        const uint16_t* x,
        float t_prev, float t_curr,
        size_t N)
{
    const float  delta  = t_prev - t_curr;
    const __m512 vdelta = _mm512_set1_ps(delta);

    const size_t vecN = N & ~size_t(15);
    size_t i = 0;

    for (; i < vecN; i += 16) {
        __m256i vbase_u16 = _mm256_loadu_si256((const __m256i*)(base + i));
        __m256i vx_u16    = _mm256_loadu_si256((const __m256i*)(x    + i));

        __m512 base_ps = bf16bits_to_ps(vbase_u16);
        __m512 x_ps    = bf16bits_to_ps(vx_u16);

        __m512 out_ps  = _mm512_fmadd_ps(vdelta, x_ps, base_ps);
        __m256i out_u16= ps_to_bf16bits(out_ps);

        _mm256_storeu_si256((__m256i*)(dst + i), out_u16);
    }

    for (; i < N; ++i) {
        uint32_t b = uint32_t(base[i]) << 16;
        uint32_t v = uint32_t(x[i])    << 16;
        float fb, fx;
        std::memcpy(&fb, &b, 4);
        std::memcpy(&fx, &v, 4);
        float fr = fb + delta * fx;

        uint32_t bits; std::memcpy(&bits, &fr, 4);
        bits += ((bits >> 16) & 1u) + 0x7FFFu;
        dst[i] = uint16_t(bits >> 16);
    }
}

template <class Buffer>
inline void bf16_axpy_into(Buffer& update_img,
                           const Buffer& denoise_noise,
                           const Buffer& all_fc_out,
                           float t_prev, float t_curr)
{
    static_assert(sizeof(std::bfloat16_t)==2, "BF16 must be 16 bits");
    const size_t N   = update_img.size();
    auto* dst  = reinterpret_cast<uint16_t*>(update_img.data());
    auto* base = reinterpret_cast<const uint16_t*>(denoise_noise.data());
    auto* x    = reinterpret_cast<const uint16_t*>(all_fc_out.data());
    bf16_axpy_into_u16(dst, base, x, t_prev, t_curr, N);
}

#endif
