#ifndef LAYERNORM_HPP
#define LAYERNORM_HPP

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw")

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>  // memcpy

// ----- bf16 storage type -----
using dtype_out = __bf16;               // 16-bit bfloat16 storage
#if defined(__AVX512BF16__) && (__has_include(<avx512bf16intrin.h>))
  #include <avx512bf16intrin.h>
  #define HAVE_AVX512_BF16 1
#else
  #define HAVE_AVX512_BF16 0
#endif
// ----- helpers: scalar bit-casts -----
static inline float bfloat16_to_float(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
static inline uint16_t float_to_bfloat16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    // round-to-nearest-even
    uint32_t r = ((x >> 16) & 1u) + 0x7FFFu;
    return (uint16_t)((x + r) >> 16);
}

// ====== vector helpers (load/store 16 bf16) ======
static inline __m512 load_bf16_to_fp32(const uint16_t* p) {
    // load 16×u16, widen to 16×u32, shift into f32 exponent bits, reinterpret as f32
    __m256i u16 = _mm256_loadu_si256((const __m256i*)p);
    __m512i u32 = _mm512_cvtepu16_epi32(u16);   // AVX-512BW
    u32 = _mm512_slli_epi32(u32, 16);
    return _mm512_castsi512_ps(u32);
}
    
static inline void store_fp32_to_bf16(uint16_t* p, __m512 v) {
    // portable RNE pack; still fast enough (only on stores)
    alignas(32) float tmp[16];
    _mm256_store_ps(tmp,     _mm512_castps512_ps256(v));
    _mm256_store_ps(tmp + 8, _mm512_extractf32x8_ps(v, 1));
    for (int i = 0; i < 16; ++i) p[i] = float_to_bfloat16(tmp[i]);
}

// ================== POINTER IMPLEMENTATION ==================
inline void layernorm_bf16_avx512_noaffine_ptr(
    const dtype_out* src,   // [B*H] bf16 storage
    dtype_out*       dst,   // [B*H] bf16 storage
    size_t B, size_t H, float eps = 1e-6f)
{
    // Use only the u16 views for all memory access to avoid aliasing UB
    const uint16_t* src_bits = reinterpret_cast<const uint16_t*>(src);
    uint16_t*       dst_bits = reinterpret_cast<uint16_t*>(dst);

    // Do NOT add `#pragma omp parallel for` here. The rows are independent and the threaded result is
    // bit-identical in isolation, but outlining the loop body changes how -ffast-math reassociates the
    // fp32 mean/variance accumulations below, which moves a handful of bf16 results by one ULP and
    // diverges the sampler over steps. Measured: 3/262144 step-1 latent elements, 85% by step 4.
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
            store_fp32_to_bf16(dst_bits + off + i, y);
        }
        for (; i < H; ++i) {
            float x = bfloat16_to_float(row[i]);
            dst_bits[off + i] = float_to_bfloat16((x - mean) * invstd);
        }
    }
}

// ================= ORIGINAL BUFFER API (unchanged) =================
template <class T> struct buffer; // your real buffer<T> providing .data()

inline void layernorm_bf16_avx512_noaffine(
    const buffer<dtype_out>& src_buf,
    buffer<dtype_out>&       dst_buf,
    size_t B, size_t H, float eps = 1e-6f)
{
    layernorm_bf16_avx512_noaffine_ptr(src_buf.data(), dst_buf.data(), B, H, eps);
}


#endif