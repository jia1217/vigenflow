#pragma once
// AVX-512 packing into the BFP16 A layout of the BFP16 bias GEMM. Same bytes as floatToBfp16(8, ...) over pack_a_activations_bfp16's block
// order, without the float copy, the reordered scratch matrix or the scalar loop.

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ops/typedef.hpp"

// Byte offset of the 8-value block holding row m, columns k..k+7, in pack_a_activations_bfp16's
// layout: rows_per_slab-row slabs, then k64 chunk, 32-row core group, row-block pair, k block,
// pair half, row. K must be a multiple of 64. rows_per_slab is the GEMM's per-core m_size:
// 128 for the bias GEMM, 64 for the m64 T5 design.
struct a_bfp_geom {
    static constexpr size_t kRowsPerSlab = 128, kRowsPerCore = 32, kKSub = 64, kR = 8;
    size_t slab_rows, s_inner, s_kb, s_zp, s_rg, s_k64, s_slab;

    explicit a_bfp_geom(size_t K, size_t rows_per_slab = kRowsPerSlab)
        : slab_rows(rows_per_slab), s_inner(kR), s_kb(2 * kR), s_zp((kKSub / kR) * s_kb), s_rg(2 * s_zp),
          s_k64((rows_per_slab / kRowsPerCore) * s_rg), s_slab((K / kR) * rows_per_slab) {}

    size_t byte_off(size_t m, size_t k) const {
        const size_t slab = m / slab_rows, m128 = m % slab_rows;
        const size_t rg = m128 / kRowsPerCore, mg = m128 % kRowsPerCore;
        const size_t rb = mg / kR, mr = mg % kR;
        return (slab * s_slab + (k / kKSub) * s_k64 + rg * s_rg + (rb / 2) * s_zp + ((k % kKSub) / kR) * s_kb +
                (rb % 2) * s_inner + mr) * 9;
    }
};

static inline __m512 bfp16_load_bf16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

// 16 float lanes -> two v8bfp16ebs8 blocks ([shared exponent][8 x int8], truncating), as floatToBfp16.
static inline void bfp16ebs8_store2(__m512 v, uint8_t* dst0, uint8_t* dst1) {
    const __m512i x = _mm512_castps_si512(v);
    const __m512i exp = _mm512_and_si512(_mm512_srli_epi32(x, 23), _mm512_set1_epi32(0xFF));
    // Max exponent within each 8-lane block: 128-bit-lane swap, then 64, then 32.
    __m512i mx = _mm512_max_epi32(exp, _mm512_shuffle_i32x4(exp, exp, _MM_SHUFFLE(2, 3, 0, 1)));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_CDAB));

    __m512i man = _mm512_and_si512(x, _mm512_set1_epi32(0x007FFFFF));
    man = _mm512_mask_or_epi32(man, _mm512_test_epi32_mask(exp, exp), man, _mm512_set1_epi32(0x00800000));
    man = _mm512_mask_sub_epi32(man, _mm512_movepi32_mask(x), _mm512_setzero_si512(), man);
    // >> 17 keeps 7 magnitude bits; sign-extend the low byte, then shift by (maxExp - exp) <= 31.
    __m512i v8 = _mm512_srli_epi32(man, 17);
    v8 = _mm512_srai_epi32(_mm512_slli_epi32(v8, 24), 24);
    v8 = _mm512_srav_epi32(v8, _mm512_min_epi32(_mm512_sub_epi32(mx, exp), _mm512_set1_epi32(31)));

    alignas(16) uint8_t m[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(m), _mm512_cvtepi32_epi8(v8));
    const __m128i exps = _mm512_cvtepi32_epi8(mx);
    dst0[0] = uint8_t(_mm_cvtsi128_si32(exps));
    std::memcpy(dst0 + 1, m, 8);
    dst1[0] = uint8_t(_mm_extract_epi8(exps, 8));
    std::memcpy(dst1 + 1, m + 8, 8);
}

// bf16 [rows, width] -> packed A columns [k_offset, k_offset + width) of a K-wide GEMM input.
inline void pack_bf16_rows_bfp16(const dtype_out* src, size_t rows, size_t width, uint8_t* dst, size_t K,
                                 size_t k_offset = 0, size_t rows_per_slab = a_bfp_geom::kRowsPerSlab) {
    const a_bfp_geom geom(K, rows_per_slab);
    const auto* bits = reinterpret_cast<const uint16_t*>(src);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < width; c += 16)
            bfp16ebs8_store2(bfp16_load_bf16(bits + r * width + c), dst + geom.byte_off(r, k_offset + c),
                             dst + geom.byte_off(r, k_offset + c + 8));
}

// Zero rows [from, to) of a packed K-wide A (a zero block is 9 zero bytes).
inline void zero_bfp16_rows(uint8_t* dst, size_t from, size_t to, size_t K) {
    const a_bfp_geom geom(K);
    for (size_t r = from; r < to; ++r)
        for (size_t k = 0; k < K; k += 8) std::memset(dst + geom.byte_off(r, k), 0, 9);
}
