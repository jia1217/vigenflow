#pragma once
// BFP16: eight values share one exponent and take nine bytes. The packers here quantize BF16
// rows and write each block where the GEMM reads it, so no unpacked copy is stored.
#include <cassert>
#include <cstring>
#include <stddef.h>
#include "ops/bf16.hpp"

inline constexpr size_t bfp_bytes(size_t elems) { return elems / 8 * 9; }

// Packed activation layout for the 128-row BFP16 GEMM. Each nine-byte
// v8bfp16ebs8 block covers eight adjacent K values from one row.
// K must be a multiple of 64. Pass a block-aligned column to byte_off().
// Within each slab the device reads 64-column chunks, 32-row groups,
// pairs of row blocks, K blocks, pair halves, then individual rows.
struct a_bfp_geom {
    static constexpr size_t kRowsPerSlab = 128;  // rows per shim A transfer
    static constexpr size_t kRowsPerCore = 32;   // rows per core-tile A tile
    static constexpr size_t kKSub        = 64;   // K per core-tile A tile
    static constexpr size_t kR           = 8;    // rows per 8x8 block

    size_t s_inner, s_kb, s_zp, s_rg, s_k64, s_slab;

    explicit a_bfp_geom(size_t K)
        : s_inner(kR),
          s_kb(2 * kR),
          s_zp((kKSub / kR) * s_kb),
          s_rg(2 * s_zp),
          s_k64((kRowsPerSlab / kRowsPerCore) * s_rg),
          s_slab((K / kR) * kRowsPerSlab) {}

    // Byte offset of the block holding row m, columns k .. k+7.
    inline size_t byte_off(size_t m, size_t k) const {
        const size_t slab = m / kRowsPerSlab, m128 = m % kRowsPerSlab;
        const size_t rg = m128 / kRowsPerCore, mg = m128 % kRowsPerCore;
        const size_t rb = mg / kR, mr = mg % kR;
        return (slab * s_slab + (k / kKSub) * s_k64 + rg * s_rg +
                (rb / 2) * s_zp + ((k % kKSub) / kR) * s_kb +
                (rb % 2) * s_inner + mr) * 9;
    }
};

// ---- BFP16-ebs8 emission fused into the RMSNorm+RoPE pass -------------------
// Reproduces host/helper.h floatToBfp16(block=8) + shuffleMatrixForBfp16ebs8:
//   * a block is 8 consecutive elements -> 9 bytes: [sharedExp][8 x int8]
//   * mantissa keeps the implicit bit, is two's-complemented by sign, shifted
//     right by 17, then arithmetic-shifted by (maxExp - exp). AIE2p truncates,
//     so no rounding is applied anywhere.
//   * the shuffle reorders a (tileHeight=32 x tileWidth=128) tile into
//     subtiles of 16 rows x 1 block. Working it through, each 9-byte block
//     lands at a CONTIGUOUS 9-byte destination:
//         dst = (tileStartY + subtileIdx) * row_bytes + h * 144 + i * 9
//     with tileStartY = (r/32)*32, ty = r%32, i = ty%16,
//          subtileIdx = (ty/16)*16 + b   (b = block index within the head)
//     and, because tileWidth == head_dim == 128, one tile column == one head.
//
// Convert 16 fp32 lanes (= 2 BFP blocks) and store 9 bytes at each destination.
inline void bfp16ebs8_store2(__m512 v, uint8_t* dst0, uint8_t* dst1) {
    const __m512i x = _mm512_castps_si512(v);
    const __m512i exp = _mm512_and_si512(
        _mm512_srli_epi32(x, 23), _mm512_set1_epi32(0xFF));

    // Max exponent within each 8-lane block: 128-bit-lane swap, then 64, then 32.
    __m512i mx = _mm512_max_epi32(
        exp, _mm512_shuffle_i32x4(exp, exp, _MM_SHUFFLE(2, 3, 0, 1)));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_CDAB));

    __m512i man = _mm512_and_si512(x, _mm512_set1_epi32(0x007FFFFF));
    // Implicit bit only for normals (exp != 0).
    man = _mm512_mask_or_epi32(
        man, _mm512_test_epi32_mask(exp, exp), man,
        _mm512_set1_epi32(0x00800000));
    // Two's complement for negative lanes.
    const __mmask16 neg = _mm512_movepi32_mask(x);
    man = _mm512_mask_sub_epi32(man, neg, _mm512_setzero_si512(), man);

    // >> 17 keeps 7 magnitude bits, then sign-extend the low byte so the
    // per-lane arithmetic shift below matches int8 semantics.
    __m512i v8 = _mm512_srli_epi32(man, 17);
    v8 = _mm512_srai_epi32(_mm512_slli_epi32(v8, 24), 24);
    // Shifts >= 32 saturate to 0 / -1, which an arithmetic shift by 31 gives.
    const __m512i sh = _mm512_min_epi32(
        _mm512_sub_epi32(mx, exp), _mm512_set1_epi32(31));
    v8 = _mm512_srav_epi32(v8, sh);

    const __m128i packed = _mm512_cvtepi32_epi8(v8);
    alignas(16) uint8_t m[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(m), packed);

    dst0[0] = static_cast<uint8_t>(_mm_cvtsi128_si32(_mm512_cvtepi32_epi8(mx)) & 0xFF);
    std::memcpy(dst0 + 1, m, 8);
    dst1[0] = static_cast<uint8_t>(
        (_mm_extract_epi8(_mm512_cvtepi32_epi8(mx), 8)) & 0xFF);
    std::memcpy(dst1 + 1, m + 8, 8);
}

// FP32 -> BF16 (round to nearest even) -> FP32.
inline __m512 roundtrip_fp32_through_bf16(__m512 value)
{
    __m512i bits = _mm512_castps_si512(value);
    const __m512i lsb = _mm512_and_si512(
        _mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    bits = _mm512_add_epi32(
        bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb));
    return _mm512_castsi512_ps(
        _mm512_and_si512(bits, _mm512_set1_epi32(static_cast<int>(0xffff0000))));
}

// Pack a plain [rows, K] bf16 activation block straight into the bfp16-A layout.
// Used where an A operand arrives as a finished bf16 block rather than out of a
// fused compute pass - the double-block output projection reads the attention
// result, which the attention kernel has already written.
template <class Geom>
inline void pack_a_bfp16_avx512_geom(
    const dtype_in* src,
    uint8_t* bfp_out,
    size_t rows,
    size_t K,
    const Geom& geom)
{
    assert(K % 16 == 0 && "packed BFP emit needs K to be a multiple of 16");

    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t) {
        const dtype_in* in_row = src + t * K;
        for (size_t k = 0; k + 16 <= K; k += 16)
            bfp16ebs8_store2(
                bf16_load16_to_f32(in_row + k),
                bfp_out + geom.byte_off(t, k),
                bfp_out + geom.byte_off(t, k + 8));
    }
}

inline void pack_a_bfp16_avx512(
    const dtype_in* src,
    uint8_t* bfp_out,
    size_t rows,
    size_t K)
{
    pack_a_bfp16_avx512_geom(src, bfp_out, rows, K, a_bfp_geom(K));
}

// Encode 16 independent BFP blocks at once: v[e] holds element e of each of the
// 16 blocks. Writes the 16 consecutive 9-byte records at dst. Used by the
// transposed V path, where one BFP block runs down 8 KV rows of a single
// channel and the 16 channels of a group land in one contiguous 144-byte run.
inline void bfp16ebs8_store16x8(const __m512 v[8], uint8_t* dst) {
    __m512i xs[8], ex[8];
    __m512i mx = _mm512_setzero_si512();
    for (int e = 0; e < 8; ++e) {
        xs[e] = _mm512_castps_si512(v[e]);
        ex[e] = _mm512_and_si512(
            _mm512_srli_epi32(xs[e], 23), _mm512_set1_epi32(0xFF));
        mx = _mm512_max_epi32(mx, ex[e]);
    }

    alignas(16) uint8_t shared_exp[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(shared_exp),
                    _mm512_cvtepi32_epi8(mx));

    __m128i m[8];
    for (int e = 0; e < 8; ++e) {
        __m512i man = _mm512_and_si512(xs[e], _mm512_set1_epi32(0x007FFFFF));
        man = _mm512_mask_or_epi32(
            man, _mm512_test_epi32_mask(ex[e], ex[e]), man,
            _mm512_set1_epi32(0x00800000));
        const __mmask16 neg = _mm512_movepi32_mask(xs[e]);
        man = _mm512_mask_sub_epi32(man, neg, _mm512_setzero_si512(), man);

        __m512i v8 = _mm512_srli_epi32(man, 17);
        v8 = _mm512_srai_epi32(_mm512_slli_epi32(v8, 24), 24);
        const __m512i sh = _mm512_min_epi32(
            _mm512_sub_epi32(mx, ex[e]), _mm512_set1_epi32(31));
        v8 = _mm512_srav_epi32(v8, sh);
        m[e] = _mm512_cvtepi32_epi8(v8);
    }

    // 8x16 -> 16x8 byte transpose, so each block's 8 mantissas become one
    // 64-bit store instead of eight scattered byte stores. After the three
    // unpack levels w[k] holds block 2k in its low half and block 2k+1 in its
    // high half.
    __m128i t[8], u[8], w[8];
    for (int k = 0; k < 4; ++k) {
        t[2 * k]     = _mm_unpacklo_epi8(m[2 * k], m[2 * k + 1]);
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
        w[2 * k]     = _mm_unpacklo_epi32(u[k], u[k + 4]);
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
