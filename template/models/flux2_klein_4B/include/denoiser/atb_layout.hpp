#pragma once
// Where a value of A, B and C is in the packed BFP16 matrices of the ATB GEMMs
// (npu_designs/gemm/atb_acc_bfp16/), and how to read one row of C.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <immintrin.h>

namespace atb {

// Byte offset of the nine-byte block with row `row` and columns k..k+7 of A.
inline size_t a_byte_off(size_t row, size_t k, size_t K) {
    constexpr size_t tm = 192, tk = 128;
    const size_t row_in = row % tm;
    const size_t c8 = row_in % 8;
    size_t rem = row_in / 8;
    const size_t c2b = rem % 2; rem /= 2;
    const size_t c2a = rem % 2;
    const size_t tm32 = row_in / 32;
    const size_t kb = k / 8;
    const size_t tk8 = kb % (tk / 8);
    const size_t ktile = kb / (tk / 8);
    constexpr size_t inner_per = (tm / 32) * 2 * (tk / 8) * 2 * 8;
    const size_t sub = (((tm32 * 2 + c2a) * (tk / 8) + tk8) * 2 + c2b) * 8 + c8;
    const size_t b = (row / tm) * ((K / tk) * inner_per) + ktile * inner_per + sub;
    return b * 9;
}

struct ABlocks {
    size_t K;
    explicit ABlocks(size_t K_) : K(K_) {}
    size_t byte_off(size_t row, size_t k) const { return a_byte_off(row, k, K); }
};

// The weight files hold B for 64 x 128 tiles. Move every block to its place in the 128 x 96 tiles.
// src and dst are both K*N/8*9 bytes.
inline void retile_b(const uint8_t* src, uint8_t* dst, size_t K, size_t N) {
    constexpr size_t tn = 96, tk = 128;
    if (K % tk || N % (8 * tn) || N % 1024 || K % 64)
        throw std::runtime_error("B retile shape is not divisible by the tile");
    const size_t blocks = N * (K / 8);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t b = 0; b < blocks; ++b) {
        size_t t = b;
        const size_t c8 = t % 8; t /= 8;
        const size_t c2 = t % 2; t /= 2;
        const size_t tk8 = t % (tk / 8); t /= (tk / 8);
        const size_t tn16 = t % (tn / 16); t /= (tn / 16);
        const size_t ktile = t % (K / tk); t /= (K / tk);
        const size_t n8 = t % (N / (8 * tn)); t /= (N / (8 * tn));
        const size_t col8 = t;
        // Inverse of transpose (1, 0, 5, 2, 6, 3, 4) on
        // (N/(8*tn), 8, tn/16, 2, 8, K/tk, tk/8).
        const size_t col = n8 * (8 * tn) + col8 * tn + ((tn16 * 2 + c2) * 8 + c8);
        const size_t kb = ktile * (tk / 8) + tk8;
        // Inverse of transpose (1, 0, 3, 5, 6, 2, 4) on
        // (8, N/1024, K/64, 8, 8, 2, 8).
        const size_t d0 = col / 1024;
        size_t rem = col % 1024;
        const size_t d1 = rem / 128; rem %= 128;
        const size_t d2 = rem / 16; rem %= 16;
        const size_t d3 = rem / 8;
        const size_t d4 = rem % 8;
        const size_t d5 = kb / 8;
        const size_t d6 = kb % 8;
        const size_t s1 = d0, s0 = d1, s3 = d2, s5 = d3, s6 = d4, s2 = d5, s4 = d6;
        const size_t src_block =
            (((((s0 * (N / 1024) + s1) * (K / 64) + s2) * 8 + s3) * 8 + s4) * 2 + s5) * 8 + s6;
        std::memcpy(dst + b * 9, src + src_block * 9, 9);
    }
}

inline void check_c_bfp16_geometry(size_t M, size_t N, size_t tm, size_t tn) {
    if (!tm || !tn || M % tm || N % tn || tm % 16 || tn % 16)
        throw std::invalid_argument("Unsupported packed C geometry");
}

// One 8x8 ebs8 block is 8 rows of (exponent, 8 mantissas): 72 bytes.
inline size_t c_bfp16_tile_bytes(size_t tm, size_t tn) {
    return (tm / 8) * (tn / 8) * 72;
}

// DDR order: tile column, tile row, then the core's packed 8x8 blocks.
inline const uint8_t* c_bfp16_tile(const uint8_t* packed, size_t M, size_t tm,
                                   size_t tn, size_t tr, size_t tc) {
    const size_t row_tiles = M / tm;
    return packed + (tc * row_tiles + tr) * c_bfp16_tile_bytes(tm, tn);
}

// 2^(e-133) for a BFP16-ebs8 block exponent. Exponent 255 is the NaN code.
inline const float* bfp_ebs8_scale() {
    static const auto table = [] {
        std::array<float, 256> scale{};
        for (int e = 0; e < 255; ++e) scale[e] = std::ldexp(1.0f, e - 133);
        scale[255] = std::numeric_limits<float>::quiet_NaN();
        return scale;
    }();
    return table.data();
}

// Nine bytes of one row inside an 8x8 acc_bfp block: [exponent][8 mantissas].
// col must be a multiple of 8. This is the same block the full decoder visits.
inline const uint8_t* c_bfp16_row8(const uint8_t* packed, size_t M, size_t row, size_t col,
                                   size_t tm, size_t tn) {
    const size_t tr = row / tm;
    const size_t tc = col / tn;
    const size_t row_in = row - tr * tm;
    const size_t col_in = col - tc * tn;
    const size_t br = row_in >> 3;
    const size_t r = row_in & 7;
    const size_t bc = col_in >> 3;
    const size_t n_bc_pairs = tn >> 4; // (tn/8)/2
    const size_t block_index = ((br >> 1) * n_bc_pairs + (bc >> 1)) * 4
        + (((br & 1) << 1) + (bc & 1));
    return c_bfp16_tile(packed, M, tm, tn, tr, tc) + block_index * 72 + r * 9;
}

inline __m256 load_bfp_row8_f32(const uint8_t* p, const float* scale) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 1));
    return _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), _mm256_set1_ps(scale[p[0]]));
}

// Packed BFP16 C -> row-major BF16 [M, N]. Same block order as the decoder,
// with the scale LUT in place of a per-element ldexp. Rounding is RNE.
inline void store_m256_bf16(__m256 v, uint16_t* dst) {
    const __m512i wide = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_castps_si256(v), 0);
    const __m256i bits = (__m256i)_mm512_cvtneps_pbh(_mm512_castsi512_ps(wide));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_castsi256_si128(bits));
}

// One row of packed acc_bfp C, written as row-major BF16. Same values as
// unpack_c_bfp16_to_bf16 for that row; an ebs8 code is exactly a BF16 number.
inline void decode_c_bfp16_row_bf16(const uint8_t* packed, size_t M, size_t N, size_t row,
                                    size_t tm, size_t tn, uint16_t* dst) {
    const float* scale = bfp_ebs8_scale();
    const size_t tr = row / tm;
    const size_t row_in = row - tr * tm;
    const size_t br = row_in >> 3;
    const size_t r = row_in & 7;
    const size_t n_bc_pairs = tn >> 4;
    const size_t br_pair = br >> 1;
    const size_t local_br = br & 1;
    const size_t row_tiles = M / tm;
    const size_t tile_bytes = c_bfp16_tile_bytes(tm, tn);
    const size_t blocks_per_tile = tn >> 3;
    for (size_t tc = 0, col = 0; col < N; ++tc) {
        const uint8_t* tile = packed + (tc * row_tiles + tr) * tile_bytes;
        for (size_t bc = 0; bc < blocks_per_tile; ++bc, col += 8) {
            const size_t block_index = (br_pair * n_bc_pairs + (bc >> 1)) * 4
                + ((local_br << 1) + (bc & 1));
            const uint8_t* p = tile + block_index * 72 + r * 9;
            store_m256_bf16(load_bfp_row8_f32(p, scale), dst + col);
        }
    }
}

}  // namespace atb
