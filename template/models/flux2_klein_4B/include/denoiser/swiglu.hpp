#pragma once
// SwiGLU between the two MLP layers, from the packed C of the first straight into the packed A of
// the second: out = SiLU(first half of the row) * (second half).
#include "denoiser/atb_layout.hpp"
#include "ops/bfp16.hpp"

using namespace atb;

inline __m512 swiglu_fast_exp_avx512(__m512 x) {
    const __m512 v_log2e = _mm512_set1_ps(1.44269504089f);
    const __m512 v_ln2 = _mm512_set1_ps(0.69314718056f);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, v_log2e), 0);
    const __m512 r = _mm512_fnmadd_ps(n, v_ln2, x);
    __m512 poly = _mm512_set1_ps(1.0f / 120.0f);
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f / 24.0f));
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f / 6.0f));
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f / 2.0f));
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f));
    poly = _mm512_fmadd_ps(poly, r, v_one);
    __m512i power = _mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127));
    power = _mm512_slli_epi32(power, 23);
    return _mm512_mul_ps(_mm512_castsi512_ps(power), poly);
}

// Eight-wide SiLU(x) * y. The top eight lanes are zero.
inline __m512 swiglu_m256_product(__m256 x8, __m256 y8) {
    const __m512 lo = _mm512_set1_ps(-88.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512i xz = _mm512_setzero_si512();
    __m512i yz = _mm512_setzero_si512();
    xz = _mm512_inserti64x4(xz, _mm256_castps_si256(x8), 0);
    yz = _mm512_inserti64x4(yz, _mm256_castps_si256(y8), 0);
    const __m512 x = _mm512_castsi512_ps(xz);
    const __m512 y = _mm512_castsi512_ps(yz);
    __m512 neg = _mm512_max_ps(lo, _mm512_sub_ps(_mm512_setzero_ps(), x));
    neg = _mm512_min_ps(neg, hi);
    const __m512 silu = _mm512_div_ps(x, _mm512_add_ps(one, swiglu_fast_exp_avx512(neg)));
    return _mm512_mul_ps(silu, y);
}

// Rows [row_begin, rows) of an M x N C into columns k0.. of an A with K columns. row_begin is a
// multiple of 192.
inline void swiglu_to_mlp_out_range(
    const uint8_t* packed, size_t M, size_t N,
    uint8_t* resident, size_t K, size_t k0,
    size_t row_begin, size_t rows)
{
    constexpr size_t tm = 192;
    constexpr size_t tn = 96;
    check_c_bfp16_geometry(M, N, tm, tn);
    if (N % 2 || (N / 2) % tn)
        throw std::invalid_argument("Resident SwiGLU needs N/2 in whole N tiles");
    if (rows > M || row_begin % tm || row_begin > rows)
        throw std::invalid_argument("Resident SwiGLU row count exceeds M");
    const float* scale = bfp_ebs8_scale();
    const size_t hidden = N / 2;
    const size_t half_tiles = hidden / tn;
    // Address with the M the GEMM wrote. Stop once the real rows are covered;
    // a trailing partial tile still includes the padded rows inside it.
    const size_t row_tiles = (rows + tm - 1) / tm;
    const atb::ABlocks geom(K);

    #pragma omp parallel for schedule(static)
    for (size_t tr = row_begin / tm; tr < row_tiles; ++tr) {
        for (size_t tc = 0; tc < half_tiles; ++tc) {
            for (size_t br = 0; br < tm / 8; ++br) {
                const size_t row0 = tr * tm + br * 8;
                for (size_t bc = 0; bc < tn / 8; bc += 2) {
                    const size_t col = tc * tn + bc * 8;
                    const uint8_t* x = c_bfp16_row8(packed, M, row0, col, tm, tn);
                    const uint8_t* y = c_bfp16_row8(packed, M, row0, hidden + col, tm, tn);
                    const size_t k = k0 + col;
                    for (int e = 0; e < 8; ++e) {
                        const __m512 lo = swiglu_m256_product(
                            load_bfp_row8_f32(x + e * 9, scale),
                            load_bfp_row8_f32(y + e * 9, scale));
                        const __m512 hi = swiglu_m256_product(
                            load_bfp_row8_f32(x + 72 + e * 9, scale),
                            load_bfp_row8_f32(y + 72 + e * 9, scale));
                        const __m512 wide = _mm512_insertf32x8(lo, _mm512_castps512_ps256(hi), 1);
                        const __m256i bits = (__m256i)_mm512_cvtneps_pbh(wide);
                        const __m512 rounded = _mm512_castsi512_ps(
                            _mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
                        const size_t row = row0 + static_cast<size_t>(e);
                        bfp16ebs8_store2(
                            rounded,
                            resident + geom.byte_off(row, k),
                            resident + geom.byte_off(row, k + 8));
                    }
                }
            }
        }
    }
}
