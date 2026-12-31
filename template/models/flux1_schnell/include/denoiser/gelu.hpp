#ifndef GELU_HPP
#define GELU_HPP

#include <immintrin.h>

constexpr float LOG2E = 1.44269504089f;
constexpr float LN2 = 0.69314718056f;

constexpr float P5_COEFF_1 = 1.0f;
constexpr float P5_COEFF_2 = 1.0f / 2.0f;
constexpr float P5_COEFF_3 = 1.0f / 6.0f;
constexpr float P5_COEFF_4 = 1.0f / 24.0f;
constexpr float P5_COEFF_5 = 1.0f / 120.0f;

inline __m512 fast_exp_avx512(__m512 x) {
    const __m512 v_log2e = _mm512_set1_ps(LOG2E);
    const __m512 v_ln2 = _mm512_set1_ps(LN2);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512i v_127 = _mm512_set1_epi32(127);

    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, v_log2e), 0);
    __m512 r = _mm512_fnmadd_ps(n, v_ln2, x);

    __m512 poly = _mm512_set1_ps(P5_COEFF_5);
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(P5_COEFF_4));
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(P5_COEFF_3));
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(P5_COEFF_2));
    poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(P5_COEFF_1));
    poly = _mm512_fmadd_ps(poly, r, v_one);

    __m512i n_int = _mm512_cvttps_epi32(n);
    __m512i power_of_2_bits = _mm512_add_epi32(n_int, v_127);
    power_of_2_bits = _mm512_slli_epi32(power_of_2_bits, 23);
    __m512 power_of_2 = _mm512_castsi512_ps(power_of_2_bits);

    return _mm512_mul_ps(power_of_2, poly);
}

inline __m512 fast_gelu_avx512(__m512 x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
    constexpr float GELU_COEFF = 0.044715f;

    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_sqrt_2_pi = _mm512_set1_ps(SQRT_2_OVER_PI);
    const __m512 v_gelu_coeff = _mm512_set1_ps(GELU_COEFF);

    const __m512 v_clamp_max = _mm512_set1_ps(9.0f);
    const __m512 v_clamp_min = _mm512_set1_ps(-9.0f);

    __m512 x_cubed = _mm512_mul_ps(x, _mm512_mul_ps(x, x));
    __m512 inner = _mm512_mul_ps(v_sqrt_2_pi, _mm512_fmadd_ps(v_gelu_coeff, x_cubed, x));

    __m512 exp_arg = _mm512_mul_ps(inner, v_two);

    exp_arg = _mm512_max_ps(v_clamp_min, exp_arg);
    exp_arg = _mm512_min_ps(v_clamp_max, exp_arg);

    __m512 exp_2z = fast_exp_avx512(exp_arg);
    __m512 tanh_val = _mm512_div_ps(_mm512_sub_ps(exp_2z, v_one), _mm512_add_ps(exp_2z, v_one));
    return _mm512_mul_ps(v_half, _mm512_mul_ps(x, _mm512_add_ps(v_one, tanh_val)));
}

#endif
