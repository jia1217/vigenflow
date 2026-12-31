#pragma once
// The input of the MLP's second GEMM: A = up * SiLU(gate), in the packed layout.
#include "denoiser/time_embedding.hpp"
#include "ops/bfp16.hpp"

inline void swiglu_pack(const dtype_out* gate, const dtype_out* up, uint8_t* a, size_t rows, size_t k) {
    const a_bfp_geom geom(k);
    const __m512 one = _mm512_set1_ps(1.0f);
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t)
        for (size_t i = 0; i < k; i += 16) {
            const __m512 x = bf16_load16_to_f32(gate + t * k + i);
            const __m512 e = exp512_ps_approx(_mm512_sub_ps(_mm512_setzero_ps(), x));
            const __m512 silu = roundtrip_fp32_through_bf16(_mm512_mul_ps(x, _mm512_div_ps(one, _mm512_add_ps(e, one))));
            alignas(64) dtype_out product[16];
            f32_store16_to_bf16_rne(product, _mm512_mul_ps(silu, bf16_load16_to_f32(up + t * k + i)));
            bfp16ebs8_store2(bf16_load16_to_f32(product), a + geom.byte_off(t, i), a + geom.byte_off(t, i + 8));
        }
}
