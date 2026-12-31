#ifndef MODULATE_HPP
#define MODULATE_HPP

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include "ops/typedef.hpp"
#include "ops/layernorm.hpp"

inline void scale_shift_bf16_avx512(
    const dtype_out* M_ptr,   // M_buf
          dtype_out* out_ptr, // out_buf
    const dtype_out* sc_ptr,  // sc_buf  (scale)
    const dtype_out* sh_ptr,  // sh_buf  (shift)
    const size_t    rows
) {
    const size_t ROWS = rows;
    constexpr size_t COLS = 3072;
    constexpr size_t VL   = 16;

    // raw 16-bit views for AVX512
    auto const *M_bits = reinterpret_cast<const uint16_t*>(M_ptr);
    auto       *O_bits = reinterpret_cast<      uint16_t*>(out_ptr);
    auto const *S_bits = reinterpret_cast<const uint16_t*>(sc_ptr);
    auto const *T_bits = reinterpret_cast<const uint16_t*>(sh_ptr);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < ROWS; ++i) {
        size_t base = i * COLS;
        for (size_t j = 0; j < COLS; j += 16) {
          __m512 m   = load_bf16_to_fp32(M_bits + base + j);
          __m512 s   = load_bf16_to_fp32(S_bits         + j);
          __m512 b   = load_bf16_to_fp32(T_bits         + j);
      
          // (1) add the “+1” term to the scale
          __m512 one = _mm512_set1_ps(1.0f);
          __m512 s1  = _mm512_add_ps(s, one);
      
          // (2) Do y = (1+scale)*M + shift
          __m512 y   = _mm512_fmadd_ps(m, s1, b);
      
          store_fp32_to_bf16(O_bits + base + j, y);
        }
      }
}

template<typename dtype_out>
inline void apply_add_gate_avx512(
    const dtype_out* data_ptr, // [N, D] in bfloat16
    const dtype_out* gate_ptr, // [D]   in bfloat16
    const dtype_out* add_ptr,  // [N, D] in bfloat16
    // const buffer<dtype_out> &gate_buf, // [D]   in bfloat16
    // const buffer<dtype_out> &add_buf,  // [N, D] in bfloat16
          dtype_out* out_ptr,  // [N, D] out in bfloat16
    size_t N,                          // rows
    size_t D                           // cols
) {
    static_assert(sizeof(dtype_out) == 2, "This implementation assumes a 16-bit datatype");

    const dtype_out* data = data_ptr;
    const dtype_out* gate = gate_ptr;
    const dtype_out* add  = add_ptr;
          dtype_out* out  = out_ptr;

    // Parallelize the outer loop over rows
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        size_t base = i * D;

        // Vectorized inner loop, processes 16 elements (256 bits of bf16) at a time
        size_t j = 0;
        for (; j + 16 <= D; j += 16) {
            // 1. Load 16 bfloat16s from each buffer
            __m256i data_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + base + j));
            __m256i gate_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + j));
            __m256i add_bf16  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add + base + j));

            // 2. Convert all three vectors from bfloat16 to float32
            __m512 data_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(data_bf16), 16));
            __m512 gate_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(gate_bf16), 16));
            __m512 add_f32  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(add_bf16), 16));

            // 3. Perform the Fused Multiply-Add operation: (data * gate) + add
            __m512 result_f32 = _mm512_fmadd_ps(data_f32, gate_f32, add_f32);

            // 4. Convert the float32 result back to a bfloat16 vector
            __m256bh result_bf16 = _mm512_cvtneps_pbh(result_f32);

            // 5. Store the 16 bfloat16 results back to the output buffer
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + base + j), (__m256i)result_bf16);
        }

        // Scalar remainder loop for any leftover elements
        for (; j < D; ++j) {
            float dv = static_cast<float>(data[base + j]);
            float gv = static_cast<float>(gate[j]);
            float av = static_cast<float>(add[base + j]);
            out[base + j] = static_cast<dtype_out>(dv * gv + av);
        }
    }
}
#endif