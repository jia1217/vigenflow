//===- passThrough.cc -------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2022, Advanced Micro Devices, Inc.
// Modified for VigenFlow. See THIRD_PARTY_NOTICES.md.
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>
#include <stdlib.h>
#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

template <typename T, int M>
static inline void zero_vectorized(T *__restrict c) {
    constexpr int r = 256 / (sizeof(T) * 8); // one 256 bit store unit
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    const T *__restrict c_end = c + M;
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}

template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, typename T_out>
void matmul_vectorized_2x2_bfp16_bf16_new1(const bfloat16 *__restrict pA,
                                      const bfp16ebs8 *__restrict pB,
                                      T_out *__restrict pC) {
  const unsigned sizeA = r * s;
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;
  static_assert(rowA % 2 == 0);
  static_assert(sizeA == 64);
  static_assert(sizeB == 64);
  static_assert(sizeC == 64);

   alignas(aie::vector_decl_align)
bfp16ebs8 converted_A[rowA * colA * sizeA / 8];

aie::block_vector_output_buffer_stream<bfp16ebs8, 64>
    pA_bfp16_out(converted_A);

pA_bfp16_out.seek(0);

// Store A in this order:
// row z/K0, row z+1/K0, row z/K1, row z+1/K1, ...
for (unsigned z = 0; z < rowA; z += 2) {
  for (unsigned i = 0; i < colA; ++i) {
    for (unsigned inner = 0; inner < 2; ++inner) {
      const bfloat16 *pA_block =
          pA + ((z + inner) * colA + i) * sizeA;

      aie::vector<bfloat16, 64> A_bf16 =
          aie::load_v<64>(pA_block);

      aie::accum<accfloat, 64> A_float;
      A_float = A_bf16;

      pA_bfp16_out.push(
          A_float.template to_vector<bfp16ebs8>());
    }
  }
}
  // The K-reduction body below is already manually unrolled. Keep these tile
  // loops rolled so each iteration owns only two stream states and four
  // accumulators at a time.
  for (unsigned z = 0; z < rowA; z += 2) { // rowA = 4
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
    pB1bfp16.seek(0);
    for (unsigned j = 0; j < colB; j += 2) { // colB = 16
        T_out *__restrict pC1 = pC + (z * colB + j) * sizeC;
        T_out *__restrict pC2 = pC + ((z + 1) * colB + j) * sizeC;

        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pA_bfp16(converted_A);
        pA_bfp16.seek(z * colA);

        
        
        aie::block_vector<bfp16ebs8, sizeB> B0;
        aie::block_vector<bfp16ebs8, sizeB> B1;

        aie::accum<accfloat, sizeC> accC00(aie::load_v<sizeC>(pC1));
        aie::accum<accfloat, sizeC> accC01(aie::load_v<sizeC>(pC1 + sizeC));
        aie::accum<accfloat, sizeC> accC10(aie::load_v<sizeC>(pC2));
        aie::accum<accfloat, sizeC> accC11(aie::load_v<sizeC>(pC2 + sizeC));

         for (unsigned i = 0; i < colA; ++i) //colA = 8
      chess_unroll_loop(colA) //1_2

          {

            aie::block_vector<bfp16ebs8, 64> A0;
            aie::block_vector<bfp16ebs8, 64> A1;
            A0 = pA_bfp16.pop();
            A1 = pA_bfp16.pop();
            B0 = pB1bfp16.pop();
            B1 = pB1bfp16.pop();
  

            accC00 = mac_8x8_8x8T(A0, B0, accC00);
            accC01 = mac_8x8_8x8T(A0, B1, accC01);
            accC10 = mac_8x8_8x8T(A1, B0, accC10);
            accC11 = mac_8x8_8x8T(A1, B1, accC11);
          }


        aie::store_v(pC1, accC00.template to_vector<T_out>());
        pC1 += sizeC;
        aie::store_v(pC1, accC01.template to_vector<T_out>());
        pC1 += sizeC;
        aie::store_v(pC2, accC10.template to_vector<T_out>());
        pC2 += sizeC;
        aie::store_v(pC2, accC11.template to_vector<T_out>());
        pC2 += sizeC;

    }
  }
}


constexpr aie::rounding_mode round_mode_odd = aie::rounding_mode::conv_odd;
template <typename T_in, typename T_out, int DIM_M, int DIM_K, int DIM_N>
void matmul_vectorized_different_datatypes(T_in *__restrict pA,
  bfp16ebs8 *__restrict pB,
  T_out *__restrict pC) {

constexpr int r = 8;
constexpr int s = 8;
constexpr int t = 8;

constexpr int m = DIM_M;
constexpr int k = DIM_K;
constexpr int n = DIM_N;

static_assert(m % (2 * r) == 0);
static_assert(k % s == 0);
static_assert(n % (2 * t) == 0);
::aie::set_rounding(round_mode_odd);
matmul_vectorized_2x2_bfp16_bf16_new1<m / r, k / s, n / t, r, s, t, T_out>(pA, pB, pC);
}

extern "C" {

#ifndef DIM_M
#define DIM_M 128
#endif

#ifndef DIM_K
#define DIM_K 64
#endif

#ifndef DIM_N
#define DIM_N 128
#endif

#ifndef N
#define N 4*128
#endif



void matmul_bf16_f32(bfloat16 *__restrict a_in, bfp16ebs8 *__restrict b_in, bfloat16 *__restrict c_out, int offset) {             \
  bfloat16 *__restrict c_out_temp = c_out + offset*32*DIM_N;
  matmul_vectorized_different_datatypes<bfloat16, bfloat16, 32, DIM_K, DIM_N>(a_in, b_in, c_out_temp);     
                          
}
void zero_m_float(
    bfloat16 *restrict c
  ) {
      zero_vectorized<bfloat16, DIM_M*DIM_N>(c);
  }
}
