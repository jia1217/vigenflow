//===- mm.cc ----------------------------------------------000---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2025, Advanced Micro Devices, Inc.
// Modified for VigenFlow. See THIRD_PARTY_NOTICES.md.
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>


#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#define log2e 1.44269504089
#define scale 0.088388347
#define matirx_add 1.0
#define NEG_INF -1e10
using namespace aie;

// Repeat each of 8 per-row values across its row of an 8x8 tile:
// lanes 8i..8i+7 all hold rows[i].
static inline aie::vector<bfloat16, 64>
broadcast_rows_8x8(const bfloat16 *__restrict rows) {
  const aie::vector<bfloat16, 8> v = aie::load_v<8>(rows);
  // Repeat every lane 2x, 4x, 8x with three shuffles.
  const aie::vector<bfloat16, 32> w = v.template grow<32>();
  const aie::vector<bfloat16, 32> x2 = aie::interleave_zip(w, w, 1).first;
  const aie::vector<bfloat16, 32> x4 = aie::interleave_zip(x2, x2, 2).first;
  const auto [lo, hi] = aie::interleave_zip(x4, x4, 4);
  return aie::concat(lo, hi);
}

// Multiply each row of the tiles by its own scale. Runs in place: each tile is read
// before it is written. The separate __restrict pointers let the loop pipeline.
template <typename T, unsigned rows, unsigned cols>
static inline void rescale_tiles(const T *__restrict in, T *__restrict out,
                                 const bfloat16 *__restrict row_scale) {
  AIE_LOOP_UNROLL(1)
  for (unsigned z = 0; z < rows; ++z) {
    const aie::vector<bfloat16, 64> scale_z = broadcast_rows_8x8(row_scale + z * 8);
    AIE_LOOP_UNROLL(16)
    for (unsigned j = 0; j < cols; ++j) {
      aie::accum<accfloat, 64> y = aie::mul(scale_z, aie::load_v<64>(in));
      in += 64;
      aie::store_v(out, y.template to_vector<T>());
      out += 64;
    }
  }
}

// C = C * row_scale (per row) + A * B.
template <typename T_out, unsigned rowA, unsigned colA, unsigned colB,
          unsigned r, unsigned s, unsigned t>
void matmul_vectorized_2x2_bf16_bfp16(const bfloat16 *__restrict pA,
                                      const bfp16ebs8 *__restrict pB,
                                      T_out *__restrict pC,
                                      const bfloat16 *__restrict row_scale) {
  const unsigned sizeA = r * s;
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;
  static_assert(rowA % 2 == 0);
  static_assert(colA % 2 == 0);
  static_assert(sizeA == 64);
  static_assert(sizeB == 64);
  static_assert(sizeC == 64);

  // Size the packed BFP storage in bytes; Peano sizeof(bfp16ebs8) is 1.
  constexpr unsigned scratch_bytes =
      rowA * colA * aie::block_vector<bfp16ebs8, sizeA>::memory_bytes();
  static_assert(scratch_bytes % sizeof(bfp16ebs8) == 0);
  alignas(aie::vector_decl_align)
  bfp16ebs8 converted_A[scratch_bytes / sizeof(bfp16ebs8)];

aie::block_vector_output_buffer_stream<bfp16ebs8, 64>
    pA_bfp16_out(converted_A);

pA_bfp16_out.seek(0);

// Store A in this order:
// row z/K0, row z+1/K0, row z/K1, row z+1/K1, ...
for (unsigned z = 0; z < rowA; z += 2) {
  const bfloat16 *__restrict pA0 = pA + z * colA * sizeA;
  const bfloat16 *__restrict pA1 = pA0 + colA * sizeA;
  AIE_LOOP_UNROLL(8)
  for (unsigned i = 0; i < colA; ++i) {
    aie::accum<accfloat, 64> a0(aie::load_v<64>(pA0));
    pA0 += sizeA;
    aie::accum<accfloat, 64> a1(aie::load_v<64>(pA1));
    pA1 += sizeA;
    pA_bfp16_out.push(a0.template to_vector<bfp16ebs8>());
    pA_bfp16_out.push(a1.template to_vector<bfp16ebs8>());
  }
}
  // A separate pass, so that the main loop only accumulates.
  rescale_tiles<T_out, rowA, colB>(pC, pC, row_scale);
  // The K-reduction body below is already manually unrolled.
  for (unsigned z = 0; z < rowA; z += 2) {
    AIE_LOOP_UNROLL(8)
    for (unsigned j = 0; j < colB; j += 2) { // colB = 16
        T_out *__restrict pC1 = pC + (z * colB + j) * sizeC;
        T_out *__restrict pC2 = pC + ((z + 1) * colB + j) * sizeC;

        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pA_bfp16(converted_A);
        pA_bfp16.seek(z * colA);
        aie::block_vector_input_buffer_stream<bfp16ebs8, sizeB> pB_stream(pB);
        pB_stream.seek(j * colA);
        aie::block_vector<bfp16ebs8, sizeB> B0;
        aie::block_vector<bfp16ebs8, sizeB> B1;

        aie::accum<accfloat, sizeC> accC00(aie::load_v<sizeC>(pC1));
        aie::accum<accfloat, sizeC> accC01(aie::load_v<sizeC>(pC1 + sizeC));
        aie::accum<accfloat, sizeC> accC10(aie::load_v<sizeC>(pC2));
        aie::accum<accfloat, sizeC> accC11(aie::load_v<sizeC>(pC2 + sizeC));

         // Unlike the QK matmul, unroll K fully: 8 steps per group are too few for
         // a loop (14.8-15.1 ms per call instead of 14.2).
         AIE_LOOP_UNROLL(colA)
         for (unsigned i = 0; i < colA; ++i) //colA = 8
          {

            aie::block_vector<bfp16ebs8, 64> A0;
            aie::block_vector<bfp16ebs8, 64> A1;
            A0 = pA_bfp16.pop();
            A1 = pA_bfp16.pop();
            B0 = pB_stream.pop();
            B1 = pB_stream.pop();
  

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

// 2x1 ones-GEMM row-sum: C is [M, 8], one 8x8 tile per 8 Q rows.
template <typename T_in, typename T_out, unsigned rowA, unsigned colA,
          unsigned r, unsigned s, unsigned t>
static inline void matmul_vectorized_2x1_mmul_reduce_add(const T_in *__restrict pA,
                                              T_out *__restrict pC) {

  using MMUL = aie::mmul<r, s, t, T_in, T_in, accfloat>;

  event0();

  AIE_LOOP_UNROLL_FULL
  for (unsigned z = 0; z < rowA; z += 2)
     {
      T_out *__restrict pC1 = pC + z * MMUL::size_C;
      T_out *__restrict pC2 = pC + (z + 1) * MMUL::size_C;

      const T_in *__restrict pA1 = pA + (z * colA + 0) * MMUL::size_A;
      const T_in *__restrict pA2 = pA + ((z + 1) * colA + 0) * MMUL::size_A;

      aie::vector<T_in, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pA1);
      pA1 += MMUL::size_A;
      aie::vector<T_in, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pA2);
      pA2 += MMUL::size_A;

      aie::vector<T_in, MMUL::size_B> B0 =
          aie::broadcast<T_in, MMUL::size_B>(T_in(matirx_add));

      // The first K step initializes the accumulators, so c_out needs no zero
      // pass and no load (~0.17 ms faster; the same change on the QK matmul
      // spills badly and is slower).
      MMUL C00;
      MMUL C10;
      C00.mul(A0, B0);
      C10.mul(A1, B0);

      AIE_LOOP_UNROLL_FULL
      for (unsigned i = 1; i < colA; ++i)
        {
          A0 = aie::load_v<MMUL::size_A>(pA1);
          pA1 += MMUL::size_A;
          A1 = aie::load_v<MMUL::size_A>(pA2);
          pA2 += MMUL::size_A;
          B0 = aie::broadcast<T_in, MMUL::size_B>(T_in(matirx_add));

          C00.mac(A0, B0);
          C10.mac(A1, B0);
        }

      aie::store_v(pC1, C00.template to_vector<T_out>());
      aie::store_v(pC2, C10.template to_vector<T_out>());
    }

  event1();
}


// C = A * B * scale. The accumulators start at zero, so C is neither cleared nor
// loaded. Each result tile is rounded to bf16, scaled and rounded again.
// Keep the K loop: unrolled by 4 it pipelines at one vmac per cycle. Fully
// unrolled, the zero start and the scaling here make the call slower.
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, typename T_out>
void matmul_vectorized_2x2_bfp16_bfp16(const bfp16ebs8 *__restrict pA,
                                       const bfp16ebs8 *__restrict pB,
                                       T_out *__restrict pC) {
  constexpr unsigned sizeA = r * s;
  constexpr unsigned sizeB = s * t;
  constexpr unsigned sizeC = r * t;
  static_assert(rowA % 2 == 0);
  static_assert(colB % 2 == 0);
  static_assert(colA % 4 == 0);
  static_assert(sizeA == 64);
  static_assert(sizeB == 64);
  static_assert(sizeC == 64);

  const aie::vector<T_out, sizeC> scale_vec = aie::broadcast<T_out, sizeC>(scale);
  for (unsigned z = 0; z < rowA; z += 2) {
    AIE_LOOP_UNROLL(1)
    for (unsigned j = 0; j < colB; j += 2) {
      T_out *__restrict pC1 = pC + (z * colB + j) * sizeC;
      T_out *__restrict pC2 = pC + ((z + 1) * colB + j) * sizeC;
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pA_bfp16(pA);
      pA_bfp16.seek(z * colA);
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB_bfp16(pB);
      pB_bfp16.seek(j * colA);

      aie::accum<accfloat, sizeC> accC00 = aie::zeros<accfloat, sizeC>();
      aie::accum<accfloat, sizeC> accC01 = aie::zeros<accfloat, sizeC>();
      aie::accum<accfloat, sizeC> accC10 = aie::zeros<accfloat, sizeC>();
      aie::accum<accfloat, sizeC> accC11 = aie::zeros<accfloat, sizeC>();

      AIE_LOOP_UNROLL(4)
      for (unsigned i = 0; i < colA; ++i)
      {
        auto A0 = pA_bfp16.pop();
        auto A1 = pA_bfp16.pop();
        auto B0 = pB_bfp16.pop();
        auto B1 = pB_bfp16.pop();

        accC00 = mac_8x8_8x8T(A0, B0, accC00);
        accC01 = mac_8x8_8x8T(A0, B1, accC01);
        accC10 = mac_8x8_8x8T(A1, B0, accC10);
        accC11 = mac_8x8_8x8T(A1, B1, accC11);
      }

      {
        aie::accum<accfloat, sizeC> y = aie::mul(accC00.template to_vector<T_out>(), scale_vec);
        aie::store_v(pC1, y.template to_vector<T_out>());
      }
      {
        aie::accum<accfloat, sizeC> y = aie::mul(accC01.template to_vector<T_out>(), scale_vec);
        aie::store_v(pC1 + sizeC, y.template to_vector<T_out>());
      }
      {
        aie::accum<accfloat, sizeC> y = aie::mul(accC10.template to_vector<T_out>(), scale_vec);
        aie::store_v(pC2, y.template to_vector<T_out>());
      }
      {
        aie::accum<accfloat, sizeC> y = aie::mul(accC11.template to_vector<T_out>(), scale_vec);
        aie::store_v(pC2 + sizeC, y.template to_vector<T_out>());
      }
    }
  }
}
template <unsigned m, unsigned k, unsigned n>
static inline void
matmul_vectorized_8x8x8_bf16_bf16_reduce_add(const bfloat16 *__restrict pA,
                                  bfloat16 *__restrict pC) {

  // After extensive experimentation, the 8x8x8 aie::mmul size was found to be
  // optimal for AIE2P, in combination with the 2x2 mmul expanded kernel
  constexpr int r = 8;
  constexpr int s = 8;
  constexpr int t = 8;

 
  static_assert(m % (2 * r) == 0); // 'm' dimension
  static_assert(k % s == 0);       // 'k' dimension
  static_assert(n == t);           // one 8-wide N tile

  return matmul_vectorized_2x1_mmul_reduce_add<bfloat16, bfloat16, (m / r), (k / s),
                                    r, s, t>(pA, pC);
}

// bf16 MatMul kernel definion with bf16 outputs.
template <unsigned m, unsigned k, unsigned n>
static inline void
matmul_vectorized_8x8x8_bf16_bfp16(const bfloat16 *__restrict pA,
                                   const bfp16ebs8 *__restrict pB,
                                   bfloat16 *__restrict pC,
                                   const bfloat16 *__restrict row_scale) {

  // After extensive experimentation, the 8x8x8 aie::mmul size was found to be
  // optimal for AIE2P, in combination with the 2x2 mmul expanded kernel
  constexpr int r = 8;
  constexpr int s = 8;
  constexpr int t = 8;

  // Since the kernel has been expanded 2 times for both A ('m' dimension) and B
  // ('n' dimension), the following assertions veirify this even division for
  // the single AIE MatMul dimensionality Notice that 'k' dimension is not
  // spatially expanded.
  static_assert(m % (2 * r) == 0); // 'm' dimension
  static_assert(k % s == 0);       // 'k' dimension
  static_assert(n % (2 * t) == 0); // 'n' dimension

  return matmul_vectorized_2x2_bf16_bfp16<
      bfloat16, (m / r), (k / s), (n / t), r, s, t>(
          pA, pB, pC, row_scale);
}


template <unsigned m, unsigned k, unsigned n>
static inline void
matmul_vectorized_8x8x8_bfp16_bfp16_b_col_maj(
    const bfp16ebs8 *__restrict pA, const bfp16ebs8 *__restrict pB,
    bfloat16 *__restrict pC) {

  // After extensive experimentation, the 8x8x8 aie::mmul size was found to be
  // optimal for AIE2P, in combination with the 2x2 mmul expanded kernel
  constexpr int r = 8;
  constexpr int s = 8;
  constexpr int t = 8;

  // Since the kernel has been expanded 2 times for both A ('m' dimension) and B
  // ('n' dimension), the following assertions veirify this even division for
  // the single AIE MatMul dimensionality Notice that 'k' dimension is not
  // spatially expanded.
  static_assert(m % (2 * r) == 0); // 'm' dimension
  static_assert(k % s == 0);       // 'k' dimension
  static_assert(n % (2 * t) == 0); // 'n' dimension

  return matmul_vectorized_2x2_bfp16_bfp16<
      (m / r), (k / s), (n / t), r, s, t, bfloat16>(
          pA, pB, pC);
}


// Row maximum, exp(S - max) and the correction exp(old max - new max).
// The scores stay in the 8x8 tiles of the matmuls: tile (z, j) holds
// rows 8z..8z+7 of keys 8j..8j+7.
template <int M, int N>
static inline void max_exp_tiles(bfloat16 *restrict S, bfloat16 *restrict res,
                  bfloat16 *restrict f_out, float *restrict correction_out,
                  bfloat16 *restrict m_new) {
  event0();
  constexpr int state_vec = 16;
  static_assert(M % state_vec == 0 && N == 64);
  alignas(aie::vector_decl_align) bfloat16 max_cmp[M];
  const bfloat16 *__restrict pS = S;
  // Row max: across the 8 tiles of a row group, then across the 8 columns.
  for (int z = 0; z < M / 8; ++z) {
    aie::vector<bfloat16, 32> lo = aie::load_v<32>(pS);
    aie::vector<bfloat16, 32> hi = aie::load_v<32>(pS + 32);
    pS += 64;
    AIE_LOOP_UNROLL_FULL
    for (int j = 1; j < N / 8; ++j) {
      lo = aie::max(lo, aie::load_v<32>(pS));
      hi = aie::max(hi, aie::load_v<32>(pS + 32));
      pS += 64;
    }
    auto [e0, o0] = aie::interleave_unzip(lo, hi, 1);
    const aie::vector<bfloat16, 32> m4 = aie::max(e0, o0);
    auto [e1, o1] = aie::interleave_unzip(m4, m4, 1);
    const aie::vector<bfloat16, 32> m2 = aie::max(e1, o1);
    auto [e2, o2] = aie::interleave_unzip(m2, m2, 1);
    const aie::vector<bfloat16, 32> m1 = aie::max(e2, o2);
    aie::store_v(max_cmp + z * 8, m1.template extract<8>(0));
  }
  for (int i = 0; i < M; i += state_vec) {
    auto row_max = aie::load_v<state_vec>(max_cmp + i);
    auto old_max = aie::load_v<state_vec>(res + i);
    aie::store_v(max_cmp + i, aie::max(row_max, old_max));
  }

  // exp(S - m)
  const aie::vector<bfloat16, 64> log2e_vec = aie::broadcast<bfloat16, 64>(log2e);
  pS = S;
  for (int z = 0; z < M / 8; ++z) {
    const aie::vector<bfloat16, 64> row_max = broadcast_rows_8x8(max_cmp + z * 8);
    AIE_LOOP_UNROLL(8)
    for (int j = 0; j < N / 8; ++j) {
      const aie::vector<bfloat16, 64> d = aie::sub(aie::load_v<64>(pS), row_max);
      pS += 64;
      aie::accum<accfloat, 64> e = aie::mul(d, log2e_vec);
      aie::store_v(f_out, aie::exp2<bfloat16>(e.template to_vector<float>()));
      f_out += 64;
    }
  }

  // exp(m_left - m_new). Do not unroll or pipeline this loop: Peano (llvm-aie
  // 21.0.0.2026080301) then computes the i = 16 pass wrong, so rows 16-31 of
  // every 48-row block come out wrong (cos 0.994 instead of 0.99996).
  const auto log2e_state = aie::broadcast<bfloat16, state_vec>(log2e);
#pragma clang loop pipeline(disable) unroll(disable)
  for (int i = 0; i < M; i += state_vec) {
    auto m_left_bf16 = aie::load_v<state_vec>(res + i);
    auto new_max = aie::load_v<state_vec>(max_cmp + i);
    auto c_val = aie::sub(m_left_bf16, new_max);
    aie::accum<accfloat, state_vec> c_in = aie::mul(c_val, log2e_state);
    aie::accum<accfloat, state_vec> correction_f32;
    correction_f32 = aie::exp2(c_in.template to_vector<float>());
    aie::store_v(correction_out + i, correction_f32.template to_vector<float>());
    aie::store_v(m_new + i, new_max);
  }
  event1();
}

template <const int DIM_M, const int REDUCE_N>
static inline void update_l(bfloat16 *f, float *l_left, float *correction, bfloat16 *correction_bf16, float *l_new) {
  event0();
  static_assert(DIM_M % 16 == 0);
  constexpr int state_vec = 16;
  alignas(aie::vector_decl_align) bfloat16 row_add[DIM_M];
  AIE_LOOP_UNROLL_FULL
  for(int i = 0; i < DIM_M/8; i += 1) {

    aie::vector<bfloat16, 64> f_row = aie::load_v<64>(f);
    // Column 0 of the 8x8 row-sum tile: elements 0, 8, ..., 56.
    aie::store_v(row_add + i * 8,
                 aie::filter_even(aie::filter_even(aie::filter_even(f_row))));
    f += REDUCE_N * 8;
  }

  AIE_LOOP_UNROLL(3)
  for (int i = 0; i < DIM_M; i += state_vec) {
    auto l_left_f32 = aie::load_v<state_vec>(l_left + i);
    auto correction_f32 = aie::load_v<state_vec>(correction + i);
    auto row_add_vec = aie::load_v<state_vec>(row_add + i);
    aie::accum<accfloat, state_vec> cout =
        aie::mul(l_left_f32, correction_f32);
    cout = aie::add(cout, row_add_vec);
    aie::store_v(l_new + i, cout.template to_vector<float>());
    aie::accum<accfloat, state_vec> correct_accum;
    correct_accum.from_vector(correction_f32);
    aie::store_v(correction_bf16 + i,
                 correct_accum.template to_vector<bfloat16>());
  }
  event1();
}

template <const int N>
static inline void div_o_m(bfloat16 *restrict y_left, float *restrict l_new, bfloat16 *restrict o_new) {
  event0();
  aie::vector<float, 8> l_new_f32 = aie::load_v<8>(l_new);
  aie::accum<accfloat, 8> acc_l_new;
  acc_l_new.from_vector(l_new_f32);
  aie::vector<bfloat16, 8> l_new_bf16_1 = acc_l_new.to_vector<bfloat16>();
  const auto inv_l = aie::inv(l_new_bf16_1);
  aie::vector<bfloat16, 8> C00 = aie::broadcast<bfloat16, 8>(inv_l.get(0));
  aie::vector<bfloat16, 8> C01 = aie::broadcast<bfloat16, 8>(inv_l.get(1));
  aie::vector<bfloat16, 8> C02 = aie::broadcast<bfloat16, 8>(inv_l.get(2));
  aie::vector<bfloat16, 8> C03 = aie::broadcast<bfloat16, 8>(inv_l.get(3));
  aie::vector<bfloat16, 8> C04 = aie::broadcast<bfloat16, 8>(inv_l.get(4));
  aie::vector<bfloat16, 8> C05 = aie::broadcast<bfloat16, 8>(inv_l.get(5));
  aie::vector<bfloat16, 8> C06 = aie::broadcast<bfloat16, 8>(inv_l.get(6));
  aie::vector<bfloat16, 8> C07 = aie::broadcast<bfloat16, 8>(inv_l.get(7));
  
  aie::vector<bfloat16, 64> l_new_bf16 = aie::concat(C00, C01, C02, C03, C04, C05, C06, C07); 
  AIE_PREPARE_FOR_PIPELINING     // compiler pragma
  AIE_LOOP_MIN_ITERATION_COUNT(16)
  for(int i = 0; i < 16; i += 1)
     {
      aie::vector<bfloat16, 64> y_left_bf16 = aie::load_v<64>(y_left);
      y_left += 64;
      aie::accum<accfloat, 64> acc_mul_0 = aie::mul(y_left_bf16, l_new_bf16);
      aie::store_v(o_new, acc_mul_0.template to_vector<bfloat16>());
      o_new += 64;
     }
  
  event1();
}


template <const int N>
static inline void initial_m(bfloat16 *m_new) {
  event0();
  static_assert(N % 16 == 0);
  auto init_m = aie::broadcast<bfloat16, 16>(NEG_INF);
  AIE_LOOP_UNROLL(3)
  for (int i = 0; i < N; i += 16) {
    aie::store_v(m_new + i, init_m);
  }
  event1();
}

extern "C" {

// If you want to compile microkernels with different inner tile sizes,
// define DIM_M, DIM_K and DIM_N at compile time using -DDIM_M 32 etc.
// These dimensions must be divisible by the r, s, t dimensions used in
// the kernels.

#ifndef ATTN_QUERY_ROWS
#define ATTN_QUERY_ROWS 48
#endif
#ifndef DIM_M
#define DIM_M ATTN_QUERY_ROWS
#endif

#ifndef DIM_K
#define DIM_K 128
#endif

#ifndef DIM_N
#define DIM_N 64
#endif

// 2x1 mmul N: one 8x8 C tile per 8 Q rows. update_l reads that tile.
#ifndef REDUCE_ADD_N
#define REDUCE_ADD_N 8
#endif


// Round FP32 -> BF16 conversions to nearest even. Without it the hardware's
// default rounding biases scores, probabilities and the output (Qwen attention
// error 15.2% instead of 7.4%).
#define SET_ROUNDING() ::aie::set_rounding(::aie::rounding_mode::conv_even)

void initial_m(bfloat16 *m_new) {
  SET_ROUNDING();
  initial_m<DIM_M>(m_new);
}

void div_o_m(bfloat16 *y_left, float *l_new, bfloat16 *o_new, int num_l) {
  SET_ROUNDING();
  float *l_new_offset = l_new + num_l*8;
  bfloat16 *y_left_offset = y_left +  num_l * 1024;
  div_o_m<DIM_M>(y_left_offset, l_new_offset, o_new);
}


// Key masking for padded K/V slots: in the [DIM_M, 64] scores (8x8 tiles) of K
// block `block_index`, keys from `valid_keys` on get NEG_INF, so the softmax
// gives them zero weight. A no-op unless the block reaches past valid_keys.
// Fully padded blocks are filled with vector stores; the one partial block
// uses a lane mask per half tile.
void mask_scores(bfloat16 *s, int32_t block_index, int32_t valid_keys) {
  const int first = valid_keys - block_index * DIM_N;
  if (first >= DIM_N) return;
  constexpr int V = 32;
  const bfloat16 neg = (bfloat16)NEG_INF;
  if (first <= 0) {
    const aie::vector<bfloat16, V> fill = aie::broadcast<bfloat16, V>(neg);
    for (int i = 0; i < DIM_M * DIM_N; i += V) aie::store_v(s + i, fill);
    return;
  }
  for (int j = 0; j < DIM_N / 8; ++j) {
    const int from = first - j * 8;   // first padded column of this tile column
    if (from >= 8) continue;
    const uint32_t cols = from <= 0 ? 0xFFu : (0xFFu << from) & 0xFFu;
    const aie::mask<V> m = aie::mask<V>::from_uint32(cols * 0x01010101u);
    for (int z = 0; z < DIM_M / 8; ++z) {
      bfloat16 *p = s + (z * (DIM_N / 8) + j) * 64;
      aie::store_v(p, aie::select(aie::load_v<V>(p), neg, m));
      aie::store_v(p + V, aie::select(aie::load_v<V>(p + V), neg, m));
    }
  }
}

void matmul_bfp16_bfp16_b_col_maj(bfp16ebs8 *a_in, bfp16ebs8 *b_in,
                                  bfloat16 *c_out) {
  SET_ROUNDING();
  matmul_vectorized_8x8x8_bfp16_bfp16_b_col_maj<DIM_M, DIM_K, DIM_N>(
      a_in, b_in, c_out);
}

void reduce_add_matrix(bfloat16 *f, bfloat16 *c_out) {
  SET_ROUNDING();
  matmul_vectorized_8x8x8_bf16_bf16_reduce_add<DIM_M, DIM_N, REDUCE_ADD_N>(f, c_out);
}


void update_l(bfloat16 *f, float *l_left, float *correction, bfloat16 *correction_bf16, float *l_new) { 
  SET_ROUNDING();
  update_l<DIM_M, REDUCE_ADD_N>(f, l_left, correction, correction_bf16, l_new);
}

void reduce_max_vector_bfloat16(bfloat16 *s_in, bfloat16 *res,
                   bfloat16 *f_out, float *correction_out,
                   bfloat16 *m_new) {
  SET_ROUNDING();
  max_exp_tiles<DIM_M, DIM_N>(s_in, res, f_out, correction_out, m_new);
}

// y = y * correction (per row) + f * V
void matmul_bf16_bfp16_rescale_y(bfloat16 *a_in, bfp16ebs8 *b_in,
                                 bfloat16 *c_out, bfloat16 *correction) {
  SET_ROUNDING();
  matmul_vectorized_8x8x8_bf16_bfp16<DIM_M, DIM_N, DIM_K>(
      a_in, b_in, c_out, correction);
}


} // extern "C"
