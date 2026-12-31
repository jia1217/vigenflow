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

// A arrives already in bfp16, pre-tiled by the host into row-block-major 8x8
// block order (block_vector index = row_block * colA + k_block). That removes
// the bf16->bfp16 conversion on every call.
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, typename T_out, bool first_k = false>
void matmul_vectorized_2x2_bfp16_bfp16(const bfp16ebs8 *__restrict pA,
                                       const bfp16ebs8 *__restrict pB,
                                       T_out *__restrict pC) {
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;
  static_assert(rowA % 2 == 0);
  static_assert(r * s == 64);
  static_assert(sizeB == 64);
  static_assert(sizeC == 64);

  for (unsigned z = 0; z < rowA; z += 2)
  chess_prepare_for_pipelining
  {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
    pB1bfp16.seek(0);
    for (unsigned j = 0; j < colB; j += 2)
    chess_prepare_for_pipelining
    {
      T_out *__restrict pC1 = pC + (z * colB + j) * sizeC;
      T_out *__restrict pC2 = pC + ((z + 1) * colB + j) * sizeC;

      // One stream, not two: the host interleaves the row-block pair
      // (z, z+1) along k so a single sequential stream feeds both operands.
      // Three concurrent stream states schedule far worse on this core.
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pA_bfp16(pA);
      pA_bfp16.seek(z * colA);

      aie::block_vector<bfp16ebs8, sizeB> B0;
      aie::block_vector<bfp16ebs8, sizeB> B1;

      aie::accum<accfloat, sizeC> accC00(first_k ? aie::zeros<T_out, sizeC>() : aie::load_v<sizeC>(pC1));
      aie::accum<accfloat, sizeC> accC01(first_k ? aie::zeros<T_out, sizeC>() : aie::load_v<sizeC>(pC1 + sizeC));
      aie::accum<accfloat, sizeC> accC10(first_k ? aie::zeros<T_out, sizeC>() : aie::load_v<sizeC>(pC2));
      aie::accum<accfloat, sizeC> accC11(first_k ? aie::zeros<T_out, sizeC>() : aie::load_v<sizeC>(pC2 + sizeC));

#ifndef __chess__
      // Peano ignores the chess_* loop hints; unroll the whole K reduction.
      AIE_LOOP_UNROLL_FULL
#endif
      for (unsigned i = 0; i < colA; ++i)
      chess_unroll_loop(colA)
      {
        aie::block_vector<bfp16ebs8, 64> A0 = pA_bfp16.pop();
        aie::block_vector<bfp16ebs8, 64> A1 = pA_bfp16.pop();
        B0 = pB1bfp16.pop();
        B1 = pB1bfp16.pop();

        // The first K tile overwrites C, so no clear or C loads are needed.
        if (first_k && i == 0) {
          accC00 = mul_8x8_8x8T(A0, B0);
          accC01 = mul_8x8_8x8T(A0, B1);
          accC10 = mul_8x8_8x8T(A1, B0);
          accC11 = mul_8x8_8x8T(A1, B1);
        } else {
          accC00 = mac_8x8_8x8T(A0, B0, accC00);
          accC01 = mac_8x8_8x8T(A0, B1, accC01);
          accC10 = mac_8x8_8x8T(A1, B0, accC10);
          accC11 = mac_8x8_8x8T(A1, B1, accC11);
        }
      }

      aie::store_v(pC1, accC00.template to_vector<T_out>());
      aie::store_v(pC1 + sizeC, accC01.template to_vector<T_out>());
      aie::store_v(pC2, accC10.template to_vector<T_out>());
      aie::store_v(pC2 + sizeC, accC11.template to_vector<T_out>());
    }
  }
}


constexpr aie::rounding_mode round_mode_odd = aie::rounding_mode::conv_odd;
template <typename T_out, int DIM_M, int DIM_K, int DIM_N, bool first_k = false>
void matmul_vectorized_different_datatypes(bfp16ebs8 *__restrict pA,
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
matmul_vectorized_2x2_bfp16_bfp16<m / r, k / s, n / t, r, s, t, T_out, first_k>(pA, pB, pC);
}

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

// SiLU(t) = t * sigmoid(t) = h + h*tanh(h), h = t/2.
// tanh is a native AIE2P op; this form needs no reciprocal.
template <unsigned N_in>
static inline void silu_inplace_tanh(bfloat16 *__restrict data) {
  constexpr unsigned V = 32;
  static_assert(N_in % (4 * V) == 0);
  const auto half = aie::broadcast<bfloat16, V>((bfloat16)0.5f);

  for (unsigned i = 0; i < N_in; i += 4 * V)
  chess_prepare_for_pipelining chess_loop_range(16, ) {
    const auto x0 = aie::load_v<V>(data + i);
    const auto x1 = aie::load_v<V>(data + i + V);
    const auto x2 = aie::load_v<V>(data + i + 2 * V);
    const auto x3 = aie::load_v<V>(data + i + 3 * V);

    aie::accum<accfloat, V> h0 = aie::mul(x0, half);
    aie::accum<accfloat, V> h1 = aie::mul(x1, half);
    aie::accum<accfloat, V> h2 = aie::mul(x2, half);
    aie::accum<accfloat, V> h3 = aie::mul(x3, half);

    const auto t0 = aie::tanh<bfloat16>(h0.template to_vector<float>());
    const auto t1 = aie::tanh<bfloat16>(h1.template to_vector<float>());
    const auto t2 = aie::tanh<bfloat16>(h2.template to_vector<float>());
    const auto t3 = aie::tanh<bfloat16>(h3.template to_vector<float>());

    const auto g0 = h0.template to_vector<bfloat16>();
    const auto g1 = h1.template to_vector<bfloat16>();
    const auto g2 = h2.template to_vector<bfloat16>();
    const auto g3 = h3.template to_vector<bfloat16>();

    const auto r0 = aie::mac(h0, g0, t0);
    const auto r1 = aie::mac(h1, g1, t1);
    const auto r2 = aie::mac(h2, g2, t2);
    const auto r3 = aie::mac(h3, g3, t3);

    aie::store_v(data + i, r0.template to_vector<bfloat16>());
    aie::store_v(data + i + V, r1.template to_vector<bfloat16>());
    aie::store_v(data + i + 2 * V, r2.template to_vector<bfloat16>());
    aie::store_v(data + i + 3 * V, r3.template to_vector<bfloat16>());
  }
}

#ifdef VGF_GELU
// GELU, tanh approximation (FLUX MLP: torch gelu(approximate="tanh"), host fast_gelu_avx512):
//   gelu(x) = h + h*tanh(u),  h = x/2,  u = sqrt(2/pi) * (x + 0.044715 x^3) = x * (c0 + c1 x^2).
// Same structure as silu_inplace_tanh: tanh is native, no reciprocal or exp.
template <unsigned N_in>
static inline void gelu_inplace_tanh(bfloat16 *__restrict data) {
  constexpr unsigned V = 32;
  static_assert(N_in % (2 * V) == 0);
  const auto half = aie::broadcast<bfloat16, V>((bfloat16)0.5f);
  const auto c1 = aie::broadcast<bfloat16, V>((bfloat16)0.0356774081f);  // sqrt(2/pi) * 0.044715
  aie::accum<accfloat, V> c0;
  c0.from_vector(aie::broadcast<float, V>(0.7978845608f));               // sqrt(2/pi)

  for (unsigned i = 0; i < N_in; i += 2 * V)
  chess_prepare_for_pipelining chess_loop_range(16, ) {
    const auto x0 = aie::load_v<V>(data + i);
    const auto x1 = aie::load_v<V>(data + i + V);

    const auto sq0 = aie::mul(x0, x0).template to_vector<bfloat16>();
    const auto sq1 = aie::mul(x1, x1).template to_vector<bfloat16>();
    const auto p0 = aie::mac(c0, sq0, c1).template to_vector<bfloat16>();  // c0 + c1 x^2
    const auto p1 = aie::mac(c0, sq1, c1).template to_vector<bfloat16>();
    const aie::accum<accfloat, V> u0 = aie::mul(x0, p0);
    const aie::accum<accfloat, V> u1 = aie::mul(x1, p1);
    const auto t0 = aie::tanh<bfloat16>(u0.template to_vector<float>());
    const auto t1 = aie::tanh<bfloat16>(u1.template to_vector<float>());

    aie::accum<accfloat, V> h0 = aie::mul(x0, half);
    aie::accum<accfloat, V> h1 = aie::mul(x1, half);
    const auto r0 = aie::mac(h0, h0.template to_vector<bfloat16>(), t0);  // h + h*tanh(u)
    const auto r1 = aie::mac(h1, h1.template to_vector<bfloat16>(), t1);

    aie::store_v(data + i, r0.template to_vector<bfloat16>());
    aie::store_v(data + i + V, r1.template to_vector<bfloat16>());
  }
}

#endif

extern "C" {



void matmul_bf16_f32(bfp16ebs8 *__restrict a_in, bfp16ebs8 *__restrict b_in, bfloat16 *__restrict c_out, int offset) {             \
  bfloat16 *__restrict c_out_temp = c_out + offset*32*DIM_N;
  matmul_vectorized_different_datatypes<bfloat16, 32, DIM_K, DIM_N>(a_in, b_in, c_out_temp);     
                          
}
void matmul_bf16_f32_init(bfp16ebs8 *__restrict a_in, bfp16ebs8 *__restrict b_in,
                        bfloat16 *__restrict c_out, int offset) {
  bfloat16 *__restrict c_out_temp = c_out + offset*32*DIM_N;
  matmul_vectorized_different_datatypes<bfloat16, 32, DIM_K, DIM_N, true>(a_in, b_in, c_out_temp);
}

#ifdef VGF_BIAS
// Fused bias (FLUX.1 linears all have one), passed by RTP as in
// the c128 GroupNorm array under vae/: seed this core's C tile with its bias panel, then
// every K tile goes through matmul_bf16_f32, whose accumulators start from the stored C.
//
// The tile is stored block-major, the way matmul's accumulators write it:
//   [row block zb < DIM_M/8][column block jb < DIM_N/8][8 x 8 row-major]
// element (zb*16 + jb)*64 + r*8 + c is output (8*zb + r, 8*jb + c). (Checked on the
// NPU: a row-major seed landed exactly where this layout predicts, 100% of values.)
// The bias is per column, so each block is its 8 bias values repeated on 8 rows.
// bias_all holds this AIE column's panels (num_N x DIM_N bf16, two per RTP i32 word).
void init_c_with_bias(bfloat16 *__restrict c, bfloat16 *__restrict bias_all, int panel) {
  const bfloat16 *__restrict bias = bias_all + panel * DIM_N;
  constexpr int row_blocks = DIM_M / 8;
  constexpr int col_blocks = DIM_N / 8;
  for (int zb = 0; zb < row_blocks; ++zb)
  chess_prepare_for_pipelining chess_loop_range(row_blocks, row_blocks) {
    const bfloat16 *__restrict b = bias;
    for (int jb = 0; jb < col_blocks; ++jb) {
      const aie::vector<bfloat16, 8> b8 = aie::load_v<8>(b);
      b += 8;
      const auto b16 = aie::concat(b8, b8);
      const auto b32 = aie::concat(b16, b16);
      aie::store_v(c, aie::concat(b32, b32));
      c += 64;
    }
  }
}

#endif
#ifdef VGF_GELU
// Activation on the finished C tile, chosen per call by config RTP word 3. The runtime
// sequence writes ACT_RTP_SENTINEL | mode (array.py) so the host can find and patch
// it (ActRtpPatcher); only the low 4 bits are the mode:
//   0 = none, 1 = SiLU, 2 = GELU (tanh). (Plain 0 / 1 from older instruction files still work.)
void act_m_float(bfloat16 *restrict c, int act) {
  const int mode = act & 0xF;
  if (mode == 1) silu_inplace_tanh<DIM_M * DIM_N>(c);
  else if (mode == 2) gelu_inplace_tanh<DIM_M * DIM_N>(c);
}
#else
// RTP do_silu: 0 = leave MM C unchanged, nonzero = apply SiLU in place.
void silu_m_float(bfloat16 *restrict c, int do_silu) {
  if (do_silu == 0) {
    return;
  }
  silu_inplace_tanh<DIM_M * DIM_N>(c);
}
#endif
}
