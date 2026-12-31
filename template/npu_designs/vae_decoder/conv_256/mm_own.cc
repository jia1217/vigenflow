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
#include "../im2row_blockA.h"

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
#ifdef __chess__
bfp16ebs8 converted_A[rowA * colA * sizeA / 8];
#else
// sizeof(bfp16ebs8) is 1 with Peano, but a block takes 9 bytes: size the
// buffer in bytes, or the conversion below overruns it and the stack.
uint8_t converted_A_bytes[rowA * colA * sizeA / 8 * 9];
bfp16ebs8 *converted_A = reinterpret_cast<bfp16ebs8 *>(converted_A_bytes);
#endif

aie::block_vector_output_buffer_stream<bfp16ebs8, 64>
    pA_bfp16_out(converted_A);

pA_bfp16_out.seek(0);

// Store A in this order:
// row z/K0, row z+1/K0, row z/K1, row z+1/K1, ...
// pA is 8x8-tiled [32, 64] from im2row: tile (tm, tk) at ((tm * colA + tk) * 64).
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

#ifndef __chess__
         // Peano ignores the chess_* loop hints; unroll the whole K reduction.
         AIE_LOOP_UNROLL_FULL
#endif
         for (unsigned i = 0; i < colA; ++i) //colA = 16
      chess_unroll_loop(colA)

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

// GroupNorm apply fused into SiLU: silu(x * A[c] + B[c]) on a [66,64]
// NHWC window.  A and B are one 64-channel chunk (the same vector every row).
//
// Uses the tanh identity instead of exp2/reciprocal:
//
//     silu(t) = t*sigmoid(t) = (t/2)*(1 + tanh(t/2)) = h + h*tanh(h),  h = t/2
//
// tanh is a native aie2p elementary instruction, exactly as cheap as exp2, and
// this form needs no reciprocal.  aie::inv is *not* an instruction - it is a
// software fast-inverse (magic constant 0x7eb5 plus a Newton-Raphson step) in
// bf16, and it would add bf16<->fp32 conversions and accumulator spills.
//
// The /2 is folded into the GroupNorm affine (A/2, B/2), so h costs one MAC,
// and h + h*tanh(h) is a second MAC onto that same accumulator: the body is
// 2 MACs and 1 tanh per stream, with no bf16-domain arithmetic at all.
//
// No clamp is needed: tanh saturates, so h -> +inf gives 2h = t and
// h -> -inf gives h - h = 0, which are the correct SiLU limits.
//
// Four streams, not two: the chain mac -> tanh -> mac is latency bound, and
// with two streams the scheduler left 58% of the bundles NOPs.
//
// V is 32, half a row: an accfloat accumulator is then two registers instead
// of four, which is what keeps this loop from spilling.  The affine vectors
// have period 64 (one NHWC row), so a V=32 stream sees only half of them -
// with a 4*V = 128 element stride the streams land on channels 0-31, 32-63,
// 0-31, 32-63, so streams 0/2 take the low half of A and B and streams 1/3
// take the high half.  N_in = 4224 = 33 * 128, so the unroll divides exactly.
template <unsigned N_in>
void silu_affine_inplace(bfloat16 *__restrict data,
                         const bfloat16 *__restrict scale,
                         const bfloat16 *__restrict shift) {
  constexpr unsigned V = 32;
  static_assert(N_in % (4 * V) == 0, "N_in must be a multiple of 4*V");

  const auto half = aie::broadcast<bfloat16, V>((bfloat16)0.5f);
  const auto a_lo =
      aie::mul(aie::load_v<V>(scale), half).template to_vector<bfloat16>();
  const auto a_hi =
      aie::mul(aie::load_v<V>(scale + V), half).template to_vector<bfloat16>();
  // (B/2) preloaded as the MAC seed, so the affine is a single instruction.
  const aie::accum<accfloat, V> b_lo = aie::mul(aie::load_v<V>(shift), half);
  const aie::accum<accfloat, V> b_hi =
      aie::mul(aie::load_v<V>(shift + V), half);

  for (unsigned i = 0; i < N_in; i += 4 * V)
  chess_prepare_for_pipelining chess_loop_range(8, ) {
    const auto x0 = aie::load_v<V>(data + i);
    const auto x1 = aie::load_v<V>(data + i + V);
    const auto x2 = aie::load_v<V>(data + i + 2 * V);
    const auto x3 = aie::load_v<V>(data + i + 3 * V);

    // h = x*(A/2) + (B/2), accumulated in fp32.
    aie::accum<accfloat, V> h0 = aie::mac(b_lo, x0, a_lo);
    aie::accum<accfloat, V> h1 = aie::mac(b_hi, x1, a_hi);
    aie::accum<accfloat, V> h2 = aie::mac(b_lo, x2, a_lo);
    aie::accum<accfloat, V> h3 = aie::mac(b_hi, x3, a_hi);

    const auto t0 = aie::tanh<bfloat16>(h0.template to_vector<float>());
    const auto t1 = aie::tanh<bfloat16>(h1.template to_vector<float>());
    const auto t2 = aie::tanh<bfloat16>(h2.template to_vector<float>());
    const auto t3 = aie::tanh<bfloat16>(h3.template to_vector<float>());

    const auto g0 = h0.template to_vector<bfloat16>();
    const auto g1 = h1.template to_vector<bfloat16>();
    const auto g2 = h2.template to_vector<bfloat16>();
    const auto g3 = h3.template to_vector<bfloat16>();

    // h + h*tanh(h); the cancellation for h << 0 happens in the fp32
    // accumulator, not in bf16.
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


extern "C" {

// DIM_M stays 32: it is the matmul's own output-row count, and raising it to
// 64 would double converted_A (256 -> 512 blocks, 2,304 -> 4,608 B) and blow
// the 4 KB core stack.  The 64-row block is built by calling this twice.
#ifndef DIM_M
#define DIM_M 32
#endif

#ifndef DIM_K
#define DIM_K 64
#endif

#ifndef DIM_N
#define DIM_N 128
#endif

// Output pixels held in the core's C accumulator: two DIM_M halves.
#ifndef C_ROWS
#define C_ROWS 64
#endif


void matmul_bf16_f32(bfloat16 *__restrict a_in, bfp16ebs8 *__restrict b_in, bfloat16 *__restrict c_out,  int half) {
  // a_in is one packed [32, 64] tile; `half` picks which [32, 128] half of the
  // [64, 128] accumulator it lands in.  Calling this twice against the same
  // b_in is what halves B traffic per output pixel.
  bfloat16 *__restrict c_tile = c_out + half * DIM_M * DIM_N;
  matmul_vectorized_different_datatypes<bfloat16, bfloat16, DIM_M, DIM_K, DIM_N>(a_in, b_in, c_tile);
}

// Broadcast bias[128] across the 8x8-tiled [C_ROWS, DIM_N] accumulator so
// GEMM accumulates on top of the convolution bias instead of zero.
void init_c_with_bias(bfloat16 *__restrict c, bfloat16 *__restrict bias_all,
                     int panel) {
  bfloat16 *__restrict bias = bias_all + panel * DIM_N;
  constexpr int row_tiles = C_ROWS / 8;
  constexpr int n_tiles = DIM_N / 8;
  for (int row_tile = 0; row_tile < row_tiles; ++row_tile) {
    bfloat16 *__restrict bias_ptr = bias;
    AIE_LOOP_UNROLL_FULL
    for (int n_tile = 0; n_tile < n_tiles; ++n_tile) {
      aie::vector<bfloat16, 8> b8 = aie::load_v<8>(bias_ptr);
      bias_ptr += 8;
      auto b16 = aie::concat(b8, b8);
      auto b32 = aie::concat(b16, b16);
      aie::store_v(c, aie::concat(b32, b32));
      c += 64;
    }
  }
}

// Raw A window pitch: one 64-channel chunk, i.e. exactly one k-tile.
#ifndef N
#define N 64
#endif
#define N_66_64 66*64

// Per-core count of raw [66,64] windows seen so far.  DMA delivers three H
// taps of channel-chunk 0, then three of chunk 1, so half = (seq/3) %
// n_chunks picks the matching 64-slice of A and B.  Alignment holds
// across complete output rows because each row issues exactly 3*n_chunks
// windows.
static int g_silu_affine_seq = 0;

// silu_gn_off comes from rtp slot 3: 1 = skip the fused GroupNorm+SiLU
// pre-pass and leave the raw window untouched, anything else = apply it.
// Bailing out before the counter bump keeps g_silu_affine_seq consistent
// with the number of windows actually scaled.
//
// Image-boundary rows: the host leaves A's H = -1 and H = image_height rows
// zero, but silu(0*A+B) = silu(B) != 0, while conv padding must be zero at
// the conv input.  Only two lanes ever see such a row, and only on one H tap
// of one output row per width block:
//   boundary_lane 1 (top lane, core row 0):    output row 0,             tap 0
//   boundary_lane 2 (bottom lane, core row 3): output row output_rows-1, tap 2
// Those windows are written as zeros instead of activated.  Internal halo
// rows are real pixels and are activated as usual.  Window order per output
// row is [channel chunk][H tap] and every output row issues 3*n_chunks
// windows, so tap and output row both follow from the same counter.
//
// matmul also sets conv_odd, but on a freshly loaded core this pre-pass runs
// before the first matmul, so set it here too; otherwise the first window
// after load uses the reset rounding mode and run 0 differs from later runs.
void silu_affine_input(bfloat16 *a, bfloat16 *gn_a, bfloat16 *gn_b,
                       int input_pairs, int silu_gn_off, int output_rows,
                       int boundary_lane) {
  if (silu_gn_off == 1) {
    return;
  }
  ::aie::set_rounding(aie::rounding_mode::conv_odd);
  const int n_chunks = (2 * input_pairs) / 3;
  const int seq = g_silu_affine_seq++;
  if (boundary_lane != 0) {
    const int tap = seq % 3;
    const int output_row = (seq / (3 * n_chunks)) % output_rows;
    if ((boundary_lane == 1 && output_row == 0 && tap == 0) ||
        (boundary_lane == 2 && output_row == output_rows - 1 && tap == 2)) {
      zero_vectorized<bfloat16, N_66_64>(a);
      return;
    }
  }
  const int half = (seq / 3) % n_chunks;
  silu_affine_inplace<N_66_64>(a, gn_a + half * N, gn_b + half * N);
}


void im2row_blockA_left_one_block(bfloat16 *a, bfloat16 *out, int panel, int half) {
  passthrough_left_block<bfloat16, bfloat16, N>(a, out, panel, half);
}
void im2row_blockA_right_one_block(bfloat16 *a, bfloat16 *out, int panel, int half) {
  passthrough_right_block<bfloat16, bfloat16, N>(a, out, panel, half);
}
void im2row_blockA_middle_one_block(bfloat16 *a, bfloat16 *out, int panel, int half) {
  passthrough_middle_block<bfloat16, bfloat16, N>(a, out, panel, half);
}
}
