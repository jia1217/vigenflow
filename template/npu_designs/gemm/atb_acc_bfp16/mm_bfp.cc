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
    constexpr int r = 512 / (sizeof(T) * 8); // one 512-bit store per step
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    const T *__restrict c_end = c + M;
    // 512-bit stores unrolled by 4 pipeline at one store per cycle; the
    // 256-bit loop without hints did not pipeline (~1.4 ms slower overall).
    AIE_LOOP_MIN_ITERATION_COUNT(M / r)
    AIE_LOOP_UNROLL(4)
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}

// A arrives as BFP16 with each pair of 8-row blocks interleaved along K.
// Keep the two operand streams; tune unrolling without changing their layout.
#ifndef MM_N_UNROLL
#define MM_N_UNROLL 8
#endif
#ifndef MM_K_UNROLL
#define MM_K_UNROLL 8
#endif
#ifndef MM_ENABLE_INIT
#define MM_ENABLE_INIT 1
#endif
#ifndef MM_K_UNROLL_INIT
#define MM_K_UNROLL_INIT MM_K_UNROLL
#endif
#define MM_PRAGMA_IMPL(x) _Pragma(#x)
#define MM_PRAGMA(x) MM_PRAGMA_IMPL(x)
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, typename T_out, bool Initialize = false>
void matmul_vectorized_2x2_bfp16_bfp16(const bfp16ebs8 *__restrict pA,
                                       const bfp16ebs8 *__restrict pB,
                                       T_out *__restrict pC) {
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;
  static_assert(rowA % 2 == 0);
  static_assert(r * s == 64);
  static_assert(sizeB == 64);
  static_assert(sizeC == 64);

  for (unsigned z = 0; z < rowA; z += 2) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
    pB1bfp16.seek(0);
     MM_PRAGMA(clang loop unroll_count(Initialize ? 1 : MM_N_UNROLL))
    for (unsigned j = 0; j < colB; j += 2) {
      T_out *__restrict pC1 = pC + (z * colB + j) * sizeC;
      T_out *__restrict pC2 = pC + ((z + 1) * colB + j) * sizeC;

      // One stream, not two: the host interleaves the row-block pair
      // (z, z+1) along k so a single sequential stream feeds both operands.
      // Three concurrent stream states schedule far worse on this core.
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pA_bfp16(pA);
      pA_bfp16.seek(z * colA);

      aie::block_vector<bfp16ebs8, sizeB> B0;
      aie::block_vector<bfp16ebs8, sizeB> B1;

      aie::accum<accfloat, sizeC> accC00, accC01, accC10, accC11;
      if constexpr (Initialize) {
        const auto A0 = pA_bfp16.pop();
        const auto A1 = pA_bfp16.pop();
        B0 = pB1bfp16.pop();
        B1 = pB1bfp16.pop();
        accC00 = mul_8x8_8x8T(A0, B0);
        accC01 = mul_8x8_8x8T(A0, B1);
        accC10 = mul_8x8_8x8T(A1, B0);
        accC11 = mul_8x8_8x8T(A1, B1);
      } else {
        accC00 = aie::accum<accfloat, sizeC>(aie::load_v<sizeC>(pC1));
        accC01 = aie::accum<accfloat, sizeC>(aie::load_v<sizeC>(pC1 + sizeC));
        accC10 = aie::accum<accfloat, sizeC>(aie::load_v<sizeC>(pC2));
        accC11 = aie::accum<accfloat, sizeC>(aie::load_v<sizeC>(pC2 + sizeC));
      }
    MM_PRAGMA(clang loop unroll_count(Initialize ? MM_K_UNROLL_INIT : MM_K_UNROLL))
      for (unsigned i = Initialize ? 1 : 0; i < colA; ++i)
      {
        aie::block_vector<bfp16ebs8, 64> A0 = pA_bfp16.pop();
        aie::block_vector<bfp16ebs8, 64> A1 = pA_bfp16.pop();
        B0 = pB1bfp16.pop();
        B1 = pB1bfp16.pop();

        accC00 = mac_8x8_8x8T(A0, B0, accC00);
        accC01 = mac_8x8_8x8T(A0, B1, accC01);
        accC10 = mac_8x8_8x8T(A1, B0, accC10);
        accC11 = mac_8x8_8x8T(A1, B1, accC11);
      }

      aie::store_v(pC1, accC00.template to_vector<T_out>());
      aie::store_v(pC1 + sizeC, accC01.template to_vector<T_out>());
      aie::store_v(pC2, accC10.template to_vector<T_out>());
      aie::store_v(pC2 + sizeC, accC11.template to_vector<T_out>());
    }
  }
}


#ifndef MM_PIPE
#define MM_PIPE 1
#endif
#ifndef MM_ACC_BFP
#define MM_ACC_BFP 0
#endif
// Software-pipelined accumulating variant: two accumulator sets. The next
// block's partial sums are loaded before the current block's results are
// stored, so the converting loads overlap the multiplies instead of idling
// the multiply unit between blocks. Same MAC order per accumulator as the
// original, so results are bit-identical. Macros, not lambdas: Peano spills
// reference-captured accumulators to the stack.
#define MM_LOAD4(J, C00, C01, C10, C11)                                        \
  C00 = Acc(aie::load_v<sizeC>(pCz1 + (J) * sizeC));                           \
  C01 = Acc(aie::load_v<sizeC>(pCz1 + ((J) + 1) * sizeC));                     \
  C10 = Acc(aie::load_v<sizeC>(pCz2 + (J) * sizeC));                           \
  C11 = Acc(aie::load_v<sizeC>(pCz2 + ((J) + 1) * sizeC));
#define MM_STORE4(J, C00, C01, C10, C11)                                       \
  aie::store_v(pCz1 + (J) * sizeC, C00.template to_vector<T_out>());           \
  aie::store_v(pCz1 + ((J) + 1) * sizeC, C01.template to_vector<T_out>());     \
  aie::store_v(pCz2 + (J) * sizeC, C10.template to_vector<T_out>());           \
  aie::store_v(pCz2 + ((J) + 1) * sizeC, C11.template to_vector<T_out>());
#define MM_MAC_BLOCK(C00, C01, C10, C11)                                       \
  {                                                                            \
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pA_bfp16(pA);         \
    pA_bfp16.seek(z * colA);                                                   \
    _Pragma("clang loop unroll(full)")                                         \
    for (unsigned i = 0; i < colA; ++i) {                                      \
      aie::block_vector<bfp16ebs8, 64> A0 = pA_bfp16.pop();                    \
      aie::block_vector<bfp16ebs8, 64> A1 = pA_bfp16.pop();                    \
      aie::block_vector<bfp16ebs8, sizeB> B0 = pB1bfp16.pop();                 \
      aie::block_vector<bfp16ebs8, sizeB> B1 = pB1bfp16.pop();                 \
      C00 = mac_8x8_8x8T(A0, B0, C00);                                         \
      C01 = mac_8x8_8x8T(A0, B1, C01);                                         \
      C10 = mac_8x8_8x8T(A1, B0, C10);                                         \
      C11 = mac_8x8_8x8T(A1, B1, C11);                                         \
    }                                                                          \
  }
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, typename T_out>
void matmul_vectorized_2x2_bfp16_bfp16_pipe(const bfp16ebs8 *__restrict pA,
                                            const bfp16ebs8 *__restrict pB,
                                            T_out *__restrict pC) {
  constexpr unsigned sizeB = s * t;
  constexpr unsigned sizeC = r * t;
  static_assert(rowA % 2 == 0);
  static_assert(colB % 4 == 0);
  static_assert(r * s == 64 && sizeB == 64 && sizeC == 64);
  using Acc = aie::accum<accfloat, sizeC>;

  for (unsigned z = 0; z < rowA; z += 2) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
    pB1bfp16.seek(0);
    T_out *__restrict pCz1 = pC + (z * colB) * sizeC;
    T_out *__restrict pCz2 = pC + ((z + 1) * colB) * sizeC;

    Acc x00, x01, x10, x11, y00, y01, y10, y11;
    MM_LOAD4(0, x00, x01, x10, x11)
    _Pragma("clang loop unroll(full)")
    for (unsigned j = 0; j < colB; j += 4) {
      MM_LOAD4(j + 2, y00, y01, y10, y11)
      MM_MAC_BLOCK(x00, x01, x10, x11)
      MM_STORE4(j, x00, x01, x10, x11)
      if (j + 4 < colB) {
        MM_LOAD4(j + 4, x00, x01, x10, x11)
      }
      MM_MAC_BLOCK(y00, y01, y10, y11)
      MM_STORE4(j + 2, y00, y01, y10, y11)
    }
  }
}
#undef MM_LOAD4
#undef MM_STORE4
#undef MM_MAC_BLOCK

// 1x2 blocks (one A row-block times two B column-blocks): two accumulators
// per block, so the next block's pair loads while the current pair multiplies
// (the core has five 2048-bit accumulator registers). Needs A in plain
// (row-block, k) order: block z occupies stream positions z*colA .. z*colA+colA-1.
// B keeps the (column-pair, k, B0, B1) order of the 2x2 kernel.
#define MM_LOAD2(J, C0, C1)                                                    \
  C0 = Acc(aie::load_v<sizeC>(pCz + (J) * sizeC));                             \
  C1 = Acc(aie::load_v<sizeC>(pCz + ((J) + 1) * sizeC));
#define MM_STORE2(J, C0, C1)                                                   \
  aie::store_v(pCz + (J) * sizeC, C0.template to_vector<T_out>());             \
  aie::store_v(pCz + ((J) + 1) * sizeC, C1.template to_vector<T_out>());
#define MM_MAC_BLOCK2(J, C0, C1)                                               \
  {                                                                            \
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sA(pA);               \
    sA.seek(z * colA);                                                         \
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sB(pB);               \
    sB.seek((J) * colA);                                                       \
    _Pragma("clang loop unroll(full)")                                         \
    for (unsigned i = 0; i < colA; ++i) {                                      \
      aie::block_vector<bfp16ebs8, 64> A0 = sA.pop();                          \
      aie::block_vector<bfp16ebs8, sizeB> B0 = sB.pop();                       \
      aie::block_vector<bfp16ebs8, sizeB> B1 = sB.pop();                       \
      C0 = mac_8x8_8x8T(A0, B0, C0);                                           \
      C1 = mac_8x8_8x8T(A0, B1, C1);                                           \
    }                                                                          \
  }
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, typename T_out>
void matmul_vectorized_1x2_bfp16_bfp16_pipe(const bfp16ebs8 *__restrict pA,
                                            const bfp16ebs8 *__restrict pB,
                                            T_out *__restrict pC) {
  constexpr unsigned sizeB = s * t;
  constexpr unsigned sizeC = r * t;
  static_assert(colB % 4 == 0);
  static_assert(r * s == 64 && sizeB == 64 && sizeC == 64);
  using Acc = aie::accum<accfloat, sizeC>;

  for (unsigned z = 0; z < rowA; ++z) {
    T_out *__restrict pCz = pC + (z * colB) * sizeC;
    Acc x0, x1, y0, y1;
    MM_LOAD2(0, x0, x1)
    _Pragma("clang loop unroll(full)")
    for (unsigned j = 0; j < colB; j += 4) {
      MM_LOAD2(j + 2, y0, y1)
      MM_MAC_BLOCK2(j, x0, x1)
      MM_STORE2(j, x0, x1)
      if (j + 4 < colB) {
        MM_LOAD2(j + 4, x0, x1)
      }
      MM_MAC_BLOCK2(j + 2, y0, y1)
      MM_STORE2(j + 2, y0, y1)
    }
  }
}
#undef MM_LOAD2
#undef MM_STORE2
#undef MM_MAC_BLOCK2

// ---- MM_PIPE == 3: cross-block pipelined bf16-accumulating kernel ---------
// Scheduling technique from mlir-aie's gemm_asymmetric_tile_buffering/config2:
// one flat loop over all 2x2 blocks of the call; the next block's partial sums
// are prefetched as plain bf16 vectors (vector registers, not accumulators)
// before the current block's results are stored; A and B streams are created
// per block at computed byte bases (no seek); the loop is handed to the
// post-RA pipeliner. Same MAC order per accumulator, so results are
// bit-identical to the plain kernel. Needs
//   -mllvm -aie-postpipeliner-maxii=120 -mllvm -aie-postpipeliner-maxtry-ii=50
#ifndef AIE_LOOP_GPR_REALLOC
#define AIE_LOOP_GPR_REALLOC _Pragma("clang loop hint(aie-gpr-realloc, 1)")
#endif
#ifndef MM_POSTPIPE
#define MM_POSTPIPE _Pragma("clang loop pipeline(disable)")
#endif
template <unsigned rowA, unsigned colA, unsigned colB, typename T_out>
void matmul_2x2_bfp16_flat_pipe(const bfp16ebs8 *__restrict pA_in,
                                const bfp16ebs8 *__restrict pB_in,
                                T_out *__restrict pC_in) {
  constexpr unsigned L = 64;                       // one 8x8 block
  constexpr int blk_bytes = 72;                    // 64 bfp16 values
  constexpr int band_bytes = 2 * colA * blk_bytes; // one 16-row A / 16-col B band
  constexpr int nbc = colB / 2;
  constexpr int nblk = (rowA / 2) * nbc;
  static_assert(colA == 16 && rowA % 2 == 0 && colB % 2 == 0);

  const bfp16ebs8 __aie_dm_resource_a *__restrict pA =
      (const bfp16ebs8 __aie_dm_resource_a *)pA_in;
  const bfp16ebs8 __aie_dm_resource_b *__restrict pB =
      (const bfp16ebs8 __aie_dm_resource_b *)pB_in;
  T_out __aie_dm_resource_c *__restrict pC = (T_out __aie_dm_resource_c *)pC_in;

  using AStream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, L, aie_dm_resource::a>;
  using BStream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, L, aie_dm_resource::b>;
  using MMUL = aie::mmul<8, 8, 8, bfp16ebs8>;
  using Acc = aie::accum<accfloat, L>;

  // Block (br, bc) owns C at row-block 2br, 2br+1 and column-block 2bc, 2bc+1.
  T_out __aie_dm_resource_c *__restrict p1 = pC;
  T_out __aie_dm_resource_c *__restrict p2 = pC + colB * L;
  aie::vector<T_out, L> c0 = aie::load_v<L>(p1);
  aie::vector<T_out, L> c1 = aie::load_v<L>(p1 + L);
  aie::vector<T_out, L> c2 = aie::load_v<L>(p2);
  aie::vector<T_out, L> c3 = aie::load_v<L>(p2 + L);

  int br = 0, bc = 0;
  AIE_LOOP_GPR_REALLOC
  MM_POSTPIPE
  for (int blk = 0; blk < nblk; blk++) {
    AStream a_stream(pA + br * band_bytes);
    BStream b_stream(pB + bc * band_bytes);

    MMUL acc0((Acc(c0)));
    MMUL acc1((Acc(c1)));
    MMUL acc2((Acc(c2)));
    MMUL acc3((Acc(c3)));

    auto kstep = [&]<bool BFILL>() __attribute__((always_inline)) {
      aie::block_vector<bfp16ebs8, L> A0, A1, B0, B1;
      if constexpr (BFILL) {
        B0 = b_stream.pop();
        B1 = b_stream.pop();
        A0 = a_stream.pop();
        A1 = a_stream.pop();
      } else {
        A0 = a_stream.pop();
        A1 = a_stream.pop();
        B0 = b_stream.pop();
        B1 = b_stream.pop();
      }
      acc0.mac(A0, aie::op_transpose(B0));
      acc1.mac(A0, aie::op_transpose(B1));
      acc2.mac(A1, aie::op_transpose(B0));
      acc3.mac(A1, aie::op_transpose(B1));
    };
    kstep.template operator()<true>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<true>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();

    // Next block's C position. The last iteration prefetches one block past
    // the stripe: read only, inside the core's data memory.
    const bool wrap = (bc == nbc - 1);
    T_out __aie_dm_resource_c *__restrict n1 = p1 + 2 * L + (wrap ? colB * L : 0);
    T_out __aie_dm_resource_c *__restrict n2 = n1 + colB * L;
    c0 = aie::load_v<L>(n1);
    c1 = aie::load_v<L>(n1 + L);
    c2 = aie::load_v<L>(n2);
    c3 = aie::load_v<L>(n2 + L);

    aie::store_v(p1, acc0.template to_vector<T_out>());
    aie::store_v(p1 + L, acc1.template to_vector<T_out>());
    aie::store_v(p2, acc2.template to_vector<T_out>());
    aie::store_v(p2 + L, acc3.template to_vector<T_out>());

    p1 = n1;
    p2 = n2;
    bc = wrap ? 0 : bc + 1;
    br += wrap ? 1 : 0;
  }
}

// ---- MM_ACC_BFP: C accumulated and stored as bfp16 (config2 of mlir-aie's
// gemm_asymmetric_tile_buffering, Wang et al. arXiv:2511.16041). One call
// handles a 32-row stripe of the core's C tile against one 128-K B tile:
// flat post-RA-pipelined loop over the stripe's 2x2 blocks, next block's
// partial sums prefetched as bfp16 block vectors. C stripe layout is linear
// in block order: for (row-pair, col-pair): (2br,2bc) (2br,2bc+1) (2br+1,2bc)
// (2br+1,2bc+1), 72 bytes each.
template <unsigned rowA, unsigned colA, unsigned colB>
void matmul_2x2_bfp16_accbfp(const bfp16ebs8 *__restrict pA_in,
                             const bfp16ebs8 *__restrict pB_in,
                             bfp16ebs8 *__restrict pC_in) {
  constexpr unsigned L = 64;
  constexpr int blk_bytes = 72;
  constexpr int band_bytes = 2 * colA * blk_bytes;
  constexpr int nbc = colB / 2;
  constexpr int nblk = (rowA / 2) * nbc;
  static_assert(colA == 16 && rowA % 2 == 0 && colB % 2 == 0);

  const bfp16ebs8 __aie_dm_resource_a *__restrict pA =
      (const bfp16ebs8 __aie_dm_resource_a *)pA_in;
  const bfp16ebs8 __aie_dm_resource_b *__restrict pB =
      (const bfp16ebs8 __aie_dm_resource_b *)pB_in;
  bfp16ebs8 __aie_dm_resource_c *__restrict pC =
      (bfp16ebs8 __aie_dm_resource_c *)pC_in;

  using AStream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, L, aie_dm_resource::a>;
  using BStream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, L, aie_dm_resource::b>;
  using CInStream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, L, aie_dm_resource::c>;
  using COutStream = aie::block_vector_output_buffer_stream<bfp16ebs8, L, aie_dm_resource::c>;
  using MMUL = aie::mmul<8, 8, 8, bfp16ebs8>;

  CInStream cin(pC);
  COutStream cout(pC);
  aie::block_vector<bfp16ebs8, L> c0 = cin.pop();
  aie::block_vector<bfp16ebs8, L> c1 = cin.pop();
  aie::block_vector<bfp16ebs8, L> c2 = cin.pop();
  aie::block_vector<bfp16ebs8, L> c3 = cin.pop();

  int br = 0, bc = 0;
  AIE_LOOP_GPR_REALLOC
  MM_POSTPIPE
  for (int blk = 0; blk < nblk; blk++) {
    AStream a_stream(pA + br * band_bytes);
    BStream b_stream(pB + bc * band_bytes);

    MMUL acc0((aie::accum<accfloat, L>(c0)));
    MMUL acc1((aie::accum<accfloat, L>(c1)));
    MMUL acc2((aie::accum<accfloat, L>(c2)));
    MMUL acc3((aie::accum<accfloat, L>(c3)));

    auto kstep = [&]<bool BFILL>() __attribute__((always_inline)) {
      aie::block_vector<bfp16ebs8, L> A0, A1, B0, B1;
      if constexpr (BFILL) {
        B0 = b_stream.pop();
        B1 = b_stream.pop();
        A0 = a_stream.pop();
        A1 = a_stream.pop();
      } else {
        A0 = a_stream.pop();
        A1 = a_stream.pop();
        B0 = b_stream.pop();
        B1 = b_stream.pop();
      }
      acc0.mac(A0, aie::op_transpose(B0));
      acc1.mac(A0, aie::op_transpose(B1));
      acc2.mac(A1, aie::op_transpose(B0));
      acc3.mac(A1, aie::op_transpose(B1));
    };
    kstep.template operator()<true>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<true>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();
    kstep.template operator()<false>();

    // Prefetch the next block (the last iteration reads 288 bytes past the
    // stripe: read only, inside the core's data memory).
    c0 = cin.pop();
    c1 = cin.pop();
    c2 = cin.pop();
    c3 = cin.pop();

    cout.push(acc0.template to_vector<bfp16ebs8>());
    cout.push(acc1.template to_vector<bfp16ebs8>());
    cout.push(acc2.template to_vector<bfp16ebs8>());
    cout.push(acc3.template to_vector<bfp16ebs8>());

    bc = (bc == nbc - 1) ? 0 : bc + 1;
    br += (bc == 0) ? 1 : 0;
  }
}

constexpr aie::rounding_mode round_mode_odd = aie::rounding_mode::conv_odd;
template <typename T_out, int TileM, int TileK, int TileN>
void matmul_vectorized_different_datatypes(bfp16ebs8 *__restrict pA,
  bfp16ebs8 *__restrict pB,
  T_out *__restrict pC) {

constexpr int r = 8;
constexpr int s = 8;
constexpr int t = 8;

constexpr int m = TileM;
constexpr int k = TileK;
constexpr int n = TileN;

static_assert(m % (2 * r) == 0);
static_assert(k % s == 0);
static_assert(n % (2 * t) == 0);
::aie::set_rounding(round_mode_odd);
#if MM_PIPE == 3
matmul_2x2_bfp16_flat_pipe<m / r, k / s, n / t, T_out>(pA, pB, pC);
#elif MM_PIPE == 2
matmul_vectorized_1x2_bfp16_bfp16_pipe<m / r, k / s, n / t, r, s, t, T_out>(pA, pB, pC);
#elif MM_PIPE == 1
matmul_vectorized_2x2_bfp16_bfp16_pipe<m / r, k / s, n / t, r, s, t, T_out>(pA, pB, pC);
#else
matmul_vectorized_2x2_bfp16_bfp16<m / r, k / s, n / t, r, s, t, T_out>(pA, pB, pC);
#endif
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



void matmul_bf16_f32(bfp16ebs8 *__restrict a_in, bfp16ebs8 *__restrict b_in, bfloat16 *__restrict c_out, int offset) {
#if MM_NOOP
  return;  // data-movement-only timing: every lock handshake stays, no math
#endif
#if MM_ACC_BFP
  // c_out is the core's bfp16 C tile (declared as bf16 words by the design);
  // offset selects the 32-row stripe.
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  matmul_2x2_bfp16_accbfp<4, DIM_K / 8, DIM_N / 8>(
      a_in, b_in,
      reinterpret_cast<bfp16ebs8 *>(c_out) + offset * (32 * DIM_N / 8 * 9));
  return;
#endif
  bfloat16 *__restrict c_out_temp = c_out + offset*32*DIM_N;
  matmul_vectorized_different_datatypes<bfloat16, 32, DIM_K, DIM_N>(a_in, b_in, c_out_temp);     
                          
}
#if MM_ENABLE_INIT
void matmul_bf16_f32_init(bfp16ebs8 *__restrict a_in,
                         bfp16ebs8 *__restrict b_in,
                         bfloat16 *__restrict c_out, int offset) {
#if MM_NOOP
  return;
#endif
  ::aie::set_rounding(round_mode_odd);
  matmul_vectorized_2x2_bfp16_bfp16<4, DIM_K / 8, DIM_N / 8,
      8, 8, 8, bfloat16, true>(a_in, b_in, c_out + offset * 32 * DIM_N);
}
#endif

// Compress the finished bf16 C tile to bfp16 in place: each 64-value chunk
// (one 8x8 block, eight N values per shared exponent) becomes 72 bytes.
// Source and destination alias on purpose; ascending traversal reads 128
// bytes before writing 72, so no unread input is overwritten.
void pack_c_bfp16(bfloat16 *c) {
  constexpr unsigned lanes = 64;
  static_assert(DIM_M * DIM_N % lanes == 0);
  static_assert(aie::block_vector<bfp16ebs8, lanes>::memory_bytes() == 72);
  aie::block_vector_output_buffer_stream<bfp16ebs8, lanes> packed(
      reinterpret_cast<bfp16ebs8 *>(c));
  for (unsigned block = 0; block < DIM_M * DIM_N / lanes; ++block) {
    aie::accum<accfloat, lanes> values(aie::load_v<lanes>(c + block * lanes));
    packed.push(values.to_vector<bfp16ebs8>());
  }
}

void zero_m_float(
    bfloat16 *restrict c
  ) {
#if MM_ACC_BFP
      const aie::accum<accfloat, 64> acc = aie::zeros<accfloat, 64>();
      aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out_stream(
          reinterpret_cast<bfp16ebs8 *>(c));
      for (int i = 0; i < DIM_M * DIM_N / 64; i++)
        out_stream.push(acc.template to_vector<bfp16ebs8>());
      return;
#endif
      zero_vectorized<bfloat16, DIM_M*DIM_N>(c);
  }
}
