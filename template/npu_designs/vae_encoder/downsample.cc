//===- passThrough.cc -------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2022, Advanced Micro Devices, Inc.
// Modified for VigenFlow. See THIRD_PARTY_NOTICES.md.
//===----------------------------------------------------------------------===//

// The core of the three stride-2 convolutions (downsample_128, _256 and _512).
//
// A core computes two halves of ROWS output pixels each, for 128 output channels. The raw window
// holds 4 * ROWS + 1 input pixels of 64 channels: output pixel i reads input pixels 2i, 2i+1, 2i+2.
// The host already added the zero column and row that the convolution pads on the right and bottom.
//
//   ROWS            32 or 16
//   VGF_PACK_BFP    im2row writes BFP16. Otherwise it writes BF16, and matmul converts it.

#define NOCPP

#include <stdint.h>
#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

constexpr int K = 64;   // input channels in one tile
constexpr int N = 128;  // output channels in one tile
constexpr int BLOCK = 64;  // values in an 8 x 8 block
static_assert(ROWS % 16 == 0);

#ifdef VGF_PACK_BFP
using packed_t = bfp16ebs8;
#else
using packed_t = bfloat16;
#endif

// Eight output pixels x 64 channels become eight 8 x 8 blocks, one per eight channels.
// Emits block 0 first, so that few vectors are live at a time.
template <typename Emit>
static inline __attribute__((always_inline)) void pack_eight_pixels(const bfloat16 *__restrict src, Emit emit) {
  auto pixel = [&](int i) { return aie::load_v<K>(src + 2 * i * K); };  // stride 2
  auto [c0, c1] = aie::interleave_zip(pixel(0), pixel(1), 8);
  auto [c2, c3] = aie::interleave_zip(pixel(2), pixel(3), 8);
  auto [c4, c5] = aie::interleave_zip(pixel(4), pixel(5), 8);
  auto [c6, c7] = aie::interleave_zip(pixel(6), pixel(7), 8);

  auto [c00, c01] = aie::interleave_zip(c0, c2, 16);
  auto [c02, c03] = aie::interleave_zip(c1, c3, 16);
  auto [c04, c05] = aie::interleave_zip(c4, c6, 16);
  auto [c06, c07] = aie::interleave_zip(c5, c7, 16);

  auto [b0, b1] = aie::interleave_zip(c00, c04, 32);
  emit(b0);
  emit(b1);
  auto [b2, b3] = aie::interleave_zip(c01, c05, 32);
  emit(b2);
  emit(b3);
  auto [b4, b5] = aie::interleave_zip(c02, c06, 32);
  emit(b4);
  emit(b5);
  auto [b6, b7] = aie::interleave_zip(c03, c07, 32);
  emit(b6);
  emit(b7);
}

extern "C" {

// Seed the 8 x 8 blocked output tile with the bias of this core's 128 channels.
void init_c_with_bias(bfloat16 *__restrict c, const bfloat16 *__restrict bias_all, int panel) {
  const bfloat16 *__restrict bias = bias_all + panel * N;
  for (int row_tile = 0; row_tile < 2 * ROWS / 8; ++row_tile) {
    AIE_LOOP_UNROLL_FULL
    for (int n_tile = 0; n_tile < N / 8; ++n_tile) {
      auto b8 = aie::load_v<8>(bias + n_tile * 8);
      auto b16 = aie::concat(b8, b8);
      auto b32 = aie::concat(b16, b16);
      aie::store_v(c, aie::concat(b32, b32));
      c += BLOCK;
    }
  }
}

// Copy the input pixels under kernel column `tap` for one half of the output pixels.
void im2row_stride2(const bfloat16 *raw, packed_t *out, int tap, int half) {
  const bfloat16 *src = raw + (tap + 2 * half * ROWS) * K;
#ifdef VGF_PACK_BFP
  // Blocks of two rows of blocks alternate, the order in which matmul reads them.
  ::aie::set_rounding(aie::rounding_mode::conv_odd);
  aie::block_vector_output_buffer_stream<bfp16ebs8, BLOCK> stream(out);
  for (int b = 0; b < ROWS / 8; ++b) {
    pack_eight_pixels(src, [&](auto block) __attribute__((always_inline)) {
      stream.push(aie::accum<accfloat, BLOCK>(block).template to_vector<bfp16ebs8>());
      stream.seek(1);
    });
    stream.seek((b & 1) == 0 ? -15 : -1);
    src += 2 * 8 * K;
  }
#else
  AIE_LOOP_UNROLL_FULL
  for (int b = 0; b < ROWS / 8; ++b) {
    pack_eight_pixels(src, [&](auto block) __attribute__((always_inline)) {
      aie::store_v(out, block);
      out += BLOCK;
    });
    src += 2 * 8 * K;
  }
#endif
}

// C += A x B for one half: [ROWS, 64] x [64, 128]. A and B are BFP16 blocks, C is BF16.
void matmul_half(const packed_t *__restrict a, const bfp16ebs8 *__restrict b, bfloat16 *__restrict c, int half) {
  constexpr unsigned row_blocks = ROWS / 8, k_blocks = K / 8, n_blocks = N / 8;
  ::aie::set_rounding(aie::rounding_mode::conv_odd);
  c += half * ROWS * N;

#ifdef VGF_PACK_BFP
  const bfp16ebs8 *a_blocks = a;
#else
  // sizeof(bfp16ebs8) is 1 with Peano, but a block takes 9 bytes, so the size is in bytes.
  alignas(aie::vector_decl_align) uint8_t a_bytes[row_blocks * k_blocks * BLOCK / 8 * 9];
  bfp16ebs8 *a_blocks = reinterpret_cast<bfp16ebs8 *>(a_bytes);
  aie::block_vector_output_buffer_stream<bfp16ebs8, BLOCK> a_out(a_blocks);
  for (unsigned z = 0; z < row_blocks; z += 2)
    for (unsigned i = 0; i < k_blocks; ++i)
      for (unsigned inner = 0; inner < 2; ++inner) {
        aie::accum<accfloat, BLOCK> block(aie::load_v<BLOCK>(a + ((z + inner) * k_blocks + i) * BLOCK));
        a_out.push(block.template to_vector<bfp16ebs8>());
      }
#endif

  for (unsigned z = 0; z < row_blocks; z += 2) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, BLOCK> b_in(b);
    for (unsigned j = 0; j < n_blocks; j += 2) {
      bfloat16 *__restrict c0 = c + (z * n_blocks + j) * BLOCK;
      bfloat16 *__restrict c1 = c + ((z + 1) * n_blocks + j) * BLOCK;
      aie::block_vector_input_buffer_stream<bfp16ebs8, BLOCK> a_in(a_blocks);
      a_in.seek(z * k_blocks);

      aie::accum<accfloat, BLOCK> acc00(aie::load_v<BLOCK>(c0));
      aie::accum<accfloat, BLOCK> acc01(aie::load_v<BLOCK>(c0 + BLOCK));
      aie::accum<accfloat, BLOCK> acc10(aie::load_v<BLOCK>(c1));
      aie::accum<accfloat, BLOCK> acc11(aie::load_v<BLOCK>(c1 + BLOCK));
      AIE_LOOP_UNROLL_FULL
      for (unsigned i = 0; i < k_blocks; ++i) {
        const aie::block_vector<bfp16ebs8, BLOCK> a0 = a_in.pop(), a1 = a_in.pop();
        const aie::block_vector<bfp16ebs8, BLOCK> b0 = b_in.pop(), b1 = b_in.pop();
        acc00 = mac_8x8_8x8T(a0, b0, acc00);
        acc01 = mac_8x8_8x8T(a0, b1, acc01);
        acc10 = mac_8x8_8x8T(a1, b0, acc10);
        acc11 = mac_8x8_8x8T(a1, b1, acc11);
      }
      aie::store_v(c0, acc00.template to_vector<bfloat16>());
      aie::store_v(c0 + BLOCK, acc01.template to_vector<bfloat16>());
      aie::store_v(c1, acc10.template to_vector<bfloat16>());
      aie::store_v(c1 + BLOCK, acc11.template to_vector<bfloat16>());
    }
  }
}
}
