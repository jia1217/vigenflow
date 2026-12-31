#ifndef IM2ROW_BLOCKA_H
#define IM2ROW_BLOCKA_H

// The core owns a [66, 64] raw A window: 64 output pixels along W plus one
// halo pixel on each side, for one 64-channel chunk (exactly one GEMM k-tile).
// Each invocation writes one [32, 64] packed tile - half the output pixels for
// one W tap - so a single B tile can be matmul'd against both halves before it
// is released.  That is the whole point of the 64-row block: B is streamed
// once per 64 output pixels instead of once per 32.
constexpr int k_tile = 64;
constexpr int m_tile = 32;   // output pixels per packed tile (half of 64)
constexpr int packed_tile_size = m_tile * k_tile;
constexpr int raw_w = 66;    // 64 + 2 halo pixels along W
constexpr int m_block = 8;             // output pixels per packed block
constexpr int m_blocks = m_tile / m_block;
constexpr int block_size = m_block * k_tile;

// A packed block holds 8 output pixels x 64 channels as [k_tile/8][8 m][8 k]:
// element (m, k) of the block sits at (k >> 3) * k_tile + (m & 7) * 8 + (k & 7).
// So packed vector j is row0[8j:8j+8] || row1[8j:8j+8] || ... || row7[8j:8j+8],
// which is what three interleave stages over the eight raw rows produce - zip
// by 8 pairs the rows, by 16 groups them in fours, by 32 in eights - and they
// come out in j order.  One block is then 8 loads and 8 full-width stores
// instead of 64 eight-element stores.
template <typename T>
static inline void pack_block_8x8(T *__restrict blk,
                                  aie::vector<T, k_tile> v0,
                                  aie::vector<T, k_tile> v1,
                                  aie::vector<T, k_tile> v2,
                                  aie::vector<T, k_tile> v3,
                                  aie::vector<T, k_tile> v4,
                                  aie::vector<T, k_tile> v5,
                                  aie::vector<T, k_tile> v6,
                                  aie::vector<T, k_tile> v7) {
  auto [c0, c1] = aie::interleave_zip(v0, v1, 8);
  auto [c2, c3] = aie::interleave_zip(v2, v3, 8);
  auto [c4, c5] = aie::interleave_zip(v4, v5, 8);
  auto [c6, c7] = aie::interleave_zip(v6, v7, 8);

  auto [c00, c01] = aie::interleave_zip(c0, c2, 16);
  auto [c02, c03] = aie::interleave_zip(c1, c3, 16);
  auto [c04, c05] = aie::interleave_zip(c4, c6, 16);
  auto [c06, c07] = aie::interleave_zip(c5, c7, 16);

  auto [c000, c001] = aie::interleave_zip(c00, c04, 32);
  auto [c002, c003] = aie::interleave_zip(c01, c05, 32);
  auto [c004, c005] = aie::interleave_zip(c02, c06, 32);
  auto [c006, c007] = aie::interleave_zip(c03, c07, 32);

  aie::store_v(blk + 0 * k_tile, c000);
  aie::store_v(blk + 1 * k_tile, c001);
  aie::store_v(blk + 2 * k_tile, c002);
  aie::store_v(blk + 3 * k_tile, c003);
  aie::store_v(blk + 4 * k_tile, c004);
  aie::store_v(blk + 5 * k_tile, c005);
  aie::store_v(blk + 6 * k_tile, c006);
  aie::store_v(blk + 7 * k_tile, c007);
}

// N is the raw window's channel pitch, which equals k_tile here: one raw row
// is exactly one packed row, so each row is loaded once and stored once.
template <int N, typename T>
static inline void pack_block_from_rows(T *__restrict blk, T *__restrict src) {
  pack_block_8x8(blk, aie::load_v<k_tile>(src + 0 * N),
                 aie::load_v<k_tile>(src + 1 * N),
                 aie::load_v<k_tile>(src + 2 * N),
                 aie::load_v<k_tile>(src + 3 * N),
                 aie::load_v<k_tile>(src + 4 * N),
                 aie::load_v<k_tile>(src + 5 * N),
                 aie::load_v<k_tile>(src + 6 * N),
                 aie::load_v<k_tile>(src + 7 * N));
}

template <typename T_in, typename T_out, int N>
static inline void copy_32_rows(T_in *__restrict a, T_out *__restrict out,
                                int input_row_offset) {
  T_in *__restrict pA = a + input_row_offset * N;
  AIE_LOOP_UNROLL_FULL
  for (int b = 0; b < m_blocks; ++b) {
    pack_block_from_rows<N>(out + b * block_size, pA);
    pA += m_block * N;
  }
}

// half 0 -> output pixels 0..31, half 1 -> output pixels 32..63.
// Raw index for output pixel i at W tap `panel` is (panel - 1) + half*32 + i
// on the leftmost width block, and panel + half*32 + i everywhere else.

template <typename T_in, typename T_out, int N>
void passthrough_left_block(T_in *a, T_out *out, int panel, int half) {
  event0();
  const int base = panel - 1 + half * m_tile;
  if (base >= 0) {
    copy_32_rows<T_in, T_out, N>(a, out, base);
    return;
  }

  // Only (half 0, panel 0) reaches W = -1, and only for its first pixel.  The
  // zero is folded into the first block's row 0 so `a` is never read before
  // its start; every later row shifts down by one and the tail blocks pack
  // normally from raw row 7 onwards.
  const aie::vector<T_out, k_tile> zeros = aie::zeros<T_out, k_tile>();
  pack_block_8x8(out, zeros, aie::load_v<k_tile>(a + 0 * N),
                 aie::load_v<k_tile>(a + 1 * N),
                 aie::load_v<k_tile>(a + 2 * N),
                 aie::load_v<k_tile>(a + 3 * N),
                 aie::load_v<k_tile>(a + 4 * N),
                 aie::load_v<k_tile>(a + 5 * N),
                 aie::load_v<k_tile>(a + 6 * N));

  T_in *__restrict pA = a + (m_block - 1) * N;
  AIE_LOOP_UNROLL_FULL
  for (int b = 1; b < m_blocks; ++b) {
    pack_block_from_rows<N>(out + b * block_size, pA);
    pA += m_block * N;
  }
}

template <typename T_in, typename T_out, int N>
void passthrough_right_block(T_in *a, T_out *out, int panel, int half) {
  event0();
  const int base = panel + half * m_tile;
  if (half == 0 || panel < 2) {
    copy_32_rows<T_in, T_out, N>(a, out, base);
    return;
  }

  // (half 1, panel 2) is the one tap that would read W = image_width; the
  // shim fetched a junk pixel there, so the last block takes zeros for its
  // final row and that raw row is never loaded.
  T_in *__restrict pA = a + base * N;
  AIE_LOOP_UNROLL_FULL
  for (int b = 0; b < m_blocks - 1; ++b) {
    pack_block_from_rows<N>(out + b * block_size, pA);
    pA += m_block * N;
  }
  const aie::vector<T_out, k_tile> zeros = aie::zeros<T_out, k_tile>();
  pack_block_8x8(out + (m_blocks - 1) * block_size,
                 aie::load_v<k_tile>(pA + 0 * N),
                 aie::load_v<k_tile>(pA + 1 * N),
                 aie::load_v<k_tile>(pA + 2 * N),
                 aie::load_v<k_tile>(pA + 3 * N),
                 aie::load_v<k_tile>(pA + 4 * N),
                 aie::load_v<k_tile>(pA + 5 * N),
                 aie::load_v<k_tile>(pA + 6 * N), zeros);
}

template <typename T_in, typename T_out, int N>
void passthrough_middle_block(T_in *a, T_out *out, int panel, int half) {
  event0();
  copy_32_rows<T_in, T_out, N>(a, out, panel + half * m_tile);
}

#endif
