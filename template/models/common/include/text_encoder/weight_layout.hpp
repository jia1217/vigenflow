#pragma once
// Reading the Qwen3 weights. The *_BFP_npu.bin files hold the layout the GEMM reads. The four
// layers whose N is padded to a multiple of 1024 may also come as plain *_BFP.bin files, which
// are converted here. Both give the same bytes.
#include <cassert>
#include <cstring>
#include <exception>
#include <vector>
#include "ops/bfp16.hpp"
#include "ops/weight_files.hpp"

// Pack shuffled B so each AIE column's weights are one contiguous range.
// A v8bfp16ebs8 element is 9 bytes: one shared exponent + eight mantissas.
inline std::vector<uint8_t> pack_b_weights_by_aie_column(
    const std::vector<uint8_t>& weights, size_t K, size_t N,
    size_t tile_k = 64, size_t tile_n = 128, size_t aie_cols = 8) {
    constexpr size_t bfp_values_per_block = 8;
    constexpr size_t bfp_block_bytes = 9;

    if (tile_k == 0 || tile_n == 0 || aie_cols == 0 ||
        K % tile_k != 0 || tile_k % bfp_values_per_block != 0 ||
        N % (tile_n * aie_cols) != 0) {
        throw std::invalid_argument("Unsupported B weight dimensions");
    }

    const size_t k_blocks = K / bfp_values_per_block;
    const size_t k_blocks_per_tile = tile_k / bfp_values_per_block;
    const size_t expected_bytes = N * k_blocks * bfp_block_bytes;
    if (weights.size() != expected_bytes) {
        throw std::invalid_argument("Unexpected BFP16 weight-buffer size");
    }

    const size_t n_groups = N / (tile_n * aie_cols);
    const size_t k_tiles = K / tile_k;
    const size_t blocks_per_col = N * k_blocks / aie_cols;
    const size_t bytes_per_k_tile = k_blocks_per_tile * bfp_block_bytes;
    std::vector<uint8_t> packed(weights.size());

    for (size_t col = 0; col < aie_cols; ++col) {
        size_t dst_block = col * blocks_per_col;
        for (size_t n_group = 0; n_group < n_groups; ++n_group) {
            for (size_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                for (size_t n = 0; n < tile_n; ++n) {
                    const size_t src_block =
                        col * tile_n * k_blocks +
                        n_group * aie_cols * tile_n * k_blocks +
                        k_tile * k_blocks_per_tile + n * k_blocks;
                    std::copy_n(weights.data() + src_block * bfp_block_bytes,
                                bytes_per_k_tile,
                                packed.data() + dst_block * bfp_block_bytes);
                    dst_block += k_blocks_per_tile;
                }
            }
        }
        assert(dst_block == (col + 1) * blocks_per_col);
    }
    return packed;
}

inline std::vector<uint8_t> shuffleMatrixForBfp16ebs8(
    size_t matrixWidth, size_t matrixHeight, size_t tileWidth,
    size_t tileHeight, std::vector<uint8_t> bfpMatrix, bool unshuffle = false) {
    assert(matrixWidth % tileWidth == 0);
    assert(matrixHeight % tileHeight == 0);
    assert(tileWidth % 64 == 0);
    assert(tileHeight % 8 == 0);
    assert(bfpMatrix.size() == (size_t)matrixWidth * matrixHeight * 1.125);
    // Subtiles are 16 rows of one 9-byte block (8 values + exponent). Each block row is
    // copied whole: tile widths are multiples of 9 bytes, so a block never crosses an
    // output tile row (same bytes as the former per-byte loop, about 4x faster).
    const size_t W = matrixWidth * 9 / 8, TW = tileWidth * 9 / 8;
    constexpr size_t SW = 9, SH = 16;
    std::vector<uint8_t> res(W * matrixHeight);
    for (size_t ty = 0; ty < matrixHeight; ty += tileHeight)
        for (size_t tx = 0; tx < W; tx += TW) {
            size_t count = 0;
            for (size_t sy = 0; sy < tileHeight; sy += SH)
                for (size_t sx = 0; sx < TW; sx += SW)
                    for (size_t i = 0; i < SH; ++i, count += SW) {
                        const size_t in = (ty + sy + i) * W + tx + sx;
                        const size_t out = (ty + count / TW) * W + tx + count % TW;
                        if (!unshuffle) std::memcpy(&res[out], &bfpMatrix[in], SW);
                        else std::memcpy(&res[in], &bfpMatrix[out], SW);
                    }
        }
    return res;
}

// convert_weights writes shuffled BFP for N not divisible by 1024. The
// mm_nk512 program needs N padded to a multiple of 1024 and column-packed.
inline void load_shuffled_bfp_pad_and_pack(const std::filesystem::path& path,
                                           uint8_t* dst, int K, int N,
                                           int N_pad) {
    std::vector<uint8_t> shuffled(bfp_bytes(static_cast<size_t>(K) * N));
    read_file(path, shuffled.data(), shuffled.size());
    std::vector<uint8_t> raw =
        shuffleMatrixForBfp16ebs8(K, N, 64, N, shuffled, true);
    std::vector<uint8_t> padded(bfp_bytes(static_cast<size_t>(K) * N_pad), 0);
    std::memcpy(padded.data(), raw.data(), raw.size());
    std::vector<uint8_t> reshuffled =
        shuffleMatrixForBfp16ebs8(K, N_pad, 64, N_pad, padded);
    std::vector<uint8_t> packed =
        pack_b_weights_by_aie_column(reshuffled, K, N_pad);
    std::memcpy(dst, packed.data(), packed.size());
}

// One weight file into its buffer: a plain read (n_pad 0) or load_shuffled_bfp_pad_and_pack.
struct BfpWeightFill { std::filesystem::path path; uint8_t* dst; size_t bytes; int k, n, n_pad; };

// All of them in parallel (each writes its own buffer, so the bytes are as a serial load's).
inline void fill_bfp_weights(const std::vector<BfpWeightFill>& fills) {
    std::exception_ptr error;
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t f = 0; f < fills.size(); ++f) {
        try {
            const auto& w = fills[f];
            if (w.n_pad) load_shuffled_bfp_pad_and_pack(w.path, w.dst, w.k, w.n, w.n_pad);
            else read_file(w.path, w.dst, w.bytes);
        } catch (...) {
            #pragma omp critical
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}
