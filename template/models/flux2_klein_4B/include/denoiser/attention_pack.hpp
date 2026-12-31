#pragma once
// The inputs of the attention: RMSNorm and rotary embedding of Q and K, and the packed BFP16
// buffers. K and V alternate in blocks of 64 rows in one buffer.
#include <cassert>
#include <cmath>
#include "denoiser/atb_layout.hpp"
#include "ops/bfp16.hpp"

using namespace atb;

// inv_rms for one head, fp32 throughout (no intermediate bf16 rounding).
inline float rms_inv_scale_f32(const dtype_in* in, int cols) {
    __m512 acc_lo = _mm512_setzero_ps();
    __m512 acc_hi = _mm512_setzero_ps();

    int i = 0;
    for (; i + 32 <= cols; i += 32) {
        const __m512 lo = bf16_load16_to_f32(in + i);
        const __m512 hi = bf16_load16_to_f32(in + i + 16);
        acc_lo = _mm512_fmadd_ps(lo, lo, acc_lo);
        acc_hi = _mm512_fmadd_ps(hi, hi, acc_hi);
    }
    for (; i + 16 <= cols; i += 16) {
        const __m512 v = bf16_load16_to_f32(in + i);
        acc_lo = _mm512_fmadd_ps(v, v, acc_lo);
    }

    float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(acc_lo, acc_hi));
    for (; i < cols; ++i) {
        const float v = static_cast<float>(in[i]);
        sum_sq += v * v;
    }
    return 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + 1e-6f);
}

inline void qk_rmsnorm_rope_row(
    const dtype_in* q_src,
    const dtype_in* k_src,
    const dtype_in* q_gamma,
    const dtype_in* k_gamma,
    const float* c_row,
    const float* s_row,
    int H,
    int D,
    uint8_t* q_bfp,
    uint8_t* kv_bfp,
    size_t row,
    size_t rows)
{
    assert(D % 16 == 0 && rows % 64 == 0);
    const size_t tile_bytes = static_cast<size_t>(D) / 8 * 9;
    const size_t row_bytes = static_cast<size_t>(H) * tile_bytes;
    for (int h = 0; h < H; ++h) {
        const size_t head_offset = static_cast<size_t>(h) * D;
        uint8_t* q_packed = q_bfp + h * tile_bytes
            + (row % 16) * 9 + (row / 16) * 16 * row_bytes;
        uint8_t* k_packed = kv_bfp
            + (static_cast<size_t>(h) * 2 * (rows / 64) + 2 * (row / 64)) * 64 * tile_bytes
            + (row % 16) * 9 + ((row % 64) / 16) * 16 * tile_bytes;
        const __m512 q_inv =
            _mm512_set1_ps(rms_inv_scale_f32(q_src + head_offset, D));
        const __m512 k_inv =
            _mm512_set1_ps(rms_inv_scale_f32(k_src + head_offset, D));

        for (int d = 0; d + 16 <= D; d += 16) {
            const __m512 q = _mm512_mul_ps(
                _mm512_mul_ps(bf16_load16_to_f32(q_src + head_offset + d), q_inv),
                bf16_load16_to_f32(q_gamma + d));
            const __m512 k = _mm512_mul_ps(
                _mm512_mul_ps(bf16_load16_to_f32(k_src + head_offset + d), k_inv),
                bf16_load16_to_f32(k_gamma + d));

            const __m512 c = _mm512_loadu_ps(c_row + d);
            const __m512 s = _mm512_loadu_ps(s_row + d);

            const __m512 q_rotated = _mm512_fmadd_ps(
                _mm512_permute_ps(q, 0b11110101),
                s,
                _mm512_mul_ps(_mm512_permute_ps(q, 0b10100000), c));
            const __m512 k_rotated = _mm512_fmadd_ps(
                _mm512_permute_ps(k, 0b11110101),
                s,
                _mm512_mul_ps(_mm512_permute_ps(k, 0b10100000), c));

            // Preserve the native BF16 rounding, including subnormal handling,
            // before packing. Only a 16-value temporary is needed.
            alignas(64) dtype_out rounded[16];
            const size_t b = static_cast<size_t>(d) / 8;
            f32_store16_to_bf16_rne(rounded, q_rotated);
            bfp16ebs8_store2(bf16_load16_to_f32(rounded),
                q_packed + b * row_bytes, q_packed + (b + 1) * row_bytes);
            f32_store16_to_bf16_rne(rounded, k_rotated);
            bfp16ebs8_store2(bf16_load16_to_f32(rounded),
                k_packed + b * tile_bytes, k_packed + (b + 1) * tile_bytes);
        }
    }
}

inline __m512 c_bfp16_row16_as_bf16_f32(const uint8_t* row8, const uint8_t* row8_hi,
                                        const float* scale) {
    const __m256 lo = load_bfp_row8_f32(row8, scale);
    const __m256 hi = load_bfp_row8_f32(row8_hi, scale);
    const __m512 wide = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
    const __m256i bits = (__m256i)_mm512_cvtneps_pbh(wide);
    const __m512i expanded = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16);
    return _mm512_castsi512_ps(expanded);
}

// One packed matrix. M is the packed-C row count, D the head width. Column
// groups of 16 stay inside a tn=96 tile, and each 8-row group is one acc_bfp
// block, so the 16 channels of those 8 rows are 144 contiguous bytes.
// row_base is the concatenated attention row where this stream starts. It is
// 0 for the single block and for double-block text; double-block image starts
// at 512. The packed rows themselves always start at 0.
inline void pack_v_attn_from_c_bfp16(
    const uint8_t* packed, size_t M,
    uint8_t* kv_bfp,
    int rows, int H, int D, size_t capacity,
    size_t row_base)
{
    constexpr size_t tm = 192;
    constexpr size_t tn = 96;
    constexpr size_t block_rows = 64;
    if (row_base % block_rows)
        throw std::invalid_argument("V pack row_base must be a multiple of 64");
    const size_t tile_bytes = static_cast<size_t>(D) / 8 * 9;
    const size_t block_bytes = block_rows * tile_bytes;
    const size_t local = static_cast<size_t>(rows);
    const size_t pair0 = row_base / block_rows;
    const size_t pair1 = (row_base + local + block_rows - 1) / block_rows;
    const size_t pairs = pair1 - pair0;
    const size_t num_blocks = 2 * (capacity / block_rows);
    const int tasks = static_cast<int>(pairs * static_cast<size_t>(H));
    const float* scale = bfp_ebs8_scale();

    #pragma omp parallel for schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const size_t pair = pair0 + static_cast<size_t>(task) / static_cast<size_t>(H);
        const size_t h = static_cast<size_t>(task) % static_cast<size_t>(H);
        uint8_t* dst = kv_bfp + (h * num_blocks + 2 * pair + 1) * block_bytes;
        for (size_t rb = 0; rb < block_rows / 8; ++rb) {
            const size_t row0 = pair * block_rows + rb * 8 - row_base;
            for (size_t g = 0; g * 16 < static_cast<size_t>(D); ++g) {
                const size_t col = h * static_cast<size_t>(D) + g * 16;
                __m512 got[8];
                if (row0 >= local) {
                    for (int e = 0; e < 8; ++e) got[e] = _mm512_setzero_ps();
                } else {
                    const uint8_t* blk = c_bfp16_row8(packed, M, row0, col, tm, tn);
                    for (int e = 0; e < 8; ++e) {
                        if (row0 + static_cast<size_t>(e) >= local) {
                            got[e] = _mm512_setzero_ps();
                            continue;
                        }
                        got[e] = c_bfp16_row16_as_bf16_f32(blk + e * 9, blk + 72 + e * 9, scale);
                    }
                }
                bfp16ebs8_store16x8(got, dst + (g * (block_rows / 8) + rb) * tile_bytes);
            }
        }
    }
}
