#pragma once
// The inputs of the attention: RMSNorm and rotary embedding of Q and K, and the packed BFP16
// buffers. K and V alternate in blocks of 64 rows in one buffer. 30 heads of 128 channels.
#include <vector>
#include "denoiser/norm.hpp"

inline constexpr size_t HEADS = 30, HEAD = 128;
inline constexpr size_t HEAD_BYTES = bfp_bytes(HEAD), KV_BLOCK_BYTES = 64 * HEAD_BYTES;

// c: a GEMM result, [rows][4096]. scale: 128 values. cos and sin: [rows][128], each value twice.
// place(row, head) gives the first BFP16 block of a head and the distance to the next one.
template <class Place>
inline void rmsnorm_rope_pack(const dtype_out* c, const float* scale, const float* cos, const float* sin, size_t rows, Place&& place) {
    const __m512 sign_even = _mm512_castsi512_ps(_mm512_maskz_set1_epi32(0x5555, int(0x80000000u)));
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < rows; ++t)
        for (size_t h = 0; h < HEADS; ++h) {
            alignas(64) float row[HEAD];
            alignas(64) dtype_out normed[HEAD], rotated[16];
            convert_bf16_to_f32_avx2(c + t * GEMM_WIDTH + h * HEAD, row, HEAD);
            rmsnorm_avx2(row, HEAD);
            mul_and_store_bf16_avx2(row, scale, normed, HEAD);
            const auto [dst, pitch] = place(t, h);
            for (size_t d = 0; d < HEAD; d += 16) {
                // (x0, x1) -> (x0 cos - x1 sin, x1 cos + x0 sin)
                const __m512 x = bf16_load16_to_f32(normed + d);
                const __m512 swapped = _mm512_mul_ps(_mm512_loadu_ps(sin + t * HEAD + d), _mm512_permute_ps(x, 0b10110001));
                f32_store16_to_bf16_rne(rotated, _mm512_fmadd_ps(_mm512_loadu_ps(cos + t * HEAD + d), x,
                                                                 _mm512_xor_ps(swapped, sign_even)));
                bfp16ebs8_store2(bf16_load16_to_f32(rotated), dst + d / 8 * pitch, dst + (d / 8 + 1) * pitch);
            }
        }
}

inline void pack_q(const dtype_out* c, const float* scale, const float* cos, const float* sin, size_t rows, uint8_t* q) {
    constexpr size_t row_bytes = HEADS * HEAD_BYTES;
    rmsnorm_rope_pack(c, scale, cos, sin, rows, [=](size_t t, size_t h) {
        return std::pair(q + t / 16 * 16 * row_bytes + h * HEAD_BYTES + t % 16 * 9, row_bytes);
    });
}

// capacity: rows of K, and of V, for each head in the buffer.
inline uint8_t* kv_block(uint8_t* kv, size_t h, size_t block, size_t capacity) {
    return kv + (h * (capacity / 32) + block) * KV_BLOCK_BYTES;
}

inline void pack_k(const dtype_out* c, const float* scale, const float* cos, const float* sin, size_t rows, uint8_t* kv, size_t capacity) {
    rmsnorm_rope_pack(c, scale, cos, sin, rows, [=](size_t t, size_t h) {
        return std::pair(kv_block(kv, h, t / 64 * 2, capacity) + t % 64 / 16 * 16 * HEAD_BYTES + t % 16 * 9, HEAD_BYTES);
    });
}

// V is stored by columns: a BFP16 block holds eight tokens of one channel.
inline void pack_v(const dtype_out* c, size_t rows, uint8_t* kv, size_t capacity) {
    const size_t pairs = (rows + 63) / 64;
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t pair = 0; pair < pairs; ++pair)
        for (size_t h = 0; h < HEADS; ++h) {
            uint8_t* dst = kv_block(kv, h, 2 * pair + 1, capacity);
            for (size_t r = 0; r < 8; ++r)
                for (size_t g = 0; g < HEAD / 16; ++g) {
                    __m512 values[8];
                    for (size_t e = 0; e < 8; ++e) {
                        const size_t row = pair * 64 + r * 8 + e;
                        values[e] = row < rows ? bf16_load16_to_f32(c + row * GEMM_WIDTH + h * HEAD + g * 16) : _mm512_setzero_ps();
                    }
                    bfp16ebs8_store16x8(values, dst + (g * 8 + r) * HEAD_BYTES);
                }
        }
}
