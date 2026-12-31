#pragma once
// Rotary position embedding on several axes, such as image, row, column and text position.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>
#include <immintrin.h>
#include "ops/typedef.hpp"

inline void build_pos_cs_from_pos_all_128(
    const float* pos_all,
    float* pos_c,
    float* pos_s,
    int seq_len,
    int hidden_dim
) {
    int half_dim = hidden_dim / 2; // 64

    // pos_all has 4 floats per coordinate pair (c, -s, s, c) -> 256 total
    int floats_per_token_in = half_dim * 4;

    // Output has 2 floats per coordinate pair -> 128 total
    int floats_per_token_out = hidden_dim;

    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < half_dim; j++) {

            // Read index in the packed pos_all buffer
            int read_idx = (i * floats_per_token_in) + (j * 4);

            // Write index for the outputs (advances by 2 each loop)
            int write_idx = (i * floats_per_token_out) + (j * 2);

            // 1. Map freqs_cis[..., 0] -> [c, s]
            // pos_all indices 0 and 2
            pos_c[write_idx + 0] = pos_all[read_idx + 0]; // c
            pos_c[write_idx + 1] = pos_all[read_idx + 2]; // s

            // 2. Map freqs_cis[..., 1] -> [-s, c]
            // pos_all indices 1 and 3
            pos_s[write_idx + 0] = pos_all[read_idx + 1]; // -s
            pos_s[write_idx + 1] = pos_all[read_idx + 3]; // c
        }
    }
}

inline void rope_avx(
    const std::vector<float> &pos,
    int N,
    int dim,
    float theta,
    std::vector<float> &out
) {
    assert(dim % 2 == 0);
    int D = dim / 2;
    float *omega = static_cast<float*>(_mm_malloc(sizeof(float) * D, 32)); //meaning 32-byte aligned
    float log_theta = logf(theta);
    for(int k = 0; k < D; ++k) {
        omega[k] = expf(-log_theta * ((float)k / (float)D));
    }
    // --- 2) scratch buffer for pos[n]*omega vector
    float *tmp = static_cast<float*>(_mm_malloc(sizeof(float) * D, 32));

    // --- 3) main loop over positions
    for(int n = 0; n < N; ++n) {
        // broadcast pos[n] into an AVX register
        __m256 pv = _mm256_set1_ps(pos[n]);

        // 3a) vectorize the multiplication: tmp[k] = pos[n] * omega[k]
        int k = 0;
        for(; k + 7 < D; k += 8) {
            __m256 w = _mm256_load_ps(&omega[k]);         // aligned load
            __m256 x = _mm256_mul_ps(pv, w);             // elementwise mul
            _mm256_store_ps(&tmp[k], x);                 // aligned store
        }
        for(; k < D; ++k) {
            tmp[k] = pos[n] * omega[k];
            // std::cout << "tmp: " << tmp[k] << std::endl;
        }

        // 3b) compute sin/cos and pack into out[]
        k = 0;
        for(; k + 7 < D; k += 8) {
            __m256 x = _mm256_load_ps(&tmp[k]);
            // Replace _mm256_cos_ps and _mm256_sin_ps with scalar implementations
            // float cos_vals[8] __attribute__((aligned(32)));
            // float sin_vals[8] __attribute__((aligned(32)));
            // This works perfectly on both Windows and Linux
            alignas(32) float cos_vals[8];
            alignas(32) float sin_vals[8];
            for(int i = 0; i < 8; ++i){
            cos_vals[i] = cosf(((float*)&x)[i]);
            sin_vals[i] = sinf(((float*)&x)[i]);
            }
            __m256 c = _mm256_load_ps(cos_vals);  // now safe
            __m256 s = _mm256_load_ps(sin_vals);

            // scatter the 8 results
            for(int i = 0; i < 8; ++i) {
                float cc = ((float*)&c)[i];
                float ss = ((float*)&s)[i];
                int base = ((n * D + (k + i)) * 4);
                out[base + 0] =  cc;
                out[base + 1] = -ss;
                out[base + 2] =  ss;
                out[base + 3] =  cc;
            }
        }
        // tail-scalar for any remaining k
        for(; k < D; ++k) {
            float x  = tmp[k];
            float cc = cosf(x);
            float ss = sinf(x);
            int base = ((n * D + k) * 4);
            out[base + 0] =  cc;
            out[base + 1] = -ss;
            out[base + 2] =  ss;
            out[base + 3] =  cc;
        }
    }
    _mm_free(tmp);
    _mm_free(omega);
}

// ids: [seq_len][axes]. axes: the channels of a head that each axis rotates, 128 together.
// table: [seq_len][64][4], cos, -sin, sin, cos of each channel pair.
inline void compute_rope_embeddings(const int* ids, int seq_len, const std::vector<int>& axes, float theta, float* table) {
    size_t offset = 0;
    for (size_t a = 0; a < axes.size(); ++a) {
        std::vector<float> positions(seq_len);
        for (int i = 0; i < seq_len; ++i) positions[i] = float(ids[axes.size() * i + a]);
        const size_t width = size_t(axes[a]) / 2 * 4;
        std::vector<float> values(seq_len * width);
        rope_avx(positions, seq_len, axes[a], theta, values);
        for (int i = 0; i < seq_len; ++i) std::copy_n(&values[i * width], width, table + size_t(i) * 256 + offset);
        offset += width;
    }
}
