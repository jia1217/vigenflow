#pragma once
// The starting noise, and its reordering into tokens.
#include <algorithm>
#include <random>
#include <vector>
#include "ops/typedef.hpp"

inline void get_noise_3d_cpp(
    int64_t num_samples,
    int64_t height,
    int64_t width,
    uint64_t seed,
    buffer<dtype_in>& noise
) {
    size_t total_size = static_cast<size_t>(num_samples * height * width);

    noise.resize(total_size);

    // 64-bit Mersenne Twister generator seeded
    std::mt19937_64 gen(seed);

    // Normal distribution with mean = 0.0 and stddev = 1.0
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (size_t i = 0; i < total_size; ++i) {
        noise[i] = static_cast<dtype_in>(dist(gen));
    }
}

inline void prc_img_c(
    const dtype_in* src,      // Input tensor [C][H][W]
    dtype_in* dst_data,       // Output data [H*W][C]
    int C, int H, int W
) {
    for (int c = 0; c < C; c++) {
        int c_offset = c * H * W;
        for (int h = 0; h < H; h++) {
            int h_offset = h * W;
            for (int w = 0; w < W; w++) {
                dtype_in val = src[c_offset + h_offset + w];
                dst_data[(h_offset + w) * C + c] = val;
            }
        }
    }
}
