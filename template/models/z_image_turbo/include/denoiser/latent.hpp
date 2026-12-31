#pragma once
// The latent of the image as tokens. A token is 2 x 2 latent pixels with 16 channels.
#include <random>
#include <vector>
#include "ops/typedef.hpp"

inline constexpr size_t TOKEN = 64;

// The noise is drawn as [16][H/8][W/8]. The transformer reads the four pixels of a token one after the other.
inline std::vector<float> make_noise(int h16, int w16, uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> tokens(size_t(h16) * w16 * TOKEN);
    for (int c = 0; c < 16; ++c)
        for (int y = 0; y < 2 * h16; ++y)
            for (int x = 0; x < 2 * w16; ++x)
                tokens[(size_t(y / 2) * w16 + x / 2) * TOKEN + (y % 2 * 2 + x % 2) * 16 + c] = normal(generator);
    return tokens;
}

// The VAE decoder and the preview read the four pixels of one channel after the other.
template <class T>
inline buffer<dtype_out> channels_first(const T* tokens, size_t count) {
    buffer<dtype_out> out(count * TOKEN);
    for (size_t t = 0; t < count; ++t)
        for (size_t p = 0; p < 4; ++p)
            for (size_t c = 0; c < 16; ++c) out[t * TOKEN + c * 4 + p] = dtype_out(tokens[t * TOKEN + p * 16 + c]);
    return out;
}
