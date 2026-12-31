#pragma once

#include <filesystem>
#include <vector>

#include "ops/typedef.hpp"

// Small BF16 tables that stay loaded: the RMSNorm scales of Q and K, 128 values per head.
struct QkNorm {
    buffer<dtype_out> q, k;
};

struct HostWeights {
    static constexpr int NUM_DOUBLE = 5;   // double-stream blocks
    static constexpr int NUM_SINGLE = 20;  // single-stream blocks

    std::vector<QkNorm> double_text, double_image;
    std::vector<QkNorm> single;
};

HostWeights load_host_weights(const std::filesystem::path& denoising_weights_path);
