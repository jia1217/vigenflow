#pragma once

#include <filesystem>
#include <vector>

// Small tables that stay loaded: the RMSNorm scales of one block.
struct BlockNorms {
    std::vector<float> attention_in, attention_out;  // 3840 each: before and after the attention
    std::vector<float> mlp_in, mlp_out;              // 3840 each: before and after the MLP
    std::vector<float> q, k;                         // 128 each, the same for every head
};

struct HostWeights {
    static constexpr int NUM_CAPTION = 2;  // blocks on the caption alone ("context refiner")
    static constexpr int NUM_IMAGE = 2;    // blocks on the image alone ("noise refiner")
    static constexpr int NUM_JOINT = 30;   // blocks on image and caption together

    std::vector<BlockNorms> caption, image, joint;
};

HostWeights load_host_weights(const std::filesystem::path& denoising_weights_path);

// The folder with the norms, biases and BF16 matrices, from the folder with the packed matrices.
std::filesystem::path plain_weights(const std::filesystem::path& denoising_weights_path);
