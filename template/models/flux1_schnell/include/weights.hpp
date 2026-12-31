#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "ops/typedef.hpp"

// BF16 tables loaded once and reused by the text encoder and the denoiser.
struct LayerNorm {
    std::vector<uint16_t> B;
    std::vector<uint16_t> bias;
    std::vector<uint16_t> B_img;
    std::vector<uint16_t> bias_img;
    std::vector<uint16_t> u16_fbias_img_q;
    std::vector<uint16_t> u16_fbias_img_k;
    std::vector<uint16_t> u16_fbias_img_v;
    std::vector<uint16_t> u16_scale_q;
    std::vector<uint16_t> u16_scale_k;
    std::vector<uint16_t> u16_fbias_txt_q;
    std::vector<uint16_t> u16_fbias_txt_k;
    std::vector<uint16_t> u16_fbias_txt_v;
    std::vector<uint16_t> u16_scale_q_txt;
    std::vector<uint16_t> u16_scale_k_txt;
    buffer<dtype_out> scale_q;
    buffer<dtype_out> scale_k;
    buffer<dtype_out> scale_q_txt;
    buffer<dtype_out> scale_k_txt;
    std::vector<uint16_t> u16_bias_img2;
    std::vector<uint16_t> u16_B_img2;
    std::vector<uint16_t> u16_bias_txt2;
    std::vector<uint16_t> u16_img_mlp0_bias;
    std::vector<uint16_t> u16_txt_mlp0_bias;
    std::vector<uint16_t> u16_img_mlp1_bias;
    std::vector<uint16_t> u16_txt_mlp1_bias;
};

struct dit_struct {
    std::vector<uint16_t> u16_B_img;
    std::vector<uint16_t> u16_bias_img;
    std::vector<uint16_t> u16_fbias_img_q;
    std::vector<uint16_t> u16_fbias_img_k;
    std::vector<uint16_t> u16_fbias_img_v;
    std::vector<uint16_t> u16_scale_q;
    std::vector<uint16_t> u16_scale_k;
    std::vector<uint16_t> u16_B_img2;
    std::vector<uint16_t> u16_bias_img2;
    std::vector<uint16_t> u16_bias_concat;
};

struct HostWeights {
    static constexpr int NUM_LAYERS = 19;
    static constexpr int NUM_DIT = 38;

    std::vector<uint16_t> u16_bias_img0;
    std::vector<uint16_t> u16_w_img0;
    std::vector<uint16_t> u16_bias_t50;
    std::vector<uint16_t> u16_w_t50;
    std::vector<uint16_t> u16_bias_clip_vector;
    std::vector<uint16_t> u16_w_clip_vector;
    std::vector<uint16_t> u16_bias2_clip_vector;
    std::vector<uint16_t> u16_w2_clip_vector;
    std::vector<uint16_t> u16_bias_num_vector;
    std::vector<uint16_t> u16_w_num_vector;
    std::vector<uint16_t> u16_bias2_num_vector;
    std::vector<uint16_t> u16_w2_num_vector;
    std::vector<LayerNorm> ln;
    std::vector<dit_struct> dn;
    std::vector<dit_struct> fn;
};

HostWeights load_host_weights(const std::filesystem::path& denoising_weights_path);
