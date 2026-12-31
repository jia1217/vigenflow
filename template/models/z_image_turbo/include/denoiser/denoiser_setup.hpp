#pragma once
// The weights and buffers of the denoiser. A --keep_denoising worker keeps them between images.
#include <vector>

#include "ops/typedef.hpp"
#include "pipeline.hpp"

struct BlockWeights { buffer<uint8_t> q, k, v, o, up, gate, down; };

struct DenoiserWeights {
    std::vector<BlockWeights> caption, image, joint;
    // The projections: BF16, row-major. The weights are padded to [2560][4096], [64][4096] and [3840][512].
    buffer<dtype_out> caption_weight, image_weight, final_weight;
    buffer<dtype_out> caption_bias, image_bias, final_bias;  // [3840], [3840], [64]
    std::vector<float> caption_norm;                         // [2560]
    buffer<dtype_out> caption_padding;                       // [3840], the token after the last real one
    ModulationTables modulation;
};

struct DenoiserBuffers {
    // Position tables, [image + caption tokens][128]. The caption's rows are the last 512.
    buffer<float> rope_cos, rope_sin;

    // ---------- Projections: BF16, row-major ----------
    buffer<dtype_out> caption_in, caption_out;  // [512][2560], [512][4096]
    buffer<dtype_out> image_in, image_out;      // [image tokens][64], [image tokens][4096]
    buffer<dtype_out> final_in, final_out;      // [image tokens][3840], [image tokens][512], 64 columns used

    // ---------- Block GEMMs: packed BFP16 A, row-major BF16 C ----------
    // m: the GEMM rows of the joint blocks. The caption and image blocks use the first rows.
    buffer<uint8_t> a;         // [m][4096]   input of Q, K, V, the output projection, MLP up and gate
    buffer<dtype_out> c, k;    // [m][4096]   c: Q, V, the output projection and MLP down
    buffer<dtype_out> up, gate;  // [m][10240]
    buffer<uint8_t> down_in;   // [m][10240]

    // ---------- Attention, one set for each number of tokens ----------
    struct Attention {
        size_t capacity = 0;     // rows of K, and of V, for each head
        buffer<uint8_t> q, kv;
        buffer<dtype_out> out;   // [tokens][3840]
    };
    Attention caption_attention, image_attention, joint_attention;

    // The hidden states, updated in place: the image tokens, then the caption.
    buffer<dtype_out> state;            // [image + caption tokens][3840]
    buffer<dtype_out> caption_state;    // [512][3840], the same for every step
};

struct DenoiserSetup : DenoiserWeights, DenoiserBuffers {};

// denoiser_setup.cpp
std::shared_ptr<DenoiserSetup> make_denoiser_setup(HostRun& run);
