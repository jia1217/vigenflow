#pragma once
// The weights and buffers of the denoiser. A --keep_denoising worker keeps them between images.
#include <vector>

#include "ops/typedef.hpp"
#include "pipeline.hpp"

struct DoubleStreamWeights {
    struct Stream { buffer<uint8_t> q, k, v, o, up, down; };
    Stream text, image;
};
struct SingleStreamWeights { buffer<uint8_t> q, k, v, up, out; };

struct DenoiserWeights {
    std::vector<DoubleStreamWeights> double_blocks;
    std::vector<SingleStreamWeights> single_blocks;
    buffer<dtype_out> text_weight, image_weight, final_weight;  // [7680][3072], [128][3072], [3072][512]
    ModulationTables modulation;
};

// Image tokens are the output's, then the references'. Output tokens are the output's alone.
struct DenoiserBuffers {
    std::vector<ImageSize> image_sizes;  // the sizes these buffers are for
    buffer<float> rope_cos, rope_sin;    // [text + image tokens][128]

    // ---------- Input projections and final layer: BF16, row-major ----------
    buffer<dtype_out> text_in, text_out;    // [512][7680], [512][3072]
    buffer<dtype_out> image_in, image_out;  // [image tokens][128], [image tokens][3072]
    buffer<dtype_out> final_in, final_out;  // [output tokens][3072], [output tokens][512], 128 columns used

    // ---------- Block GEMMs: packed BFP16 (atb_layout.hpp) ----------
    // Rows after the last token stay zero from the start, because every pass writes the same rows.
    struct Stream {
        buffer<uint8_t> a;         // [m][3072]   input of Q, K, V, the output projection and MLP up
        buffer<uint8_t> q, k;      // [m][3072]   Q and K stay until RMSNorm reads both
        buffer<uint8_t> c;         // [m][3072]   V, then the output projection
        buffer<uint8_t> up;        // [m][18432]
        buffer<uint8_t> down_in;   // [m][9216], or [m][12288] in the single-stream blocks: attention, then MLP
        buffer<uint8_t> down;      // [m][3072]
    };
    Stream text, image, joint;

    // ---------- Attention ----------
    buffer<uint8_t> attention_q, attention_kv;
    buffer<dtype_out> attention_out;  // [text + image tokens][3072]

    // The hidden state, updated in place: 512 text rows, then the image rows.
    buffer<dtype_out> state;
};

struct DenoiserSetup : DenoiserWeights, DenoiserBuffers {};

// denoiser_setup.cpp. The buffers are made again when an edit brings references of other sizes.
std::shared_ptr<DenoiserSetup> load_denoiser_weights(HostRun& run);
void make_denoiser_buffers(DenoiserSetup& setup, HostNpu& npu);
