#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "ops/launch.hpp"
#include "ops/typedef.hpp"
#include "runtime/npu_utils.hpp"
#include "runtime/ops/attention24.hpp"
#include "runtime/ops/row_chunks.hpp"
#include "text_encoder/qwen3_encoder.hpp"
#include "worker/lora_bfp_merge.hpp"
#include "worker/options.hpp"

// The programs of the transformer blocks for one number of tokens.
struct BlockPrograms {
    size_t tokens = 0;     // tokens that go in and come out
    size_t gemm_rows = 0;  // the same, padded to a multiple of 512
    npu_app qkvo, up, down;  // mm_nk512.xclbin. The MLP's gate runs on `up` too
    std::unique_ptr<runtime_shapes::Attention24> attention;  // attention.xclbin, 30 heads
};

// NPU programs and resident text weights opened once, then reused by the stages.
struct HostNpu {
    static constexpr int NUM_TEXT_LAYERS = 35;  // the text features are the output of layer 35 of 36
    static constexpr size_t CAPTION = 512;      // caption tokens, after padding

    std::unique_ptr<npu_manager> manager;

    qwen3::Model text;  // text encoder, mm_nk512.xclbin
    std::filesystem::path text_weights_path;

    // Projections and modulation, projection.xclbin.
    npu_app time_embed1, time_embed2, block_modulation, final_modulation, caption_input;
    std::unique_ptr<runtime_shapes::RowChunks> image_input, final_projection;

    BlockPrograms caption, image, joint;  // joint: the image tokens, then the caption

    void load_text_weights();
};

HostNpu open_npu_programs(const HostOptions& options, lora_bfp::Lora* lora,
                          const std::filesystem::path& text_weights_path,
                          const std::filesystem::path& denoising_weights_path);
