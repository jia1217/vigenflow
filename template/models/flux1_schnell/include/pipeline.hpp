#pragma once

#include <array>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include "npu_programs.hpp"
#include "worker/options.hpp"
#include "weights.hpp"
#include "resident_resources.hpp"
#include "text_encoder/t5_clip_lib.hpp"
#include "ops/typedef.hpp"

// Shared types stored in ResidentResources. The text encoder writes them and
// the denoiser reads them, so both translation units must use these definitions.
struct PreparedText {
    buffer<dtype_out> img;
    buffer<float> img_ids;
    buffer<dtype_out> txt;
    buffer<float> txt_ids;
    buffer<dtype_out> vec;
};

struct bo_mmdit_buffer_struct {
    std::array<buffer<dtype_out>, 8> C_out;
};

struct bo_dit_buffer_struct {
    std::array<buffer<dtype_out>, 4> C_out_dit;
};

struct Tokenizers {
    std::shared_future<std::unique_ptr<tokenizers::Tokenizer>> t5, clip;
};
// Starts reading the tokenizer files on their own threads.
Tokenizers load_tokenizers(const std::filesystem::path& text_weights_path);

// What the stages share. main.cpp calls them in the order below.
struct HostRun {
    HostOptions* options = nullptr;
    HostNpu* npu = nullptr;
    HostWeights* weights = nullptr;
    lora_bfp::Lora* lora = nullptr;

    Tokenizers tokenizers;

    std::filesystem::path text_weights_path;
    std::filesystem::path denoising_weights_path;
    std::filesystem::path vae_weights_path;

    bool keep_denoising = false;
    bool reuse_text = false;

    ResidentResources* text_resources = nullptr;
    ResidentResources* denoise_resources = nullptr;

    // Started by the text encoder and joined by the denoiser, so the T5 release
    // overlaps the denoising weight preload.
    std::jthread text_cleanup;

    buffer<dtype_out> current_img;
    double text_wall_ms = 0;
    double denoise_wall_ms = 0;
    double vae_decode_wall_ms = 0;
};

void run_text_encoder(HostRun& run);
void run_denoising(HostRun& run);
void run_vae_decoder(HostRun& run);
