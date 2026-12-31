#pragma once

#include <array>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include "model.hpp"
#include "npu_programs.hpp"
#include "ops/typedef.hpp"
#include "resident_resources.hpp"
#include "tokenizers_cpp.h"
#include "weights.hpp"
#include "worker/options.hpp"

// Four rows of 3840 factors for one block at one step.
struct BlockModulation {
    const dtype_out *attention_scale, *attention_gate, *mlp_scale, *mlp_gate;
};

// The modulation of every block and step, for each number of steps from 4 to 8: 30 rows in all.
struct ModulationTables {
    static constexpr int ROWS = (model::min_steps + model::max_steps) * (model::max_steps - model::min_steps + 1) / 2;
    static constexpr size_t WIDTH = 4 * 3840;
    static constexpr int BLOCKS = HostWeights::NUM_IMAGE + HostWeights::NUM_JOINT;

    std::array<buffer<dtype_out>, BLOCKS> blocks;  // [30][15360], the image blocks first
    buffer<dtype_out> final_scale;                 // [30][3840]

    static size_t row(int steps, int step) {
        size_t first = 0;
        for (int n = model::min_steps; n < steps; ++n) first += n;
        return first + step;
    }
    BlockModulation block(int index, int steps, int step) const {
        const dtype_out* m = blocks[index].data() + row(steps, step) * WIDTH;
        return {m, m + 3840, m + 2 * 3840, m + 3 * 3840};
    }
};
// modulation.cpp. The tables depend on the weights only, so the denoiser setup makes them once.
ModulationTables make_modulation(HostNpu& npu, const std::filesystem::path& plain_weights_path, lora_bfp::Lora* lora);

// The noise level before step `step`: 1 at the start and 0 after the last one.
float sigma(int steps, int step);

struct Tokenizers {
    std::shared_future<std::unique_ptr<tokenizers::Tokenizer>> qwen;
};
// Starts reading the tokenizer file on its own thread.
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

    // Started by the text encoder and joined by the denoiser, so freeing the text
    // weights overlaps the denoiser setup.
    std::jthread text_cleanup;

    buffer<dtype_out> current_img;  // latent tokens [image tokens][64]
    double text_wall_ms = 0;
    double denoise_wall_ms = 0;
    double vae_decode_wall_ms = 0;
};

// The text encoder writes this and the denoiser reads it.
struct TextFeatures {
    buffer<dtype_out> values{HostNpu::CAPTION * 2560};
    size_t tokens = 0;  // the rows after these are padding
};
inline TextFeatures& text_features(ResidentResources& text_resources) {
    return text_resources.get<TextFeatures>("text_features", [] { return std::make_shared<TextFeatures>(); });
}

void run_text_encoder(HostRun& run);
void run_denoising(HostRun& run);
void run_vae_decoder(HostRun& run);
