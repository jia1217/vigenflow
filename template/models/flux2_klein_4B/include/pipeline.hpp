#pragma once

#include <array>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>

#include "npu_programs.hpp"
#include "ops/typedef.hpp"
#include "resident_resources.hpp"
#include "tokenizers_cpp.h"
#include "weights.hpp"
#include "worker/options.hpp"
#include "worker/reference_images.hpp"

// Shift, scale and gate of one normalization and its residual, 3072 values each.
struct Modulation {
    buffer<dtype_out> shift, scale, gate;
};

// The modulation of each step. FLUX.2 shares it between the blocks of a kind.
struct ModulationTables {
    struct Step {
        std::array<Modulation, 2> image, text;  // double-stream blocks: [0] attention, [1] MLP
        Modulation single;
        Modulation final;  // no gate
    };
    static constexpr int STEPS = 4;
    static constexpr float timesteps[STEPS + 1] = {1.0f, 0.9673840403556824f, 0.9081438779830933f, 0.7671999335289001f, 0.0f};
    std::array<Step, STEPS> step;
};
// modulation.cpp. The time steps are fixed, so the denoiser setup calls it once.
ModulationTables make_modulation(HostNpu& npu, const std::filesystem::path& denoising_weights_path);

struct Tokenizers {
    std::shared_future<std::unique_ptr<tokenizers::Tokenizer>> qwen;
};
// Starts reading the tokenizer file on its own thread.
Tokenizers load_tokenizers(const std::filesystem::path& text_weights_path);

// The encoded reference images of an edit. Empty for text-to-image.
struct References {
    std::vector<ImageSize> sizes;
    buffer<dtype_out> tokens;  // [tokens of all references][128]
};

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

    References references;
    buffer<dtype_out> current_img;  // latent tokens [image tokens][128]
    double text_wall_ms = 0;
    double vae_encode_wall_ms = 0;
    double denoise_wall_ms = 0;
    double vae_decode_wall_ms = 0;
};

// The text encoder writes the features [512][7680] here and the denoiser reads them.
inline buffer<dtype_out>& text_features(ResidentResources& text_resources) {
    return text_resources.get<buffer<dtype_out>>("text_features", [] {
        return std::make_shared<buffer<dtype_out>>(512 * 7680);
    });
}

// preview.cpp: reads the latent mean and variance that a preview frame needs.
void load_preview_affine(const std::filesystem::path& vae_weights_path);

void run_text_encoder(HostRun& run);
void run_vae_encoder(HostRun& run);
void run_denoising(HostRun& run);
void run_vae_decoder(HostRun& run);
