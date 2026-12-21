#pragma once

#include "server_config.hpp"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace server {

// A preview frame the worker wrote while denoising: a JPEG, removed after the callback returns.
struct PreviewFrame {
    int step = 0;
    int steps = 0;
    std::string path;
};

// Per-request inputs forwarded to the selected model worker.
struct GenParams {
    const config::ModelConfig* model = &config::default_model();
    int seed = 42;
    int steps = 4;
    int width = config::kImageWidth;
    int height = config::kImageHeight;
    int upscale_factor = 0;  // Factor upscalers: output = input x factor (0: square size from width)
    int strength = -1;       // Factor upscalers: --creativity (-1: the worker's default)
    std::string prompt;  // Omitted prompt keeps the worker's default.
    std::string input_image;  // Edit models: first prepared reference, kept for the one-image path.
    std::vector<std::string> input_images;  // Edit models: references in request order.
    std::string input_last_image;  // MiniMax-H3: optional last frame, passed as uploaded.
    bool resize_references = false;  // Qwen edit: pass --resize-references.
    // Models with keep_denoising: run in the kept worker (started with --worker --keep_denoising),
    // which holds the denoising weights between images; false stops that worker first. The request
    // parser sets it to model.keep_denoising unless the request says otherwise.
    bool keep_denoising = false;
    // Names from the worker's loras.jsonc, passed as --lora (empty: --lora none);
    // nullopt when the worker has no LoRA list.
    std::optional<std::vector<std::string>> loras;
    // Video models: frames (8k + 1, from "seconds" or "num_frames") and frames per second.
    int num_frames = 0;
    int frame_rate = 0;
    // Models with supports_preview: a preview frame after every preview_interval steps (0 = none),
    // at most preview_size pixels on its longest side, passed to on_preview as it is written.
    int preview_interval = 0;
    int preview_size = 256;
    std::function<void(const PreviewFrame&)> on_preview;
};

}  // namespace server
