#pragma once

#include "server_config.hpp"

#include <optional>
#include <string>
#include <vector>

namespace server {

// Per-request inputs forwarded to the selected model worker.
struct GenParams {
    const config::ModelConfig* model = &config::default_model();
    int seed = 42;
    int steps = 4;
    int width = config::kImageWidth;
    int height = config::kImageHeight;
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
};

}  // namespace server
