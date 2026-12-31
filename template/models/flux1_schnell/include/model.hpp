#pragma once
// What the shared worker code in models/common/ needs to know about FLUX.1 Schnell.
#include <utility>
#include <vector>

#include "worker/lora_bfp_merge.hpp"
#include "vae_decoder/latent_format.hpp"

namespace model {

inline constexpr const char* folder = "flux1_schnell";
inline constexpr const char* title = "FLUX.1-Schnell";
inline constexpr const char* default_prompt =
    "Retro game style detective in old school suit, upper body shot, colorful, futuristic design with vibrant glow";
inline constexpr size_t max_references = 0;  // no image editing
inline constexpr const char *default_edit_prompt = nullptr, *vae_encoder_weights = nullptr;
inline constexpr int default_seed = 0, default_steps = 4, min_steps = 1, max_steps = 4;
inline constexpr bool text_depends_on_steps = true;  // the text stage also computes the modulation of each step
inline constexpr const char* noise_shape = "[16, H/8, W/8]";  // of the --noise file. nullptr: no such option

// Folders below the weights path.
inline constexpr const char* text_weights = "text_BFP";
inline constexpr const char* denoising_weights = "denoising_BFP";
inline constexpr const char* vae_weights = "VAE_BFP/vae";
inline const std::vector<std::pair<const char*, const char*>> tokenizer_files = {
    {"text_encoder/tokenizer.json", "CLIP tokenizer"}, {"text_encoder_2/tokenizer.json", "T5 tokenizer"}};
inline constexpr auto latent_format = runtime_shapes::LatentFormat::flux1;

inline constexpr auto lora_arch = lora_bfp::Arch::flux1;
inline lora_bfp::WeightDirs lora_dirs(const std::filesystem::path& text, const std::filesystem::path& denoising) {
    return {denoising / "transformer_BFP", text / "text_encoder_BFP", text / "text_encoder_2_BFP"};
}

// GiB that one run needs, by megapixels. The largest drop of MemAvailable during one image without a LoRA,
// measured 2026-11-04 on a 32 GB Ryzen AI 9 HX 370 at 512x512, 1216x832, 1536x1536 and 2048x2048.
inline const std::vector<std::pair<double, double>> balanced_gib = {{0.25, 11.0}, {0.965, 11.3}, {2.25, 12.2}, {4.0, 13.1}};
// A --keep_denoising worker needs this much more. Measured 2026-12-02 at 1024x1024 only: 19.1 GiB, the peak while
// a later image loads the T5 and modulation weights again beside the kept denoising weights.
inline const std::vector<std::pair<double, double>> edit_gib = {{0, 0}};  // no image editing
inline constexpr double kept_weights_gib = 8.3;

}  // namespace model
