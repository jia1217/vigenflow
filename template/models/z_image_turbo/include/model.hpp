#pragma once
// What the shared worker code in models/common/ needs to know about Z-Image-Turbo.
#include <utility>
#include <vector>

#include "worker/lora_bfp_merge.hpp"
#include "vae_decoder/latent_format.hpp"

namespace model {

inline constexpr const char* folder = "z_image_turbo";
inline constexpr const char* title = "Z-Image-Turbo";
inline constexpr const char* default_prompt =
    "Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, red floral forehead pattern. "
    "Elaborate high bun, golden phoenix headdress, red flowers, beads. Holds round folding fan with lady, trees, bird. "
    "Neon lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. Soft-lit outdoor night background, "
    "silhouetted tiered pagoda (西安大雁塔), blurred colorful distant lights.";
inline constexpr size_t max_references = 0;  // text-to-image only
inline constexpr const char* default_edit_prompt = nullptr;
inline constexpr int default_seed = 42, default_steps = 8, min_steps = 4, max_steps = 8;
inline constexpr bool text_depends_on_steps = false;
inline constexpr const char* noise_shape = nullptr;  // no --noise option

// Folders below the weights path. The embedding and the norms are in text_encoder/ and denoising/bf16_parts/,
// and the packed matrices in the folders beside them.
inline constexpr const char* text_weights = "text_encoder";
inline constexpr const char* packed_text_weights = "text_bfp";
inline constexpr const char* denoising_weights = "denoising_bfp";
inline constexpr const char* plain_denoising_weights = "denoising/bf16_parts";
inline constexpr const char* vae_weights = "vae_decoder";
inline constexpr const char* vae_encoder_weights = nullptr;
inline const std::vector<std::pair<const char*, const char*>> tokenizer_files = {{"tokenizer.json", "Qwen3 tokenizer"}};
inline constexpr auto latent_format = runtime_shapes::LatentFormat::z_image;

inline constexpr auto lora_arch = lora_bfp::Arch::zimage;
inline lora_bfp::WeightDirs lora_dirs(const std::filesystem::path&, const std::filesystem::path& denoising) {
    return {denoising, {}, {}};
}

// GiB that one run needs, by megapixels. The largest drop of MemAvailable during one image without a LoRA,
// measured 2026-12-30 on a 32 GB Ryzen AI 9 HX 370 at 512x512, 1024x1024, 1536x1536 and 2048x2048.
inline const std::vector<std::pair<double, double>> balanced_gib = {{0.25, 8.5}, {1.0, 8.5}, {2.25, 8.7}, {4.0, 9.8}};
inline const std::vector<std::pair<double, double>> edit_gib = {{0, 0}};  // no image editing
// A --keep_denoising worker needs this much more. Measured 2026-12-30 at 512x512 and 1024x1024: the peak while a
// later image loads the text weights again beside the kept denoising weights.
inline constexpr double kept_weights_gib = 4.3;

}  // namespace model
