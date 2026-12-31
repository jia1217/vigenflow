#pragma once
// What the shared worker code in models/common/ needs to know about FLUX.2 klein 4B.
#include <utility>
#include <vector>

#include "worker/lora_bfp_merge.hpp"
#include "vae_decoder/latent_format.hpp"

namespace model {

inline constexpr const char* folder = "flux2_klein_4B";
inline constexpr const char* title = "FLUX.2 klein 4B";
inline constexpr const char* default_prompt =
    "A beautiful anime girl with long silver hair and blue eyes, wearing a flowing white dress. Standing in a field "
    "of flowers under golden sunset. Soft warm lighting, gentle breeze, petals floating in the air. Highly detailed, "
    "delicate face, clean line art, vibrant colors, dreamy atmosphere.";
inline constexpr size_t max_references = 4;  // reference images of an edit
inline constexpr const char* default_edit_prompt = "change the dress color from white to red";
inline constexpr int default_seed = 42, default_steps = 4, min_steps = 4, max_steps = 4;  // distilled for 4 steps
inline constexpr bool text_depends_on_steps = false;
inline constexpr const char* noise_shape = nullptr;  // no --noise option

// Folders below the weights path.
inline constexpr const char* text_weights = "text_packed_weights";
inline constexpr const char* denoising_weights = "denoising_packed_weights";
inline constexpr const char* vae_weights = "vae_decoder_packed_weights";
inline constexpr const char* vae_encoder_weights = "vae_encoder_packed_weights";
inline const std::vector<std::pair<const char*, const char*>> tokenizer_files = {
    {"other/tokenizer.json", "Qwen3 tokenizer"}};
inline constexpr auto latent_format = runtime_shapes::LatentFormat::flux2;

inline constexpr auto lora_arch = lora_bfp::Arch::flux2;
inline lora_bfp::WeightDirs lora_dirs(const std::filesystem::path&, const std::filesystem::path& denoising) {
    return {denoising, {}, {}};
}

// GiB that one run needs, by megapixels. The largest drop of MemAvailable during one image without a LoRA,
// measured 2026-12-30 on a 32 GB Ryzen AI 9 HX 370 at 512x512, 1024x1024, 1536x1536 and 2048x2048.
inline const std::vector<std::pair<double, double>> balanced_gib = {{0.25, 5.2}, {1.0, 6.0}, {2.25, 6.7}, {4.0, 10.2}};
// The same for an edit, by the megapixels of the output and the references together. Measured 2026-12-30 with
// references of 512x512 to 2048x2048. The last point, four references at 2048x2048, is an estimate.
inline const std::vector<std::pair<double, double>> edit_gib = {{0.5, 5.6}, {2.0, 6.4}, {4.25, 8.0}, {8.0, 9.2}, {20.0, 14.0}};
// A --keep_denoising worker needs this much more. Measured 2026-12-30 at 512x512 and 1024x1024: the peak while a
// later image loads the text weights again beside the kept denoising weights.
inline constexpr double kept_weights_gib = 3.5;

}  // namespace model
