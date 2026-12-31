// Live preview frames for FLUX.2 klein. The model-independent part is in models/common/src/preview.cpp.
#define VGF_LIVE_PREVIEW_IMPL
#include "worker/vgf_live_preview.hpp"
#include "worker/preview.hpp"

#include <array>
#include <cmath>

#include "ops/bf16.hpp"
#include "ops/weight_files.hpp"
#include "pipeline.hpp"

namespace {
#include "worker/preview_weights.inc"  // kPreviewWeight[3][9][32], kPreviewBias[3]

// Per packed channel (128): latent = token * sqrt(var + 1e-4) + mean, as in the VAE decoder.
std::array<float, 128> latent_scale, latent_shift;
}  // namespace

void load_preview_affine(const std::filesystem::path& vae) {
    const auto mean = read_bf16(vae / "bn_running_mean_bf16_u16.bin", 128);
    const auto var = read_bf16(vae / "bn_running_var_bf16_u16.bin", 128);
    for (int i = 0; i < 128; ++i) {
        latent_scale[i] = std::sqrt(float(var[i]) + 1e-4f);
        latent_shift[i] = float(mean[i]);
    }
}

namespace model_preview {
void frame(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma, int h16, int w16) {
    vgf_preview::frame_2x2(step, steps, latents, velocity, sigma, -1.0f, h16, w16, 32, latent_scale.data(),
                           latent_shift.data(), kPreviewWeight, kPreviewBias);
}
}  // namespace model_preview
