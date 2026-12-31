// Live preview frames for Z-Image-Turbo. The model-independent part is in models/common/src/preview.cpp.
#define VGF_LIVE_PREVIEW_IMPL
#include "worker/vgf_live_preview.hpp"
#include "worker/preview.hpp"

namespace {
#include "worker/preview_weights.inc"  // kPreviewWeight[3][9][16], kPreviewBias[3]

// VAE input: z = token / 0.3611 + 0.1159 (as in the VAE decoder), the same for all 64 packed channels.
struct Affine {
    float scale[64], shift[64];
    Affine() { for (int i = 0; i < 64; ++i) { scale[i] = 1.0f / 0.3611f; shift[i] = 0.1159f; } }
};
const Affine kAffine;
}  // namespace

namespace model_preview {
// Z-Image's velocity points from the noise to the image, so it is added.
void frame(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma, int h16, int w16) {
    vgf_preview::frame_2x2(step, steps, latents, velocity, sigma, 1.0f, h16, w16, 16, kAffine.scale, kAffine.shift,
                           kPreviewWeight, kPreviewBias);
}
}  // namespace model_preview
