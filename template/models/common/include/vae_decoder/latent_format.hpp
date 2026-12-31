#pragma once
namespace runtime_shapes {
// How the denoiser's tokens become the decoder's input. The decoder itself is the same.
//   flux1  16 channels, one scale and shift
//   flux2  32 channels, a mean and variance per packed channel, then a 1x1 convolution
//   z_image  as flux1. Its weight files have other names, and they leave out the attention of the
//            middle block, so the decoder skips that layer.
enum class LatentFormat { flux1, flux2, z_image };
}  // namespace runtime_shapes
