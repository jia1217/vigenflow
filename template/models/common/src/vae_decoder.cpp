// Decode the denoised latent on the NPU and write the image. One decoder serves every size:
// it patches the instructions for the requested height and width (vae_decoder.hpp).
#include <bits/stdc++.h>

#include "model.hpp"
#include "pipeline.hpp"
#include "runtime/npu_utils.hpp"
#include "vae_decoder/vae_decoder.hpp"
#include "ops/utils.hpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

namespace fs = std::filesystem;

// .png is written as PNG, anything else as BMP.
static void write_image(const fs::path& path, const uint8_t* rgb, int width, int height) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    std::string extension = path.extension().string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return std::tolower(c); });
    const int ok = extension == ".png" ? stbi_write_png(path.c_str(), width, height, 3, rgb, width * 3)
                                       : stbi_write_bmp(path.c_str(), width, height, 3, rgb);
    if (!ok) throw std::runtime_error("Cannot write " + path.string());
}

void run_vae_decoder(HostRun& run) {
    const HostOptions& options = *run.options;
    const std::string weights = run.vae_weights_path.string();
    const std::string programs = (fs::path(options.npu_files_path) / "vae_runtime_files").string();

    // A process can have 16 programs open. In a worker that also edits images, the VAE encoder needs the
    // places of the decoder's programs, so there the decoder opens its own and closes them after the image.
    std::optional<npu_manager> own_manager;
    if (model::max_references > 0) own_manager.emplace(npu_device::device_npu2);

    runtime_shapes::VaeDecoder decoder(own_manager ? *own_manager : *run.npu->manager, weights, programs,
                                       options.image_H, options.image_W, run.keep_denoising, model::latent_format);

    const auto start = std::chrono::steady_clock::now();
    const auto* tokens = reinterpret_cast<const uint16_t*>(run.current_img.data());
    auto output = decoder.decode(decoder.latent(tokens, options.image_H, options.image_W));
    run.vae_decode_wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    const auto rgb = runtime_shapes::image_bytes(output);
    write_image(options.output_path, rgb.data(), options.image_W, options.image_H);
    print_progress_bar("VAE Decoder", 0, 1, std::chrono::duration<double>(run.vae_decode_wall_ms / 1000.0));
    std::cout << std::endl;
}
