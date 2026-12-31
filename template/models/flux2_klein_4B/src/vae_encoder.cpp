// Encodes the reference images of an edit, one after the other, each at its own size.
// Their tokens follow the output image's tokens in the denoiser.
#include "vae_encoder/vae_encoder.hpp"

#include <iostream>

#include "ops/utils.hpp"
#include "pipeline.hpp"

namespace fs = std::filesystem;

void run_vae_encoder(HostRun& run) {
    const HostOptions& options = *run.options;
    run.references = {};
    run.vae_encode_wall_ms = 0;
    if (options.input_images.empty()) return;

    References& references = run.references;
    references.sizes = reference_sizes(options.input_images);
    size_t tokens = 0;
    for (const ImageSize& size : references.sizes) tokens += size.tokens();
    references.tokens = buffer<dtype_out>(tokens * 128);

    const fs::path weights = fs::path(options.weights_path) / model::vae_encoder_weights;
    const fs::path programs = options.npu_files_path;
    auto* out = reinterpret_cast<uint16_t*>(references.tokens.data());
    for (size_t i = 0; i < references.sizes.size(); ++i) {
        const ImageSize size = references.sizes[i];
        const auto rgb = read_reference(options.input_images[i], size);
        // Programs belong to one size, and a manager holds at most 64. So each reference opens its own.
        npu_manager manager(npu_device::device_npu2);
        runtime_shapes::VaeEncoder encoder(manager, weights, programs / "vae_runtime_files",
                                           programs / "vae_encoder_runtime_files", size.h, size.w);
        const auto start = time_utils::now();
        encoder.tokens(encoder.encode(rgb.data(), size.h, size.w), run.vae_weights_path, out);
        const double ms = time_utils::duration_us(start, time_utils::now()).first / 1000.0;
        out += size.tokens() * 128;
        run.vae_encode_wall_ms += ms;
        print_progress_bar("VAE Encoder", 0, 1, std::chrono::duration<double>(ms / 1000.0));
        std::cout << std::endl;
    }
}
