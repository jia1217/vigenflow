// FLUX.1 Schnell on the NPU: prompt -> text encoder -> denoiser -> VAE decoder -> image.
//
// Each stage has one .cpp file here and its headers in ../include/<stage>/. Command line, LoRA,
// memory checks and server requests are in session.cpp, options.cpp, preview.cpp and
// ../include/worker/. They are not needed to follow the model.
#include <iostream>

#include "npu_programs.hpp"
#include "pipeline.hpp"
#include "weights.hpp"
#include "worker/session.hpp"

static int run(int argc, const char* argv[]) {
    // Options, memory check, LoRA files and tokenizers. Stops here for --help or a bad option.
    Session session;
    if (const auto exit_code = session.start(argc, argv)) return *exit_code;

    // Weight tables and NPU programs stay open for every image.
    HostWeights weights = load_host_weights(session.denoising_weights);
    HostNpu npu = open_npu_programs(session.options, session.lora.get(),
                                    session.text_weights, session.denoising_weights);
    HostRun run = session.make_run(npu, weights);

    // One image without --worker, one per request with it.
    ResidentResources kept_text, kept_denoiser;  // used with --keep_denoising
    while (session.next_image(run)) {
        ResidentResources image_text;
        run.text_resources = run.keep_denoising ? &kept_text : &image_text;
        run_text_encoder(run);  // text_encoder.cpp: CLIP-L and T5-XXL, then the modulation tables

        {
            ResidentResources image_denoiser;  // freed before the VAE decoder allocates its buffers
            run.denoise_resources = run.keep_denoising ? &kept_denoiser : &image_denoiser;
            run_denoising(run);  // denoiser.cpp: 19 double-stream and 38 single-stream blocks per step
        }

        run_vae_decoder(run);  // vae_decoder.cpp: latent -> PNG or BMP
        session.finish_image(run);
    }
    return 0;
}

int main(int argc, const char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
}
