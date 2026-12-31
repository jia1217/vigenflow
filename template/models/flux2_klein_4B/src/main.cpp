// FLUX.2 klein 4B on the NPU: prompt -> text encoder -> denoiser -> VAE decoder -> image.
// An edit also has 1 to 4 reference images, which the VAE encoder turns into tokens for the denoiser.
//
// Each stage has one .cpp file here and its headers in ../include/<stage>/. The VAE decoder, the
// command line, LoRA, memory checks and server requests are shared with the other models and are
// in ../../common/.
#include <iostream>

#include "npu_programs.hpp"
#include "pipeline.hpp"
#include "weights.hpp"
#include "worker/session.hpp"

static int run(int argc, const char* argv[]) {
    // Options, memory check, LoRA files and tokenizer. Stops here for --help or a bad option.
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
        run_text_encoder(run);  // text_encoder.cpp: 27 layers of Qwen3-4B
        run_vae_encoder(run);   // vae_encoder.cpp: reference images -> tokens, only for an edit

        {
            ResidentResources image_denoiser;  // freed before the VAE decoder allocates its buffers
            run.denoise_resources = run.keep_denoising ? &kept_denoiser : &image_denoiser;
            run_denoising(run);  // denoiser.cpp: 5 double-stream and 20 single-stream blocks per step
        }

        run_vae_decoder(run);  // models/common/src/vae_decoder.cpp: latent -> PNG or BMP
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
