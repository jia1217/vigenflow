#include "worker/session.hpp"

#include <omp.h>
#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <iomanip>
#include <iostream>

#include "model.hpp"
#include "ops/utils.hpp"
#include "runtime/ops/attention24.hpp"
#include "worker/preview.hpp"

namespace fs = std::filesystem;

Session::Session() : protocol_(std::cout.rdbuf()) {}
Session::~Session() = default;

// Only a model with reference images has this stage.
static double vae_encode_ms(const auto& run) {
    if constexpr (requires { run.vae_encode_wall_ms; }) return run.vae_encode_wall_ms;
    else return 0;
}

static void set_default_threads() {
    constexpr int default_openmp_threads = 12;
    const char* configured = std::getenv("OMP_NUM_THREADS");
    if (configured == nullptr || configured[0] == '\0') {
        omp_set_dynamic(0);
        omp_set_num_threads(default_openmp_threads);
    }
}

std::optional<int> Session::start(int argc, const char* argv[]) {
    set_default_threads();
    if (const auto exit_code = parse_host_options(argc, argv, options)) return exit_code;
    if (const auto exit_code = validate_host_options(options)) return exit_code;
    resolve_host_paths(options);

    // Pinned NPU buffers may not count in this process's RSS. Raising the OOM
    // score keeps a memory shortage from killing a desktop program first.
    memory_check::raise_oom_score();
    // PR_SET_PDEATHSIG follows the spawning thread, which a threaded HTTP
    // server may finish after one request. Watch the parent process instead.
    if (options.worker) {
        const auto parent = getppid();
        if (parent == 1) return 0;
        parent_watchdog_ = std::jthread([parent](std::stop_token stop) {
            while (!stop.stop_requested()) {
                if (getppid() != parent) {
                    std::raise(SIGTERM);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
        std::cout.rdbuf(std::cerr.rdbuf());
    }

    std::vector<lora_bfp::LoraEntry> lora_list;
    try {
        runtime_shapes::validate_image(options.image_H, options.image_W);
        if (!memory_check::steps_allowed(options.num_steps))
            throw std::runtime_error("--steps must be " + memory_check::allowed_steps() + " (got " + std::to_string(options.num_steps) + ")");
        lora_list = lora_bfp::read_lora_config(options.lora_config);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
    if (options.list_loras) {
        lora_bfp::print_lora_list(lora_list, options.lora_config);
        return 0;
    }
    if (const auto exit_code = require_host_inputs(options)) return exit_code;

    std::vector<std::string> worker_args;
    if (options.worker) {
        worker_args = worker_restart_args(options);
        release_args_ = worker_args;
        release_args_.insert(release_args_.end(), {"--seed", std::to_string(options.seed),
                                                   "--steps", std::to_string(options.num_steps)});
    }
    requests_ = std::make_unique<memory_check::RequestReader>(options.worker_input);
    if (const auto exit_code = apply_memory_policy(options, protocol_, *requests_, worker_args)) return exit_code;

    // --keep_denoising keeps only the denoising weight buffers; the text
    // encoder and VAE load and free per image.
    if (options.keep_denoising)
        std::cout << "Memory mode: keep-denoising (denoising weights stay loaded between images)\n";
    std::cout << "H = " << options.image_H << "\n"
              << "W = " << options.image_W << "\n"
              << "Prompt = " << options.prompt << "\n";

    text_weights = fs::path(options.weights_path) / model::text_weights;
    denoising_weights = fs::path(options.weights_path) / model::denoising_weights;
    vae_weights = fs::path(options.weights_path) / model::vae_weights;
    lora = load_selected_loras(options, lora_list, text_weights, denoising_weights);

    tokenizers_ = load_tokenizers(text_weights);  // in the background, while the weights load
    return std::nullopt;
}

HostRun Session::make_run(HostNpu& npu, HostWeights& weights) {
    HostRun run;
    run.options = &options;
    run.npu = &npu;
    run.weights = &weights;
    run.lora = lora.get();
    run.tokenizers = tokenizers_;
    run.text_weights_path = text_weights;
    run.denoising_weights_path = denoising_weights;
    run.vae_weights_path = vae_weights;
    run.keep_denoising = options.keep_denoising;
    return run;
}

bool Session::next_image(HostRun& run) {
    request_id_ = nullptr;
    if (options.worker) {
        WorkerRead read;
        do read = read_worker_request(options, *requests_, release_args_, protocol_, request_id_);
        while (read == WorkerRead::bad_line);
        if (read == WorkerRead::end) return false;
    } else if (images_done_) {
        return false;
    }

    request_start_ = time_utils::now();
    run.reuse_text = options.keep_denoising && images_done_ &&
                     options.prompt == text_prompt_ &&
                     (!model::text_depends_on_steps || options.num_steps == text_steps_);
    if (images_done_ && !run.reuse_text) run.npu->load_text_weights();
    run.current_img = {};
    run.text_wall_ms = run.denoise_wall_ms = run.vae_decode_wall_ms = 0;
    return true;
}

void Session::finish_image(HostRun& run) {
    text_prompt_ = options.prompt;
    text_steps_ = options.num_steps;
    ++images_done_;

    const double e2e_seconds = (run.text_wall_ms + vae_encode_ms(run) + run.denoise_wall_ms + run.vae_decode_wall_ms) / 1000.0;
    std::cout << std::fixed << std::setprecision(2) << "E2E runtime: " << e2e_seconds << " s" << std::endl;
    if (!options.worker) return;
    if (model_preview::reply_if_stopped(protocol_, request_id_, options.output_path)) return;

    nlohmann::json reply{
        {"id", request_id_},
        {"ok", true},
        {"output", options.output_path},
        {"e2e_seconds", e2e_seconds},
        {"text_encoder_seconds", run.text_wall_ms / 1000.0},
        {"denoising_seconds", run.denoise_wall_ms / 1000.0},
        {"vae_decoder_seconds", run.vae_decode_wall_ms / 1000.0},
        {"request_seconds", time_utils::duration_us(request_start_, time_utils::now()).first / 1e6},
        {"reused", images_done_ > 1},
        {"text_cached", run.reuse_text}
    };
    if (!options.input_images.empty()) reply["vae_encoder_seconds"] = vae_encode_ms(run) / 1000.0;
    protocol_ << reply.dump() << std::endl;
}
