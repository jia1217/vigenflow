#include "worker/options.hpp"

#include <boost/program_options.hpp>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>

#include "model.hpp"
#include "worker/preview.hpp"
#include "worker/reference_images.hpp"
#include "worker/vgf_live_preview.hpp"

namespace po = boost::program_options;
namespace fs = std::filesystem;

std::optional<int> parse_host_options(int argc, const char* argv[], HostOptions& options) {
    const std::string weights_help = std::string(model::title) + " NPU weights directory (" + model::denoising_weights +
                                     "/, " + model::text_weights + "/, " + model::vae_weights + "/)";
    const std::string steps_help = std::string("Number of sample steps (") + model::title + ": " +
                                   memory_check::allowed_steps() + ")";
    const std::string references_help = "Edit these images instead of generating one: 1 to " +
        std::to_string(model::max_references) + " files, PNG, JPEG or BMP, sides 16..2048, cropped to multiples of 16";
    const std::string noise_help = std::string("Starting noise, ") + (model::noise_shape ? model::noise_shape : "") +
                                   " bf16, instead of --seed (or set FLUX_NOISE_BIN)";
    try {
        po::options_description desc("Allowed options", 110, 55);
        desc.add_options()
            ("help,h", "Show this help message and exit")
            ("output,o", po::value<std::string>(&options.output_path),
                "Path to save the generated image")
            ("weights_path,w", po::value<std::string>(&options.weights_path),
                weights_help.c_str())
            ("npu_files_path,n", po::value<std::string>(&options.npu_files_path)->default_value(options.npu_files_path),
                "NPU files directory (text_files/, denoising_files/, attention_runtime_files/, vae_runtime_files/)")
            ("prompt,p", po::value<std::string>(&options.prompt),
                "Text description of the image (omitted = built-in demo prompt)")
            ;
        if (model::max_references > 0)
            desc.add_options()
                ("input_image,i", po::value<std::vector<std::string>>(&options.input_images)->multitoken()->composing(),
                    references_help.c_str());
        desc.add_options()
            ("height,H", po::value<int>(&options.image_H)->default_value(options.image_H),
                "Output height: multiple of 16, 16..2048")
            ("width,W", po::value<int>(&options.image_W)->default_value(options.image_W),
                "Output width: multiple of 16, 16..2048")
            ("seed", po::value<int>(&options.seed)->default_value(options.seed), "Random seed")
            ("steps", po::value<int>(&options.num_steps)->default_value(options.num_steps),
                steps_help.c_str())
            ("lora", po::value<std::vector<std::string>>(&options.lora_args)->composing(),
                "LoRA to merge: a name from --lora_config, a .safetensors file, or none (repeat for several)")
            ("lora_scale", po::value<float>(&options.lora_scale)->default_value(1.0f),
                "LoRA strength (when given, replaces the scales in --lora_config)")
            ("lora_config", po::value<std::string>(&options.lora_config)->default_value(options.lora_config),
                "LoRA list: names, files, scales, trigger words, download sources, which are enabled")
            ("list_loras", po::bool_switch(&options.list_loras), "Show the LoRAs in --lora_config and exit")
            ("preview", po::value<std::string>(&vgf_preview::options().path),
                "Save rough JPEGs while denoising as <name>_<step>.jpg")
            ("preview_interval", po::value<int>(&vgf_preview::options().interval)->default_value(1),
                "Steps between preview images")
            ("preview_size", po::value<int>(&vgf_preview::options().size)->default_value(256),
                "Longest preview side in pixels: 16..2048");

        // Diagnostic noise input and server worker flags stay accepted outside the public help list.
        po::options_description extra;
        if (model::noise_shape)
            extra.add_options()("noise", po::value<std::string>(&options.noise_path), noise_help.c_str());
        extra.add_options()
            ("worker", po::bool_switch(&options.worker),
                "Read JSON requests from stdin until EOF (with --keep_denoising)")
            ("keep_denoising", po::bool_switch(&options.keep_denoising),
                "--worker: keep only the denoising weights between images; "
                "the text encoder and VAE decoder load and free for each image")
            ("worker_balanced", po::bool_switch(&options.worker_balanced),
                "--worker: serve each request in its own process and keep nothing loaded")
            ("worker_input", po::value<std::string>(&options.worker_input),
                "--worker: requests read before this start");

        // An unquoted prompt would otherwise drop every word after the first.
        std::vector<std::string> stray;
        extra.add_options()("stray", po::value<std::vector<std::string>>(&stray));
        po::positional_options_description positional;
        positional.add("stray", -1);

        po::options_description all;
        all.add(desc).add(extra);
        po::variables_map parsed;
        po::store(po::command_line_parser(argc, argv).options(all).positional(positional).run(), parsed);
        po::notify(parsed);

        if (!stray.empty()) {
            std::cerr << "Error: unexpected argument \"" << stray.front()
                      << "\" (put the prompt in quotes: -p \"a cat sitting on a sofa\")\n";
            return 1;
        }
        const bool edit = !options.input_images.empty();
        if (edit) check_references(options.input_images);
        if (!parsed.count("prompt")) options.prompt = edit ? model::default_edit_prompt : model::default_prompt;
        if (edit && parsed["lora_config"].defaulted()) options.lora_config = HostOptions::edit_lora_config;
        options.lora_scale_given = !parsed["lora_scale"].defaulted();
        if (parsed.count("help")) {
            std::cout << "usage: ./run.exe [options]\n\n" << desc << "\n";
            return 0;
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\nRun with --help for usage information.\n";
        return 1;
    }
    return std::nullopt;
}

std::optional<int> validate_host_options(HostOptions& options) {
    if (vgf_preview::options().interval < 1 ||
        vgf_preview::options().size < 16 ||
        vgf_preview::options().size > 2048) {
        std::cerr << "Error: --preview_interval must be at least 1 and --preview_size 16..2048\n";
        return 2;
    }
    if (options.worker && vgf_preview::options().enabled()) {
        std::cerr << "Error: --preview cannot be used with --worker (send preview in each request)\n";
        return 2;
    }
    if (options.worker && !options.keep_denoising && !options.worker_balanced) {
        std::cerr << "Error: --worker requires --keep_denoising\n";
        return 1;
    }
    return std::nullopt;
}

static fs::path executable_dir() {
    std::error_code error;
    const auto exe = fs::read_symlink("/proc/self/exe", error);
    if (error) return fs::current_path();
    return exe.parent_path();
}

static void resolve_one_path(std::string& path, bool prefer_worker_folder) {
    if (path.empty() || fs::path(path).is_absolute() || fs::exists(path)) return;
    const auto beside_exe = (executable_dir() / path).lexically_normal();
    if (fs::exists(beside_exe) || prefer_worker_folder) path = beside_exe.string();
}

void resolve_host_paths(HostOptions& options) {
    const HostOptions defaults;
    resolve_one_path(options.weights_path, options.weights_path == defaults.weights_path);
    resolve_one_path(options.npu_files_path, options.npu_files_path == defaults.npu_files_path);
    resolve_one_path(options.lora_config, options.lora_config == defaults.lora_config ||
                                                 options.lora_config == HostOptions::edit_lora_config);
    if (!options.noise_path.empty()) resolve_one_path(options.noise_path, false);
}

static bool missing_path(const fs::path& path, const char* what) {
    if (fs::exists(path)) return false;
    std::cerr << "Error: " << what << " not found: " << path << "\n";
    return true;
}

std::optional<int> require_host_inputs(const HostOptions& options) {
    const fs::path weights = options.weights_path;
    const fs::path npu = options.npu_files_path;
    bool missing = false;
    if (missing_path(weights, "weights directory")) {
        missing = true;
    } else {
        missing |= missing_path(weights / model::text_weights, "text encoder weights");
        missing |= missing_path(weights / model::denoising_weights, "denoising weights");
        missing |= missing_path(weights / model::vae_weights, "VAE weights");
        if (!options.input_images.empty())
            missing |= missing_path(weights / model::vae_encoder_weights, "VAE encoder weights");
        for (const auto& [file, what] : model::tokenizer_files)
            missing |= missing_path(weights / model::text_weights / file, what);
    }
    missing |= missing_path(npu, "NPU files directory");
    if (!options.noise_path.empty()) missing |= missing_path(options.noise_path, "noise file");
    if (missing) {
        std::cerr << "Install converted weights and NPU programs, or pass --weights_path and --npu_files_path.\n"
                  << "From the project root: make weights MODEL=" << model::folder << "\n"
                  << "For the NPU programs, see \"Get the NPU programs\" in README.md.\n"
                  << "Then run from models/" << model::folder << ", or pass absolute paths.\n";
        return 1;
    }

    const fs::path output = options.output_path;
    if (output.has_parent_path()) {
        std::error_code error;
        fs::create_directories(output.parent_path(), error);
        if (error) {
            std::cerr << "Error: cannot create output directory " << output.parent_path()
                      << ": " << error.message() << "\n";
            return 1;
        }
    }
    return std::nullopt;
}

std::vector<std::string> worker_restart_args(const HostOptions& options) {
    std::vector<std::string> args = {
        "--weights_path", options.weights_path,
        "--npu_files_path", options.npu_files_path,
        "--height", std::to_string(options.image_H),
        "--width", std::to_string(options.image_W),
        "--lora_config", options.lora_config
    };
    for (const auto& lora : options.lora_args) {
        args.insert(args.end(), {"--lora", lora});
    }
    if (options.lora_scale_given) {
        std::ostringstream scale;
        scale << std::setprecision(9) << options.lora_scale;
        args.insert(args.end(), {"--lora_scale", scale.str()});
    }
    if (!options.noise_path.empty()) {
        args.insert(args.end(), {"--noise", options.noise_path});
    }
    return args;
}

std::optional<int> apply_memory_policy(HostOptions& options,
                                       std::ostream& protocol,
                                       memory_check::RequestReader& requests,
                                       const std::vector<std::string>& worker_args) {
    if (options.worker && options.worker_balanced) {
        return memory_check::serve_requests_in_balanced_runs(
            protocol, requests, worker_args, options.image_H, options.image_W,
            std::string(model::default_prompt), options.seed, options.num_steps);
    }

    const auto memory = memory_check::read_meminfo();
    if (!memory) return std::nullopt;

    using memory_check::gib;
    const double references = reference_megapixels(options.input_images);
    const double balanced_need = memory_check::balanced_gib(options.image_H, options.image_W, references);
    const double need = options.keep_denoising ? balanced_need + model::kept_weights_gib : balanced_need;
    const std::string mode_name = options.keep_denoising ? "keep-denoising" : "balanced";
    std::cout << "Memory check: " << gib(memory->available_gib) << " available of " << gib(memory->total_gib)
              << "; " << mode_name << " mode at " << options.image_W << "x" << options.image_H
              << " needs about " << gib(need) << std::endl;

    const double headroom = memory_check::headroom_gib(*memory);
    if (options.keep_denoising && memory->available_gib < need + headroom) {
        std::cout << "Not enough memory for " << mode_name << " mode (it needs " << gib(need + headroom)
                  << " available); using balanced mode, about "
                  << gib(balanced_need) << std::endl;
        options.keep_denoising = false;
        if (options.worker) {
            return memory_check::serve_requests_in_balanced_runs(
                protocol, requests, worker_args, options.image_H, options.image_W,
                std::string(model::default_prompt), options.seed, options.num_steps);
        }
    }
    if (!options.keep_denoising && memory->available_gib < balanced_need) {
        std::cerr << "Error: "
                  << memory_check::not_enough_memory(memory->available_gib, options.image_H, options.image_W, references)
                  << std::endl;
        return 1;
    }
    return std::nullopt;
}

std::unique_ptr<lora_bfp::Lora> load_selected_loras(const HostOptions& options,
                                                    const std::vector<lora_bfp::LoraEntry>& lora_list,
                                                    const fs::path& text_weights_path,
                                                    const fs::path& denoising_weights_path) {
    std::vector<std::string> lora_notes;
    const auto lora_specs = lora_bfp::select_loras(
        lora_list, options.lora_config, options.lora_args,
        options.lora_scale_given ? std::optional<float>(options.lora_scale) : std::nullopt,
        lora_notes);
    if (lora_specs.empty()) return nullptr;

    const char* rounding = std::getenv("FLUX_LORA_ROUNDING");
    auto lora = std::make_unique<lora_bfp::Lora>(
        lora_specs,
        model::lora_dirs(text_weights_path, denoising_weights_path),
        rounding && std::string(rounding) == "stochastic" ? lora_bfp::Rounding::stochastic
                                                          : lora_bfp::Rounding::nearest,
        model::lora_arch);
    std::cout << lora->summary() << "\n";
    for (const auto& note : lora_notes) std::cout << note << "\n";
    return lora;
}

WorkerRead read_worker_request(HostOptions& options,
                               memory_check::RequestReader& requests,
                               const std::vector<std::string>& release_args,
                               std::ostream& protocol,
                               nlohmann::json& request_id) {
    std::string line;
    if (!requests.next(line, [&] { memory_check::release_if_low(release_args, requests.unread(), protocol); })) {
        return WorkerRead::end;
    }
    memory_check::release_if_low(release_args, line + '\n' + requests.unread(), protocol);
    try {
        const auto request = nlohmann::json::parse(line);
        request_id = request.value("id", nlohmann::json(nullptr));
        memory_check::check_request_fields(request);
        const auto next_images = request_references(request);
        // References need larger buffers than the ones this worker was started for.
        if (!next_images.empty())
            memory_check::release_if_low(release_args, line + '\n' + requests.unread(), protocol,
                memory_check::balanced_gib(options.image_H, options.image_W, reference_megapixels(next_images)) -
                memory_check::balanced_gib(options.image_H, options.image_W));
        const auto next_preview = request.contains("preview") && !request.at("preview").is_null()
            ? vgf_preview::parse_request(request.at("preview")) : vgf_preview::Options{};
        const auto next_prompt = request.value("prompt", std::string(next_images.empty() ? model::default_prompt
                                                                                              : model::default_edit_prompt));
        const auto next_output = request.at("output").get<std::string>();
        const auto next_seed = request.value("seed", options.seed);
        const auto next_steps = request.value("steps", options.num_steps);
        if (next_prompt.empty() || next_output.empty() || !memory_check::steps_allowed(next_steps)) {
            throw std::runtime_error("prompt/output must be nonempty and steps must be " +
                                     memory_check::allowed_steps());
        }
        options.prompt = next_prompt;
        options.input_images = next_images;
        options.output_path = next_output;
        options.seed = next_seed;
        options.num_steps = next_steps;
        vgf_preview::options() = next_preview;
        vgf_preview::sink() = [&protocol, request_id](int step, int steps, const std::string& file) {
            protocol << nlohmann::json{{"id", request_id}, {"event", "preview"}, {"step", step},
                                       {"steps", steps}, {"path", file}}.dump() << std::endl;
        };
        model_preview::request_begin(options.prompt);
        return WorkerRead::request;
    } catch (const std::exception& error) {
        protocol << nlohmann::json{{"id", request_id}, {"ok", false}, {"error", error.what()}}.dump() << std::endl;
        return WorkerRead::bad_line;
    }
}
