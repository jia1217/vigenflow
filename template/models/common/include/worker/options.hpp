#pragma once

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model.hpp"
#include "worker/lora_config.hpp"
#include "worker/memory_check.hpp"

// Command-line and worker-request state for one run.
struct HostOptions {
    std::string weights_path = std::string("../all_model_weights/") + model::folder;
    std::string npu_files_path = std::string("../all_npu_files/") + model::folder;
    std::string output_path = "./images/output.png";
    std::string noise_path = model::noise_shape && std::getenv("FLUX_NOISE_BIN") ? std::getenv("FLUX_NOISE_BIN") : "";
    std::string prompt;
    std::vector<std::string> input_images;  // reference images: the run is an edit
    int seed = model::default_seed;
    int num_steps = model::default_steps;
    int image_H = 1024;
    int image_W = 1024;
    std::vector<std::string> lora_args;
    float lora_scale = 1.0f;
    std::string lora_config = "loras.jsonc";
    static constexpr const char* edit_lora_config = "loras_edit.jsonc";  // the default for an edit
    bool list_loras = false;
    bool lora_scale_given = false;
    bool worker = false;
    bool keep_denoising = false;
    bool worker_balanced = false;
    std::string worker_input;
};

enum class WorkerRead { request, bad_line, end };

// Returns an exit code when the process should stop here: 0 for --help, 1 for a bad command line.
std::optional<int> parse_host_options(int argc, const char* argv[], HostOptions& options);
std::optional<int> validate_host_options(HostOptions& options);

// If a relative path is missing from the current directory, look beside run.exe.
void resolve_host_paths(HostOptions& options);

// Returns 1 when weights, tokenizers, NPU programs, or the output folder are missing.
std::optional<int> require_host_inputs(const HostOptions& options);

std::vector<std::string> worker_restart_args(const HostOptions& options);

// Returns an exit code when memory policy finishes the process here.
std::optional<int> apply_memory_policy(HostOptions& options,
                                       std::ostream& protocol,
                                       memory_check::RequestReader& requests,
                                       const std::vector<std::string>& worker_args);

std::unique_ptr<lora_bfp::Lora> load_selected_loras(const HostOptions& options,
                                                    const std::vector<lora_bfp::LoraEntry>& lora_list,
                                                    const std::filesystem::path& text_weights_path,
                                                    const std::filesystem::path& denoising_weights_path);

// Reads one JSON request into options. A bad line is reported and the worker keeps reading.
WorkerRead read_worker_request(HostOptions& options,
                               memory_check::RequestReader& requests,
                               const std::vector<std::string>& release_args,
                               std::ostream& protocol,
                               nlohmann::json& request_id);
