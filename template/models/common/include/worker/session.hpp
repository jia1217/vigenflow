#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "ops/utils.hpp"
#include "pipeline.hpp"
#include "worker/memory_check.hpp"
#include "worker/options.hpp"

// Everything around the model: options, memory check, LoRA files, and the requests that the
// web server sends to a kept worker.
class Session {
public:
    HostOptions options;
    std::filesystem::path text_weights, denoising_weights, vae_weights;
    std::unique_ptr<lora_bfp::Lora> lora;

    Session();
    ~Session();

    // Returns an exit code when the process should stop here.
    std::optional<int> start(int argc, const char* argv[]);

    HostRun make_run(HostNpu& npu, HostWeights& weights);

    // Prepare the next image. False when there is none left.
    bool next_image(HostRun& run);

    // Print the times and, for a worker, answer the request.
    void finish_image(HostRun& run);

private:
    std::ostream protocol_;  // the real stdout. A worker sends JSON here and its log to stderr.
    std::jthread parent_watchdog_;
    std::unique_ptr<memory_check::RequestReader> requests_;
    std::vector<std::string> release_args_;
    Tokenizers tokenizers_;

    nlohmann::json request_id_ = nullptr;
    time_utils::time_point request_start_;
    size_t images_done_ = 0;
    // A repeated prompt and step count can reuse the previous text outputs.
    std::string text_prompt_;
    int text_steps_ = -1;
};
