#include "worker.hpp"

#include "file_utils.hpp"
#include "lora_list.hpp"
#include "server_config.hpp"

// Boost 1.86+ moved the classic process API under boost/process/v1/.
#if __has_include(<boost/process/v1/child.hpp>)
#include <boost/process/v1/args.hpp>
#include <boost/process/v1/child.hpp>
#include <boost/process/v1/cmd.hpp>
#include <boost/process/v1/io.hpp>
#include <boost/process/v1/pipe.hpp>
#include <boost/process/v1/start_dir.hpp>
namespace bp = boost::process::v1;
#else
#include <boost/process/args.hpp>
#include <boost/process/child.hpp>
#include <boost/process/cmd.hpp>
#include <boost/process/io.hpp>
#include <boost/process/pipe.hpp>
#include <boost/process/start_dir.hpp>
namespace bp = boost::process;
#endif

#include <nlohmann/json.hpp>

#include <boost/gil/extension/io/bmp.hpp>
#include <boost/gil/extension/io/png.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#endif
#include <memory>
#include <optional>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <mutex>

namespace fs = std::filesystem;

namespace server {

namespace {

struct ProgressTiming {
    double elapsed_seconds = 0.0;
    double seconds_per_step = 0.0;
    double total_seconds = 0.0;  // seconds_per_step x steps done
};

// Parse the last "<label>:  NN%|....| i/N [mm:ss<mm:ss, X.XXs/it]" line printed by run.exe.
std::optional<ProgressTiming> parse_progress_timing(
    const std::string& output,
    const std::string& label) {
    const std::regex re(
        label +
        R"(:\s+\d+%\|[^\r\n]*\|\s+(\d+)/\d+\s+\[(\d+):(\d+)<[^\]\r\n]*,\s*([0-9]+\.?[0-9]*)s/it\])");

    std::optional<ProgressTiming> result;
    for (std::sregex_iterator it(output.begin(), output.end(), re), end; it != end; ++it) {
        ProgressTiming timing;
        timing.elapsed_seconds =
            std::stoi((*it)[2].str()) * 60.0 + std::stoi((*it)[3].str());
        timing.seconds_per_step = std::stod((*it)[4].str());
        timing.total_seconds = timing.seconds_per_step * std::stoi((*it)[1].str());
        result = timing;
    }
    return result;
}

// Reference encoding time: the sum over every finished "VAE Encoder: 100%|...| N/N [..., X.XXs/it]" line,
// X * N each. FLUX.2 Edit prints one 1/1 line per reference, FLUX.3 one N/N line for all of them.
std::optional<double> parse_vae_encoder_seconds(const std::string& output) {
    static const std::regex re(
        R"(VAE Encoder:\s+\d+%\|[^\r\n]*\|\s+(\d+)/(\d+)\s+\[[^\]\r\n]*,\s*([0-9]+\.?[0-9]*)s/it\])");
    std::optional<double> total;
    for (std::sregex_iterator it(output.begin(), output.end(), re), end; it != end; ++it) {
        const int done = std::stoi((*it)[1].str());
        const int count = std::stoi((*it)[2].str());
        if (done != count) continue;  // an unfinished bar would be counted twice
        total = total.value_or(0.0) + std::stod((*it)[3].str()) * count;
    }
    return total;
}

// Parse run.exe's "E2E runtime: <value><unit>" or "E2E time: <value> s" line (the Windows FLUX.1, Z-Image and
// FLUX.2 edit workers print the latter).
std::optional<double> parse_e2e_runtime_seconds(const std::string& output) {
    static const std::regex re(R"(E2E\s+(?:runtime|time):\s*([0-9]+(?:\.[0-9]+)?)\s*(us|ms|s)?)");

    std::optional<double> result;
    for (std::sregex_iterator it(output.begin(), output.end(), re), end; it != end; ++it) {
        double value = std::stod((*it)[1].str());
        const std::string unit = (*it)[2].matched ? (*it)[2].str() : "ms";
        if (unit == "us") {
            value /= 1000000.0;
        } else if (unit == "ms") {
            value /= 1000.0;
        }
        result = value;
    }
    return result;
}

GenerationTimingInfo parse_generation_timing_info(const std::string& output) {
    GenerationTimingInfo timing;

    if (const auto text_timing = parse_progress_timing(output, "Text Encoder")) {
        timing.text_encoder_seconds = text_timing->total_seconds;  // Wan2.2 prints one step per layer
    }
    timing.vae_encoder_seconds = parse_vae_encoder_seconds(output);
    if (const auto denoising_timing = parse_progress_timing(output, "Denoising")) {
        timing.denoising_seconds_per_step = denoising_timing->seconds_per_step;
        timing.denoising_total_seconds = denoising_timing->elapsed_seconds;
    }
    if (const auto vae_timing = parse_progress_timing(output, "VAE Decoder")) {
        timing.vae_decoder_seconds = vae_timing->total_seconds;  // and one per part of the video
    }
    timing.e2e_runtime_seconds = parse_e2e_runtime_seconds(output);

    return timing;
}

#ifdef _WIN32
// Quote one argument so the worker's C runtime splits the command line back into the same
// argv element, including quotes, trailing backslashes and newlines in prompts.
std::string quote_windows_arg(const std::string& arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string quoted = "\"";
    for (auto it = arg.begin();; ++it) {
        std::size_t backslashes = 0;
        while (it != arg.end() && *it == '\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            quoted.append(backslashes * 2, '\\');  // before the closing quote
            break;
        }
        if (*it == '"') {
            quoted.append(backslashes * 2 + 1, '\\');
        } else {
            quoted.append(backslashes, '\\');
        }
        quoted.push_back(*it);
    }
    quoted.push_back('"');
    return quoted;
}
#endif

// The worker process making the current image, for stop_generation(). Set while it runs.
struct Running {
    int pid = 0;
    const config::ModelConfig* model = nullptr;
    bool stop_requested = false;
#ifdef _WIN32
    HANDLE stop_event = nullptr;  // named Local\vgf-stop-<pid>: the worker stops when it is set
#endif
};
std::mutex running_mutex;
Running running;

class RunningScope {
public:
    RunningScope(int pid, const config::ModelConfig& model) {
        std::lock_guard lock(running_mutex);
        running = {pid, &model, false};
#ifdef _WIN32
        if (model.supports_cancel) {
            // Windows has no SIGUSR1: the worker waits on a named auto-reset event. Created (and cleared
            // of a late Stop from the previous request) before a kept worker gets the next request.
            const auto name = "Local\\vgf-stop-" + std::to_string(pid);
            running.stop_event = CreateEventA(nullptr, FALSE, FALSE, name.c_str());
            if (running.stop_event) ResetEvent(running.stop_event);
        }
#endif
    }
    ~RunningScope() {
        std::lock_guard lock(running_mutex);
#ifdef _WIN32
        if (running.stop_event) CloseHandle(running.stop_event);
#endif
        running = {};
    }
    bool stop_requested() const {
        std::lock_guard lock(running_mutex);
        return running.stop_requested;
    }
};

// Preview frames for an output file: the worker writes <stem>_preview_<step>.jpg next to it.
std::string preview_path(const std::string& output) {
    const fs::path path(output);
    return (path.parent_path() / (path.stem().string() + "_preview.jpg")).string();
}

// A frame the worker reported: passed to the request's callback, then removed. Only files the
// worker was asked to write are read.
void deliver_preview(const GenParams& params, const std::string& output, int step, int steps, const std::string& path) {
    const fs::path base(preview_path(output)), frame(path);
    const std::string prefix = base.stem().string() + "_";
    const std::string name = frame.filename().string();
    if (frame.parent_path() != base.parent_path() || name.rfind(prefix, 0) != 0 || frame.extension() != ".jpg") return;
    if (params.on_preview) {
        try {
            params.on_preview({step, steps, path});
        } catch (const std::exception& e) {
            std::cerr << "[WARN] Preview frame " << step << "/" << steps << " not delivered: " << e.what() << "\n";
        }
    }
    std::error_code ec;
    fs::remove(frame, ec);
}

// "[PREVIEW] 3/12 /path/to/frame.jpg", as a one-shot worker prints each frame.
bool parse_preview_line(const std::string& line, int& step, int& steps, std::string& path) {
    static const std::regex pattern(R"(^\[PREVIEW\] (\d+)/(\d+) (.+)$)");
    std::smatch match;
    if (!std::regex_match(line, match, pattern)) return false;
    try {
        step = std::stoi(match[1].str());
        steps = std::stoi(match[2].str());
    } catch (const std::exception&) {
        return false;
    }
    path = match[3].str();
    return true;
}

// The worker's reason for failing: its last "Error: " or "ERROR: " line, or "" when it printed none.
std::string worker_error_reason(const std::string& output) {
    const auto at_error = output.rfind("Error: "), at_upper = output.rfind("ERROR: ");
    const auto at = at_error == std::string::npos ? at_upper
                  : at_upper == std::string::npos ? at_error : std::max(at_error, at_upper);
    if (at == std::string::npos) return "";
    const auto end = output.find_first_of("\r\n", at);
    return output.substr(at + 7, end == std::string::npos ? end : end - at - 7);
}

// A worker kept running between requests (run.exe --worker --keep_denoising): it holds the denoising
// weights; the text encoder and VAE decoder load and free for each image. One JSON request line per
// image on its stdin, one JSON reply line on its stdout; its progress and messages come on stderr.
struct KeptWorker {
    std::string key;  // executable + startup arguments: another value needs another worker
    std::string model_id;
    bp::opstream requests;
    bp::ipstream replies;
    bp::ipstream log;
    bp::child child;
    std::thread log_reader;
    std::mutex log_mutex;
    std::string recent_log;  // stderr since the current request was sent
    std::string pending_line;  // stderr after the last line end, not printed yet
    std::chrono::steady_clock::time_point last_log_time;
    std::uint64_t next_id = 0;

    // The reply comes on stdout, so the end of this image's stderr (its last timing line) may still be
    // in the pipe. Wait until the log has printed a whole line and stayed quiet briefly (at most 1 s),
    // so the server's own lines come after it instead of in the middle.
    void drain_log() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard lock(log_mutex);
                if (pending_line.empty() &&
                    std::chrono::steady_clock::now() - last_log_time > std::chrono::milliseconds(50))
                    return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::lock_guard lock(log_mutex);
        if (!pending_line.empty()) {
            std::cout << pending_line << "\n" << std::flush;
            pending_line.clear();
        }
    }
};
std::unique_ptr<KeptWorker> kept_worker;  // used only under run_worker's lock

// End the kept worker, if any: it returns at the end of its requests; after 60 s it is killed.
void stop_kept_worker() {
    if (!kept_worker) return;
    auto& worker = *kept_worker;
    if (config::kVerboseConsole) std::cout << "[INFO] Stopping the kept " << worker.model_id << " worker (releases its denoising weights)\n";
    worker.requests.pipe().close();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (worker.child.running() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::error_code ec;
    if (worker.child.running(ec)) worker.child.terminate(ec);
    worker.child.wait(ec);
    if (worker.log_reader.joinable()) worker.log_reader.join();
    kept_worker.reset();
}

// first_prompt: the prompt of the request that starts the worker, so the worker's own start-up line
// ("Prompt = ...") shows it. Not part of the key: later prompts come in the requests.
KeptWorker& kept_worker_for(const config::ModelConfig& model, const std::vector<std::string>& args,
                            const std::string& first_prompt) {
    std::string key = model.worker_exe;
    for (const auto& arg : args) key += '\n' + arg;
    if (kept_worker && (kept_worker->key != key || !kept_worker->child.running())) stop_kept_worker();
    if (kept_worker) {
        if (config::kVerboseConsole) std::cout << "[INFO] Using the kept " << model.id << " worker (denoising weights already loaded)\n";
        return *kept_worker;
    }
#ifndef _WIN32
    // A worker that exits while a request is written to it must not end the server.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    auto worker = std::make_unique<KeptWorker>();
    worker->key = key;
    worker->model_id = model.id;
    std::vector<std::string> start_args = args;
    start_args.insert(start_args.end(), {"--worker", "--keep_denoising"});
    if (!model.is_ideogram() && !first_prompt.empty()) start_args.push_back("--prompt=" + first_prompt);
    if (config::kVerboseConsole) std::cout << "[INFO] Starting a kept " << model.id << " worker; it holds the denoising weights between images\n";
#ifdef _WIN32
    // Quoted as for the one-image run: Boost.Process only doubles embedded quotes.
    std::string command_line = quote_windows_arg(model.worker_exe);
    for (const auto& arg : start_args) command_line += " " + quote_windows_arg(arg);
    worker->child = bp::child(
        bp::cmd(command_line),
        bp::std_in < worker->requests,
        bp::std_out > worker->replies,
        bp::std_err > worker->log,
        bp::start_dir = fs::path(model.worker_exe).parent_path().string());
#else
    worker->child = bp::child(
        model.worker_exe,
        bp::args(start_args),
        bp::std_in < worker->requests,
        bp::std_out > worker->replies,
        bp::std_err > worker->log,
        bp::start_dir = fs::path(model.worker_exe).parent_path().string());
#endif
    KeptWorker* raw = worker.get();
    worker->log_reader = std::thread([raw] {
        char ch = '\0';
        // Printed a whole line at a time ('\r' ends a progress-bar update), so a line is never split.
        while (raw->log.get(ch)) {
            std::lock_guard lock(raw->log_mutex);
            raw->recent_log.push_back(ch);
            raw->pending_line.push_back(ch);
            raw->last_log_time = std::chrono::steady_clock::now();
            if (ch == '\n' || ch == '\r') {
                std::cout << raw->pending_line << std::flush;
                raw->pending_line.clear();
            }
        }
        std::lock_guard lock(raw->log_mutex);
        if (!raw->pending_line.empty()) std::cout << raw->pending_line << "\n" << std::flush;
        raw->pending_line.clear();
    });
    kept_worker = std::move(worker);
    return *kept_worker;
}

// One image in the kept worker. args: the worker's startup arguments (no prompt, seed, steps or output).
// references: an edit model's reference images, sent with each request (not startup arguments).
GenerationTimingInfo run_in_kept_worker(const config::ModelConfig& model, const std::vector<std::string>& args,
                                        const GenParams& params, const std::string& output,
                                        const std::vector<std::string>& references) {
    auto& worker = kept_worker_for(model, args, params.prompt);
    {
        std::lock_guard lock(worker.log_mutex);
        worker.recent_log.clear();
    }
    nlohmann::json request = {{"id", ++worker.next_id}, {"seed", params.seed}, {"output", output}};
    request["steps"] = params.steps;
    if (params.preview_interval > 0 && model.supports_preview) {
        request["preview"] = {{"path", preview_path(output)}, {"interval", params.preview_interval},
                              {"size", params.preview_size}};
    }
    if (!params.prompt.empty()) request["prompt"] = params.prompt;
    if (!references.empty()) request["input_image"] = references;
    // Kandinsky: scale (or square size) and creativity change per image, so they go in the request.
    if (!model.upscale_factors.empty()) {
        if (params.upscale_factor > 0) request["scale"] = params.upscale_factor;
        else request["upscaling_size"] = params.width;
        if (params.strength >= 0) request["creativity"] = params.strength;
    }
    RunningScope scope(static_cast<int>(worker.child.id()), model);
    worker.requests << request.dump() << std::endl;

    std::string line;
    while (worker.requests && std::getline(worker.replies, line)) {
        nlohmann::json reply;
        if (!line.empty() && line.front() == '{') reply = nlohmann::json::parse(line, nullptr, false);
        if (!reply.is_object() || reply.value("id", nlohmann::json()) != request["id"]) {
            std::lock_guard lock(worker.log_mutex);  // not this request's reply; whole line, between log lines
            std::cout << line << "\n" << std::flush;
            continue;
        }
        if (reply.contains("event")) {  // {"event": "preview", "step", "steps", "path"} before the reply
            const nlohmann::json none;
            if (reply["event"] == "preview" && reply.value("step", none).is_number_integer() &&
                reply.value("steps", none).is_number_integer() && reply.value("path", none).is_string()) {
                deliver_preview(params, output, reply["step"].get<int>(), reply["steps"].get<int>(),
                                reply["path"].get<std::string>());
            }
            continue;
        }
        worker.drain_log();
        if (!reply.value("ok", false) && reply.value("cancelled", false)) throw GenerationStopped();
        if (!reply.value("ok", false)) {
            throw std::runtime_error(reply.value("error", std::string("the worker could not make this ") + (model.video ? "video" : "image")));
        }
        auto seconds = [&](const char* key) -> std::optional<double> {
            if (reply.contains(key) && reply[key].is_number()) return reply[key].get<double>();
            return std::nullopt;
        };
        GenerationTimingInfo timing;
        timing.text_encoder_seconds = seconds("text_encoder_seconds");
        timing.vae_encoder_seconds = seconds("vae_encoder_seconds");
        timing.denoising_total_seconds = seconds("denoising_seconds");
        if (timing.denoising_total_seconds && params.steps > 0) {
            timing.denoising_seconds_per_step = *timing.denoising_total_seconds / params.steps;
        }
        timing.vae_decoder_seconds = seconds("vae_decoder_seconds");
        timing.e2e_runtime_seconds = seconds("e2e_seconds");
        return timing;
    }
    // The worker ended (or its input closed) without a reply.
    std::string log;
    {
        std::lock_guard lock(worker.log_mutex);
        log = worker.recent_log;
    }
    stop_kept_worker();
    const auto reason = worker_error_reason(log);
    throw std::runtime_error(reason.empty() ? "the kept " + std::string(model.id) + (model.video ? " worker stopped without a video" : " worker stopped without an image")
                                            : reason);
}

}  // namespace

WorkerResult run_worker(const GenParams& params) {
    // Also serialize direct callers: all workers share one NPU.
    static std::mutex worker_mutex;
    std::lock_guard worker_lock(worker_mutex);
    const auto& model = *params.model;
    // Name the install command instead of the first file the worker cannot open.
    // Ideogram's worker finds its weights itself, so it has no folder here.
    std::error_code weights_error;  // an unreadable folder counts as missing
    if (*model.weights_directory && !fs::is_directory(model.weights_path, weights_error)) {
#ifdef _WIN32
        const std::string installer = "prepare\\prepare_base.exe";
#else
        const std::string installer = "prepare/prepare_base.exe";
#endif
        throw std::runtime_error("The weights of " + std::string(model.id) + " are not installed (no folder " +
                                 model.weights_path + "). Run `" + installer + " --only " + model.weights_directory +
                                 "` in the VigenFlow folder, then try again.");
    }
    ensure_output_dir();

    static std::atomic<std::uint64_t> job_counter{0};
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();

    // Most workers write BMP output, encoded as PNG below; a writes_png worker's file is the response.
    // Video models write an MP4, served as is.
    const std::string filename = "output_" + std::to_string(ms) + "_" + std::to_string(++job_counter) +
                                 (model.video ? ".mp4" : model.writes_png ? ".png" : ".bmp");
    const std::string fullpath = (fs::path(config::output_dir) / filename).string();

    std::vector<std::string> reference_paths = params.input_images;
    if (reference_paths.empty() && !params.input_image.empty()) reference_paths.push_back(params.input_image);

    // One --input_image followed by every path. Repeating the flag is a different option.
    const std::string& npu_files = model.npu_files_path;

    std::vector<std::string> exec_args;
    if (!model.weights_path.empty()) {
        exec_args.insert(exec_args.end(), {model.is_ideogram() ? "--text-weights" : "--weights_path", model.weights_path});
    }
    if (!npu_files.empty()) {
        exec_args.insert(exec_args.end(), {"--npu_files_path", npu_files});
    }
    if (model.upscales) {
        // The image, the square side, the seed and the output; no prompt, steps or LoRAs.
        // SeedVR2 gets the image already resized to the square by the server. Kandinsky gets
        // the original (native reference) so it can pick its enhancement or upscaling strength.
        if (reference_paths.empty()) throw std::logic_error("upscale request without an input image");
        exec_args.insert(exec_args.end(), {"--input_image", reference_paths.front()});
        if (params.upscale_factor > 0)
            exec_args.insert(exec_args.end(), {"--scale", std::to_string(params.upscale_factor)});
        else
            exec_args.insert(exec_args.end(), {"--upscaling_size", std::to_string(params.width)});
        if (params.strength >= 0) exec_args.insert(exec_args.end(), {"--creativity", std::to_string(params.strength)});
    }
    if (!params.prompt.empty() && !model.upscales) {
        // One argv element preserves quotes, newlines and leading option-like text.
        exec_args.push_back("--prompt=" + params.prompt);
    }
    if (model.edits_image && !model.upscales) {
        if (reference_paths.empty()) throw std::logic_error("edit request without an input image");
        exec_args.push_back("--input_image");
        exec_args.insert(exec_args.end(), reference_paths.begin(), reference_paths.end());
    }
    // Qwen's compiled default is 1488x848, so its requested size is always sent.
    // Other workers omit 1024x1024 because some of them have no size options.
    if (!model.upscales && (model.native_references || model.video || params.width != config::kImageWidth ||
                            params.height != config::kImageHeight)) {
        exec_args.insert(exec_args.end(), {
            "--height", std::to_string(params.height), "--width", std::to_string(params.width)});
    }
    if (params.resize_references) exec_args.push_back("--resize-references");
    std::string loras;
    if (params.loras && !model.upscales && !model.is_ideogram()) {
        if (params.loras->empty()) exec_args.insert(exec_args.end(), {"--lora", "none"});
        for (const auto& name : *params.loras) {
            exec_args.insert(exec_args.end(), {"--lora", name});
            loras += (loras.empty() ? "" : ",") + name;
        }
    }
    exec_args.insert(exec_args.end(), {"--seed", std::to_string(params.seed)});
    if (model.video) {
        exec_args.insert(exec_args.end(), {"--num_frames", std::to_string(params.num_frames), "--frame_rate",
                                           std::to_string(params.frame_rate)});
        if (!reference_paths.empty()) {
            exec_args.push_back(std::string(model.id) == "minimax-h3" ? "--first_image" : "--image");
            exec_args.push_back(reference_paths.front());
        }
        if (!params.input_last_image.empty()) {
            exec_args.insert(exec_args.end(), {"--last_image", params.input_last_image});
        }
    } else if (!model.upscales) {
        exec_args.insert(exec_args.end(), {"--steps", std::to_string(params.steps)});
    }
    exec_args.insert(exec_args.end(), {"--output", fullpath});

    if (config::kVerboseConsole) {
        std::cout << "[INFO] Model: " << model.id << "\n";
        std::cout << "[INFO] Starting " << model.worker_exe << " (seed=" << params.seed
                  << ", steps=" << params.steps << ", size=" << params.width << "x" << params.height
                  << (model.video ? ", frames=" + std::to_string(params.num_frames) + " at " +
                                        std::to_string(params.frame_rate) + " fps" : "")
                  << (model.edits_image ? ", references=" + std::to_string(reference_paths.size()) : "")
                  << (model.video && !reference_paths.empty() ? ", image to video" : "")
                  << (model.video && !params.input_last_image.empty() ? ", last frame" : "")
                  << (params.resize_references ? ", resize-references" : "")
                  << (params.loras ? ", loras=" + (loras.empty() ? std::string("none") : loras) : "") << ")\n";
        std::cout << "[INFO] Output path: " << fullpath << "\n";
    } else {
        // Beta 7 console: what this request generates; the worker's progress and timings follow.
        // Without a list the worker applies the LoRAs its configuration enables by default.
        std::string lora_names;
        if (params.loras) {
            for (const auto& name : *params.loras) lora_names += (lora_names.empty() ? "" : ", ") + name;
        } else if (!model.upscales && !model.video) {
            try {
                if (const auto defaults = read_loras(model))
                    for (const auto& lora : *defaults)
                        if (lora.enabled) lora_names += (lora_names.empty() ? "" : ", ") + lora.name;
            } catch (const std::exception&) { lora_names = "default"; }
        }
        std::cout << "[INFO] Model: " << model.id << " | Size: " << params.width << "x" << params.height;
        if (model.video) {
            std::cout << " | Frames: " << params.num_frames << " at " << params.frame_rate << " fps";
        } else if (!model.upscales) {
            std::cout << " | LoRAs: " << (lora_names.empty() ? "none" : lora_names);
        }
        std::cout << "\n" << std::flush;
    }

    const auto start_time = std::chrono::steady_clock::now();
    GenerationTimingInfo timing;
    const bool use_kept_worker = params.keep_denoising && model.keep_denoising;
    if (use_kept_worker) {
        // Startup arguments: everything but the per-image prompt, seed, steps, output and (edit models,
        // the upscaler, video models) input images; those go in each request. The upscaler takes one image,
        // a video model its start image or none.
        const bool request_references = model.edits_image || model.video;
        const std::vector<std::string> request_images =
            model.upscales && !reference_paths.empty() ? std::vector<std::string>{reference_paths.front()}
                                                      : reference_paths;
        std::vector<std::string> kept_args;
        for (std::size_t i = 0; i < exec_args.size(); ++i) {
            const auto& arg = exec_args[i];
            if (arg.rfind("--prompt=", 0) == 0) continue;
            if (arg == "--seed" || arg == "--steps" || arg == "--output") { ++i; continue; }
            if (request_references && arg == "--input_image") { i += request_images.size(); continue; }
            if (model.video && arg == "--image") { ++i; continue; }
            if (!model.upscale_factors.empty() &&
                (arg == "--scale" || arg == "--upscaling_size" || arg == "--creativity")) { ++i; continue; }
            kept_args.push_back(arg);
        }
        try {
            timing = run_in_kept_worker(model, kept_args, params, fullpath,
                                        request_references ? request_images : std::vector<std::string>{});
        } catch (...) {
            cleanup_generated_image(fullpath, false);
            throw;
        }
        if (!fs::exists(fullpath)) throw std::runtime_error(std::string("the kept worker answered but the output ") +
                                                                 (model.video ? "video" : "image") + " was not created");
    } else {
        // Any kept worker ends first: it holds memory and would share the NPU with this run.
        stop_kept_worker();

        bp::ipstream child_output;
        std::string worker_output;
        if (params.preview_interval > 0 && model.supports_preview) {
            exec_args.insert(exec_args.end(), {"--preview", preview_path(fullpath), "--preview_interval",
                                               std::to_string(params.preview_interval), "--preview_size",
                                               std::to_string(params.preview_size)});
        }

        // Start run.exe in its own folder so its relative default paths resolve.
#ifdef _WIN32
        // Boost.Process only doubles embedded quotes, which a backslash before a quote breaks.
        std::string command_line = quote_windows_arg(model.worker_exe);
        for (const auto& arg : exec_args) command_line += " " + quote_windows_arg(arg);
        bp::child child(
            bp::cmd(command_line),
            (bp::std_out & bp::std_err) > child_output,
            bp::start_dir = fs::path(model.worker_exe).parent_path().string());
#else
        bp::child child(
            model.worker_exe,
            bp::args(exec_args),
            (bp::std_out & bp::std_err) > child_output,
            bp::start_dir = fs::path(model.worker_exe).parent_path().string());
#endif

        std::thread output_reader([&]() {
            // Echoed a line at a time ('\r' ends a progress-bar update); preview lines are handled, not shown.
            std::string line;
            int step = 0, steps = 0;
            std::string frame;
            char ch = '\0';
            while (child_output.get(ch)) {
                worker_output.push_back(ch);
                if (ch != '\n' && ch != '\r') {
                    line.push_back(ch);
                    continue;
                }
                if (parse_preview_line(line, step, steps, frame)) {
                    deliver_preview(params, fullpath, step, steps, frame);
                } else {
                    std::cout << line << ch << std::flush;
                }
                line.clear();
            }
            if (!line.empty()) std::cout << line << std::flush;
        });

        bool stopped = false;
        {
            RunningScope scope(static_cast<int>(child.id()), model);
            child.wait();
            stopped = scope.stop_requested();
        }
        if (output_reader.joinable()) {
            output_reader.join();
        }

#ifdef _WIN32
        // A Windows worker confirms Stop with exit code 3; other failures are reported as errors.
        if (child.exit_code() == 3 && stopped) {
#else
        if (child.exit_code() != 0 && stopped) {
#endif
            cleanup_generated_image(fullpath, false);
            throw GenerationStopped();
        }
        if (child.exit_code() != 0) {
            cleanup_generated_image(fullpath, false);
            std::cerr << "[ERROR] run.exe failed with exit code " << child.exit_code() << "\n";
            // The worker's own reason (its last "Error: " line, e.g. not enough memory), if it printed one.
            // Workers print "Error: " or "ERROR: "; report the later one.
            const auto reason = worker_error_reason(worker_output);
            if (!reason.empty()) throw std::runtime_error(reason);
            throw std::runtime_error(
                "run.exe failed with exit code " + std::to_string(child.exit_code()));
        }

        if (!fs::exists(fullpath)) {
            throw std::runtime_error("run.exe finished but output image was not created");
        }

        timing = parse_generation_timing_info(worker_output);
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - start_time)
                                .count();
    timing.worker_wall_seconds = static_cast<double>(elapsed_ms) / 1000.0;
    if (timing.e2e_runtime_seconds) {
        std::cout << "[INFO] Model inference time: " << *timing.e2e_runtime_seconds << " s\n";
    }
    std::cout << "[INFO] Worker wall time: " << timing.worker_wall_seconds
              << (use_kept_worker ? (model.video ? " s (kept worker: this video's loading and inference)\n"
                                               : " s (kept worker: this image's loading and inference)\n")
                                  : " s (includes startup, loading, inference and shutdown)\n");

    if (model.video) {
        // Served unchanged: check for an MP4 header ("ftyp" box at byte 4).
        std::ifstream in(fullpath, std::ios::binary);
        char head[8] = {};
        if (!in.read(head, 8) || std::string(head + 4, 4) != "ftyp") {
            cleanup_generated_image(fullpath, false);
            throw std::runtime_error("the worker did not write an MP4 video");
        }
        if (config::kVerboseConsole) {
            std::cout << "[INFO] Video ready: " << fullpath << "\n";
            std::cout << "[INFO] Waiting for next request\n";
        } else {
            std::cout << std::flush;
        }
        return {fullpath, timing};
    }
    if (model.writes_png) {
        // Served unchanged, so only check that the worker left a readable PNG.
        try {
            boost::gil::read_image_info(fullpath, boost::gil::png_tag{});
        } catch (...) {
            cleanup_generated_image(fullpath, false);
            throw;
        }
        if (config::kVerboseConsole) {
            std::cout << "[INFO] Image ready: " << fullpath << "\n";
            std::cout << "[INFO] Waiting for next request\n";
        } else {
            std::cout << std::flush;
        }
        return {fullpath, timing};
    }

    // Encode real PNG bytes for clients that display the image inline.
    const std::string png_path = fs::path(fullpath).replace_extension(".png").string();
    try {
        const auto bmp = boost::gil::read_image_info(fullpath, boost::gil::bmp_tag{});
        boost::gil::rgb8_image_t image;
        boost::gil::read_image(fullpath, image, boost::gil::bmp_tag{});
        // ponytail: Boost.GIL ignores top-down BMP orientation; remove this flip when its reader is fixed.
        if (bmp._info._top_down) {
            boost::gil::write_view(png_path, boost::gil::flipped_up_down_view(boost::gil::const_view(image)),
                                  boost::gil::png_tag{});
        } else {
            boost::gil::write_view(png_path, boost::gil::const_view(image), boost::gil::png_tag{});
        }
    } catch (...) {
        cleanup_generated_image(fullpath, false);
        cleanup_generated_image(png_path, false);
        throw;
    }
    cleanup_generated_image(fullpath, false);
    if (config::kVerboseConsole) {
        std::cout << "[INFO] Image ready: " << png_path << "\n";
        std::cout << "[INFO] Waiting for next request\n";
    } else {
        std::cout << std::flush;
    }

    return {png_path, timing};
}

StopResult stop_generation() {
    std::lock_guard lock(running_mutex);
    if (!running.pid || !running.model) return StopResult::idle;
    if (!running.model->supports_cancel) return StopResult::unsupported;
#ifdef _WIN32
    if (!running.stop_requested && (!running.stop_event || !SetEvent(running.stop_event)))
        return StopResult::unsupported;
#else
    if (!running.stop_requested) kill(running.pid, SIGUSR1);
#endif
    running.stop_requested = true;
    return StopResult::stopping;
}

void cleanup_generated_image(const std::string& image_path, bool keep_on_disk) {
    if (keep_on_disk) return;

    std::error_code ec;
    fs::remove(image_path, ec);
}

}  // namespace server
