#pragma once
// Memory check: what a single run and a --keep_denoising worker need at an image size against MemAvailable.
//
// The needs of each model are in its include/model.hpp. A LoRA's files are mapped, so the kernel can reclaim them
// and they do not count.
//   balanced         frees each stage's weights and buffers before the next stage
//   --keep_denoising a worker that keeps the denoising weights between images
//
// Out of memory: the NPU buffers are pinned (unevictable) shared memory, which the kernel may not count in
// this process's RSS: in a tester's global OOM a resident worker read 3-4 MiB RSS beside ~16 GiB of
// unevictable shmem, and desktop programs were killed instead. So every run sets its oom_score_adj to 1000
// (raise_oom_score), and a resident worker gives its memory back when MemAvailable falls below
// kLowMemoryGib, while it waits for a request or when one arrives (release_if_low): it replaces itself (exec:
// same PID, same pipes) with a worker that serves each request in one balanced run. Images after the first
// allocate almost nothing more (<= 0.1 GiB measured), so the check at a request's start covers its run.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include "model.hpp"
#include "worker/vgf_live_preview.hpp"
#include "worker/preview.hpp"
#include "worker/reference_images.hpp"
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace memory_check {

struct Memory { double total_gib = 0, available_gib = 0; };

// MemTotal and MemAvailable from /proc/meminfo; nullopt where it cannot be read.
inline std::optional<Memory> read_meminfo() {
    std::ifstream f("/proc/meminfo");
    Memory m;
    bool total = false, available = false;
    for (std::string key; f >> key;) {
        double kb = 0;
        f >> kb;
        f.ignore(1 << 10, '\n');
        if (key == "MemTotal:") m.total_gib = kb / 1048576, total = true;
        else if (key == "MemAvailable:") m.available_gib = kb / 1048576, available = true;
    }
    if (!total || !available) return std::nullopt;
    return m;
}

// GiB at a number of megapixels, interpolated linearly between the measured sizes.
inline double interpolate(const std::vector<std::pair<double, double>>& points, double mp) {
    if (mp <= points.front().first) return points.front().second;
    for (size_t i = 1; i < points.size(); ++i)
        if (mp <= points[i].first) {
            const auto [x0, y0] = points[i - 1];
            const auto [x1, y1] = points[i];
            return y0 + (y1 - y0) * (mp - x0) / (x1 - x0);
        }
    return points.back().second;
}

// references: the megapixels of an edit's reference images together.
inline double balanced_gib(int H, int W, double references = 0) {
    const double mp = double(H) * W / 1048576, need = interpolate(model::balanced_gib, mp);
    return references > 0 ? std::max(need, interpolate(model::edit_gib, mp + references)) : need;
}

// Left free above a --keep_denoising worker's need, for the NPU driver and everything else running: 3 GiB, or 5% of
// the RAM where that is more. Balanced mode needs no headroom: it runs when its need is available (so a 16 GB
// machine can run it with little else open) and is refused otherwise (not_enough_memory).
constexpr double kHeadroomGib = 3.0;

inline double headroom_gib(const Memory& memory) { return std::max(kHeadroomGib, 0.05 * memory.total_gib); }

// A resident worker releases its memory below this much MemAvailable (below the headroom, so a worker that
// just loaded within it is not released at once).
constexpr double kLowMemoryGib = 2.0;

inline bool steps_allowed(int steps) { return steps >= model::min_steps && steps <= model::max_steps; }
inline std::string allowed_steps() {
    const auto low = std::to_string(model::min_steps);
    return model::min_steps == model::max_steps ? low : low + "-" + std::to_string(model::max_steps);
}

inline std::string gib(double v) {
    std::ostringstream s;
    s.setf(std::ios::fixed);
    s.precision(1);
    s << v << " GiB";
    return s.str();
}

// Why a run is refused: less than balanced mode's need is available.
inline std::string not_enough_memory(double available_gib, int H, int W, double references = 0) {
    return "Not enough memory: " + gib(available_gib) + " available, balanced mode at " + std::to_string(W) + "x" +
           std::to_string(H) + (references > 0 ? " with these reference images" : "") + " needs about " +
           gib(balanced_gib(H, W, references)) + "; close other programs and try again";
}

// First to be killed if the system runs out of memory (see the top). Raising the value needs no privilege.
inline void raise_oom_score() {
    std::ofstream f("/proc/self/oom_score_adj");
    f << 1000 << std::flush;
}

// The worker's request lines from fd 0, read without stdio buffering so that bytes not yet handled can be
// passed on to the program that replaces this one (release_if_low). Starts with `unread` (--worker_input).
class RequestReader {
    std::string buffer_;
    bool eof_ = false;
public:
    explicit RequestReader(std::string unread = {}) : buffer_(std::move(unread)) {}
    const std::string& unread() const { return buffer_; }
    // The next line, false at end of input; while none is complete, calls idle() about once a second.
    template <class Idle> bool next(std::string& line, Idle&& idle) {
        for (;;) {
            if (const auto end = buffer_.find('\n'); end != std::string::npos) {
                line = buffer_.substr(0, end);
                buffer_.erase(0, end + 1);
                return true;
            }
            if (eof_) {
                if (buffer_.empty()) return false;
                line = std::move(buffer_);
                buffer_.clear();
                return true;
            }
            pollfd input{0, POLLIN, 0};
            const int ready = poll(&input, 1, 1000);
            if (ready == 0) { idle(); continue; }
            if (ready < 0) { if (errno != EINTR) eof_ = true; continue; }
            char chunk[1 << 16];
            const ssize_t n = read(0, chunk, sizeof chunk);
            if (n > 0) buffer_.append(chunk, size_t(n));
            else if (n == 0 || (errno != EINTR && errno != EAGAIN)) eof_ = true;
        }
    }
};

// A resident worker below kLowMemoryGib: replace this program with one that serves the requests in balanced
// runs. args: this worker's options without --worker; unread: request bytes not yet handled (the
// current request's line first). Every descriptor but 0-2 closes at exec, the NPU device's with it, which
// frees the pinned buffers. extra_gib: what the current request still allocates. Returns only when memory
// is not low.
inline void release_if_low(std::vector<std::string> args, const std::string& unread, std::ostream& protocol,
                           double extra_gib = 0) {
    const auto memory = read_meminfo();
    if (!memory || memory->available_gib >= kLowMemoryGib + extra_gib) return;
    std::cerr << "Memory check: only " << gib(memory->available_gib) << " available; releasing the kept "
              << "weights, requests now run in balanced mode" << std::endl;
    args.insert(args.begin(), "/proc/self/exe");
    args.insert(args.end(), {"--worker", "--worker_balanced"});
    if (!unread.empty()) args.push_back("--worker_input=" + unread);
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    protocol.flush();
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
#ifndef CLOSE_RANGE_CLOEXEC
#define CLOSE_RANGE_CLOEXEC (1U << 2)
#endif
    if (syscall(SYS_close_range, 3U, ~0U, CLOSE_RANGE_CLOEXEC) != 0) {  // before Linux 5.11
        std::vector<int> fds;
        if (DIR* dir = opendir("/proc/self/fd")) {
            while (const dirent* entry = readdir(dir))
                if (const int fd = std::atoi(entry->d_name); fd > 2 && fd != dirfd(dir)) fds.push_back(fd);
            closedir(dir);
        }
        for (const int fd : fds) fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    execv("/proc/self/exe", argv.data());
    std::cerr << "Error: could not restart the worker in balanced mode: " << std::strerror(errno) << std::endl;
    _exit(1);
}

// The last "<label>: ...| i/N [mm:ss<mm:ss, X.XXs/it]" progress line's X (as the server parses it).
inline std::optional<double> seconds_per_it(const std::string& log, const std::string& label) {
    const std::regex re(label + R"(: +\d+%\|[^\r\n]*\| \d+/\d+ \[[^\],\r\n]*, ([0-9]+(?:\.[0-9]+)?)s/it\])");
    std::optional<double> value;
    for (std::sregex_iterator it(log.begin(), log.end(), re), end; it != end; ++it) value = std::stod((*it)[1].str());
    return value;
}

// Throws unless a worker request is an object with an output and no unknown field.
inline void check_request_fields(const nlohmann::json& request) {
    if (!request.is_object() || !request.contains("output")) throw std::runtime_error("request requires output");
    for (auto it = request.begin(); it != request.end(); ++it)
        if (it.key() != "id" && it.key() != "prompt" && it.key() != "output" && it.key() != "seed" &&
            it.key() != "steps" && it.key() != "preview" && !(model::max_references > 0 && it.key() == "input_image"))
            throw std::runtime_error("unsupported request field: " + it.key() +
                                     "; restart the worker to change resolution or LoRA");
}

// --worker when the kept weights do not fit (or were released): the same JSON protocol, but each request
// runs this program once in balanced mode (args: everything but the prompt, output, seed and steps); its
// output goes to stderr, and its stage times into the reply. Nothing stays resident between requests.
// A request is refused while less than balanced mode's need at H x W is available. Returns the exit code for main.
inline int serve_requests_in_balanced_runs(std::ostream& protocol, RequestReader& requests,
                                           const std::vector<std::string>& args, int H, int W,
                                           const std::string& default_prompt, int default_seed, int default_steps) {
    for (std::string line; requests.next(line, [] {});) {
        nlohmann::json id = nullptr, reply;
        try {
            const auto request = nlohmann::json::parse(line);
            id = request.value("id", nlohmann::json(nullptr));
            check_request_fields(request);
            const auto images = request_references(request);
            const double references = reference_megapixels(images);
            const auto prompt = request.value("prompt", images.empty() ? default_prompt : std::string(model::default_edit_prompt));
            const auto output = request.at("output").get<std::string>();
            const int seed = request.value("seed", default_seed), steps = request.value("steps", default_steps);
            const auto preview = request.contains("preview") && !request.at("preview").is_null()
                ? vgf_preview::parse_request(request.at("preview")) : vgf_preview::Options{};
            model_preview::request_begin(prompt, false);  // Stop button: unstopped (the run prints the prompt)
            if (prompt.empty() || output.empty() || !steps_allowed(steps))
                throw std::runtime_error("prompt/output must be nonempty and steps must be " + allowed_steps());
            if (const auto memory = read_meminfo(); memory && memory->available_gib < balanced_gib(H, W, references))
                throw std::runtime_error(not_enough_memory(memory->available_gib, H, W, references));
            std::vector<std::string> child = {"/proc/self/exe"};
            child.insert(child.end(), args.begin(), args.end());
            child.insert(child.end(), {"--prompt", prompt, "--output", output,
                                       "--seed", std::to_string(seed), "--steps", std::to_string(steps)});
            if (!images.empty()) {
                child.push_back("--input_image");
                child.insert(child.end(), images.begin(), images.end());
            }
            if (preview.enabled())
                child.insert(child.end(), {"--preview", preview.path, "--preview_interval", std::to_string(preview.interval),
                                           "--preview_size", std::to_string(preview.size)});
            std::vector<char*> argv;
            for (auto& a : child) argv.push_back(a.data());
            argv.push_back(nullptr);
            const auto start = std::chrono::steady_clock::now();
            std::cout << std::flush;
            std::cerr << std::flush;
            int output_pipe[2];
            if (pipe2(output_pipe, O_CLOEXEC) != 0) throw std::runtime_error("pipe failed");
            const pid_t pid = fork();
            if (pid < 0) {
                close(output_pipe[0]);
                close(output_pipe[1]);
                throw std::runtime_error("fork failed");
            }
            if (pid == 0) {
                // The child's stdout would mix with the protocol: both its streams come to this process,
                // which copies them to stderr, as the resident worker's.
                prctl(PR_SET_PDEATHSIG, SIGTERM);
                const int null_in = open("/dev/null", O_RDONLY);
                dup2(null_in, 0);
                dup2(output_pipe[1], 1);
                dup2(output_pipe[1], 2);
                execv("/proc/self/exe", argv.data());
                _exit(127);
            }
            close(output_pipe[1]);
            model_preview::relay_child(pid);  // Stop button: a stop is passed on to this run
            std::string log;
            size_t scanned = 0;  // the run's "[PREVIEW] s/S <file>" lines become preview events as they arrive
            const std::regex preview_line(R"(^\[PREVIEW\] (\d+)/(\d+) (.+)$)");
            char chunk[1 << 14];
            for (;;) {
                const ssize_t n = read(output_pipe[0], chunk, sizeof chunk);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                log.append(chunk, size_t(n));
                for (size_t end; (end = log.find('\n', scanned)) != std::string::npos; scanned = end + 1) {
                    const std::string text = log.substr(scanned, end - scanned);
                    std::smatch m;
                    if (preview.enabled() && std::regex_match(text, m, preview_line))
                        protocol << nlohmann::json{{"id", id}, {"event", "preview"}, {"step", std::stoi(m[1].str())},
                                                   {"steps", std::stoi(m[2].str())}, {"path", m[3].str()}}.dump()
                                 << std::endl;
                }
                for (ssize_t done = 0; done < n;) {
                    const ssize_t w = write(2, chunk + done, size_t(n - done));
                    if (w < 0 && errno == EINTR) continue;
                    if (w <= 0) break;
                    done += w;
                }
            }
            close(output_pipe[0]);
            int status = 0;
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            model_preview::relay_child(0);
            if (model_preview::reply_if_stopped(protocol, id, output)) continue;  // Stop button: the run ended early
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                std::string why = WIFEXITED(status) ? "exit code " + std::to_string(WEXITSTATUS(status))
                                : WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL
                                    ? std::string("killed, likely because the system ran out of memory")
                                    : "killed by signal " + std::to_string(WIFSIGNALED(status) ? WTERMSIG(status) : 0);
                if (const auto at = log.rfind("Error: "); at != std::string::npos)
                    why += ": " + log.substr(at + 7, log.find_first_of("\r\n", at) - at - 7);
                throw std::runtime_error("balanced run failed (" + why + ")");
            }
            reply = {{"id", id}, {"ok", true}, {"output", output}, {"mode", "balanced"}, {"reused", false},
                     {"request_seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()}};
            // The times the resident worker reports (the server requires e2e_seconds), from the run's output.
            std::smatch e2e;
            if (std::regex_search(log, e2e, std::regex(R"(E2E runtime: ([0-9]+(?:\.[0-9]+)?) s)")))
                reply["e2e_seconds"] = std::stod(e2e[1].str());
            else
                reply["e2e_seconds"] = reply["request_seconds"];
            if (const auto s = seconds_per_it(log, "Text Encoder")) reply["text_encoder_seconds"] = *s;
            if (const auto s = seconds_per_it(log, "VAE Encoder")) reply["vae_encoder_seconds"] = *s * double(images.size());
            if (const auto s = seconds_per_it(log, "Denoising")) reply["denoising_seconds"] = *s * steps;
            if (const auto s = seconds_per_it(log, "VAE Decoder")) reply["vae_decoder_seconds"] = *s;
        } catch (const std::exception& error) {
            reply = {{"id", id}, {"ok", false}, {"error", error.what()}};
        }
        protocol << reply.dump() << std::endl;
    }
    return 0;
}

}  // namespace memory_check
