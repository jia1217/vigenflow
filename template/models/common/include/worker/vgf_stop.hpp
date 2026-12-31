// Stop button support for the VigenFlow workers (same protocol as Ideogram 4.6 dev in 0.2.2).
//
// vgf-serve's Stop button sends SIGUSR1 to the worker making the current image. The server shows the button
// for a worker whose binary contains "Stopped by request".
//   one-shot run:  the process prints "Stopped by request" and exits with status 130 at once.
//   kept worker (started with --worker): requested() turns true. The denoising loop leaves at the next step,
//                  and the request is answered {"id", "ok": false, "cancelled": true, "error": "Stopped by request"}
//                  instead of an image. The weights stay loaded for the next request.
//   relay worker:  a kept worker that makes the image in a child process (set_child) passes the signal on.
//
// SIGUSR1 is blocked in every thread created after install() and taken by one watcher thread (sigwait), so a
// stop never interrupts an NPU wait or a read with EINTR. A handler covers threads made before install().
// Call install() once, before any thread starts: a static initializer in one source file does that.
#pragma once
#include <algorithm>
#include <vector>
#include <iostream>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <pthread.h>
#include <unistd.h>

namespace vgf_stop {

inline std::atomic<bool>& flag() { static std::atomic<bool> f{false}; return f; }
inline std::atomic<int>& child() { static std::atomic<int> pid{0}; return pid; }
inline bool& kept() { static bool k = false; return k; }

// A stop was asked for the request being made (kept workers only).
inline bool requested() { return flag().load(std::memory_order_relaxed); }
// Each new request starts unstopped (a stop that came after the last reply does not carry over).
inline void begin_request() { flag().store(false); }
// Relay workers: the child process making this image (0 when none).
inline void set_child(int pid) { child().store(pid); }

inline constexpr const char* kMessage = "Stopped by request";

// The --prompt / -p this process was started with ("" when none).
inline std::string startup_prompt() {
    std::ifstream f("/proc/self/cmdline", std::ios::binary);
    const std::string args((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<std::string> argv;
    for (size_t at = 0; at < args.size();) {
        const size_t end = std::min(args.find('\0', at), args.size());
        argv.push_back(args.substr(at, end - at));
        at = end + 1;
    }
    std::string prompt;
    for (size_t i = 1; i < argv.size(); ++i) {
        if (argv[i].rfind("--prompt=", 0) == 0) prompt = argv[i].substr(9);
        else if ((argv[i] == "--prompt" || argv[i] == "-p") && i + 1 < argv.size()) prompt = argv[++i];
    }
    return prompt;
}
// A kept worker's prompt line for each request (stderr, the server log). The startup line already showed
// the start prompt, so a first request with that same prompt is not printed twice.
inline void print_request_prompt(const std::string& prompt) {
    static bool first = true;
    const bool repeat = first && prompt == startup_prompt();
    first = false;
    if (!repeat) std::cerr << "Prompt = " << prompt << std::endl;
}

// Async-signal-safe: used by the watcher thread and by the fallback handler.
inline void on_stop() {
    if (kept()) {
        flag().store(true);
        if (const int pid = child().load(); pid > 0) kill(pid, SIGUSR1);
        return;
    }
    static const char msg[] = "\nStopped by request\n";
    if (write(STDERR_FILENO, msg, sizeof msg - 1) < 0) {}
    _exit(130);
}

inline bool install() {
    // Kept worker: the command line has --worker.
    std::ifstream cmd("/proc/self/cmdline", std::ios::binary);
    const std::string args((std::istreambuf_iterator<char>(cmd)), std::istreambuf_iterator<char>());
    for (size_t at = 0; at < args.size();) {
        const size_t end = std::min(args.find('\0', at), args.size());
        const std::string arg = args.substr(at, end - at);
        if (arg == "--worker" || arg.rfind("--worker=", 0) == 0) kept() = true;
        at = end + 1;
    }
    struct sigaction action{};
    action.sa_handler = [](int) { on_stop(); };
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &action, nullptr);
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR1);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);   // inherited by every later thread
    std::thread([set] {
        for (;;) {
            int signal = 0;
            if (sigwait(&set, &signal) == 0 && signal == SIGUSR1) on_stop();
        }
    }).detach();
    return true;
}

}  // namespace vgf_stop
