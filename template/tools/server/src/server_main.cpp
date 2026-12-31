#include "cli.hpp"
#include "file_utils.hpp"
#include "server_config.hpp"
#include "tcp_server.hpp"
#include "worker.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

void set_runtime_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void configure_worker_runtime_env() {
    // Development workers normally dump a latent beside the image. The API returns only the image.
    set_runtime_env("VGF_SERVER_WORKER", "1");
    set_runtime_env("OMP_WAIT_POLICY", "PASSIVE");
#ifndef _WIN32
    // Not on Windows: pinning the workers' OpenMP threads made every model slower on the Ryzen AI 9
    // HX 370 (Beta 7: Klein 1024 9.4 -> 10.9 s, Qwen 36.4 -> 44.0 s; LTX-Video denoising 53.7 -> 62 s).
    set_runtime_env("KMP_AFFINITY", "granularity=fine,compact,1,0");
#endif
}

}  // namespace

int main(int argc, char* argv[]) {
    configure_worker_runtime_env();
    try {
        server::config::initialize_default_paths(argc > 0 ? argv[0] : nullptr);
        const int cli_result = server::parse_cli(argc, argv);
        if (cli_result == 0) return 0;
        if (cli_result < 0) return 1;

        server::config::make_paths_absolute();
        for (auto& model : server::config::models) {
            const auto issue = server::config::worker_issue(model);
            model.available = issue.empty();
            if (model.available) continue;
            if (&model == &server::config::default_model())
                throw std::runtime_error("default model " + server::config::default_model_id + " " + issue);
            if (server::config::is_worker(model.worker_exe))
                std::cerr << "[WARN] Skipping " << model.id << " (" << issue << ")\n";
        }

        // Startup fails early if the output directory cannot be created.
        server::ensure_output_dir();

        // This call blocks forever while the HTTP server accepts requests.
        server::run_server();
    } catch (const std::exception& e) {
        std::cerr << "fatal error: " << e.what() << "\n";
        return 1;
    }
}
