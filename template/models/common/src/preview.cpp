// The parts of live preview and the Stop button that do not depend on the model.
#include "worker/preview.hpp"

#include <filesystem>
#include <iostream>

#include "worker/vgf_live_preview.hpp"
#include "worker/vgf_stop.hpp"

namespace model_preview {
bool step_done(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma, int h16, int w16) {
    if (vgf_preview::wanted(step, steps)) frame(step, steps, latents, velocity, sigma, h16, w16);
    return vgf_stop::requested();
}
void request_begin(const std::string& prompt, bool print) {
    vgf_stop::begin_request();
    if (print) vgf_stop::print_request_prompt(prompt);
}
bool reply_if_stopped(std::ostream& protocol, const nlohmann::json& id, const std::string& output) {
    if (!vgf_stop::requested()) return false;
    std::error_code ec;
    std::filesystem::remove(output, ec);
    std::cerr << "\n" << vgf_stop::kMessage << std::endl;
    protocol << nlohmann::json{{"id", id}, {"ok", false}, {"cancelled", true}, {"error", vgf_stop::kMessage}}.dump()
             << std::endl;
    return true;
}
void relay_child(int pid) { vgf_stop::set_child(pid); }
}  // namespace model_preview

// Stop button: SIGUSR1 handling starts before main() and before any thread (vgf_stop.hpp).
namespace { const bool vgf_stop_installed = vgf_stop::install(); }
