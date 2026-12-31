#pragma once
// Live preview and Stop button. frame() is in the model's own src/preview.cpp, the rest in models/common/src/preview.cpp.
#include <cstdint>
#include <ostream>
#include <string>
#include <nlohmann/json.hpp>

namespace model_preview {
// latents: x after the step, velocity: model output, both BF16 [h16*w16][packed channels]; sigma: the step's next t.
// Writes and reports frame `step` of `steps` (estimate x0 = latents - sigma * velocity).
void frame(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma, int h16, int w16);
// After step `step` of `steps`: frame() when one is due; returns true when a stop was asked (vgf_stop.hpp).
bool step_done(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma, int h16, int w16);

// Stop button (vgf_stop.hpp), kept worker. request_begin: a new request starts unstopped (and its prompt is
// printed to stderr, the server log). reply_if_stopped: when a stop was asked, removes `output`, prints the
// stop message and writes the cancelled reply; returns true then. relay_child: the balanced run's process
// (0 when none), which gets the stop.
// print = false: the balanced relay, whose run prints its own prompt line.
void request_begin(const std::string& prompt, bool print = true);
bool reply_if_stopped(std::ostream& protocol, const nlohmann::json& id, const std::string& output);
void relay_child(int pid);
}
