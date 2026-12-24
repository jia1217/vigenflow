#include "request_parser.hpp"

#include "file_utils.hpp"
#include "input_image.hpp"
#include "lora_list.hpp"
#include "server_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>
#include <vector>

using json = nlohmann::json;

namespace server {

namespace {

bool parse_bool_field(const json& value, const char* key);

bool is_blank(const std::string& body) {
    return body.find_first_not_of(" \t\r\n") == std::string::npos;
}

std::string to_lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

int get_int_field(const json& j, const char* key, int fallback) {
    if (!j.contains(key)) {
        return fallback;
    }
    if (!j[key].is_number_integer()) {
        throw BadRequest(std::string(key) + " must be an integer");
    }
    const double value = j[key].get<double>();
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        throw BadRequest(std::string(key) + " is outside the supported integer range");
    }
    return j[key].get<int>();
}

json parse_json_object(const std::string& body) {
    // An empty body means "use the server defaults".
    json j = is_blank(body) ? json::object() : json::parse(body, nullptr, false);
    if (!j.is_object()) throw BadRequest("request body must be a JSON object");
    return j;
}

// One side of "WIDTHxHEIGHT"; 0 when it is not a valid side length.
int parse_side(std::string_view text) {
    if (text.empty() || text.size() > 4 ||
        !std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c); })) {
        return 0;
    }
    const int side = std::stoi(std::string(text));
    return side >= config::kMinImageSide && side <= config::kMaxImageSide &&
                   side % config::kImageSideMultiple == 0
               ? side
               : 0;
}

// "WIDTHxHEIGHT" for generation and editing; "auto" or no size keeps 1024x1024.
void parse_size(const json& j, const config::ModelConfig& model, GenParams& params) {
    if (!j.contains("size") || j["size"] == "auto") return;
    const std::string size = j["size"].is_string() ? j["size"].get<std::string>() : "";
    const auto x = size.find('x');
    const int width = x == std::string::npos ? 0 : parse_side(std::string_view(size).substr(0, x));
    const int height = x == std::string::npos ? 0 : parse_side(std::string_view(size).substr(x + 1));
    if (model.video) {
        const auto& v = config::video_spec(model);
        if (!width || !height || width % v.multiple || height % v.multiple || std::min(width, height) < v.min_side ||
            std::max(width, height) > v.max_side) {
            throw BadRequest("video size must be WIDTHxHEIGHT, each side " + std::to_string(v.min_side) + ".." +
                             std::to_string(v.max_side) + " pixels in multiples of " + std::to_string(v.multiple));
        }
    }
    if (!width || !height) {
        throw BadRequest("size must be WIDTHxHEIGHT, each side " + std::to_string(config::kMinImageSide) + ".." +
                         std::to_string(config::kMaxImageSide) + " pixels in multiples of " +
                         std::to_string(config::kImageSideMultiple));
    }
    if (width < model.min_side || height < model.min_side) {
        throw BadRequest(std::string(model.id) + " needs each side at least " + std::to_string(model.min_side) +
                         " pixels");
    }
    params.width = width;
    params.height = height;
}

// "loras": names from the worker's loras.jsonc, as an array or comma-separated text (form fields);
// [] or "none" uses none. Without the field, the entries the list enables, as run.exe would pick.
std::optional<std::vector<std::string>> parse_loras(const json& j, const config::ModelConfig& model) {
    const auto list = read_loras(model);
    std::vector<std::string> names;
    if (!j.contains("loras")) {
        if (!list) return std::nullopt;
        for (const auto& entry : *list) {
            if (entry.enabled) names.push_back(entry.name);
        }
        return names;
    }
    const json& value = j["loras"];
    const auto add = [&](std::string name) {
        name.erase(0, name.find_first_not_of(" \t"));
        name.erase(name.find_last_not_of(" \t") + 1);
        if (!name.empty()) names.push_back(std::move(name));
    };
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        for (std::size_t start = 0, comma; start <= text.size(); start = comma + 1) {
            comma = std::min(text.find(',', start), text.size());
            add(text.substr(start, comma - start));
        }
    } else if (value.is_array()) {
        for (const auto& item : value) {
            if (!item.is_string()) throw BadRequest("loras must be a list of LoRA names");
            add(item.get<std::string>());
        }
    } else {
        throw BadRequest("loras must be a list of LoRA names");
    }
    if (names.size() == 1 && names[0] == "none") names.clear();
    if (!list) {
        if (names.empty()) return std::nullopt;
        throw BadRequest(std::string(model.id) + " has no LoRA list; see GET /v1/models");
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (std::none_of(list->begin(), list->end(), [&](const LoraInfo& entry) { return entry.name == names[i]; })) {
            throw BadRequest("unknown LoRA for " + std::string(model.id) + ": " + names[i] + "; see GET /v1/models");
        }
        if (std::find(names.begin(), names.begin() + i, names[i]) != names.begin() + i) {
            throw BadRequest("LoRA " + names[i] + " is listed twice");
        }
    }
    return names;
}

// The step count of the selected step-distilled LoRA, if any. Such LoRAs cannot be combined.
std::optional<int> lora_steps(const config::ModelConfig& model, const std::optional<std::vector<std::string>>& names) {
    if (!names || names->empty()) return std::nullopt;
    const auto list = read_loras(model);
    if (!list) return std::nullopt;
    const LoraInfo* chosen = nullptr;
    for (const auto& entry : *list) {
        if (!entry.steps || std::find(names->begin(), names->end(), entry.name) == names->end()) continue;
        if (chosen) {
            throw BadRequest("LoRAs " + chosen->name + " and " + entry.name +
                             " are both step-distilled and cannot be combined; choose one");
        }
        chosen = &entry;
    }
    return chosen ? chosen->steps : std::nullopt;
}

const config::ModelConfig& require_available(const config::ModelConfig& model) {
    if (!model.available) {
        throw BadRequest(std::string(model.id) + " is not served here (worker not built); see GET /v1/models");
    }
    return model;
}

// An explicitly selected edit default applies to /edits too; otherwise keep the Flux2 fallback.
const config::ModelConfig& request_model(const json& j, bool edit) {
    const auto& edit_default = config::default_model().edits_image ? config::default_model()
                                                                 : *config::find_model(config::kEditModelId);
    return edit && !j.contains("model") ? require_available(edit_default) : parse_model(j);
}

void check_video_aspect(const config::VideoSpec& v, int width, int height, const char* what) {
    const double ratio = double(width) / height;
    if (ratio < 1.0 / v.max_aspect || ratio > v.max_aspect) {
        char text[160];
        std::snprintf(text, sizeof text, "%s %dx%d is outside the aspect ratios this model supports (1:%g to %g:1)",
                      what, width, height, v.max_aspect, v.max_aspect);
        throw BadRequest(text);
    }
}

// The longest video also depends on the size, for models with a video token limit.
void check_frames_for_size(const config::ModelConfig& model, const GenParams& params) {
    const int size_max = config::max_frames_for_size(config::video_spec(model), params.width, params.height);
    if (params.num_frames <= size_max) return;
    char text[240];
    std::snprintf(text, sizeof text,
                  "%s makes at most %d frames (%.2f s) at %dx%d on the NPU; choose a smaller size for a longer video",
                  model.id, size_max, double(size_max) / params.frame_rate, params.width, params.height);
    throw BadRequest(text);
}

// Video length: "seconds" (rounded to the nearest valid frame count at frame_rate) or "num_frames"
// (LTX: 8k + 1; MiniMax-H3: 17k + 5 at 24 fps only).
void parse_video_length(const json& j, const config::ModelConfig& model, GenParams& params) {
    const auto& v = config::video_spec(model);
    params.frame_rate = get_int_field(j, "frame_rate", v.default_frame_rate);
    if (params.frame_rate < 1 || params.frame_rate > 60) throw BadRequest("frame_rate must be 1..60");
    if (v.fixed_frame_rate && params.frame_rate != v.default_frame_rate) {
        throw BadRequest(std::string(model.id) + " makes " + std::to_string(v.default_frame_rate) + " fps video");
    }
    if (j.contains("seconds") && j.contains("num_frames")) throw BadRequest("give seconds or num_frames, not both");
    const int max_frames = v.max_frames;
    const std::string rule = std::to_string(v.frame_step) + "k + " + std::to_string(v.frame_offset);
    if (v.round_up_frames) {
        // MiniMax-H3: round up to the next frame_step * k + frame_offset, which must lie in min..max frames.
        long long frames = v.min_frames;
        if (j.contains("num_frames")) {
            frames = get_int_field(j, "num_frames", 0);
        } else if (j.contains("seconds")) {
            if (!j["seconds"].is_number()) throw BadRequest("seconds must be a number");
            const double seconds = j["seconds"].get<double>();
            if (!(seconds > 0.0) || seconds > 3600.0) throw BadRequest("seconds must be positive");
            frames = std::llround(seconds * params.frame_rate);
        }
        const long long aligned = frames <= v.frame_offset ? v.frame_offset
            : (frames - v.frame_offset + v.frame_step - 1) / v.frame_step * v.frame_step + v.frame_offset;
        const int size_max = config::max_frames_for_size(v, params.width, params.height);
        if (aligned >= v.min_frames && aligned <= max_frames && aligned > size_max) {
            char text[240];
            if (size_max < v.min_frames) {
                std::snprintf(text, sizeof text, "%s cannot make a video at %dx%d on the NPU; choose a smaller size",
                              model.id, params.width, params.height);
            } else {
                std::snprintf(text, sizeof text,
                              "%s makes at most %d frames (%.2f s) at %dx%d on the NPU; %lld frames round up to %lld. "
                              "Choose a smaller size for a longer video",
                              model.id, size_max, double(size_max) / params.frame_rate, params.width, params.height,
                              frames, aligned);
            }
            throw BadRequest(text);
        }
        if (aligned < v.min_frames || aligned > max_frames) {
            char text[200];
            std::snprintf(text, sizeof text,
                          "%s makes %d to %d frames (%.2f to %.2f s at %d fps); %lld frames round up to %lld (%s)",
                          model.id, v.min_frames, max_frames, double(v.min_frames) / params.frame_rate,
                          double(max_frames) / params.frame_rate, params.frame_rate, frames, aligned, rule.c_str());
            throw BadRequest(text);
        }
        params.num_frames = static_cast<int>(aligned);
        return;
    }
    if (j.contains("num_frames")) {
        params.num_frames = get_int_field(j, "num_frames", 0);
        if (params.num_frames < v.min_frames || params.num_frames > max_frames ||
            (params.num_frames - v.frame_offset) % v.frame_step) {
            throw BadRequest("num_frames must be " + rule + ", " + std::to_string(v.min_frames) + ".." +
                             std::to_string(max_frames));
        }
        check_frames_for_size(model, params);
        return;
    }
    double seconds = v.default_seconds;
    if (j.contains("seconds")) {
        if (!j["seconds"].is_number()) throw BadRequest("seconds must be a number");
        seconds = j["seconds"].get<double>();
        if (!(seconds > 0.0) || seconds > 3600.0) throw BadRequest("seconds must be positive");
    }
    const double min_k = double(v.min_frames - v.frame_offset) / v.frame_step;
    const double k = std::max(min_k, std::round((seconds * params.frame_rate - v.frame_offset) / v.frame_step));
    params.num_frames = static_cast<int>(v.frame_step * k + v.frame_offset);
    if (params.num_frames > max_frames) {
        char limit[64];
        std::snprintf(limit, sizeof limit, "%.1f s at %d fps", double(max_frames) / params.frame_rate, params.frame_rate);
        throw BadRequest("at most " + std::to_string(max_frames) + " frames (" + limit + ")");
    }
    // No length in the request: a large size gets the longest video that fits. A length that was asked for is refused.
    if (!j.contains("seconds")) {
        const int size_max = config::max_frames_for_size(v, params.width, params.height);
        if (size_max >= v.min_frames) params.num_frames = std::min(params.num_frames, size_max);
    }
    check_frames_for_size(model, params);
}

// "stream": true answers with server-sent events. Preview frames come with it, from
//   "preview": true or {"enabled": true, "interval": 1, "size": 256}: a frame after every interval steps
//   "partial_images": N (OpenAI's field): at most N frames, spread over the steps.
// A model without previews (see "supports_preview" in GET /v1/models) sends only the final image.
void parse_preview(const json& j, const config::ModelConfig& model, GenerationRequest& request) {
    if (j.contains("stream")) request.stream = parse_bool_field(j["stream"], "stream");
    bool enabled = false;
    int interval = 1;
    int size = 256;
    if (j.contains("preview")) {
        json preview = j["preview"];
        if (preview.is_string() && !preview.get<std::string>().empty() && preview.get<std::string>().front() == '{') {
            preview = json::parse(preview.get<std::string>(), nullptr, false);  // a multipart form field
        }
        if (preview.is_object()) {
            for (const auto& item : preview.items()) {
                if (item.key() != "enabled" && item.key() != "interval" && item.key() != "size") {
                    throw BadRequest("preview takes enabled, interval and size; got " + item.key());
                }
            }
            enabled = !preview.contains("enabled") || parse_bool_field(preview["enabled"], "preview.enabled");
            interval = get_int_field(preview, "interval", interval);
            size = get_int_field(preview, "size", size);
            if (interval < 1) throw BadRequest("preview.interval must be at least 1");
            if (size < config::kMinPreviewSide || size > config::kMaxPreviewSide) {
                throw BadRequest("preview.size must be " + std::to_string(config::kMinPreviewSide) + ".." +
                                 std::to_string(config::kMaxPreviewSide));
            }
        } else {
            enabled = parse_bool_field(preview, "preview");
        }
    }
    if (j.contains("partial_images")) {
        const int count = get_int_field(j, "partial_images", 0);
        if (count < 0) throw BadRequest("partial_images must be 0 or more");
        if (count > 0 && !enabled) {
            // N frames, evenly spaced: every ceil(steps / (N + 1)) steps gives at most N before the end.
            enabled = true;
            interval = std::max(1, (request.params.steps + count) / (count + 1));
        }
        request.partial_images = enabled ? count : 0;
    }
    if (enabled && !request.stream) {
        throw BadRequest("preview frames are sent as server-sent events: add \"stream\": true");
    }
    if (enabled && model.supports_preview) {
        request.params.preview_interval = interval;
        request.params.preview_size = size;
    }
}

GenerationRequest parse_fields(const json& j, bool edit, bool video = false) {
    GenerationRequest request;
    const config::ModelConfig* selected = &request_model(j, edit);
    // A merged model: input images go to its edit model, a prompt alone to its generation model.
    if (const auto* partner = edit ? config::edit_partner(*selected) : config::generation_partner(*selected))
        selected = partner;
    const auto& model = *selected;
    if (model.video != video) {
        throw BadRequest(video ? std::string(model.id) + " does not make videos; select a video model"
                               : std::string(model.id) + " makes videos; send it to POST /v1/videos/generations");
    }
    if (model.edits_image != edit) {
        throw BadRequest(edit ? std::string(model.id) + " does not edit images; select an image-edit model"
                              : std::string(model.id) +
                                    " edits an input image; send it to POST /v1/images/edits");
    }
    request.params.model = &model;
    request.params.seed = model.default_seed;
    request.params.steps = model.default_steps;

    if (j.contains("prompt")) {
        if (!j["prompt"].is_string()) {
            throw BadRequest("prompt must be a string");
        }
        request.params.prompt = j["prompt"].get<std::string>();
        if (is_blank(request.params.prompt) || request.params.prompt.find('\0') != std::string::npos) {
            throw BadRequest("prompt must be non-empty and contain no NUL characters");
        }
        if (request.params.prompt.size() > 16 * 1024) {
            throw BadRequest("prompt must be at most 16384 UTF-8 bytes");
        }
    } else if (edit && !model.upscales) {
        throw BadRequest("prompt is required for image edits");
    }
    if (model.upscales) request.params.prompt.clear();  // the upscaler has no prompt

    if (j.contains("resize_references")) {
        const bool resize = parse_bool_field(j["resize_references"], "resize_references");
        // The Beta 5 Qwen edit worker has no resize option: references must fit before upload.
        if (resize) {
            throw BadRequest(std::string(model.id) + " does not resize reference images; resize them before uploading");
        }
        request.params.resize_references = resize;
    }

    // On by default for models that support it; "keep_denoising": false runs a one-shot worker.
    request.params.keep_denoising = model.keep_denoising;
    if (j.contains("keep_denoising")) {
        const bool keep = parse_bool_field(j["keep_denoising"], "keep_denoising");
        if (keep && !model.keep_denoising) {
            throw BadRequest(std::string(model.id) + " cannot keep its denoising weights loaded between requests");
        }
        request.params.keep_denoising = keep;
    }

    request.params.seed = get_int_field(j, "seed", request.params.seed);
    // Qwen has a fixed eight-step schedule; even a malformed client steps value is ignored.
    request.params.steps = model.fixed_steps ? model.fixed_steps : get_int_field(j, "steps", request.params.steps);
    if (j.contains("response_format")) {
        if (!j["response_format"].is_string()) throw BadRequest("response_format must be a string");
        request.response_format = j["response_format"].get<std::string>();
    }
    if (get_int_field(j, "n", 1) != 1) throw BadRequest("n must be 1");
    if (model.video) {
        request.params.width = config::video_spec(model).width;
        request.params.height = config::video_spec(model).height;
    }
    parse_size(j, model, request.params);
    if (model.video) {
        const auto& v = config::video_spec(model);
        for (const int side : {request.params.width, request.params.height}) {
            if (side < v.min_side || side > v.max_side || side % v.multiple) {
                throw BadRequest("video size must be WIDTHxHEIGHT, each side " + std::to_string(v.min_side) + ".." +
                                 std::to_string(v.max_side) + " pixels in multiples of " + std::to_string(v.multiple));
            }
        }
        if (v.max_aspect > 0.0) check_video_aspect(v, request.params.width, request.params.height, "video size");
        parse_video_length(j, model, request.params);
    }
    if (model.max_aspect_ratio > 0 &&
        std::max(request.params.width, request.params.height) >
            model.max_aspect_ratio * std::min(request.params.width, request.params.height)) {
        throw BadRequest("output aspect ratio must be at most " + std::to_string(model.max_aspect_ratio) + ":1");
    }
    if (model.max_pixels && request.params.width * request.params.height > model.max_pixels) {
        throw BadRequest(std::string(model.id) + " makes images of up to " + std::to_string(model.max_pixels) +
                         " pixels (width x height), such as 1024x1024 or 1344x768");
    }
    if (!model.upscale_factors.empty()) {
        // "scale" (input x factor) or the older square "size"; with neither, the default factor.
        const bool sized = j.contains("size") && !(j["size"].is_string() && j["size"] == "auto");
        if (j.contains("scale")) {
            if (sized) throw BadRequest(std::string(model.id) + ": send scale or size, not both");
            const int factor = get_int_field(j, "scale", 0);
            const auto& f = model.upscale_factors;
            if (std::find(f.begin(), f.end(), factor) == f.end()) {
                std::string list;
                for (const int x : f) list += (list.empty() ? "" : ", ") + std::to_string(x);
                throw BadRequest("scale for " + std::string(model.id) + " must be one of: " + list);
            }
            request.params.upscale_factor = factor;
        } else if (!sized) {
            request.params.upscale_factor = model.default_upscale_factor;
        }
        if (j.contains("creativity")) {
            const int strength = get_int_field(j, "creativity", 0);
            if (strength < 0 || strength > model.max_strength)
                throw BadRequest("creativity must be 0.." + std::to_string(model.max_strength));
            request.params.strength = strength;
        }
    }
    if (model.upscales && !request.params.upscale_factor && request.params.width != request.params.height) {
        throw BadRequest(std::string(model.id) + " upscales to a square: size must be NxN, " +
                         std::to_string(config::kMinImageSide) + ".." + std::to_string(config::kMaxImageSide) +
                         " in multiples of " + std::to_string(config::kImageSideMultiple));
    }
    request.params.loras = parse_loras(j, model);
    if (model.is_ideogram() && request.params.loras && !request.params.loras->empty())
        throw BadRequest("Ideogram edits support base weights only");
    // Always checked, so two distilled LoRAs are refused even when steps is given.
    const auto distilled_steps = lora_steps(model, request.params.loras);
    if (distilled_steps && !j.contains("steps") && !model.fixed_steps && !model.steps_from_cli)
        request.params.steps = *distilled_steps;

    parse_preview(j, model, request);

    std::string ignored;
    for (const auto& item : j.items()) {
        if (item.key() != "seed" && item.key() != "steps" && item.key() != "stream" &&
            item.key() != "preview" && item.key() != "partial_images" &&
            item.key() != "response_format" && item.key() != "prompt" &&
            item.key() != "model" && item.key() != "n" && item.key() != "size" &&
            item.key() != "loras" && item.key() != "resize_references" && item.key() != "keep_denoising" &&
            !(!model.upscale_factors.empty() && (item.key() == "scale" || item.key() == "creativity")) &&
            !(model.video && (item.key() == "seconds" || item.key() == "num_frames" || item.key() == "frame_rate"))) {
            ignored += (ignored.empty() ? "" : ", ") + item.key();
        }
    }
    if (!ignored.empty() && config::kVerboseConsole) {
        std::cout << "[INFO] Ignoring request fields not supported by run.exe: "
                  << ignored << "\n";
    }

    if (!config::is_supported_steps(model, request.params.steps)) {
        throw BadRequest(std::string("steps for ") + model.id + " must be one of: " +
                         config::supported_steps_text(model));
    }
    if (request.response_format != "b64_json" && request.response_format != "url") {
        throw BadRequest("response_format must be b64_json or url");
    }
    return request;
}

struct FormPart {
    std::string name;
    std::string data;
};

// Value of `key` in a header such as: form-data; name="image"; filename="a.png"
std::optional<std::string> header_param(std::string_view header, std::string_view key) {
    std::size_t pos = header.find(';');
    while (pos != std::string_view::npos && pos < header.size()) {
        ++pos;
        while (pos < header.size() && header[pos] == ' ') ++pos;
        const std::size_t eq = header.find('=', pos);
        if (eq == std::string_view::npos) return std::nullopt;
        const std::string name = to_lower(header.substr(pos, eq - pos));
        std::string value;
        pos = eq + 1;
        if (pos < header.size() && header[pos] == '"') {
            for (++pos; pos < header.size() && header[pos] != '"'; ++pos) {
                if (header[pos] == '\\' && pos + 1 < header.size()) ++pos;
                value.push_back(header[pos]);
            }
            pos = header.find(';', pos);
        } else {
            const std::size_t end = header.find(';', pos);
            value = std::string(header.substr(pos, end == std::string_view::npos ? end : end - pos));
            pos = end;
        }
        if (name == key) return value;
    }
    return std::nullopt;
}

std::vector<FormPart> parse_multipart(const std::string& content_type, const std::string& body) {
    auto boundary = header_param(content_type, "boundary");
    if (!boundary || boundary->empty()) throw BadRequest("multipart body needs a boundary");
    const std::string delimiter = "--" + *boundary;
    const auto malformed = [] { return BadRequest("malformed multipart/form-data body"); };

    std::vector<FormPart> parts;
    std::size_t pos = body.find(delimiter);
    if (pos == std::string::npos) throw malformed();
    for (;;) {
        pos += delimiter.size();
        if (body.compare(pos, 2, "--") == 0) return parts;
        if (body.compare(pos, 2, "\r\n") != 0) throw malformed();
        pos += 2;
        const std::size_t header_end = body.find("\r\n\r\n", pos);
        if (header_end == std::string::npos) throw malformed();
        const std::size_t next = body.find("\r\n" + delimiter, header_end + 4);
        if (next == std::string::npos) throw malformed();

        FormPart part;
        const std::string_view headers(body.data() + pos, header_end - pos);
        for (std::size_t line_start = 0; line_start < headers.size();) {
            std::size_t line_end = headers.find("\r\n", line_start);
            if (line_end == std::string_view::npos) line_end = headers.size();
            const auto line = headers.substr(line_start, line_end - line_start);
            if (to_lower(line.substr(0, 20)) == "content-disposition:") {
                part.name = header_param(line, "name").value_or("");
            }
            line_start = line_end + 2;
        }
        part.data = body.substr(header_end + 4, next - header_end - 4);
        parts.push_back(std::move(part));
        pos = next + 2;
    }
}

bool parse_bool_field(const json& value, const char* key) {
    if (value.is_boolean()) return value.get<bool>();
    if (value.is_number_integer()) {
        const int number = value.get<int>();
        if (number == 0 || number == 1) return number == 1;
    }
    if (value.is_string()) {
        const std::string text = to_lower(value.get<std::string>());
        if (text == "true" || text == "1" || text == "on" || text == "yes") return true;
        if (text == "false" || text == "0" || text == "off" || text == "no" || text.empty()) return false;
    }
    throw BadRequest(std::string(key) + " must be true or false");
}

// Keep every reference the worker can accept. One-image editors still use the first.
void attach_images(GenerationRequest& request, std::vector<std::string> images) {
    const int limit = std::max(1, request.params.model->max_references);
    if (images.empty()) throw BadRequest("image edits need an input image");
    for (const auto& image : images) {
        if (image.empty()) throw BadRequest("input image is empty");
    }
    if (static_cast<int>(images.size()) > limit) {
        if (request.params.model->native_references) {
            throw BadRequest(std::string(request.params.model->id) + " accepts " +
                             (limit == 1 ? "one reference image" : "1 to " + std::to_string(limit) + " reference images"));
        }
        if (config::kVerboseConsole) std::cout << "[INFO] Received " << images.size() << " input images; editing the first\n";
        images.resize(1);
    } else if (images.size() > 1 && config::kVerboseConsole) {
        std::cout << "[INFO] Received " << images.size() << " reference images, in this order\n";
    }
    request.image = images.front();
    request.images = std::move(images);
}

// Multipart fields arrive as text; convert the integer ones for parse_fields.
json form_value(const std::string& key, const std::string& value) {
    if (key != "n" && key != "seed" && key != "steps" && key != "partial_images" && key != "scale" &&
        key != "creativity") return value;
    try {
        std::size_t used = 0;
        const long long number = std::stoll(value, &used);
        if (used == value.size()) return number;
    } catch (const std::exception&) {
    }
    throw BadRequest(key + " must be an integer");
}

}  // namespace

const config::ModelConfig& parse_model(const json& body) {
    if (!body.contains("model")) return config::default_model();
    if (!body["model"].is_string()) throw BadRequest("model must be a string");
    const auto id = body["model"].get<std::string>();
    const auto* model = config::find_model(id);
    if (!model) throw BadRequest("unknown model: " + id + "; see GET /v1/models");
    return require_available(*model);
}

std::string decode_image_data(const std::string& text) {
    std::string_view data(text);
    if (data.rfind("data:", 0) == 0) {
        const auto comma = data.find(',');
        if (comma == std::string_view::npos ||
            to_lower(data.substr(0, comma)).find(";base64") == std::string::npos) {
            throw BadRequest("image data URLs must be base64 encoded");
        }
        data.remove_prefix(comma + 1);
    }
    auto image = base64_decode(data);
    if (!image || image->empty()) {
        throw BadRequest("image must be base64 or a data:image/...;base64 URL");
    }
    return std::move(*image);
}

GenerationRequest parse_generation_request(const std::string& body) {
    return parse_fields(parse_json_object(body), false);
}

GenerationRequest parse_video_request(const std::string& body) {
    const json j = parse_json_object(body);
    if (!j.contains("model") && !config::default_model().video) {
        throw BadRequest("select a video model (see GET /v1/models, \"video\": true)");
    }
    json fields = j;
    json image_value, last_value;
    if (fields.contains("image")) {
        image_value = std::move(fields["image"]);
        fields.erase("image");
    }
    if (fields.contains("last_image")) {
        last_value = std::move(fields["last_image"]);
        fields.erase("last_image");
    }
    std::string image, last_image;
    if (!image_value.is_null() || !last_value.is_null()) {
        // Image to video: the first frame (LTX center-crops it, MiniMax-H3 stretches it).
        // MiniMax-H3 can also take a last frame, which the worker center-crops.
        const auto& model = request_model(fields, false);
        if (!model.video) {
            throw BadRequest(std::string(model.id) + " does not make videos; select a video model");
        }
        if (!model.image_to_video) {
            throw BadRequest(std::string(model.id) + " does not take an input image");
        }
        const auto& v = config::video_spec(model);
        auto decode = [](const json& value, const char* name) {
            if (value.is_null()) return std::string();
            if (!value.is_string()) throw BadRequest(std::string(name) + " must be a base64 string or data URL");
            std::string bytes = decode_image_data(value.get<std::string>());
            if (bytes.empty()) throw BadRequest(std::string(name) + " is empty");
            return bytes;
        };
        if (!image_value.is_null()) image = decode(image_value, "image");
        if (!last_value.is_null()) {
            if (!v.last_frame) throw BadRequest(std::string(model.id) + " does not take a last frame");
            last_image = decode(last_value, "last_image");
        }
        const std::string& canvas_source = !image.empty() ? image : last_image;
        if (!canvas_source.empty() && v.canvas_short_edge && (!fields.contains("size") || fields["size"] == "auto")) {
            // No size: the model's canvas for the image's own shape, as its released pipeline does
            // (set before the length is checked against what that size allows). The first frame wins.
            const auto [width, height] = encoded_image_size(canvas_source);
            check_video_aspect(v, width, height, image.empty() ? "last frame" : "input image");
            const auto [canvas_width, canvas_height] = config::video_canvas(v, width, height);
            fields["size"] = std::to_string(canvas_width) + "x" + std::to_string(canvas_height);
        }
    }
    GenerationRequest request = parse_fields(fields, false, true);
    if (!image.empty()) {
        const auto& v = config::video_spec(*request.params.model);
        if (v.max_frames_with_image && request.params.num_frames > v.max_frames_with_image) {
            char text[200];
            std::snprintf(text, sizeof text, "%s makes at most %d frames (%.2f s) from a first frame; got %d frames",
                          request.params.model->id, v.max_frames_with_image,
                          double(v.max_frames_with_image) / request.params.frame_rate, request.params.num_frames);
            throw BadRequest(text);
        }
        request.image = image;
        request.images.push_back(std::move(image));
    }
    request.last_image = std::move(last_image);
    return request;
}

GenerationRequest parse_edit_request(const std::string& content_type, const std::string& body) {
    json fields = json::object();
    std::vector<std::string> images;
    json image_value;
    const bool multipart = to_lower(content_type).rfind("multipart/form-data", 0) == 0;
    if (multipart) {
        for (auto& part : parse_multipart(content_type, body)) {
            if (part.name == "image" || part.name == "image[]") {
                images.push_back(std::move(part.data));
            } else if (!part.name.empty()) {
                // Resolve the model after reading the whole form, including fields after steps.
                fields[part.name] = part.name == "steps" ? json(part.data) : form_value(part.name, part.data);
            }
        }
        if (fields.contains("steps") && !request_model(fields, true).fixed_steps) {
            fields["steps"] = form_value("steps", fields["steps"].get<std::string>());
        }
    } else {
        fields = parse_json_object(body);
        if (fields.contains("image")) {
            image_value = std::move(fields["image"]);
            fields.erase("image");
        }
    }

    GenerationRequest request = parse_fields(fields, true);
    if (!multipart) {
        const int limit = std::max(1, request.params.model->max_references);
        if (image_value.is_array()) {
            if (image_value.empty()) throw BadRequest("image edits need an input image");
            if (static_cast<int>(image_value.size()) > limit && request.params.model->native_references) {
                throw BadRequest(std::string(request.params.model->id) + " accepts " +
                                 (limit == 1 ? "one reference image" : "1 to " + std::to_string(limit) + " reference images"));
            }
            if (!request.params.model->native_references && image_value.size() > 1 && config::kVerboseConsole) {
                std::cout << "[INFO] Received " << image_value.size() << " input images; editing the first\n";
            }
            const std::size_t keep = request.params.model->native_references ? image_value.size() : 1;
            for (std::size_t i = 0; i < keep; ++i) {
                if (!image_value[i].is_string()) throw BadRequest("image must be a base64 string or data URL");
                images.push_back(decode_image_data(image_value[i].get<std::string>()));
            }
        } else if (image_value.is_string()) {
            images.push_back(decode_image_data(image_value.get<std::string>()));
        } else if (!image_value.is_null()) {
            throw BadRequest("image must be a base64 string or data URL");
        }
    }
    attach_images(request, std::move(images));
    return request;
}

GenerationRequest parse_edit_request(const json& body, std::string image) {
    if (image.empty()) throw BadRequest("input image is empty");
    GenerationRequest request = parse_fields(body, true);
    request.images.push_back(image);
    request.image = std::move(image);
    return request;
}

}  // namespace server
