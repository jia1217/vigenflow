#include "http_handlers.hpp"

#include "file_utils.hpp"
#include "input_image.hpp"
#include "lora_list.hpp"
#include "request_parser.hpp"
#include "server_config.hpp"
#include "worker.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <ctime>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace server {

namespace {

// ponytail: all models share one NPU; use per-device locks if more NPUs are added.
std::mutex g_infer_mutex;

// Keep only the latest kMemoryImageLimit image URLs; -k true preserves older chats on disk.
std::mutex g_images_mutex;
std::deque<std::pair<std::string, std::vector<char>>> g_images;

http::response<http::string_body> make_json_response(
    http::status status, unsigned version, bool keep_alive, const json& body) {
    http::response<http::string_body> res{status, version};
    res.set(http::field::content_type, "application/json");
    res.keep_alive(keep_alive);
    res.body() = body.dump();
    res.prepare_payload();
    return res;
}

http::response<http::vector_body<char>> make_image_response(
    unsigned version, bool keep_alive, std::vector<char>&& data, const std::string& mime) {
    http::response<http::vector_body<char>> res{http::status::ok, version};
    res.set(http::field::content_type, mime);
    res.set(http::field::content_disposition, "inline");
    res.keep_alive(keep_alive);
    res.body() = std::move(data);
    res.prepare_payload();
    return res;
}

// Content type of a generated file by its extension (videos are MP4).
std::string media_type(const std::string& filename) {
    const std::string ext = fs::path(filename).extension().string();
    return ext == ".mp4" ? "video/mp4" : ext == ".bmp" ? "image/bmp" : "image/png";
}

std::string format_seconds(double seconds) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << seconds << "s";
    return out.str();
}

std::string format_e2e(double seconds, bool minutes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << seconds << "s";
    if (minutes) out << " (" << std::setprecision(2) << seconds / 60.0 << " min)";
    return out.str();
}

std::string format_whole_seconds(double seconds) {
    const auto rounded = static_cast<long long>(seconds + 0.5);
    return std::to_string(rounded) + "s";
}

nlohmann::ordered_json build_generation_info(
    const GenParams& params,
    const GenerationTimingInfo& timing) {
    nlohmann::ordered_json info;
    info["0_Model"] = params.model->id;
    info["1_Image_H"] = params.height;
    info["2_Image_W"] = params.width;
    info["3_Denoising_steps"] = params.steps;
    info["4_Seed"] = params.seed;

    if (timing.text_encoder_seconds) {
        info["5_Text_encoder"] = format_seconds(*timing.text_encoder_seconds);
    }
    // Edits and image to video. Keeps the existing numbered keys; it sorts with the text encoder.
    if (timing.vae_encoder_seconds) {
        info["5_Vae_encoder"] = format_seconds(*timing.vae_encoder_seconds);
    }
    if (timing.denoising_seconds_per_step) {
        const double total_seconds = timing.denoising_total_seconds.value_or(
            *timing.denoising_seconds_per_step * params.steps);
        info["6_Denoising"] =
            format_seconds(*timing.denoising_seconds_per_step) + "/step, " +
            format_whole_seconds(total_seconds);
    }
    if (timing.vae_decoder_seconds) {
        info["7_Vae_decoder"] = format_seconds(*timing.vae_decoder_seconds);
    }
    if (timing.e2e_runtime_seconds) {
        info["8_E2E_runtime"] = format_e2e(*timing.e2e_runtime_seconds, std::string(params.model->id) == "minimax-h3");
    }

    info["9_Worker_wall_time"] = format_seconds(timing.worker_wall_seconds);
    if (params.model->video) {
        info["11_Frames"] = params.num_frames;
        info["12_Frame_rate"] = params.frame_rate;
        info["13_Duration"] = format_seconds(static_cast<double>(params.num_frames) / params.frame_rate);
    }
    if (params.loras) {
        std::string loras;
        for (const auto& name : *params.loras) loras += (loras.empty() ? "" : ", ") + name;
        info["10_LoRAs"] = loras.empty() ? "none" : loras;
    }
    return info;
}

// The line under a chat image: chat clients do not show the response metadata.
std::string generation_summary(const GenParams& params, const GenerationTimingInfo& timing) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << '*' << (params.model->edits_image ? "Edited" : "Generated")
        << " by " << params.model->id;
    if (timing.e2e_runtime_seconds) out << " in " << *timing.e2e_runtime_seconds << " s";
    out << " (" << params.width << "x" << params.height << ", seed " << params.seed << ", " << params.steps
        << " steps; " << timing.worker_wall_seconds
        << " s in total with model loading)*";
    return out.str();
}

// Streamed chat replies carry the image in delta.images and name it in a Markdown link reference
// definition, which Markdown renderers do not show, so that a follow-up edit can find it.
constexpr std::string_view kChatImageRef = "[vigenflow-image]: ";

// Base URL as the client reached us, so returned image URLs work off-machine too.
std::string request_base_url(const http::request<http::string_body>& req) {
    const auto host = req[http::field::host];
    if (!host.empty()) {
        return "http://" + std::string(host);
    }
    return "http://127.0.0.1:" + std::to_string(config::port);
}

// Both chat and image API URLs obey the same storage setting.
std::string publish_image(const http::request<http::string_body>& req, const std::string& path) {
    const auto filename = fs::path(path).filename().string();
    if (!config::keep_images) {
        auto data = read_binary_file(path);
        cleanup_generated_image(path, false);
        std::lock_guard<std::mutex> lock(g_images_mutex);
        g_images.emplace_back(filename, std::move(data));
        while (g_images.size() > config::kMemoryImageLimit) g_images.pop_front();
    }
    return request_base_url(req) + "/images/" + filename;
}

http::message_generator handle_get_models(unsigned version, bool keep_alive) {
    json data = json::array();
    for (const auto& model : config::models) {
        if (!model.available) continue;
        json item = {{"id", model.id}, {"object", "model"}, {"created", 0}, {"owned_by", "local"},
                     {"edits_image", model.edits_image},
                     {"upscales", model.upscales}, {"prompt_required", !model.upscales},
                     {"reference_limit", model.edits_image ? model.max_references : 0},
                     {"native_references", model.native_references},
                     {"reference_token_limit", model.native_references ? model.reference_token_limit : 0},
                     {"reference_preparation", model.native_references ? model.reference_preparation : ""},
                     {"supports_preview", model.supports_preview},
                     {"supports_cancel", model.supports_cancel},
                     {"supported_steps", model.supported_steps},
                     {"default_steps", model.default_steps}, {"default_seed", model.default_seed},
                     {"supported_sizes", json::array({std::to_string(config::kImageWidth) + "x" +
                                                     std::to_string(config::kImageHeight)})},
                     {"is_default", config::default_model_id == model.id}};
        // All workers accept these output dimensions, including image editing.
        item["supported_sizes"] = json::array();
        for (const std::string size : config::kSizePresets)
            if (!model.max_pixels || std::stoi(size) * std::stoi(size.substr(size.find('x') + 1)) <= model.max_pixels)
                item["supported_sizes"].push_back(size);
        if (model.native_references) item["reference_patch_size"] = model.reference_patch_size;
        if (model.upscales) {  // square outputs only
            item["supported_sizes"] = json::array({"512x512", "768x768", "1024x1024", "1536x1536", "2048x2048"});
        }
        if (!model.upscale_factors.empty()) {  // "scale": output = input x factor; "creativity": strength
            item["upscale_factors"] = model.upscale_factors;
            item["default_upscale_factor"] = model.default_upscale_factor;
            item["max_upscale_side"] = model.max_upscale_side;
            item["strength"] = {{"min", 0}, {"max", model.max_strength}, {"default", model.default_strength}};
        }
        if (model.keep_denoising) item["keep_denoising"] = true;  // the request may set keep_denoising
        // One entry in the browser for text to image and editing: images switch to "edit_model".
        if (const auto* partner = config::edit_partner(model)) item["edit_model"] = partner->id;
        if (const auto* partner = config::generation_partner(model)) item["merged_into"] = partner->id;
        if (model.video) {  // POST /v1/videos/generations with seconds or num_frames, frame_rate
            item["video"] = true;
            if (model.image_to_video) item["image_to_video"] = true;  // optional "image": the first frame
            const auto& v = config::video_spec(model);
            item["supported_sizes"] = json::array();
            for (const char* size : v.size_presets) item["supported_sizes"].push_back(size);
            json rates = json::array();
            for (const int rate : v.frame_rates) if (rate) rates.push_back(rate);
            item["video_limits"] = {{"max_frames", v.max_frames}, {"min_frames", v.min_frames},
                                    {"frame_step", v.frame_step}, {"frame_offset", v.frame_offset},
                                    {"default_seconds", v.default_seconds},
                                    {"default_frame_rate", v.default_frame_rate}, {"frame_rates", rates},
                                    {"time_hint", v.time_hint}, {"image_fit", v.image_fit},
                                    {"canvas_short_edge", v.canvas_short_edge},
                                    {"canvas_max_pixels", v.canvas_max_pixels}, {"max_aspect", v.max_aspect},
                                    {"round_up_frames", v.round_up_frames},
                                    {"max_video_tokens", v.max_video_tokens}, {"token_side", v.token_side},
                                    {"latents_per_step", v.latents_per_step}, {"latent_offset", v.latent_offset},
                                    {"max_frames_with_image", v.max_frames_with_image},
                                    {"audio_prompt", v.audio_prompt}, {"last_frame", v.last_frame}};
        }
        item["size_limits"] = {{"min", model.min_side}, {"max", config::kMaxImageSide},
                               {"multiple", config::kImageSideMultiple}};
        if (model.max_aspect_ratio) item["size_limits"]["max_aspect"] = model.max_aspect_ratio;
        if (model.max_pixels) item["size_limits"]["max_pixels"] = model.max_pixels;
        if (model.video) {
            const auto& v = config::video_spec(model);
            item["size_limits"] = {{"min", v.min_side}, {"max", v.max_side}, {"multiple", v.multiple}};
        }
        // Read on every listing, so edits to loras.jsonc show after a refresh.
        try {
            if (const auto loras = read_loras(model)) {
                item["loras"] = json::array();
                for (const auto& lora : *loras) {
                    item["loras"].push_back({{"name", lora.name}, {"enabled", lora.enabled}, {"scale", lora.scale},
                                             {"trigger", lora.trigger}, {"license", lora.license},
                                             {"file", lora.file}, {"status", lora.status}});
                    // The UI selects these steps with the LoRA, unless --steps was given.
                    if (lora.steps) {
                        item["loras"].back()["steps"] = model.steps_from_cli ? model.default_steps : *lora.steps;
                    }
                }
            }
        } catch (const std::exception& e) {
            item["lora_error"] = e.what();
        }
        data.push_back(std::move(item));
    }
    return make_json_response(http::status::ok, version, keep_alive,
                              json{{"object", "list"}, {"data", data}});
}

http::message_generator handle_get_image_file(
    const std::string& target, unsigned version, bool keep_alive) {
    const std::string filename = target.substr(8);
    if (!is_safe_filename(filename)) {
        return make_json_response(
            http::status::bad_request, version, keep_alive, json{{"error", "invalid filename"}});
    }

    {
        std::lock_guard<std::mutex> lock(g_images_mutex);
        for (const auto& image : g_images) {
            if (image.first == filename) {
                auto res = make_image_response(version, keep_alive, std::vector<char>(image.second), media_type(filename));
                res.set(http::field::cache_control, "no-store");
                return res;
            }
        }
    }

    const std::string fullpath = (fs::path(config::output_dir) / filename).string();
    if (!fs::exists(fullpath)) {
        return make_json_response(
            http::status::not_found, version, keep_alive, json{{"error", "image not found"}});
    }

    auto data = read_binary_file(fullpath);
    return make_image_response(version, keep_alive, std::move(data), media_type(fullpath));
}

// A PNG this server returned earlier, from the memory cache or the output directory.
std::optional<std::vector<char>> find_published_image(const std::string& filename) {
    if (!is_safe_filename(filename)) return std::nullopt;
    {
        std::lock_guard<std::mutex> lock(g_images_mutex);
        for (const auto& image : g_images) {
            if (image.first == filename) return image.second;
        }
    }
    const auto path = fs::path(config::output_dir) / filename;
    if (!fs::is_regular_file(path)) return std::nullopt;
    return read_binary_file(path.string());
}

// Edit inputs are decoded before waiting for the NPU, so bad images fail fast.
WorkerResult run_generation(GenerationRequest& request) {
    std::vector<WorkerInputImage> inputs;
    std::vector<std::string> encoded = request.images;
    if (encoded.empty() && !request.image.empty()) encoded.push_back(request.image);
    const bool original = request.params.model && request.params.model->native_references;
    // A video's first frame is passed as uploaded: the worker crops and prepares it itself.
    const bool keep_as_is = original || (request.params.model && request.params.model->video);
    for (const auto& bytes : encoded) {
        if (keep_as_is) inputs.emplace_back(bytes, OriginalReference{});
        else inputs.emplace_back(bytes, request.params.width, request.params.height);
        request.params.input_images.push_back(inputs.back().path());
    }
    if (!request.params.input_images.empty()) request.params.input_image = request.params.input_images.front();
    if (const int factor = request.params.upscale_factor; factor > 0 && !inputs.empty()) {
        const auto& model = *request.params.model;
        const int w = inputs.front().width() * factor, h = inputs.front().height() * factor;
        if (std::max(w, h) > model.max_upscale_side)
            throw BadRequest("x" + std::to_string(factor) + " of " + std::to_string(inputs.front().width()) + "x" +
                             std::to_string(inputs.front().height()) + " would be " + std::to_string(w) + "x" +
                             std::to_string(h) + "; " + model.id + " makes at most " +
                             std::to_string(model.max_upscale_side) + " pixels per side. Choose a smaller scale");
        request.params.width = w;
        request.params.height = h;
    }
    if (!request.last_image.empty()) {
        inputs.emplace_back(request.last_image, OriginalReference{});
        request.params.input_last_image = inputs.back().path();
    }
    if (original) {
        long long tokens = 0;
        const auto& model = *request.params.model;
        const int patch = model.reference_patch_size;
        for (const auto& input : inputs) {
            const int w = input.width() / patch, h = input.height() / patch;
            if (std::min(w, h) * patch < model.min_side)
                throw BadRequest("each aligned reference side must be at least " + std::to_string(model.min_side) + " pixels");
            if (model.max_aspect_ratio && std::max(w, h) > model.max_aspect_ratio * std::min(w, h))
                throw BadRequest("aligned reference aspect ratio must be at most " + std::to_string(model.max_aspect_ratio) + ":1");
            tokens += static_cast<long long>(w) * h;
        }
        const int limit = model.reference_token_limit;
        if (limit > 0 && tokens > limit) {
            throw BadRequest("the reference images use " + std::to_string(tokens) + " of " +
                             std::to_string(limit) +
                             " tokens (" + std::to_string(patch) + " x " + std::to_string(patch) +
                             " pixels each). Shrink them or remove an image before uploading");
        }
    }
    std::lock_guard<std::mutex> lock(g_infer_mutex);
    return run_worker(request.params);
}

http::message_generator make_generation_response(
    const http::request<http::string_body>& req, const GenerationRequest& request,
    const WorkerResult& result, unsigned version, bool keep_alive) {
    const std::string mime = media_type(result.image_path);
    if (req[http::field::accept] == mime) {
        auto data = read_binary_file(result.image_path);
        cleanup_generated_image(result.image_path, config::keep_images);
        auto res = make_image_response(version, keep_alive, std::move(data), mime);
        std::string timing = "worker;dur=" + std::to_string(result.timing.worker_wall_seconds * 1000.0);
        if (result.timing.e2e_runtime_seconds) {
            timing += ", inference;dur=" + std::to_string(*result.timing.e2e_runtime_seconds * 1000.0);
        }
        res.set("Server-Timing", timing);
        res.set("X-Image-Model", request.params.model->id);
        return res;
    }

    const bool return_url = request.response_format == "url";
    json item;
    if (return_url) {
        item["url"] = publish_image(req, result.image_path);
    } else {
        item["b64_json"] = base64_encode(read_binary_file(result.image_path));
    }

    const auto info = build_generation_info(request.params, result.timing);
    const json body = {
        {"created", static_cast<long long>(std::time(nullptr))},
        {"model", request.params.model->id},
        {"data", json::array({item})},
        {"info", info.dump()},
        {"metadata", json::parse(info.dump())}};

    if (!return_url) cleanup_generated_image(result.image_path, config::keep_images);

    return make_json_response(http::status::ok, version, keep_alive, body);
}

// Returned by a handler that answered through its event stream; the connection does not send it.
http::message_generator streamed(unsigned version, bool keep_alive) {
    return make_json_response(http::status::ok, version, keep_alive, json{{"streamed", true}});
}

// "stream": true, as OpenAI's image API streams: a <type>.partial_image event for each preview frame
// (a JPEG, with VigenFlow's step and steps), then one <type>.completed event with the final image
// (b64_json, or url for "response_format": "url") and the generation metadata. <type> is
// image_generation or image_edit. An error after the first event is sent as an "error" event.
http::message_generator stream_generation(
    const http::request<http::string_body>& req, GenerationRequest& request, EventStream& events, bool edit,
    unsigned version, bool keep_alive) {
    const std::string type = edit ? "image_edit." : "image_generation.";
    const long long created = static_cast<long long>(std::time(nullptr));
    const std::string size = std::to_string(request.params.width) + "x" + std::to_string(request.params.height);
    int index = 0;
    request.params.on_preview = [&](const PreviewFrame& frame) {
        if (request.partial_images >= 0 && index >= request.partial_images) return;
        const json data = {{"type", type + "partial_image"}, {"created_at", created}, {"size", size},
                           {"output_format", "jpeg"}, {"partial_image_index", index++},
                           {"step", frame.step}, {"steps", frame.steps},
                           {"b64_json", base64_encode(read_binary_file(frame.path))}};
        events.send(type + "partial_image", data.dump());
    };
    const WorkerResult result = run_generation(request);
    json data = {{"type", type + "completed"}, {"created_at", created}, {"size", size},
                 {"output_format", media_type(result.image_path) == "image/png" ? "png" : "bmp"},
                 {"model", request.params.model->id}};
    if (request.response_format == "url") {
        data["url"] = publish_image(req, result.image_path);
    } else {
        data["b64_json"] = base64_encode(read_binary_file(result.image_path));
        cleanup_generated_image(result.image_path, config::keep_images);
    }
    data["metadata"] = json::parse(build_generation_info(request.params, result.timing).dump());
    events.send(type + "completed", data.dump());
    return streamed(version, keep_alive);
}

http::message_generator handle_image_generation(
    const http::request<http::string_body>& req, EventStream& events, unsigned version, bool keep_alive) {
    GenerationRequest request = parse_generation_request(req.body());
    if (request.stream) return stream_generation(req, request, events, false, version, keep_alive);
    const WorkerResult result = run_generation(request);
    return make_generation_response(req, request, result, version, keep_alive);
}

// POST /v1/videos/generations: text to video, or image to video with "image"; the response has the
// MP4 as a URL or base64 (b64_json).
http::message_generator handle_video_generation(
    const http::request<http::string_body>& req, unsigned version, bool keep_alive) {
    GenerationRequest request = parse_video_request(req.body());
    if (request.stream) throw BadRequest("stream is supported for images only");
    const WorkerResult result = run_generation(request);
    return make_generation_response(req, request, result, version, keep_alive);
}

http::message_generator handle_image_edit(
    const http::request<http::string_body>& req, EventStream& events, unsigned version, bool keep_alive) {
    GenerationRequest request =
        parse_edit_request(std::string(req[http::field::content_type]), req.body());
    if (request.stream) return stream_generation(req, request, events, true, version, keep_alive);
    const WorkerResult result = run_generation(request);
    return make_generation_response(req, request, result, version, keep_alive);
}

bool is_image_tool(const json& name) {
    return name == "generate_image" || name == "edit_image";
}

// Resolve an image reference from a chat message to encoded image bytes.
std::string load_chat_image(const std::string& url) {
    if (url.rfind("data:", 0) == 0) return decode_image_data(url);
    const auto at = url.rfind("/images/");
    if (at != std::string::npos) {
        const auto filename = url.substr(at + 8, url.find_first_of("?#", at) - (at + 8));
        if (auto image = find_published_image(filename)) return std::string(image->begin(), image->end());
        throw BadRequest("the image to edit has expired; attach it again, or start the server "
                         "with -k true to keep images");
    }
    throw BadRequest("cannot read image " + url.substr(0, 200) + "; attach the image to your message");
}

void add_markdown_images(const std::string& text, std::vector<std::string>& urls) {
    for (auto pos = text.find("!["); pos != std::string::npos; pos = text.find("![", pos + 2)) {
        const auto close = text.find("](", pos + 2);
        if (close == std::string::npos) break;
        const auto end = text.find_first_of(") \t\r\n", close + 2);
        if (end != std::string::npos && text[end] == ')') {
            urls.push_back(text.substr(close + 2, end - close - 2));
        }
    }
    for (auto pos = text.find(kChatImageRef); pos != std::string::npos; pos = text.find(kChatImageRef, pos + 1)) {
        if (pos != 0 && text[pos - 1] != '\n') continue;
        const auto start = pos + kChatImageRef.size();
        const auto end = text.find_first_of(" \t\r\n", start);
        urls.push_back(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
    }
}

bool is_tag_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == ':';
}

// Index just past the '>' that closes a tag, ignoring '>' inside quoted attributes.
std::size_t find_tag_end(const std::string& text, std::size_t pos) {
    char quote = 0;
    for (; pos < text.size(); ++pos) {
        const char c = text[pos];
        if (quote) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return pos + 1;
        }
    }
    return std::string::npos;
}

// Remove complete <tag ...>...</tag> and <tag .../> elements, or with keep_inner only
// their tags. A '<' that does not start such an element stays, e.g. "I <3 cats".
std::string strip_markup(const std::string& text, bool keep_inner) {
    std::string out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const auto lt = text.find('<', pos);
        if (lt == std::string::npos) {
            out.append(text, pos, std::string::npos);
            break;
        }
        out.append(text, pos, lt - pos);
        std::size_t name_end = lt + 1;
        while (name_end < text.size() && is_tag_name_char(text[name_end])) ++name_end;
        const std::string name = text.substr(lt + 1, name_end - lt - 1);
        const bool name_ok = !name.empty() && std::isalpha(static_cast<unsigned char>(name[0])) &&
                             name_end < text.size() &&
                             std::string(" \t\r\n/>").find(text[name_end]) != std::string::npos;
        const auto open_end = name_ok ? find_tag_end(text, name_end) : std::string::npos;
        if (open_end != std::string::npos && text[open_end - 2] == '/') {
            pos = open_end;  // <tag .../>
            continue;
        }
        const std::string close_tag = "</" + name + ">";
        const auto close = open_end == std::string::npos ? std::string::npos : text.find(close_tag, open_end);
        if (close == std::string::npos) {
            out.push_back('<');
            pos = lt + 1;
            continue;
        }
        if (keep_inner) out += strip_markup(text.substr(open_end, close - open_end), true);
        pos = close + close_tag.size();
    }
    return out;
}

std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

// Open WebUI puts markup such as <attached_files>...</attached_files> in the user's
// message; the text encoder should see only what the user typed. If everything was
// markup, keep the text inside the tags, e.g. <user_query>a cat</user_query>.
std::string clean_chat_prompt(const std::string& text) {
    std::string prompt = trim(strip_markup(text, false));
    if (prompt.empty()) prompt = trim(strip_markup(text, true));
    return prompt;
}

// Newest image in the chat: an attached image, or a Markdown image this server
// returned earlier, so follow-up messages keep editing the latest result.
std::optional<std::string> find_chat_image(const json& messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        const json role = it->value("role", json());
        if (role != "user" && role != "assistant") continue;
        const json content = it->value("content", json());
        std::vector<std::string> urls;
        if (content.is_string()) {
            add_markdown_images(content.get<std::string>(), urls);
        } else if (content.is_array()) {
            for (const auto& part : content) {
                if (!part.is_object()) continue;
                const json type = part.value("type", json());
                if (type == "text" && part.contains("text") && part["text"].is_string()) {
                    add_markdown_images(part["text"].get<std::string>(), urls);
                } else if (type == "image_url" && part.contains("image_url")) {
                    // Open WebUI sends either {"url": ...} or a plain string.
                    const json& image_url = part["image_url"];
                    if (image_url.is_string()) {
                        urls.push_back(image_url.get<std::string>());
                    } else if (image_url.is_object() && image_url.contains("url") &&
                               image_url["url"].is_string()) {
                        urls.push_back(image_url["url"].get<std::string>());
                    }
                }
            }
        }
        if (!urls.empty()) return load_chat_image(urls.back());
    }
    return std::nullopt;
}


// The image tool in Native mode signals that the user enabled Image.
// Generate here so the chat's model selects the worker, independent of WebUI's
// global image-engine model. Background chat calls must not start another worker.
http::message_generator handle_chat_completion(
    const http::request<http::string_body>& req, unsigned version, bool keep_alive) {
    const json body = json::parse(req.body(), nullptr, false);
    if (!body.is_object() || !body.contains("messages") ||
        !body["messages"].is_array() || body["messages"].empty()) {
        throw BadRequest("messages must be a non-empty array");
    }
    for (const auto& message : body["messages"]) {
        if (!message.is_object() || !message.contains("role") || !message["role"].is_string()) {
            throw BadRequest("each message must have a string role");
        }
    }
    if (body.contains("stream") && !body["stream"].is_boolean()) {
        throw BadRequest("stream must be a boolean");
    }
    const auto& model = parse_model(body);
    const json tools = body.value("tools", json::array());
    if (!tools.is_null() && !tools.is_array()) {
        throw BadRequest("tools must be an array");
    }

    static std::atomic<unsigned long long> counter{0};
    const std::string id = "chatcmpl-" + std::to_string(std::time(nullptr)) + "-" +
                           std::to_string(++counter);
    json message = {{"role", "assistant"}, {"content", " "}};
    json metadata;
    json images;  // streamed replies only
    const bool stream = body.value("stream", false);
    const auto& last = body["messages"].back();
    const json choice = body.value("tool_choice", json("auto"));
    if (choice.is_object()) {
        if (choice.value("type", json()) != "function" || !choice.contains("function") ||
            !choice["function"].is_object() ||
            !is_image_tool(choice["function"].value("name", json()))) {
            throw BadRequest("only the generate_image and edit_image tools are supported");
        }
    } else if (!choice.is_null() && choice != "auto" && choice != "none" && choice != "required") {
        throw BadRequest("invalid tool_choice");
    }
    const bool allow_image = choice != "none";
    if (last["role"] == "user" && allow_image) {
        for (const auto& tool : tools) {
            if (!tool.is_object() || tool.value("type", json()) != "function" ||
                !tool.contains("function") || !tool["function"].is_object() ||
                !is_image_tool(tool["function"].value("name", json()))) {
                continue;
            }
            std::string prompt;
            const json content = last.value("content", json());
            if (content.is_string()) {
                prompt = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto& part : content) {
                    if (part.is_object() && part.value("type", json()) == "text" &&
                        part.contains("text") && part["text"].is_string()) {
                        if (!prompt.empty()) prompt += "\n";
                        prompt += part["text"].get<std::string>();
                    }
                }
            }
            prompt = clean_chat_prompt(prompt);
            if (prompt.empty()) {
                throw BadRequest("image generation requires a text message");
            }
            json image_body = {{"model", model.id}, {"prompt", prompt}};
            for (const char* field : {"seed", "steps"}) {
                if (body.contains(field)) image_body[field] = body[field];
            }
            GenerationRequest request;
            if (model.edits_image) {
                auto image = find_chat_image(body["messages"]);
                if (!image) {
                    throw BadRequest(std::string(model.id) + " edits an image: attach one to your "
                                     "message, or generate one earlier in this chat");
                }
                request = parse_edit_request(image_body, std::move(*image));
            } else {
                request = parse_generation_request(image_body.dump());
            }
            const WorkerResult result = run_generation(request);
            std::string data_uri;
            if (stream) data_uri = "data:image/png;base64," + base64_encode(read_binary_file(result.image_path));
            const std::string url = publish_image(req, result.image_path);  // edits read it back from here
            const std::string summary = generation_summary(request.params, result.timing);
            if (stream) {
                // Open WebUI saves delta.images as files of the message and shows them from its own server,
                // so the image also appears in a browser that cannot reach this server.
                message["content"] = std::string(kChatImageRef) + url + "\n\n" + summary;
                images = json::array({{{"type", "image_url"}, {"image_url", {{"url", data_uri}}}}});
            } else {
                message["content"] = std::string(model.edits_image ? "![Edited image](" : "![Generated image](") +
                                     url + ")\n\n" + summary;
            }
            metadata = build_generation_info(request.params, result.timing);
            break;
        }
    }

    json reply = {{"id", id}, {"object", "chat.completion"},
                  {"created", static_cast<long long>(std::time(nullptr))},
                  {"model", model.id},
                  {"choices", json::array({{{"index", 0}, {"message", message},
                                             {"finish_reason", "stop"}}})}};
    if (!metadata.is_null()) reply["metadata"] = metadata;
    if (!stream) {
        return make_json_response(http::status::ok, version, keep_alive, reply);
    }

    reply["object"] = "chat.completion.chunk";
    http::response<http::string_body> res{http::status::ok, version};
    res.set(http::field::content_type, "text/event-stream");
    res.set(http::field::cache_control, "no-cache");
    res.keep_alive(keep_alive);
    // The text and the whole image in one event, with no Base64 text fragments.
    json delta = message;
    if (!images.is_null()) delta["images"] = images;
    reply["choices"] = json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}});
    res.body() = "data: " + reply.dump() + "\n\n";
    reply["choices"] = json::array({{{"index", 0}, {"delta", json::object()},
                                    {"finish_reason", "stop"}}});
    res.body() += "data: " + reply.dump() + "\n\ndata: [DONE]\n\n";
    res.prepare_payload();
    return res;
}

// A failure after the stream began: the status line is already sent, so it ends the stream as an event.
http::message_generator stream_error(EventStream& events, const std::string& message, unsigned version,
                                     bool keep_alive, const char* code = nullptr) {
    json error = {{"message", message}};
    if (code) error["code"] = code;
    events.send("error", json{{"type", "error"}, {"error", error}}.dump());
    return streamed(version, keep_alive);
}

// POST /v1/cancel: stop the image being made (the page's Stop button). Its own request then fails with
// "cancelled": true. 409 when nothing is running or the running model cannot stop.
http::message_generator handle_cancel(unsigned version, bool keep_alive) {
    switch (stop_generation()) {
    case StopResult::stopping:
        if (config::kVerboseConsole) std::cout << "[INFO] Stopping the current generation\n";
        return make_json_response(http::status::ok, version, keep_alive, json{{"stopping", true}});
    case StopResult::idle:
        return make_json_response(http::status::conflict, version, keep_alive,
                                  json{{"stopping", false}, {"error", "no generation is running"}});
    case StopResult::unsupported:
        break;
    }
    return make_json_response(http::status::conflict, version, keep_alive,
                              json{{"stopping", false}, {"error", "the running model cannot be stopped"}});
}

}  // namespace

http::message_generator handle_request(http::request<http::string_body>&& req, EventStream& events) {
    const bool keep_alive = req.keep_alive();
    const std::string target = std::string(req.target());
    if (config::kVerboseConsole) std::cout << "[REQ] " << req.method_string() << " " << target << "\n";

    try {
        const bool is_get = req.method() == http::verb::get;
        const bool is_post = req.method() == http::verb::post;

        const auto path = target.substr(0, target.find('?'));
        if (path == "/" || path == "/index.html") {
            if (is_get) {
                http::response<http::string_body> res{http::status::ok, req.version()};
                res.set(http::field::content_type, "text/html; charset=utf-8");
                res.set(http::field::cache_control, "no-store");
                res.set("X-Content-Type-Options", "nosniff");
                res.keep_alive(keep_alive);
                res.body() = kWebUi;
                res.prepare_payload();
                return res;
            }
        } else if (target == "/health") {
            if (is_get) {
                return make_json_response(
                    http::status::ok, req.version(), keep_alive, json{{"status", "ok"}});
            }
        } else if (target == "/v1/models") {
            if (is_get) {
                return handle_get_models(req.version(), keep_alive);
            }
        } else if (target == "/v1/chat/completions") {
            if (is_post) {
                return handle_chat_completion(req, req.version(), keep_alive);
            }
        } else if (target == "/v1/images/generations") {
            if (is_post) {
                return handle_image_generation(req, events, req.version(), keep_alive);
            }
        } else if (target == "/v1/videos/generations") {
            if (is_post) {
                return handle_video_generation(req, req.version(), keep_alive);
            }
        } else if (target == "/v1/cancel") {
            if (is_post) {
                return handle_cancel(req.version(), keep_alive);
            }
        } else if (target == "/v1/images/edits") {
            if (is_post) {
                return handle_image_edit(req, events, req.version(), keep_alive);
            }
        } else if (target.rfind("/images/", 0) == 0) {
            if (is_get) {
                return handle_get_image_file(target, req.version(), keep_alive);
            }
        } else {
            return make_json_response(
                http::status::not_found, req.version(), keep_alive, json{{"error", "not found"}});
        }

        return make_json_response(
            http::status::method_not_allowed,
            req.version(),
            keep_alive,
            json{{"error", "method not allowed"}});
    } catch (const BadRequest& e) {
        std::cerr << "[ERROR] " << req.method_string() << " " << target
                  << ": " << e.what() << "\n";
        if (events.started()) return stream_error(events, e.what(), req.version(), keep_alive);
        return make_json_response(
            http::status::bad_request, req.version(), keep_alive, json{{"error", e.what()}});
    } catch (const GenerationStopped& e) {
        std::cout << "[INFO] " << e.what() << "\n" << std::flush;
        if (events.started()) return stream_error(events, e.what(), req.version(), keep_alive, "cancelled");
        return make_json_response(http::status::conflict, req.version(), keep_alive,
                                  json{{"error", e.what()}, {"cancelled", true}});
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << req.method_string() << " " << target
                  << ": " << e.what() << "\n";
        if (events.started()) return stream_error(events, e.what(), req.version(), keep_alive);
        return make_json_response(
            http::status::internal_server_error,
            req.version(),
            keep_alive,
            json{{"error", e.what()}});
    }
}

}  // namespace server
