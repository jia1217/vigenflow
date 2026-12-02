#include "request_parser.hpp"

#include "file_utils.hpp"
#include "lora_list.hpp"
#include "server_config.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>
#include <vector>

using json = nlohmann::json;

namespace server {

namespace {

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
    if (!width || !height) {
        throw BadRequest("size must be WIDTHxHEIGHT, each side " + std::to_string(config::kMinImageSide) + ".." +
                         std::to_string(config::kMaxImageSide) + " pixels in multiples of " +
                         std::to_string(config::kImageSideMultiple));
    }
    if (width < model.min_side || height < model.min_side) {
        throw BadRequest(std::string(model.id) + " needs each side at least " + std::to_string(model.min_side) +
                         " pixels");
    }
    if (model.upscales && width != height) {
        throw BadRequest(std::string(model.id) + " makes square images; use a size like 1024x1024");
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

GenerationRequest parse_fields(const json& j, bool edit) {
    GenerationRequest request;
    const auto& model = request_model(j, edit);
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

    request.params.seed = get_int_field(j, "seed", request.params.seed);
    // Qwen has a fixed eight-step schedule; even a malformed client steps value is ignored.
    request.params.steps = model.fixed_steps ? model.fixed_steps : get_int_field(j, "steps", request.params.steps);
    if (j.contains("response_format")) {
        if (!j["response_format"].is_string()) throw BadRequest("response_format must be a string");
        request.response_format = j["response_format"].get<std::string>();
    }
    if (get_int_field(j, "n", 1) != 1) throw BadRequest("n must be 1");
    parse_size(j, model, request.params);
    request.params.loras = parse_loras(j, model);
    // Always checked, so two distilled LoRAs are refused even when steps is given.
    const auto distilled_steps = lora_steps(model, request.params.loras);
    if (distilled_steps && !j.contains("steps") && !model.fixed_steps && !model.steps_from_cli)
        request.params.steps = *distilled_steps;

    std::string ignored;
    for (const auto& item : j.items()) {
        if (item.key() != "seed" && item.key() != "steps" &&
            item.key() != "response_format" && item.key() != "prompt" &&
            item.key() != "model" && item.key() != "n" && item.key() != "size" &&
            item.key() != "loras") {
            ignored += (ignored.empty() ? "" : ", ") + item.key();
        }
    }
    if (!ignored.empty()) {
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

// Multipart fields arrive as text; convert the integer ones for parse_fields.
json form_value(const std::string& key, const std::string& value) {
    if (key != "n" && key != "seed" && key != "steps") return value;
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

GenerationRequest parse_edit_request(const std::string& content_type, const std::string& body) {
    json fields = json::object();
    std::vector<std::string> images;
    if (to_lower(content_type).rfind("multipart/form-data", 0) == 0) {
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
            const json value = fields["image"];
            for (const auto& item : value.is_array() ? value : json::array({value})) {
                if (!item.is_string()) throw BadRequest("image must be a base64 string or data URL");
                images.push_back(decode_image_data(item.get<std::string>()));
            }
            fields.erase("image");
        }
    }
    if (images.empty()) throw BadRequest("image edits need an input image");
    const auto& model = request_model(fields, true);
    if (model.reference_limit == 1 && images.size() > 1) {
        // Open WebUI lists the newest image first; these workers take one.
        std::cout << "[INFO] Received " << images.size() << " input images; editing the first\n";
        images.resize(1);
    }
    if (static_cast<int>(images.size()) > model.reference_limit) {
        throw BadRequest(std::string(model.id) + " accepts at most " + std::to_string(model.reference_limit) +
                         " reference images");
    }
    return parse_edit_request(fields, std::move(images));
}

GenerationRequest parse_edit_request(const json& body, std::string image) {
    return parse_edit_request(body, std::vector<std::string>{std::move(image)});
}

GenerationRequest parse_edit_request(const json& body, std::vector<std::string> images) {
    for (const auto& image : images)
        if (image.empty()) throw BadRequest("input image is empty");
    GenerationRequest request = parse_fields(body, true);
    request.images = std::move(images);
    return request;
}

}  // namespace server
