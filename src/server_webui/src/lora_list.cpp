#include "lora_list.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace server {

// Same rules as the hosts' lora_config.hpp: JSON with // comments, "name" and "file" required,
// "file" relative to the list's folder, unique names other than "none".
std::optional<std::vector<LoraInfo>> read_loras(const config::ModelConfig& model) {
    // run.exe starts in its own folder and reads loras.jsonc from there by default.
    const fs::path path = fs::path(model.worker_exe).parent_path() / "loras.jsonc";
    std::ifstream in(path);
    if (!in) return std::nullopt;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<LoraInfo> out;
    try {
        const json j = json::parse(text, nullptr, true, /*ignore_comments=*/true);
        for (const auto& e : j.at("loras")) {
            LoraInfo x;
            x.name = e.at("name").get<std::string>();
            fs::path file = e.at("file").get<std::string>();
            if (file.is_relative()) file = (path.parent_path() / file).lexically_normal();
            x.file = file.filename().string();
            x.scale = e.value("scale", 1.0f);
            x.trigger = e.value("trigger", std::string());
            x.license = e.value("license", std::string());
            if (e.contains("steps")) {
                x.steps = e.at("steps").get<int>();
                if (*x.steps < 1) throw std::runtime_error("\"steps\" of \"" + x.name + "\" must be at least 1");
            }
            x.enabled = e.value("enabled", false);
            std::error_code ec;
            x.status = fs::exists(file, ec) ? "ok" : e.value("source", std::string()).empty() ? "missing" : "download";
            if (x.name.empty() || x.name == "none") {
                throw std::runtime_error("an entry needs a \"name\" other than \"none\"");
            }
            for (const auto& o : out) {
                if (o.name == x.name) throw std::runtime_error("two entries are named \"" + x.name + "\"");
            }
            out.push_back(std::move(x));
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
    return out;
}

int steps_for_loras(const config::ModelConfig& model, const std::vector<LoraInfo>& list,
                    const std::vector<std::string>& names) {
    const LoraInfo* from = nullptr;
    for (const auto& entry : list) {
        if (!entry.steps || std::find(names.begin(), names.end(), entry.name) == names.end()) continue;
        if (from && *from->steps != *entry.steps) {
            throw std::invalid_argument("LoRAs " + from->name + " (" + std::to_string(*from->steps) + " steps) and " +
                                        entry.name + " (" + std::to_string(*entry.steps) +
                                        " steps) cannot be used together; choose one");
        }
        from = &entry;
    }
    return from ? *from->steps : model.default_steps;
}

}  // namespace server
