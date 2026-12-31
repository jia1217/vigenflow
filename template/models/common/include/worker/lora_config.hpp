#pragma once

// loras.jsonc: the LoRAs run.exe knows by name, which of them are on by default, and where to
// download a missing file from. The file itself documents its format; this header reads it,
// picks the LoRAs for a run (select_loras) and prints the list (print_lora_list).
//
// Downloads use the curl command. Hugging Face sources send HF_TOKEN (or the token saved by
// `hf auth login`) when there is one; Civitai sources send CIVITAI_TOKEN, or else the file's
// top-level "civitai_token". Tokens go to curl in a temporary header file, not on its command line.

#include "worker/lora_bfp_merge.hpp"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lora_bfp {

struct LoraEntry {
    std::string name;
    std::filesystem::path file;  // resolved against the folder of the .jsonc file
    float scale = 1.0f;
    std::string trigger, source, license;  // license: what the entry says; for information only
    bool enabled = false;
    std::string civitai_token;  // the file's "civitai_token"; CIVITAI_TOKEN in the environment wins
};

// The entries of a loras.jsonc file; none when the file does not exist.
inline std::vector<LoraEntry> read_lora_config(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) return {};
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(text, nullptr, true, /*ignore_comments=*/true);
    } catch (const nlohmann::json::parse_error& e) {
        const size_t line = 1 + size_t(std::count(text.begin(), text.begin() + std::min(e.byte, text.size()), '\n'));
        throw std::runtime_error(path.string() + " line " + std::to_string(line) + ": " + e.what() +
                                 " (JSON with // comments; no comma after the last item of a list)");
    }
    std::vector<LoraEntry> out;
    try {
        const std::string civitai_token = j.value("civitai_token", std::string());
        for (const auto& e : j.at("loras")) {
            LoraEntry x;
            x.name = e.at("name").get<std::string>();
            x.file = e.at("file").get<std::string>();
            if (x.file.is_relative()) x.file = (path.parent_path() / x.file).lexically_normal();
            x.scale = e.value("scale", 1.0f);
            x.trigger = e.value("trigger", std::string());
            x.source = e.value("source", std::string());
            x.license = e.value("license", std::string());
            x.enabled = e.value("enabled", false);
            x.civitai_token = civitai_token;
            if (x.name.empty() || x.name == "none")
                throw std::runtime_error("an entry needs a \"name\" other than \"none\"");
            for (const auto& o : out)
                if (o.name == x.name) throw std::runtime_error("two entries are named \"" + x.name + "\"");
            out.push_back(std::move(x));
        }
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
    return out;
}

namespace detail {

inline std::string shell_quote(const std::string& s) {
    std::string q = "'";
    for (const char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

inline std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return s.substr(i);
}

inline std::string hf_token() {
    for (const char* var : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})
        if (const char* t = std::getenv(var); t && *t) return t;
    std::filesystem::path file;
    if (const char* home = std::getenv("HF_HOME"); home && *home) file = std::filesystem::path(home) / "token";
    else if (const char* home = std::getenv("HOME"); home && *home) file = std::filesystem::path(home) / ".cache/huggingface/token";
    std::ifstream in(file);
    std::string token;
    std::getline(in, token);
    return trim(token);
}

// curl `url` into `dest`; `header` (e.g. an Authorization line) goes through a 0600 temporary file.
inline void curl(const std::string& url, const std::filesystem::path& dest, const std::string& header, bool progress) {
    std::string header_file;
    if (!header.empty()) {
        char name[] = "/tmp/lora_curl_header_XXXXXX";
        const int fd = ::mkstemp(name);
        if (fd < 0) throw std::runtime_error("cannot create a temporary file for the download");
        const std::string line = header + "\n";
        const bool ok = ::write(fd, line.data(), line.size()) == ssize_t(line.size());
        ::close(fd);
        header_file = name;
        if (!ok) {
            std::filesystem::remove(header_file);
            throw std::runtime_error("cannot write a temporary file for the download");
        }
    }
    std::string cmd = "curl -L --fail --show-error --retry 3 " + std::string(progress ? "--progress-bar" : "--silent") +
                      " -o " + shell_quote(dest.string());
    if (!header_file.empty()) cmd += " -H @" + shell_quote(header_file);
    cmd += " " + shell_quote(url);
    const int rc = std::system(cmd.c_str());
    if (!header_file.empty()) std::filesystem::remove(header_file);
    if (rc != 0) {
        std::error_code ec;
        std::filesystem::remove(dest, ec);
        throw std::runtime_error("download failed: " + url);
    }
}

// The URL to fetch for `source` and the header to send with it.
// What to tell the user after a failed request; have_key: a token was sent.
inline std::string download_hint(bool civitai, bool have_key) {
    if (!have_key)
        return civitai ? " (Civitai needs an API key for most downloads: create one under civitai.com > Account "
                         "settings > API Keys and put it in \"civitai_token\" in loras.jsonc, or set CIVITAI_TOKEN)"
                       : " (for a gated or private repository set HF_TOKEN or run `hf auth login`)";
    return civitai ? " (check the Civitai API key in \"civitai_token\" in loras.jsonc, or CIVITAI_TOKEN, which takes precedence)"
                   : "";
}

inline std::string download_url(const std::string& source, const std::filesystem::path& file, std::string& header,
                                const std::string& civitai_token = {}) {
    header.clear();
    auto starts = [&](const char* p) { return source.rfind(p, 0) == 0; };
    if (starts("https://huggingface.co/") || starts("https://hf.co/")) {
        const std::string prefix = starts("https://hf.co/") ? "https://hf.co/" : "https://huggingface.co/";
        std::string rest = source.substr(prefix.size());
        if (const size_t q = rest.find('?'); q != std::string::npos) rest.resize(q);
        while (!rest.empty() && rest.back() == '/') rest.pop_back();
        std::string url;
        if (rest.find("/resolve/") != std::string::npos) {
            url = "https://huggingface.co/" + rest;
        } else if (const size_t b = rest.find("/blob/"); b != std::string::npos) {
            url = "https://huggingface.co/" + rest.substr(0, b) + "/resolve/" + rest.substr(b + 6);
        } else if (std::count(rest.begin(), rest.end(), '/') == 1) {  // <owner>/<repo>: the file of the same name
            url = "https://huggingface.co/" + rest + "/resolve/main/" + file.filename().string();
        } else {
            throw std::runtime_error("unrecognized Hugging Face source " + source +
                                     " (use the repository page or the file's link)");
        }
        if (const std::string t = hf_token(); !t.empty()) header = "Authorization: Bearer " + t;
        return url;
    }
    if (starts("https://civitai.com/")) {
        const char* env = std::getenv("CIVITAI_TOKEN");
        if (const std::string t = trim(env && *env ? env : civitai_token); !t.empty()) header = "Authorization: Bearer " + t;
        if (source.find("/api/download/models/") != std::string::npos) return source;
        // https://civitai.com/models/<id>[/<slug>][?modelVersionId=<version>]
        std::string version;
        if (const size_t v = source.find("modelVersionId="); v != std::string::npos) {
            version = source.substr(v + 15);
            version = version.substr(0, version.find_first_not_of("0123456789"));
        } else if (const size_t m = source.find("/models/"); m != std::string::npos) {
            std::string id = source.substr(m + 8);
            id = id.substr(0, id.find_first_not_of("0123456789"));
            if (id.empty()) throw std::runtime_error("unrecognized Civitai source " + source);
            const auto info = std::filesystem::temp_directory_path() / ("lora_civitai_" + id + ".json");
            try {
                curl("https://civitai.com/api/v1/models/" + id, info, header, false);
            } catch (const std::runtime_error& ex) {
                throw std::runtime_error(std::string(ex.what()) + download_hint(true, !header.empty()));
            }
            std::ifstream in(info);
            const auto j = nlohmann::json::parse(in, nullptr, false);
            std::filesystem::remove(info);
            if (j.is_discarded() || !j.contains("modelVersions") || j["modelVersions"].empty())
                throw std::runtime_error("no model versions found for " + source);
            version = std::to_string(j["modelVersions"][0].at("id").get<long long>());  // the newest
        }
        if (version.empty()) throw std::runtime_error("unrecognized Civitai source " + source);
        return "https://civitai.com/api/download/models/" + version + "?type=Model&format=SafeTensor";
    }
    if (starts("https://") || starts("http://")) return source;
    throw std::runtime_error("unrecognized source " + source + " (a Hugging Face or Civitai link)");
}

// True when `file` starts like a safetensors file (a small header length and a JSON object).
inline bool looks_like_safetensors(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    uint64_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 8) || n < 2 || n > (100u << 20)) return false;
    std::string header(n, '\0');
    if (!in.read(header.data(), std::streamsize(n))) return false;
    return !nlohmann::json::parse(header, nullptr, false).is_discarded();
}

}  // namespace detail

// Download a missing LoRA file from its source. Leaves an existing file alone.
inline void ensure_lora_file(const LoraEntry& e) {
    if (std::filesystem::exists(e.file)) return;
    if (e.source.empty())
        throw std::runtime_error("LoRA \"" + e.name + "\": " + e.file.string() + " does not exist and the entry has no \"source\"");
    std::string header, url;
    try {
        url = detail::download_url(e.source, e.file, header, e.civitai_token);
    } catch (const std::runtime_error& ex) {
        throw std::runtime_error("LoRA \"" + e.name + "\": " + ex.what());
    }
    std::filesystem::create_directories(e.file.parent_path());
    const std::filesystem::path part = e.file.string() + ".part";
    std::cout << "LoRA \"" << e.name << "\": downloading " << url << "\n    to " << e.file.string() << std::endl;
    try {
        detail::curl(url, part, header, true);
    } catch (const std::runtime_error& ex) {
        const bool civitai = e.source.find("civitai.com") != std::string::npos;
        throw std::runtime_error("LoRA \"" + e.name + "\": " + ex.what() + detail::download_hint(civitai, !header.empty()));
    }
    if (!detail::looks_like_safetensors(part)) {
        std::filesystem::remove(part);
        throw std::runtime_error("LoRA \"" + e.name + "\": the download from " + url +
                                 " is not a safetensors file (a login or API token may be needed: HF_TOKEN / "
                                 "\"civitai_token\" in loras.jsonc or CIVITAI_TOKEN)");
    }
    std::filesystem::rename(part, e.file);
}

// The LoRAs for this run. With --lora values: each is a name in the config, a .safetensors file,
// or "none" (no LoRA at all). Without: the config's enabled entries. `scale` (--lora_scale, when
// given) replaces the strength of every selected LoRA. Missing files with a source are downloaded.
// `notes` gets a reminder of each LoRA's trigger words.
inline std::vector<LoraSpec> select_loras(const std::vector<LoraEntry>& config, const std::filesystem::path& config_path,
                                          const std::vector<std::string>& args, std::optional<float> scale,
                                          std::vector<std::string>& notes) {
    std::vector<LoraSpec> specs;
    auto use = [&](const LoraEntry& e) {
        ensure_lora_file(e);
        specs.push_back({e.file, scale.value_or(e.scale), e.name});
        if (!e.trigger.empty()) notes.push_back("LoRA \"" + e.name + "\" trigger words: " + e.trigger);
    };
    if (args.empty()) {
        for (const auto& e : config)
            if (e.enabled) use(e);
        return specs;
    }
    if (std::find(args.begin(), args.end(), "none") != args.end()) {
        if (args.size() > 1) throw std::runtime_error("--lora none cannot be combined with other --lora values");
        return {};
    }
    for (const auto& a : args) {
        const auto it = std::find_if(config.begin(), config.end(), [&](const LoraEntry& e) { return e.name == a; });
        if (it != config.end()) {
            use(*it);
        } else if (std::filesystem::is_regular_file(a)) {
            specs.push_back({a, scale.value_or(1.0f), {}});
        } else {
            throw std::runtime_error("--lora " + a + ": not a name in " + config_path.string() + " and not a file");
        }
    }
    return specs;
}

// Build the LoRA for this run, print its summary, and return null when nothing was selected.
inline std::unique_ptr<Lora> make_lora(const std::vector<LoraEntry>& config, const std::filesystem::path& config_path,
                                       const std::vector<std::string>& args, std::optional<float> scale,
                                       const WeightDirs& dirs, Arch arch) {
    std::vector<std::string> notes;
    const auto specs = select_loras(config, config_path, args, scale, notes);
    if (specs.empty()) return nullptr;
    const char* rounding = std::getenv("FLUX_LORA_ROUNDING");
    auto lora = std::make_unique<Lora>(specs, dirs,
                                       rounding && std::string(rounding) == "stochastic" ? Rounding::stochastic
                                                                                          : Rounding::nearest,
                                       arch);
    std::cout << lora->summary() << "\n";
    for (const auto& note : notes) std::cout << note << "\n";
    return lora;
}

// --list_loras
inline void print_lora_list(const std::vector<LoraEntry>& config, const std::filesystem::path& config_path) {
    if (config.empty()) {
        std::cout << "No LoRAs listed: " << config_path.string()
                  << (std::filesystem::exists(config_path) ? " has no entries" : " does not exist") << "\n";
        return;
    }
    size_t w = 4;
    for (const auto& e : config) w = std::max(w, e.name.size());
    std::cout << "LoRAs in " << config_path.string() << "\n";
    std::cout << "  " << std::left << std::setw(int(w)) << "name" << "  on   scale  file\n";
    for (const auto& e : config) {
        const bool have = std::filesystem::exists(e.file);
        std::cout << "  " << std::left << std::setw(int(w)) << e.name << "  " << (e.enabled ? "yes" : "no ") << "  "
                  << std::right << std::setw(5) << std::fixed << std::setprecision(2) << e.scale << "  "
                  << (have ? "ok      " : e.source.empty() ? "MISSING " : "download") << " " << e.file.string() << "\n";
        if (!e.trigger.empty()) std::cout << "  " << std::string(w, ' ') << "  trigger: " << e.trigger << "\n";
        std::cout << "  " << std::string(w, ' ') << "  license: " << (e.license.empty() ? "(not given)" : e.license) << "\n";
        if (!have && !e.source.empty()) std::cout << "  " << std::string(w, ' ') << "  source:  " << e.source << "\n";
    }
    std::cout << std::defaultfloat;
}

}  // namespace lora_bfp
