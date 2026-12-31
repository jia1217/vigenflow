// Live preview frames for the VigenFlow workers (same protocol as Ideogram 4.6 dev in 0.2.2).
//
// After a denoising step the worker estimates the finished latent, maps it to RGB with a small fitted
// 3x3 linear filter (no VAE), resizes it and writes a JPEG. The server reads the frame and sends it as a
// server-sent event.
//   one-shot run:  --preview <path> [--preview_interval N] [--preview_size N]; prints "[PREVIEW] s/S <file>"
//   kept worker:   request field "preview": {"path", "interval", "size"}; sends
//                  {"id", "event": "preview", "step", "steps", "path"} lines before the reply
// Frame N of out.jpg is out_N.jpg. No frame follows the last step. A failed frame only prints a warning.
//
// Include this header in ONE source file per worker with VGF_LIVE_PREVIEW_IMPL defined (the code is kept
// in its own file so the image math there compiles as before). Other files only need the declarations.
#pragma once
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace vgf_preview {

struct Options {
    std::string path;   // empty = off
    int interval = 1;   // steps between frames
    int size = 256;     // longest side in pixels, 16..2048
    bool enabled() const { return !path.empty(); }
    // Step `step` (1-based) of `steps` gets a frame.
    bool due(int step, int steps) const { return enabled() && step < steps && step % interval == 0; }
};

// The current request's options and where finished frames are reported. options.cpp sets both per request.
Options& options();
std::function<void(int step, int steps, const std::string& file)>& sink();
// Time spent on frames since the last reset_seconds(), kept out of the reported denoising time.
double& seconds();

// Takes --preview, --preview_interval, --preview_size out of argv (both "--x v" and "--x=v").
// Returns an error message, or "" on success.
std::string take_cli(std::vector<std::string>& args, Options& out);
// "<stem>_<step><ext>"
std::string frame_path(const std::string& path, int step);
// Prints the one-shot "[PREVIEW]" line on stdout.
void print_line(int step, int steps, const std::string& file);

// Writes one frame from an FP32 latent [h][w][C] with a 3x3 filter: weight[o][tap][C], tap = (dy+1)*3+(dx+1),
// clamped edges, output in 0..1. Reports it through sink(). Never throws.
void write_frame(int step, int steps, const float* latent, int h, int w, int C,
                 const float* weight, const float* bias);

// Frame (or, in dev builds with VGF_PREVIEW_DUMP=<file>, the last step's latent dump) wanted after `step`.
bool wanted(int step, int steps);

// Packed 2x2 tokens (FLUX-style: [h16*w16][C*4], packed channel cc = c*4 + (y%2)*2 + x%2), BF16 bits.
// x0 = latents + sigma_sign * sigma * velocity, then latent = x0 * scale[cc] + shift[cc], unpatched to
// [2*h16][2*w16][C]; then write_frame (step < steps) or the dev dump (step == steps). Never throws.
void frame_2x2(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma,
               float sigma_sign, int h16, int w16, int C, const float* scale, const float* shift,
               const float* weight, const float* bias);
// The same with FP32 latents (velocity still BF16).
void frame_2x2(int step, int steps, const float* latents, const uint16_t* velocity, float sigma,
               float sigma_sign, int h16, int w16, int C, const float* scale, const float* shift,
               const float* weight, const float* bias);

// Kept-worker request field. Throws std::runtime_error with the Ideogram message on a bad object.
template <class Json>
Options parse_request(const Json& p) {
    static const char* bad = "preview must be {path, interval >= 1, size}";
    if (!p.is_object() || !p.contains("path") || !p.at("path").is_string()) throw std::runtime_error(bad);
    Options o;
    for (auto it = p.begin(); it != p.end(); ++it)
        if (it.key() != "path" && it.key() != "interval" && it.key() != "size") throw std::runtime_error(bad);
    o.path = p.at("path").template get<std::string>();
    if (p.contains("interval")) {
        if (!p.at("interval").is_number_integer()) throw std::runtime_error(bad);
        o.interval = p.at("interval").template get<int>();
    }
    if (p.contains("size")) {
        if (!p.at("size").is_number_integer()) throw std::runtime_error(bad);
        o.size = p.at("size").template get<int>();
    }
    if (o.path.empty() || o.interval < 1 || o.size < 16 || o.size > 2048) throw std::runtime_error(bad);
    return o;
}

}  // namespace vgf_preview

#ifdef VGF_LIVE_PREVIEW_IMPL
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

namespace vgf_preview {

Options& options() { static Options o; return o; }
std::function<void(int, int, const std::string&)>& sink() {
    static std::function<void(int, int, const std::string&)> s = print_line;
    return s;
}
double& seconds() { static double s = 0; return s; }

std::string take_cli(std::vector<std::string>& args, Options& out) {
    bool interval_given = false, size_given = false;
    for (auto it = args.begin(); it != args.end();) {
        std::string key = *it, value;
        const auto eq = key.find('=');
        if (eq != std::string::npos) { value = key.substr(eq + 1); key.resize(eq); }
        if (key != "--preview" && key != "--preview_interval" && key != "--preview_size") { ++it; continue; }
        size_t used = 1;
        if (eq == std::string::npos) {
            if (it + 1 == args.end()) return "the required argument for option '" + key + "' is missing";
            value = *(it + 1);
            used = 2;
        }
        it = args.erase(it, it + used);
        if (key == "--preview") { out.path = value; continue; }
        int n = 0;
        try {
            size_t end = 0;
            n = std::stoi(value, &end);
            if (end != value.size()) throw std::invalid_argument(value);
        } catch (const std::exception&) {
            return "the argument ('" + value + "') for option '" + key + "' is invalid";
        }
        if (key == "--preview_interval") { out.interval = n; interval_given = true; }
        else { out.size = n; size_given = true; }
    }
    if (out.interval < 1) return "--preview_interval must be at least 1";
    if (out.size < 16 || out.size > 2048) return "--preview_size must be 16..2048";
    if ((interval_given || size_given) && out.path.empty()) return "--preview_interval and --preview_size need --preview";
    return "";
}

std::string frame_path(const std::string& path, int step) {
    const std::filesystem::path p(path);
    return (p.parent_path() / (p.stem().string() + "_" + std::to_string(step) + p.extension().string())).string();
}

void print_line(int step, int steps, const std::string& file) {
    // The leading newline keeps the line off the progress bar.
    std::cout << "\n[PREVIEW] " << step << "/" << steps << " " << file << std::endl;
}

void write_frame(int step, int steps, const float* latent, int h, int w, int C,
                 const float* weight, const float* bias) {
    const auto start = std::chrono::steady_clock::now();
    const Options& o = options();
    try {
        // 3x3 filter at latent resolution.
        std::vector<float> rgb(size_t(h) * w * 3);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float acc[3] = {bias[0], bias[1], bias[2]};
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int yy = std::clamp(y + dy, 0, h - 1), xx = std::clamp(x + dx, 0, w - 1);
                        const float* v = latent + (size_t(yy) * w + xx) * C;
                        const int tap = (dy + 1) * 3 + (dx + 1);
                        for (int o3 = 0; o3 < 3; ++o3) {
                            const float* k = weight + (size_t(o3) * 9 + tap) * C;
                            float s = 0;
                            for (int c = 0; c < C; ++c) s += k[c] * v[c];
                            acc[o3] += s;
                        }
                    }
                for (int o3 = 0; o3 < 3; ++o3) rgb[(size_t(y) * w + x) * 3 + o3] = acc[o3];
            }
        // Bilinear resize: longest side = o.size.
        const double scale = double(o.size) / std::max(h, w);
        const int oh = std::max(1, int(std::lround(h * scale))), ow = std::max(1, int(std::lround(w * scale)));
        std::vector<unsigned char> out(size_t(oh) * ow * 3);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < oh; ++y) {
            const float sy = std::clamp((y + 0.5f) * float(h) / oh - 0.5f, 0.f, float(h - 1));
            const int y0 = int(sy), y1 = std::min(y0 + 1, h - 1);
            const float fy = sy - y0;
            for (int x = 0; x < ow; ++x) {
                const float sx = std::clamp((x + 0.5f) * float(w) / ow - 0.5f, 0.f, float(w - 1));
                const int x0 = int(sx), x1 = std::min(x0 + 1, w - 1);
                const float fx = sx - x0;
                for (int c = 0; c < 3; ++c) {
                    auto at = [&](int yy, int xx) { return rgb[(size_t(yy) * w + xx) * 3 + c]; };
                    const float v = (at(y0, x0) * (1 - fx) + at(y0, x1) * fx) * (1 - fy) +
                                    (at(y1, x0) * (1 - fx) + at(y1, x1) * fx) * fy;
                    out[(size_t(y) * ow + x) * 3 + c] = (unsigned char)std::lround(std::clamp(v, 0.f, 1.f) * 255);
                }
            }
        }
        // Write to <file>.tmp, then rename, so a reader never sees half a file.
        const std::string file = frame_path(o.path, step), tmp = file + ".tmp";
        const auto parent = std::filesystem::path(file).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        if (!stbi_write_jpg(tmp.c_str(), ow, oh, 3, out.data(), 85)) throw std::runtime_error("cannot write " + tmp);
        std::filesystem::rename(tmp, file);
        seconds() += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        sink()(step, steps, file);
        return;
    } catch (const std::exception& e) {
        std::cerr << "\n[WARN] Preview frame " << step << " failed: " << e.what() << std::endl;
    }
    seconds() += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

namespace {
const char* dump_path() {
    const char* p = std::getenv("VGF_PREVIEW_DUMP");
    return p && *p ? p : nullptr;
}
// Ideogram's .latent format: int32 h, int32 w, then BF16 [h][w][C].
void dump_latent(const char* path, const float* lat, int h, int w, int C) {
    std::vector<uint16_t> u(size_t(h) * w * C);
    for (size_t i = 0; i < u.size(); ++i) {
        uint32_t b; std::memcpy(&b, &lat[i], 4);
        u[i] = uint16_t((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&h), 4);
    out.write(reinterpret_cast<const char*>(&w), 4);
    out.write(reinterpret_cast<const char*>(u.data()), std::streamsize(u.size() * 2));
}
}  // namespace

bool wanted(int step, int steps) { return options().due(step, steps) || (step == steps && dump_path()); }

namespace {
inline float bf16_value(uint16_t v) { uint32_t b = uint32_t(v) << 16; float f; std::memcpy(&f, &b, 4); return f; }
inline float bf16_value(float v) { return v; }
}  // namespace

template <class Latent>
static void frame_2x2_any(int step, int steps, const Latent* latents, const uint16_t* velocity, float sigma,
                          float sigma_sign, int h16, int w16, int C, const float* scale, const float* shift,
                          const float* weight, const float* bias) {
    const auto start = std::chrono::steady_clock::now();
    try {
        auto bf = [](auto v) { return bf16_value(v); };
        const int h = h16 * 2, w = w16 * 2, C4 = C * 4;
        std::vector<float> lat(size_t(h) * w * C);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < C; ++c) {
                    const int cc = c * 4 + (y % 2) * 2 + x % 2;
                    const size_t t = (size_t(y / 2) * w16 + x / 2) * C4 + cc;
                    const float x0 = bf(latents[t]) + sigma_sign * sigma * bf(velocity[t]);
                    lat[(size_t(y) * w + x) * C + c] = x0 * scale[cc] + shift[cc];
                }
        if (step < steps) {
            seconds() += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            write_frame(step, steps, lat.data(), h, w, C, weight, bias);
            return;
        }
        if (const char* p = dump_path()) dump_latent(p, lat.data(), h, w, C);
    } catch (const std::exception& e) {
        std::cerr << "\n[WARN] Preview frame " << step << " failed: " << e.what() << std::endl;
    }
    seconds() += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void frame_2x2(int step, int steps, const uint16_t* latents, const uint16_t* velocity, float sigma,
               float sigma_sign, int h16, int w16, int C, const float* scale, const float* shift,
               const float* weight, const float* bias) {
    frame_2x2_any(step, steps, latents, velocity, sigma, sigma_sign, h16, w16, C, scale, shift, weight, bias);
}
void frame_2x2(int step, int steps, const float* latents, const uint16_t* velocity, float sigma,
               float sigma_sign, int h16, int w16, int C, const float* scale, const float* shift,
               const float* weight, const float* bias) {
    frame_2x2_any(step, steps, latents, velocity, sigma, sigma_sign, h16, w16, C, scale, shift, weight, bias);
}

}  // namespace vgf_preview
#endif
