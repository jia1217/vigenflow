#include "input_image.hpp"

#include "request_parser.hpp"
#include "server_config.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#if __has_include(<stb/stb_image.h>)
#include <stb/stb_image.h>  // Ubuntu libstb-dev
#else
#include <stb_image.h>  // vcpkg stb
#endif

#include <png.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace server {

namespace {

constexpr long long kMaxInputPixels = 40'000'000;

struct Taps {
    int first = 0;
    std::vector<float> weights;
};

// Triangle filter widened by the downscale factor (bilinear with antialiasing).
std::vector<Taps> make_taps(int src_size, int dst_size) {
    const double scale = static_cast<double>(src_size) / dst_size;
    const double support = std::max(scale, 1.0);
    std::vector<Taps> taps(dst_size);
    for (int i = 0; i < dst_size; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, static_cast<int>(std::floor(center - support)));
        const int hi = std::min(src_size, static_cast<int>(std::ceil(center + support)));
        double total = 0.0;
        taps[i].first = lo;
        for (int s = lo; s < hi; ++s) {
            const double w = std::max(0.0, 1.0 - std::abs(s + 0.5 - center) / support);
            taps[i].weights.push_back(static_cast<float>(w));
            total += w;
        }
        for (auto& w : taps[i].weights) w = static_cast<float>(w / total);
    }
    return taps;
}

// Center-crop to the requested aspect ratio, then resize without stretching.
std::vector<std::uint8_t> center_crop_resize(const std::uint8_t* rgb, int width, int height,
                                          int out_width, int out_height) {
    const int crop_width = std::min(width, std::max(1, static_cast<int>(
        static_cast<long long>(height) * out_width / out_height)));
    const int crop_height = std::min(height, std::max(1, static_cast<int>(
        static_cast<long long>(width) * out_height / out_width)));
    const int x0 = (width - crop_width) / 2;
    const int y0 = (height - crop_height) / 2;
    const auto x_taps = make_taps(crop_width, out_width);
    const auto y_taps = make_taps(crop_height, out_height);

    std::vector<float> rows(static_cast<std::size_t>(crop_height) * out_width * 3);
    for (int y = 0; y < crop_height; ++y) {
        const std::uint8_t* src = rgb + (static_cast<std::size_t>(y0 + y) * width + x0) * 3;
        float* dst = rows.data() + static_cast<std::size_t>(y) * out_width * 3;
        for (int x = 0; x < out_width; ++x) {
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (std::size_t k = 0; k < x_taps[x].weights.size(); ++k) {
                const std::uint8_t* p = src + (x_taps[x].first + k) * 3;
                for (int c = 0; c < 3; ++c) sum[c] += x_taps[x].weights[k] * p[c];
            }
            for (int c = 0; c < 3; ++c) dst[x * 3 + c] = sum[c];
        }
    }

    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_width) * out_height * 3);
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width * 3; ++x) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < y_taps[y].weights.size(); ++k) {
                sum += y_taps[y].weights[k] * rows[(y_taps[y].first + k) * out_width * 3 + x];
            }
            out[static_cast<std::size_t>(y) * out_width * 3 + x] =
                static_cast<std::uint8_t>(std::clamp(std::lround(sum), 0L, 255L));
        }
    }
    return out;
}

void write_png(const std::string& path, const std::vector<std::uint8_t>& rgb, int width, int height) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGB;
    // Positive stride keeps the top-down RGB layout produced by resizing.
    const bool written = png_image_write_to_file(&image, path.c_str(), 0, rgb.data(), width * 3, nullptr);
    const std::string error = image.message;
    png_image_free(&image);
    if (!written) {
        throw std::runtime_error("failed to write input PNG: " + path + ": " + error);
    }
}

}  // namespace

WorkerInputImage::WorkerInputImage(const std::string& encoded, int out_width, int out_height,
                                   EditInputLayout layout) {
    for (const int side : {out_width, out_height}) {
        if (side < config::kMinImageSide || side > config::kMaxImageSide || side % config::kImageSideMultiple)
            throw BadRequest("invalid edit input dimensions");
    }
    const auto* bytes = reinterpret_cast<const stbi_uc*>(encoded.data());
    const int length = static_cast<int>(std::min<std::size_t>(encoded.size(), INT32_MAX));
    int width = 0, height = 0, channels = 0;
    if (!stbi_info_from_memory(bytes, length, &width, &height, &channels)) {
        throw BadRequest("input image must be a PNG, JPEG, BMP or GIF file");
    }
    // stbi_info can report a top-down BMP height as negative; decoding returns it positive.
    height = std::abs(height);
    if (static_cast<long long>(width) * height > kMaxInputPixels) {
        throw BadRequest("input image must be at most 40 megapixels");
    }
    static std::atomic<unsigned long long> counter{0};
    if (layout == EditInputLayout::original) {
        const auto* b = reinterpret_cast<const unsigned char*>(encoded.data());
        const bool png = encoded.size() > 8 && b[0] == 0x89 && b[1] == 'P' && b[2] == 'N' && b[3] == 'G';
        const bool jpeg = encoded.size() > 2 && b[0] == 0xFF && b[1] == 0xD8;
        if (!png && !jpeg) throw BadRequest("reference images for this model must be PNG or JPEG files");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
        path_ = (fs::temp_directory_path() / ("vgf-edit-input-" + std::to_string(ms) + "_" +
                 std::to_string(++counter) + (png ? ".png" : ".jpg"))).string();
        std::ofstream out(fs::path(path_), std::ios::binary);
        out.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
        out.close();
        if (!out) {
            std::error_code ec;
            fs::remove(path_, ec);
            throw std::runtime_error("failed to write input image: " + path_);
        }
        std::cout << "[INFO] Received input image: " << width << "x" << height << " (passed unchanged)\n";
        return;
    }
    if (layout == EditInputLayout::reference_size) {
        out_width = width / config::kImageSideMultiple * config::kImageSideMultiple;
        out_height = height / config::kImageSideMultiple * config::kImageSideMultiple;
        for (const int side : {out_width, out_height}) {
            if (side < config::kMinImageSide || side > config::kMaxImageSide)
                throw BadRequest("input image must center-crop to 16..2048 pixels per side");
        }
    }
    std::unique_ptr<stbi_uc, void (*)(void*)> rgb(
        stbi_load_from_memory(bytes, length, &width, &height, &channels, 3), stbi_image_free);
    if (!rgb) {
        throw BadRequest(std::string("cannot decode input image: ") + stbi_failure_reason());
    }

    std::vector<std::uint8_t> resized;
    if (layout == EditInputLayout::reference_size) {
        // Discard edge pixels without resampling.
        resized.resize(static_cast<std::size_t>(out_width) * out_height * 3);
        const int left = (width - out_width) / 2, top = (height - out_height) / 2;
        for (int y = 0; y < out_height; ++y) {
            std::copy_n(rgb.get() + (static_cast<std::size_t>(y + top) * width + left) * 3,
                        out_width * 3, resized.data() + static_cast<std::size_t>(y) * out_width * 3);
        }
    } else {
        resized = center_crop_resize(rgb.get(), width, height, out_width, out_height);
    }

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
    path_ = (fs::temp_directory_path() /
             ("vgf-edit-input-" + std::to_string(ms) + "_" + std::to_string(++counter) + ".png"))
                .string();
    try {
        write_png(path_, resized, out_width, out_height);
    } catch (...) {
        std::error_code ec;
        fs::remove(path_, ec);
        throw;
    }
    std::cout << "[INFO] Received input image: " << width << "x" << height;
    if (width != out_width || height != out_height) {
        std::cout << (layout == EditInputLayout::reference_size ? " (center-cropped to " : " (center-cropped and resized to ")
                  << out_width << "x" << out_height << ")";
    }
    std::cout << "\n";
}

WorkerInputImage::~WorkerInputImage() {
    std::error_code ec;
    fs::remove(path_, ec);
}

}  // namespace server
