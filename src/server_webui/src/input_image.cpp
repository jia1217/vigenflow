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
#include <cstdlib>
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

std::string make_temp_path(const char* extension) {
    static std::atomic<unsigned long long> counter{0};
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    return (fs::temp_directory_path() /
            ("vgf-edit-input-" + std::to_string(ms) + "_" + std::to_string(++counter) + extension))
        .string();
}

void write_bytes(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("failed to write input image: " + path);
    }
}

bool is_png(const std::string& encoded) {
    return encoded.size() >= 8 && static_cast<unsigned char>(encoded[0]) == 0x89 && encoded[1] == 'P' &&
           encoded[2] == 'N' && encoded[3] == 'G';
}

bool is_jpeg(const std::string& encoded) {
    return encoded.size() >= 3 && static_cast<unsigned char>(encoded[0]) == 0xFF &&
           static_cast<unsigned char>(encoded[1]) == 0xD8 && static_cast<unsigned char>(encoded[2]) == 0xFF;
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

std::pair<int, int> encoded_image_size(const std::string& encoded) {
    const auto* bytes = reinterpret_cast<const stbi_uc*>(encoded.data());
    const int length = static_cast<int>(std::min<std::size_t>(encoded.size(), INT32_MAX));
    int width = 0, height = 0, channels = 0;
    if (!stbi_info_from_memory(bytes, length, &width, &height, &channels) || width <= 0 || height == 0) {
        throw BadRequest("input image must be a PNG, JPEG, BMP or GIF file");
    }
    return {width, std::abs(height)};
}

WorkerInputImage::WorkerInputImage(const std::string& encoded, int out_width, int out_height) {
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
    if (static_cast<long long>(width) * height > kMaxInputPixels) {
        throw BadRequest("input image must be at most 40 megapixels");
    }
    std::unique_ptr<stbi_uc, void (*)(void*)> rgb(
        stbi_load_from_memory(bytes, length, &width, &height, &channels, 3), stbi_image_free);
    if (!rgb) {
        throw BadRequest(std::string("cannot decode input image: ") + stbi_failure_reason());
    }

    const auto resized = center_crop_resize(rgb.get(), width, height, out_width, out_height);

    path_ = make_temp_path(".png");
    try {
        write_png(path_, resized, out_width, out_height);
    } catch (...) {
        std::error_code ec;
        fs::remove(path_, ec);
        throw;
    }
    if (config::kVerboseConsole) {
        std::cout << "[INFO] Received input image: " << width << "x" << height;
        if (width != out_width || height != out_height) {
            std::cout << " (center-cropped and resized to " << out_width << "x" << out_height << ")";
        }
        std::cout << "\n";
    }
}

WorkerInputImage::WorkerInputImage(const std::string& encoded, OriginalReference) {
    const auto* bytes = reinterpret_cast<const stbi_uc*>(encoded.data());
    const int length = static_cast<int>(std::min<std::size_t>(encoded.size(), INT32_MAX));
    int width = 0, height = 0, channels = 0;
    if (!stbi_info_from_memory(bytes, length, &width, &height, &channels)) {
        throw BadRequest("input image must be a PNG, JPEG, BMP or GIF file");
    }
    // stbi_info reports a top-down BMP's height as negative; stbi_load does not.
    height = std::abs(height);
    // The Qwen worker's resize path accepts this source budget and then downsizes.
    if (width > 32768 || height > 32768 ||
        static_cast<long long>(width) * height > 64LL * 1024 * 1024) {
        throw BadRequest("input image must be at most 32768 pixels on a side and 64 megapixels");
    }
    // The edit worker reads each reference at its original size: every side 16 to 2048 pixels.
    if (width < config::kMinImageSide || height < config::kMinImageSide ||
        width > config::kMaxImageSide || height > config::kMaxImageSide) {
        throw BadRequest("reference image is " + std::to_string(width) + "x" + std::to_string(height) +
                         "; each side must be " + std::to_string(config::kMinImageSide) + " to " +
                         std::to_string(config::kMaxImageSide) + " pixels. Resize it before uploading");
    }
    width_ = width;
    height_ = height;
    // The worker reads 8-bit PNG and RGB/grayscale JPEG: a 16-bit PNG is saved as an 8-bit PNG below.
    const bool png = is_png(encoded) && !(encoded.size() > 24 && static_cast<unsigned char>(encoded[24]) == 16);
    const bool jpeg = is_jpeg(encoded);
    path_ = make_temp_path(jpeg && !png ? ".jpg" : ".png");
    try {
        if (png || jpeg) {
            write_bytes(path_, encoded);
        } else {
            std::unique_ptr<stbi_uc, void (*)(void*)> rgb(
                stbi_load_from_memory(bytes, length, &width, &height, &channels, 3), stbi_image_free);
            if (!rgb) throw BadRequest(std::string("cannot decode input image: ") + stbi_failure_reason());
            write_png(path_, std::vector<std::uint8_t>(rgb.get(), rgb.get() + static_cast<std::size_t>(width) * height * 3),
                      width, height);
        }
    } catch (...) {
        std::error_code ec;
        fs::remove(path_, ec);
        throw;
    }
    if (config::kVerboseConsole) {
        std::cout << "[INFO] Reference image: " << width << "x" << height
                  << (png || jpeg ? " (original file)\n" : " (saved as PNG at the original size)\n");
    }
}

WorkerInputImage::WorkerInputImage(WorkerInputImage&& other) noexcept
    : path_(std::move(other.path_)), width_(other.width_), height_(other.height_) {
    other.path_.clear();
}

WorkerInputImage& WorkerInputImage::operator=(WorkerInputImage&& other) noexcept {
    if (this != &other) {
        std::error_code ec;
        if (!path_.empty()) fs::remove(path_, ec);
        path_ = std::move(other.path_);
        width_ = other.width_; height_ = other.height_;
        other.path_.clear();
    }
    return *this;
}

WorkerInputImage::~WorkerInputImage() {
    if (path_.empty()) return;
    std::error_code ec;
    fs::remove(path_, ec);
}

}  // namespace server
