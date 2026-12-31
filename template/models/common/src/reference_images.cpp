#include "worker/reference_images.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "model.hpp"
#include "runtime/ops/attention24.hpp"
#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

ImageSize reference_size(const std::string& path) {
    int w = 0, h = 0, channels = 0;
    if (!stbi_info(path.c_str(), &w, &h, &channels)) throw std::runtime_error("Cannot read reference image: " + path);
    h = std::abs(h);  // stbi_info gives a negative height for a BMP stored from the top down
    const ImageSize size{h / 16 * 16, w / 16 * 16};
    try {
        runtime_shapes::validate_image(size.h, size.w);
    } catch (const std::exception&) {
        throw std::runtime_error("Reference image " + path + " is " + std::to_string(w) + "x" + std::to_string(h) +
                                 ": each side must be 16 to 2048 pixels");
    }
    return size;
}

std::vector<ImageSize> reference_sizes(const std::vector<std::string>& paths) {
    std::vector<ImageSize> sizes;
    for (const auto& path : paths) sizes.push_back(reference_size(path));
    return sizes;
}

double reference_megapixels(const std::vector<std::string>& paths) {
    double pixels = 0;
    for (const ImageSize& size : reference_sizes(paths)) pixels += double(size.h) * size.w;
    return pixels / 1048576;
}

void check_references(const std::vector<std::string>& paths) {
    bool valid = !paths.empty() && paths.size() <= model::max_references;
    for (const auto& path : paths) valid = valid && !path.empty() && path.find('\0') == std::string::npos;
    if (!valid)
        throw std::runtime_error("input_image takes 1 to " + std::to_string(model::max_references) + " image files");
}

std::vector<std::string> request_references(const nlohmann::json& request) {
    if (!request.contains("input_image")) return {};
    const auto& value = request.at("input_image");
    const auto paths = value.is_string() ? std::vector<std::string>{value.get<std::string>()}
                                         : value.get<std::vector<std::string>>();
    check_references(paths);
    return paths;
}

std::vector<uint8_t> read_reference(const std::string& path, ImageSize size) {
    int w = 0, h = 0, channels = 0;
    const std::unique_ptr<unsigned char, decltype(&stbi_image_free)> image(
        stbi_load(path.c_str(), &w, &h, &channels, 3), stbi_image_free);
    if (!image) throw std::runtime_error("Cannot read reference image: " + path);
    if (h / 16 * 16 != size.h || w / 16 * 16 != size.w)
        throw std::runtime_error("Reference image changed while it was loading: " + path);
    const int top = (h - size.h) / 2, left = (w - size.w) / 2;
    std::vector<uint8_t> rgb(size_t(size.h) * size.w * 3);
    for (int y = 0; y < size.h; ++y)
        std::memcpy(rgb.data() + size_t(y) * size.w * 3, image.get() + (size_t(y + top) * w + left) * 3,
                    size_t(size.w) * 3);
    return rgb;
}
