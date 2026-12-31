#pragma once
// Reference images for editing: any size from 16 to 2048 pixels per side, cropped at the center to
// multiples of 16.
#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

struct ImageSize {
    int h = 0, w = 0;
    bool operator==(const ImageSize&) const = default;
    size_t tokens() const { return size_t(h / 16) * (w / 16); }
};

// Reads the header only, and returns the size after the crop. Throws for a file that cannot be used.
ImageSize reference_size(const std::string& path);
std::vector<ImageSize> reference_sizes(const std::vector<std::string>& paths);
double reference_megapixels(const std::vector<std::string>& paths);

// Throws unless there are 1 to model::max_references paths.
void check_references(const std::vector<std::string>& paths);
// The "input_image" field of a worker request: one path or a list. Empty when the field is missing.
std::vector<std::string> request_references(const nlohmann::json& request);

// The cropped image, h * w * 3 bytes.
std::vector<uint8_t> read_reference(const std::string& path, ImageSize size);
