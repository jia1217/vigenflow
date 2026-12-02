#pragma once

#include <string>

namespace server {

// The edit worker's input: an uploaded PNG, JPEG, BMP or GIF, center-cropped to a
// selected aspect ratio and resized to the requested RGB dimensions (output_size). reference_size
// only center-crops it to multiples of 16 (the upscaler resizes the picture itself); original
// writes a PNG or JPEG unchanged (FLUX.3 edit prepares its references itself). The file is
// removed when this object is destroyed. Throws BadRequest for images that cannot be decoded.
enum class EditInputLayout { output_size, reference_size, original };

class WorkerInputImage {
public:
    WorkerInputImage(const std::string& encoded, int width, int height,
                     EditInputLayout layout = EditInputLayout::output_size);
    ~WorkerInputImage();
    WorkerInputImage(const WorkerInputImage&) = delete;
    WorkerInputImage& operator=(const WorkerInputImage&) = delete;

    const std::string& path() const { return path_; }

private:
    std::string path_;
};

}  // namespace server
