#pragma once

#include <string>
#include <utility>

namespace server {

// Pass the uploaded file through. Qwen edit center-crops and optionally resizes it.
struct OriginalReference {};

// Width and height of a PNG, JPEG, BMP or GIF. Throws BadRequest for other data.
std::pair<int, int> encoded_image_size(const std::string& encoded);

// The edit worker's input. The default constructor center-crops to the selected aspect
// ratio and resizes to the requested RGB dimensions. OriginalReference keeps a PNG or JPEG
// byte-for-byte, and saves a BMP or GIF as a PNG at its original size. The file is removed
// when this object is destroyed. Throws BadRequest for images that cannot be decoded.
class WorkerInputImage {
public:
    WorkerInputImage(const std::string& encoded, int width, int height);
    WorkerInputImage(const std::string& encoded, OriginalReference);
    WorkerInputImage(WorkerInputImage&& other) noexcept;
    WorkerInputImage& operator=(WorkerInputImage&& other) noexcept;
    ~WorkerInputImage();
    WorkerInputImage(const WorkerInputImage&) = delete;
    WorkerInputImage& operator=(const WorkerInputImage&) = delete;

    const std::string& path() const { return path_; }
    // Pixel size of the source image (OriginalReference only).
    int width() const { return width_; }
    int height() const { return height_; }

private:
    std::string path_;
    int width_ = 0, height_ = 0;
};

}  // namespace server
