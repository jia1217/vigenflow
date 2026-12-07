#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace server::config {

// Default output size when size is omitted or "auto".
inline constexpr int kImageHeight = 1024;
inline constexpr int kImageWidth = 1024;
// Generation and edit workers take --height/--width: each side 16..2048, multiples of 16.
inline constexpr int kMinImageSide = 16;
inline constexpr int kMaxImageSide = 2048;
inline constexpr int kImageSideMultiple = 16;
// Multi-reference (Qwen) edit worker: combined size of all references, counted as
// floor(width / 16) x floor(height / 16) per image (16384 = one 2048 x 2048 image).
inline constexpr int kMaxReferenceTokens = 16384;
// Offered by the browser client; any other valid WIDTHxHEIGHT is accepted too.
inline constexpr std::array<const char*, 11> kSizePresets = {
    "1024x1024", "768x768", "512x512", "1536x1536", "2048x2048",
    "1152x896", "896x1152", "1216x832", "832x1216", "1344x768", "768x1344"};
inline constexpr std::size_t kMemoryImageLimit = 32;

// Video models (LTX-Video): sides multiples of 32, length as seconds or 8k + 1 frames.
// The limits are the sizes tested on this NPU host (memory and time grow fast past them).
inline constexpr int kVideoWidth = 1216;
inline constexpr int kVideoHeight = 704;
inline constexpr int kMinVideoSide = 256;
inline constexpr int kMaxVideoSide = 1280;
inline constexpr int kVideoSideMultiple = 32;
inline constexpr int kMaxVideoFrames = 121;
inline constexpr int kDefaultFrameRate = 30;
inline constexpr double kDefaultVideoSeconds = 4.0;
inline constexpr std::array<const char*, 6> kVideoSizePresets = {
    "1216x704", "704x1216", "1024x576", "576x1024", "768x512", "512x768"};

// Fallback for POST /v1/images/edits when the server default is not an edit model.
inline constexpr const char* kEditModelId = "flux2-klein-4B-edit";

struct ModelConfig {
    const char* id;
    // worker: ../<directory>/run.exe, else exe_models/<directory>/run.exe; on Windows
    // ../<directory>/build-windows/Release/run.exe, else exe_models/<directory>/run.exe
    // (older Windows packages: host.exe).
    const char* directory;
    const char* weights_directory;  // ../../all_model_weights/<weights_directory> (Windows: else ../all_model_weights/...)
    const char* npu_directory;      // ../all_npu_files/<npu_directory>
    std::vector<int> supported_steps;
    int default_seed;
    bool edits_image = false;  // worker needs --input_image
    int default_steps = 4;
    bool writes_png = false;  // worker saves the final PNG itself; the others save a BMP the server converts
    int fixed_steps = 0;  // nonzero: ignore client/CLI steps and always use this schedule
    int min_side = kMinImageSide;  // smallest side the worker accepts (MOSS: 256)
    std::string worker_exe;
    std::string weights_path;
    std::string npu_files_path;
    bool available = true;  // false: no worker found; omitted from listings, requests return 400
    int max_references = 1;  // edit workers: images accepted, in request order
    // Qwen edit: pass the uploaded files through. The worker center-crops them and,
    // with resize_references, may downsize them. Output size is always sent explicitly
    // because that worker's own default is not 1024x1024.
    bool native_references = false;
    // Native references: combined size limit in 16 x 16 pixel tokens (0 = none).
    int reference_token_limit = 0;
    // Upscaler (SeedVR2): one input image, no prompt, square output only. The worker
    // takes -i <image> -u <side> instead of a prompt, steps, LoRAs and --height/--width.
    bool upscales = false;
    // How the worker itself resizes native references before encoding ("" = it does not):
    // "flux3" = FLUX.3 official rule (one reference fitted to 4 MiB pixels on a 16-px canvas,
    // several each fitted to 1 MiB pixels and cropped to the 16-px grid). Lets the UI show
    // the tokens the model really uses.
    const char* reference_preparation = "";
    bool steps_from_cli = false;  // --steps was given: it also replaces a LoRA's own step count
    // The worker can stay running between images with only its denoising weights loaded
    // (run.exe --worker --keep_denoising). Set at startup when the installed worker has the option.
    bool keep_denoising = false;
    // Text to video (LTX-Video): POST /v1/videos/generations only; the worker writes an MP4 and
    // takes --num_frames/--frame_rate instead of --steps (its step schedule is fixed).
    bool video = false;
};

// Configured at startup, then read-only while serving requests.
extern std::array<ModelConfig, 12> models;
extern std::string default_model_id;
extern std::string output_dir;
extern unsigned short port;
extern bool keep_images;  // false: delete temporary files and serve image URLs from memory

ModelConfig* find_model(const std::string& id);
ModelConfig& default_model();
void initialize_default_paths(const char* argv0);
void make_paths_absolute();
bool is_worker(const std::string& path);
bool is_supported_steps(const ModelConfig& model, int steps);
std::string supported_steps_text(const ModelConfig& model);

}  // namespace server::config
