#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace server::config {

// Console detail. Windows packages keep the Beta 7 console: the browser address, one line per
// request, the worker's progress and timings, and errors. Other builds also print the model list
// at startup and every request, worker launch and output path.
#ifdef _WIN32
inline constexpr bool kVerboseConsole = false;
#else
inline constexpr bool kVerboseConsole = true;
#endif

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

// Per video model: size limits, frame rule (frame_step * k + frame_offset frames), frame rates.
// The limits are the sizes tested on this NPU host (memory and time grow fast past them).
struct VideoSpec {
    int width, height;                  // default size
    int min_side, max_side, multiple;   // each side
    int min_frames, max_frames;
    int frame_step, frame_offset;       // valid frame counts: frame_step * k + frame_offset
    int default_frame_rate;
    std::array<int, 3> frame_rates;     // offered by the browser client; 0 = unused slot
    bool fixed_frame_rate;              // only default_frame_rate is accepted
    double default_seconds;
    std::array<const char*, 6> size_presets;
    const char* time_hint;              // browser client: how long a default video takes
    // Image to video without a size: 0 keeps the default size's area in the image's shape (LTX);
    // otherwise the model's own canvas rule (MiniMax-H3): short edge canvas_short_edge, area capped at
    // canvas_max_pixels, both sides rounded to the nearest multiple.
    int canvas_short_edge = 0;
    long long canvas_max_pixels = 0;
    double max_aspect = 0.0;            // nonzero: width/height must lie in [1/max_aspect, max_aspect]
    const char* image_fit = "It is center-cropped to the video size.";  // how the worker fits the first frame
    // true (MiniMax-H3, as its pipeline): any frame count or length is rounded up to the next valid count, which
    // must then lie in min_frames..max_frames. false (LTX): num_frames must be valid, seconds round to nearest.
    bool round_up_frames = false;
    // Nonzero: the worker's largest runtime buffer limits the video tokens, (width / token_side) x
    // (height / token_side) x latent frames, where latent frames = (frames - frame_offset) / frame_step *
    // latents_per_step + latent_offset. Longer videos need a smaller size.
    long long max_video_tokens = 0;
    int token_side = 32, latents_per_step = 0, latent_offset = 0;
    // Nonzero: the most frames when the request has a first frame (image to video).
    int max_frames_with_image = 0;
    // true (MiniMax-H3): the browser client offers Sound and Music boxes and builds the model's three-field prompt
    // (integrated_multimodal_description / overall_soundscape / non_diegetic_music). The server sends prompts as given.
    bool audio_prompt = false;
    // true (MiniMax-H3): an optional last frame, center-cropped to the video size. The first frame is separate.
    bool last_frame = false;
};
// Longest valid frame count for this size: max_frames, or less where max_video_tokens applies.
int max_frames_for_size(const VideoSpec& v, int width, int height);
// LTX-Video 2B: the constants above.
inline const VideoSpec kLtxVideoSpec = {kVideoWidth, kVideoHeight, kMinVideoSide, kMaxVideoSide, kVideoSideMultiple,
                                        9, kMaxVideoFrames, 8, 1, kDefaultFrameRate, {24, 25, 30}, false,
                                        kDefaultVideoSeconds,
                                        {"1216x704", "704x1216", "1024x576", "576x1024", "768x512", "512x768"},
                                        "about a minute"};
// MiniMax-H3 (video + audio), as the released pipeline: 24 fps only, 17k + 5 frames from 124 (5 s, rounded up
// to 17k + 5) to 345 (15 s), sides in multiples of 32, aspect 1:4 to 4:1, canvas short edge 768 with the area
// capped at 768 x 1344, except that every side is at most 1024 here: a larger canvas is scaled down to fit
// (16:9 default 1024 x 576). A first frame sets the canvas from its own shape. Up to 345 frames:
// the worker makes clips past 124 frames in overlapping 124-frame windows, one after another; with a first
// frame, it conditions the first window.
inline const VideoSpec kMinimaxH3VideoSpec = {1024, 576, 256, 1024, 32, 124, 345, 17, 5, 24, {24, 0, 0}, true, 124.0 / 24.0,
                                              {"1024x576", "576x1024", "1024x768", "768x1024", "768x768", "1024x1024"},
                                              "about 7 minutes", 768, 768LL * 1344, 4.0,
                                              "It is stretched to the video size, which follows the image's shape.", true,
                                              67536, 32, 5, 2, 0, true, true};
// Wan2.2 TI2V-5B, text or first frame to video: trained at 24 fps and 121 frames (5 s), 4k + 1 frames, sides in multiples of 32.
// Below 448 pixels the model itself breaks down (the PyTorch pipeline does too).
inline const VideoSpec kWan22VideoSpec = {1280, 704, 448, 1280, 32, 5, 121, 4, 1, 24, {24, 0, 0}, true, 121.0 / 24.0,
                                          {"1280x704", "704x1280", "1024x576", "576x1024", "768x448", "448x768"},
                                          "about 4 minutes", 0, 0, 0.0, "It is center-cropped to the video size.", false,
                                          // the largest tested video: 832 x 1120, 121 frames, the most tokens
                                          // video_canvas() makes from a first frame; larger sizes are shorter
                                          26 * 35 * 31, 32, 1, 1};
// The size a first frame of width x height gets when the request names none.
std::pair<int, int> video_canvas(const VideoSpec& v, int width, int height);

// Fallback for POST /v1/images/edits when the server default is not an edit model.
inline constexpr const char* kEditModelId = "flux2-klein-4B-edit";

// Longest side of a preview frame ("preview": {"size": ...}).
inline constexpr int kMinPreviewSide = 64;
inline constexpr int kMaxPreviewSide = 1024;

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
    // Native references: combined token limit (0 = none).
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
    // The video worker also takes a first frame (run.exe --image: LTX-Video, MiniMax-H3, Wan2.2).
    // Set at startup when the installed worker has the option.
    bool image_to_video = false;
    int reference_patch_size = 16;
    int max_aspect_ratio = 0; // 0 means no additional limit for images
    int max_pixels = 0;  // largest width x height of the output; 0 means no additional limit
    // The worker writes preview frames while denoising (run.exe --preview, or "preview" in a kept
    // worker's request). Set at startup when the installed worker has the option.
    bool supports_preview = false;
    // The worker stops the current image or video on SIGUSR1 (Windows: a named event), and a kept one
    // keeps running (POST /v1/cancel). Set at startup when the installed worker has the option.
    bool supports_cancel = false;
    // Upscalers whose output is the input times a factor (Kandinsky ImageSR): the factors, the default,
    // the largest output side, and the strength range passed as --creativity (0..max_strength).
    // Empty upscale_factors: the output is a square size (SeedVR2). A size alone still selects that.
    std::vector<int> upscale_factors;
    int default_upscale_factor = 0;
    int max_upscale_side = 0;
    int max_strength = -1;
    int default_strength = 0;

    bool is_ideogram() const { return std::string(directory) == "ideogram_4_6_dev"; }
};

// One model for text to image and editing: the browser lists the generation model, and a request with
// input images goes to its edit model (POST /v1/images/edits with either id). Both ids stay valid.
// nullptr when the model has no partner or the partner's worker is not installed.
const ModelConfig* edit_partner(const ModelConfig& generation);
const ModelConfig* generation_partner(const ModelConfig& edit);

// Configured at startup, then read-only while serving requests.
extern std::array<ModelConfig, 19> models;
// The video rules of a video model (LTX-Video, MiniMax-H3 or Wan2.2).
const VideoSpec& video_spec(const ModelConfig& model);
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
