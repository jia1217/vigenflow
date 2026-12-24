#include "server_config.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace server::config {
namespace fs = std::filesystem;

#ifdef _WIN32
// Development tree: each host's CMake build.
constexpr const char* kDevWorker = "build-windows/Release/run.exe";
#else
constexpr const char* kDevWorker = "run.exe";
#endif
constexpr const char* kPackagedWorker = "run.exe";

static ModelConfig ideogram(bool edit) {
    ModelConfig model{edit ? "ideogram-4.6-dev-edit" : "ideogram-4.6-dev", "ideogram_4_6_dev", "", "", {1, 4, 8, 12}, 42};
    model.edits_image = edit;
    model.default_steps = 12;
    model.writes_png = true;
    model.min_side = 256;
    model.max_aspect_ratio = 6;
    if (edit) {
        model.native_references = true;
        model.max_references = 10;
        model.reference_token_limit = 20480;
        model.reference_patch_size = 32;
    }
    return model;
}

// Kandinsky ImageSR 2.0 upscaler: one step, no prompt; writes PNG. It receives the original image
// (native reference): x1 enhances, x2 and x4 upscale with the input's aspect ratio. Strength is the
// worker's --creativity preset. Output sides up to 4096 were tested (4096 x 4096: 13.4 GB, 110 s).
static ModelConfig kandinsky_sr() {
    ModelConfig model{"kandinsky-imagesr-2.0", "kandinsky_image_sr", "kandinsky_image_sr", "kandinsky_image_sr", {1}, 0,
                      true, 1, true, 1, kMinImageSide, {}, {}, {}, true, 1, true, 0, true};
    model.upscale_factors = {1, 2, 4};
    model.default_upscale_factor = 2;
    model.max_upscale_side = 4096;
    model.max_strength = 8;
    model.default_strength = 4;
    return model;
}

// Ming-Image editing: the generation worker and weights. One native reference, which the worker turns upright and
// crops to the output's shape. The model edits at about one megapixel, so larger outputs are refused.
static ModelConfig ming_edit() {
    ModelConfig model{"ming-image-0.2-edit", "ming_image_0_2", "ming_image_0_2", "ming_image_0_2", {12}, 42, true, 12, true};
    model.native_references = true;
    model.max_pixels = 1100000;
    return model;
}

std::array<ModelConfig, 19> models = {{
    {"z-image-turbo", "z_image_turbo", "z_image_turbo", "z_image_turbo", {4, 8}, 42},
    {"flux1-schnell", "flux1_schnell", "flux1_schnell", "flux1_schnell", {4}, 0},
    {"flux2-klein-4B", "flux2_klein_4B", "flux2_klein_4B", "flux2_klein_4B/base", {4}, 42},
    // Distilled for 8 steps, so 8 is also its default. Its worker writes PNG whatever the file name.
    {"krea2-turbo", "krea2_turbo", "krea2_turbo", "krea2_turbo", {8}, 42, false, 8, true},
    {"qwen-image-2.1-turbo", "qwen_image_2_1_turbo", "qwen_image_2_1_turbo", "qwen_image_21/base", {8}, 42, false, 8, true, 8},
    // MOSS-Image-SFT: 50 steps (CFG 3) on its own. Its distilled LoRAs need far fewer (turbo4: 4, 6 or 8 for
    // larger images; dmd8: 8), so a selected LoRA's "steps" replaces this default. The worker takes the
    // matching CFG from the same list. Writes the PNG itself; 256 is the smallest side tested.
    {"moss-image-sft", "moss_image_sft", "moss_image_sft", "moss_image_sft", {4, 6, 8, 25, 50}, 42, false, 50, true, 0, 256},
    // Shares the Flux2 weights and NPU folder.
    // Native references like Qwen edit: 1-4 uploads passed through, each side 16..2048
    // (center-cropped to multiples of 16 by the worker), so at most 4 x 16384 tokens.
    {kEditModelId, "flux2_klein_4B_edit", "flux2_klein_4B", "flux2_klein_4B", {4}, 42, true, 4, true, 0, kMinImageSide,
     {}, {}, {}, true, 4, true, 4 * kMaxReferenceTokens},
    // Both Qwen tasks share all five weight stages and, in newer packages, the NPU folder (make_paths_absolute()).
    {"qwen-image-2.1-turbo-edit", "qwen_image_2_1_turbo_edit", "qwen_image_2_1_turbo", "qwen_image_21/edit", {8}, 42, true, 8, true, 8, kMinImageSide,
     {}, {}, {}, true, 10, true, kMaxReferenceTokens},
    // FLUX.3 image klein (distilled, 16-step flow map): own weights folder (dit, text, VAE) and
    // NPU bundle (Flux.2 Klein programs + the FLUX.3 ELF). Sizes 64..2048; writes PNG.
    {"flux3-image-klein", "flux3_image_klein", "flux3_image_klein", "flux3_image_klein/base", {16}, 42, false, 16, true},
    // FLUX.3 editing: same weights and NPU folder (older packages: base/ and, beside it, edit/ for the VAE encoder).
    // Native references: 1-10 uploads passed through; the worker prepares them as the official
    // pipeline does (EXIF rotation, Lanczos fit to its pixel budget, padding), no token limit.
    {"flux3-image-klein-edit", "flux3_image_klein_edit", "flux3_image_klein", "flux3_image_klein/base", {16}, 42, true, 16, true, 0, kMinImageSide,
     {}, {}, {}, true, 10, true, 0, false, "flux3"},
    // Ming-Image 0.2 Design: distilled for 12 steps, PNG with transparency. Its text encoder runs on the CPU.
    {"ming-image-0.2", "ming_image_0_2", "ming_image_0_2", "ming_image_0_2", {12}, 42, false, 12, true},
    ming_edit(),
    ideogram(false),
    ideogram(true),
    // SeedVR2-3B upscaler: one Euler step, no prompt; writes PNG for a .png output path.
    {"seedvr2-3B", "seedvr2_3B", "seedvr2", "seedvr2_3B", {1}, 0, true, 1, true, 1, kMinImageSide,
     {}, {}, {}, true, 1, false, 0, true},
    kandinsky_sr(),
    // LTX-Video 2B 0.9.8 distilled: text to video, multi-scale (7 + 3 fixed steps), MP4 output.
    {"ltx-video-2B", "ltx_video_2B", "ltx_video_2B", "ltx_video_2B", {10}, 42, false, 10, false, 10, config::kMinVideoSide,
     {}, {}, {}, true, 1, false, 0, false, "", false, false, true},
    // MiniMax-H3 (LightX2V 4-step adapter): text (and optional first frame) to video with audio, MP4 output.
    {"minimax-h3", "minimax_h3", "minimax_h3", "minimax_h3", {4}, 42, false, 4, false, 4, config::kMinVideoSide,
     {}, {}, {}, true, 1, false, 0, false, "", false, false, true},
    // Wan2.2 TI2V-5B with the 4-step DMD LoRA merged: text (and optional first frame) to video, MP4 output.
    {"wan2.2-5B", "wan2_2_5B", "wan2_2_5B", "wan2_2_5B", {4}, 42, false, 4, false, 4, 448,
     {}, {}, {}, true, 1, false, 0, false, "", false, false, true},
}};

// Generation model id -> its edit model id (same weights), listed as one model.
constexpr std::array<std::pair<const char*, const char*>, 5> kMergedModels = {{
    {"flux2-klein-4B", kEditModelId},
    {"qwen-image-2.1-turbo", "qwen-image-2.1-turbo-edit"},
    {"flux3-image-klein", "flux3-image-klein-edit"},
    {"ideogram-4.6-dev", "ideogram-4.6-dev-edit"},
    {"ming-image-0.2", "ming-image-0.2-edit"},
}};

const ModelConfig* edit_partner(const ModelConfig& generation) {
    for (const auto& [gen, edit] : kMergedModels) {
        if (std::string(generation.id) != gen) continue;
        const ModelConfig* partner = find_model(edit);
        return partner && partner->available && generation.available ? partner : nullptr;
    }
    return nullptr;
}

const ModelConfig* generation_partner(const ModelConfig& edit) {
    for (const auto& [gen, edit_id] : kMergedModels) {
        if (std::string(edit.id) != edit_id) continue;
        const ModelConfig* partner = find_model(gen);
        return partner && partner->available && edit.available ? partner : nullptr;
    }
    return nullptr;
}

const VideoSpec& video_spec(const ModelConfig& model) {
    const std::string id = model.id;
    return id == "minimax-h3" ? kMinimaxH3VideoSpec : id == "wan2.2-5B" ? kWan22VideoSpec : kLtxVideoSpec;
}
std::pair<int, int> video_canvas(const VideoSpec& v, int width, int height) {
    const auto snap = [&](double side) {
        const int first = (v.min_side + v.multiple - 1) / v.multiple * v.multiple, last = v.max_side / v.multiple * v.multiple;
        return std::clamp(static_cast<int>(std::nearbyint(side / v.multiple)) * v.multiple, first, last);
    };
    if (!v.canvas_short_edge) {
        // The image's shape at about the default size's area (the browser client's rule).
        const double scale = std::min(std::sqrt(double(v.width) * v.height / (double(width) * height)),
                                      double(v.max_side / v.multiple * v.multiple) / std::max(width, height));
        return {snap(width * scale), snap(height * scale)};
    }
    // MiniMax-H3's resolve_canvas_size: short edge first, then the area cap (then max_side); Python's round() is
    // round-half-to-even, as std::nearbyint in the default rounding mode.
    const double ratio = double(width) / height;
    double w = ratio >= 1.0 ? v.canvas_short_edge * ratio : v.canvas_short_edge;
    double h = ratio >= 1.0 ? v.canvas_short_edge : v.canvas_short_edge / ratio;
    if (w * h > double(v.canvas_max_pixels)) {
        const double scale = std::sqrt(double(v.canvas_max_pixels) / (w * h));
        w *= scale;
        h *= scale;
    }
    // This port's largest side: scale the canvas down to fit, keeping its shape.
    if (std::max(w, h) > v.max_side) {
        const double scale = v.max_side / std::max(w, h);
        w *= scale;
        h *= scale;
    }
    return {snap(w), snap(h)};
}

int max_frames_for_size(const VideoSpec& v, int width, int height) {
    if (!v.max_video_tokens) return v.max_frames;
    const long long per_latent = static_cast<long long>(width / v.token_side) * (height / v.token_side);
    int frames = v.max_frames;
    while (frames >= v.min_frames &&
           per_latent * ((frames - v.frame_offset) / v.frame_step * v.latents_per_step + v.latent_offset) > v.max_video_tokens) {
        frames -= v.frame_step;
    }
    return frames;
}

std::string default_model_id = "z-image-turbo";
std::string output_dir = "./images";
unsigned short port = 11283;
bool keep_images = false;  // Set true, or pass -k true, to save generated PNGs on disk.

ModelConfig* find_model(const std::string& id) {
    if (id == "ideo_npu_test" || id == "ideo_npu") return find_model("ideogram-4.6-dev-edit");
    for (auto& model : models) {
        if (id == model.id || id == model.directory) return &model;
    }
    return nullptr;
}

ModelConfig& default_model() {
    return *find_model(default_model_id);  // Validated by parse_cli before serving.
}

namespace {
// NPU files are one level above vgf-serve; model weights are two levels above.
fs::path server_root;

// Whether the file holds this text (an option name in a worker executable).
bool file_contains(const fs::path& path, const std::string& text) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return bytes.find(text) != std::string::npos;
}
}  // namespace

void initialize_default_paths(const char* argv0) {
    const fs::path server_dir = fs::absolute(argv0 && *argv0 ? argv0 : "vgf-serve").parent_path();
    server_root = (server_dir / "..").lexically_normal();
    for (auto& model : models) {
        // Development tree: ../<model>/run.exe (Windows: its build-windows/Release/run.exe).
        // Packaged: exe_models/<model>/run.exe next to vgf-serve.
        const fs::path dev = server_dir / ".." / model.directory / kDevWorker;
        const fs::path package_dir = server_dir / "exe_models" / model.directory;
        fs::path packaged = package_dir / kPackagedWorker;
#ifdef _WIN32
        // Older Windows packages use host.exe. Prefer a native run.exe when present,
        // and ignore any Linux run.exe left beside the Windows worker.
        const fs::path legacy = package_dir / "host.exe";
        if (!is_worker(packaged.string()) && is_worker(legacy.string())) packaged = legacy;
#endif
        model.worker_exe = (is_worker(dev.string()) || !is_worker(packaged.string()) ? dev : packaged)
                               .lexically_normal().string();
        if (model.is_ideogram()) {
            const auto test = server_dir / ".." / "ideo_npu_test" / kDevWorker;
            if (is_worker(packaged.string())) model.worker_exe = packaged.lexically_normal().string();
            else if (is_worker(test.string())) model.worker_exe = test.lexically_normal().string();
        }
    }
}

bool is_worker(const std::string& path) {
    if (!fs::is_regular_file(path)) return false;
#ifdef _WIN32
    // Only Windows executables: the Ubuntu run.exe files in the projects and exe_models are ELF.
    std::ifstream in(fs::path(path), std::ios::binary);
    char magic[2] = {};
    return in.read(magic, 2) && magic[0] == 'M' && magic[1] == 'Z';
#else
    return true;
#endif
}

void make_paths_absolute() {
    for (auto& model : models) {
        model.worker_exe = fs::absolute(model.worker_exe).lexically_normal().string();
        // Ideogram resolves its separate text, DiT and Klein assets from the
        // worker directory. Only forward overrides explicitly given on the CLI.
        if (model.is_ideogram()) {
            for (auto* path : {&model.weights_path, &model.npu_files_path})
                if (!path->empty()) *path = fs::absolute(*path).lexically_normal().string();
            // Older Ideogram workers reject --keep_denoising. Check the installed worker.
            model.keep_denoising = file_contains(fs::path(model.worker_exe), "keep_denoising");
            model.supports_preview = file_contains(fs::path(model.worker_exe), "preview_interval");
#ifdef _WIN32
            // The Windows worker's code is in ideogram.dll (lib/ in a package, else beside run.exe); it
            // stops on the named event. Older Windows workers have the message without the event.
            {
                const auto dir = fs::path(model.worker_exe).parent_path();
                const auto dll = fs::is_regular_file(dir / "lib/ideogram.dll") ? dir / "lib/ideogram.dll" : dir / "ideogram.dll";
                model.supports_preview = model.supports_preview || file_contains(dll, "preview_interval");
                model.supports_cancel = file_contains(fs::path(model.worker_exe), "Local\\vgf-stop-") ||
                                        file_contains(dll, "Local\\vgf-stop-");
            }
#else
            // Release workers carry libideogram.so inside run.exe; development builds load it from build/host.
            model.supports_cancel = file_contains(fs::path(model.worker_exe), "Stopped by request") ||
                                    file_contains(fs::path(model.worker_exe).parent_path() / "build/host/libideogram.so",
                                                  "Stopped by request");
#endif
            continue;
        }
        const auto& root = server_root;
        if (model.weights_path.empty()) {
            const fs::path shared = root / ".." / "all_model_weights" / model.weights_directory;
#ifdef _WIN32
            // Weights are beside the package folder, where prepare_base.exe puts them so that every package
            // on the machine shares one copy. A model found only in the package's own all_model_weights is
            // read from there: weights installed by 0.2.0-beta.1, which kept them inside the package.
            const fs::path local = root / "all_model_weights" / model.weights_directory;
            std::error_code ec;  // an unreadable folder counts as missing
            model.weights_path = (!fs::is_directory(shared, ec) && fs::is_directory(local, ec) ? local : shared).string();
#else
            model.weights_path = shared.lexically_normal().string();
#endif
        }
        if (model.npu_files_path.empty()) {
            fs::path npu = root / "all_npu_files" / model.npu_directory;
            // Newer packages have one folder for generating and editing, without base/ and edit/ inside it.
            std::error_code ec;
            if ((npu.filename() == "base" || npu.filename() == "edit") && !fs::is_directory(npu, ec)) npu = npu.parent_path();
            model.npu_files_path = npu.string();
        }
        model.weights_path = fs::absolute(model.weights_path).lexically_normal().string();
        model.npu_files_path = fs::absolute(model.npu_files_path).lexically_normal().string();
        // The file that holds the worker's options. On Windows the repo launcher loads them from
        // host_<folder>.dll in ../../lib (windows_launcher.cpp); a standalone release worker carries its
        // own, even if a DLL is also installed.
        fs::path host = model.worker_exe;
#ifdef _WIN32
        {
            const fs::path dir = host.parent_path();
            const std::string dll = "host_" + dir.filename().string() + ".dll";
            if (file_contains(host, dll)) {
                host = dir.parent_path().parent_path() / "lib" / dll;
                if (!fs::is_regular_file(host)) host = dir / dll;
            }
        }
#endif
        // Older builds of these workers reject --keep_denoising. Check the installed worker.
        const std::string id = model.id;
        model.keep_denoising = (id == "flux1-schnell" || id == "flux2-klein-4B" || id == "krea2-turbo" ||
                                id == "z-image-turbo" || id == "flux2-klein-4B-edit" ||
                                id == "qwen-image-2.1-turbo" || id == "qwen-image-2.1-turbo-edit" ||
                                id == "moss-image-sft" || id == "flux3-image-klein" ||
                                id == "seedvr2-3B" || id == "kandinsky-imagesr-2.0" || id == "ming-image-0.2" ||
                                id == "ming-image-0.2-edit" || id == "ltx-video-2B" || id == "wan2.2-5B") &&
                               file_contains(host, "keep_denoising");
        // Image workers with live preview frames (--preview_interval, as Ideogram). Older builds reject the options.
        model.supports_preview = !model.video && !model.upscales && file_contains(host, "preview_interval");
#ifdef _WIN32
        // Image and video workers that stop on the named event Local\vgf-stop-<pid> (the Stop button). Older
        // Windows workers can contain the message without handling the event.
        model.supports_cancel = !model.upscales && file_contains(host, "Local\\vgf-stop-");
#else
        // Image and video workers that stop on SIGUSR1 (the Stop button), as Ideogram.
        model.supports_cancel = !model.upscales && file_contains(host, "Stopped by request");
#endif
        // LTX-Video workers from Beta 9 on and newer Wan2.2 workers take --image (image to video); older ones would reject it.
        if (model.video) {
            model.image_to_video = file_contains(host, "Image-to-video") ||
                                   file_contains(host, "image to video: the first frame");
        }
    }
    output_dir = fs::absolute(output_dir).lexically_normal().string();
}

bool is_supported_steps(const ModelConfig& model, int steps) {
    return std::find(model.supported_steps.begin(), model.supported_steps.end(), steps)
           != model.supported_steps.end();
}

std::string supported_steps_text(const ModelConfig& model) {
    std::string result;
    for (int steps : model.supported_steps) {
        result += (result.empty() ? "" : ", ") + std::to_string(steps);
    }
    return result;
}

}  // namespace server::config
