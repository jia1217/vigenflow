#include "server_config.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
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

static ModelConfig kandinsky_sr() {
    ModelConfig model{"kandinsky-imagesr-2.0", "kandinsky_image_sr", "kandinsky_image_sr", "", {1}, 0};
    model.edits_image = model.upscales = model.writes_png = true;
    model.native_references = true;  // ImageSR chooses its timestep from the original image size.
    model.default_steps = model.fixed_steps = 1;
    return model;
}

std::vector<ModelConfig> models = {
    {"z-image-turbo", "z_image_turbo", "z_image_turbo", "z_image_turbo", {4, 8}, 42},
    {"flux1-schnell", "flux1_schnell", "flux1_schnell", "flux1_schnell", {4}, 0},
    {"flux2-klein-4B", "flux2_klein_4B", "flux2_klein_4B", "flux2_klein_4B", {4}, 42},
    // Distilled for 8 steps, so 8 is also its default. Its worker writes PNG whatever the file name.
    {"krea2-turbo", "krea2_turbo", "krea2_turbo", "krea2_turbo", {8}, 42, false, 8, true},
    {"qwen-image-2.1-turbo", "qwen_image_2_1_turbo", "qwen_image_2_1_turbo", "qwen_image_21/base", {8}, 42, false, 8, true, 8},
    // MOSS-Image-SFT: 50 steps (CFG 3) on its own. Its distilled LoRAs need far fewer (turbo4: 4, 6 or 8 for
    // larger images; dmd8: 8), so a selected LoRA's "steps" replaces this default. The worker takes the
    // matching CFG from the same list. Writes the PNG itself; 256 is the smallest side tested.
    {"moss-image-sft", "moss_image_sft", "moss_image_sft", "moss_image_sft", {4, 6, 8, 25, 50}, 42, false, 50, true, 0, 256},
    // Shares the Flux2 weights; the worker reads base/ and edit/ under its NPU folder.
    // Native references like Qwen edit: 1-4 uploads passed through, each side 16..2048
    // (center-cropped to multiples of 16 by the worker), so at most 4 x 16384 tokens.
    {kEditModelId, "flux2_klein_4B", "flux2_klein_4B", "flux2_klein_4B", {4}, 42, true, 4, true, 0, kMinImageSide,
     {}, {}, {}, true, 4, true, 4 * kMaxReferenceTokens},
    // Both Qwen tasks share all five weight stages; each host receives its own bundle root.
    {"qwen-image-2.1-turbo-edit", "qwen_image_2_1_turbo_edit", "qwen_image_2_1_turbo", "qwen_image_21/edit", {8}, 42, true, 8, true, 8, kMinImageSide,
     {}, {}, {}, true, 10, true, kMaxReferenceTokens},
    // FLUX.3 image klein (distilled, 16-step flow map): own weights folder (dit, text, VAE) and
    // NPU bundle (Flux.2 Klein programs + the FLUX.3 ELF). Sizes 64..2048; writes PNG.
    {"flux3-image-klein", "flux3_image_klein", "flux3_image_klein", "flux3_image_klein/base", {16}, 42, false, 16, true},
    // FLUX.3 editing: same weights; the worker reads base/ and, beside it, edit/ (VAE encoder).
    // Native references: 1-10 uploads passed through; the worker prepares them as the official
    // pipeline does (EXIF rotation, Lanczos fit to its pixel budget, padding), no token limit.
    {"flux3-image-klein-edit", "flux3_image_klein_edit", "flux3_image_klein", "flux3_image_klein/base", {16}, 42, true, 16, true, 0, kMinImageSide,
     {}, {}, {}, true, 10, true, 0, false, "flux3"},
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
};

// Generation model id -> its edit model id (same weights), listed as one model.
constexpr std::array<std::pair<const char*, const char*>, 4> kMergedModels = {{
    {"flux2-klein-4B", kEditModelId},
    {"qwen-image-2.1-turbo", "qwen-image-2.1-turbo-edit"},
    {"flux3-image-klein", "flux3-image-klein-edit"},
    {"ideogram-4.6-dev", "ideogram-4.6-dev-edit"},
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
    return std::string(model.id) == "minimax-h3" ? kMinimaxH3VideoSpec : kLtxVideoSpec;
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
fs::path template_root;

// Generated workers inherit one tested image pipeline. Paths and executable
// names are always derived from the local folder, never read from the manifest.
void register_workers(const fs::path& root) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(root)) {
        const auto file = entry.path() / "worker.json";
        if (!entry.is_symlink() && entry.is_directory() && fs::is_regular_file(file))
            files.push_back(file);
    }
    std::sort(files.begin(), files.end());
    for (const auto& file : files) {
        try {
            const auto spec = nlohmann::json::parse(std::ifstream(file));
            const auto id = spec.at("id").get<std::string>();
            const auto family = spec.at("family").get<std::string>();
            const auto folder = file.parent_path().filename().string();
            const auto valid = [](const std::string& name) {
                return !name.empty() && name != "." && name != ".." && name.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") == std::string::npos;
            };
            if (!valid(id) || !valid(folder) || find_model(id) || find_model(folder))
                throw std::runtime_error("invalid or duplicate worker ID or folder");
            if (family != "moss" && family != "krea2")
                throw std::runtime_error("expected family moss or krea2");
            ModelConfig model = *find_model(family == "moss" ? "moss-image-sft" : "krea2-turbo");
            model.id = id;
            model.directory = model.weights_directory = folder;
            model.shared_programs = true;
            models.push_back(std::move(model));
        } catch (const std::exception& error) {
            throw std::runtime_error(file.string() + ": " + error.what());
        }
    }
}

// Locate the development tree from tools/server/vigenflow_ubuntu, a custom OUT
// directory below the root, or the current directory.
fs::path find_template(fs::path dir) {
    for (; !dir.empty() && dir != dir.root_path(); dir = dir.parent_path()) {
        if ((fs::is_directory(dir / "lib/npu_programs/gemm") || fs::is_regular_file(dir / "runtime/worker.mk") ||
             fs::is_directory(dir / "models/all_npu_files") || fs::is_directory(dir / "models/minimax_h3/npu")) &&
            fs::is_directory(dir / "models")) return dir;
    }
    return {};
}

// Whether the file holds this text (an option name in a worker executable).
bool file_contains(const fs::path& path, const std::string& text) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() <= 0) return false;
    std::string bytes(static_cast<std::size_t>(in.tellg()), '\0');
    in.seekg(0);
    return in.read(bytes.data(), bytes.size()) && bytes.find(text) != std::string::npos;
}
}  // namespace

// Keep the launch path and the downloadable program tree in the same registry.
static fs::path program_path(const ModelConfig& model) {
    if (model.shared_programs || model.id == "krea2-turbo" || model.id == "moss-image-sft" ||
        model.id == "kandinsky-imagesr-2.0")
        return "lib/npu_programs";
    if (model.id == "minimax-h3") return fs::path("models") / model.directory / "npu";
    return fs::path("models/all_npu_files") / model.npu_directory;
}

std::string worker_catalog() {
    auto entries = nlohmann::json::array();
    for (const auto& model : models) {
        std::string package = model.id;
        for (const auto& [gen, edit] : kMergedModels)
            if (model.id == edit) package = gen;
        // Edit workers can read both base/ and edit/ even when launched with base/.
        auto programs = program_path(model);
        if (programs.filename() == "base" || programs.filename() == "edit")
            programs = programs.parent_path();
        entries.push_back({{"id", model.id}, {"directory", model.directory},
                           {"package", package}, {"weights", model.weights_directory},
                           {"programs", model.is_ideogram() ? "" : programs.generic_string()},
                           {"external", model.is_ideogram()}});
    }
    return entries.dump(2);
}

void initialize_default_paths(const char* argv0) {
    const fs::path server_dir = fs::absolute(argv0 && *argv0 ? argv0 : "vgf-serve").parent_path();
    server_root = (server_dir / "..").lexically_normal();
    template_root = find_template(server_dir);
    if (template_root.empty() && !fs::is_directory(server_dir / "exe_models") &&
        std::none_of(models.begin(), models.end(), [&](const auto& model) {
            return is_worker((server_root / model.directory / kDevWorker).string());
        })) template_root = find_template(fs::current_path());
    if (!template_root.empty()) {
        const auto local = template_root / "models";
        register_workers(local);
        if (is_worker((local / "krea2_turbo" / kDevWorker).string())) default_model_id = "krea2-turbo";
        else if (is_worker((local / "moss_image_sft" / kDevWorker).string())) default_model_id = "moss-image-sft";
        else if (is_worker((local / "ideogram_4_6_dev" / kDevWorker).string())) default_model_id = "ideogram-4.6-dev";
        else if (!is_worker((local / "z_image_turbo" / kDevWorker).string())) {
            // Preserve generated worker priority. A custom-only package can
            // also start without an explicit --model.
            const ModelConfig* fallback = nullptr;
            for (const auto& model : models) {
                if (!is_worker((local / model.directory / kDevWorker).string())) continue;
                if (!fallback || model.shared_programs) fallback = &model;
                if (model.shared_programs) break;
            }
            if (fallback) default_model_id = fallback->id;
        }
    }
    for (auto& model : models) {
        if (!template_root.empty()) {
            const auto local = template_root / "models" / model.directory / kDevWorker;
            if (is_worker(local)) {
                model.worker_exe = local.string();
                if (!model.is_ideogram()) {
                    const fs::path models_dir = template_root / "models";
                    const fs::path folder = models_dir / model.directory;
                    auto weights = models_dir / "all_model_weights" / model.weights_directory;
                    const auto programs = template_root / program_path(model);
                    if (model.id == "ltx-video-2B" && !fs::is_directory(weights))
                        weights = folder / "weights";
                    model.weights_path = weights.string();
                    model.npu_files_path = programs.string();
                }
                continue;
            }
        }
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

std::string worker_issue(const ModelConfig& model) {
    if (!is_worker(model.worker_exe)) return "worker not found: " + model.worker_exe;
    if (template_root.empty() || model.is_ideogram()) return {};
    // Check after CLI overrides. A populated weights folder may contain dangling stage symlinks.
    const fs::path weights = model.weights_path;
    if (!fs::is_directory(model.npu_files_path)) return "missing NPU programs: " + model.npu_files_path;
    if (!fs::is_directory(weights)) return "missing weights: " + weights.string();
    // Generation and editing share a folder. Only editing needs the VAE encoder.
    if (model.id == kEditModelId) {
        for (const auto& folder : {fs::path(model.npu_files_path) / "vae_encoder_runtime_files",
                                   weights / "vae_encoder_packed_weights"})
            if (!fs::is_directory(folder)) return "missing for editing: " + folder.string();
    }
    if (model.id == "kandinsky-imagesr-2.0") {
        // The packed BFP16 transformer (prepare_base), else the original BF16 checkpoint.
        bool packed = true, original = true;
        for (const char* file : {"config.json", "manifest.json", "linear.bfp", "other.safetensors"})
            packed = packed && fs::is_regular_file(weights / "transformer_bfp16" / file);
        for (const char* file : {"config.json", "diffusion_pytorch_model.safetensors"})
            original = original && fs::is_regular_file(weights / "transformer" / file);
        if (!packed && !original)
            return "missing Kandinsky weights: " + (weights / "transformer_bfp16").string();
        for (const char* file : {"config.json", "diffusion_pytorch_model.safetensors"})
            if (!fs::is_regular_file(weights / "vae" / file))
                return "missing Kandinsky file: " + (weights / "vae" / file).string();
        for (const char* path : {"gemm/bfp16/reference.json", "gemm/bfp16/insts/reference.bin",
                                 "gemm/bfp16/xclbins/mm_bfp_new.xclbin",
                                 "attention/head_dim_128/xclbins/attention.xclbin", "attention/head_dim_128/insts/attention.bin"})
            if (!fs::is_regular_file(fs::path(model.npu_files_path) / path))
                return "missing Kandinsky NPU program: " + std::string(path);
    }
    if (std::string(model.id) == "minimax-h3") {
        for (const char* stage : {"text_encoder", "dit", "vision", "vae_encoder", "vae_decoder", "audio_decoder"}) {
            if (!fs::is_directory(weights / stage) || fs::is_empty(weights / stage))
                return "missing MiniMax H3 weights: " + (weights / stage).string();
        }
        if (!fs::is_regular_file(weights / "tokenizer.json"))
            return "missing tokenizer: " + (weights / "tokenizer.json").string();
    }
    return {};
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
#ifndef _WIN32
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
            model.npu_files_path = (root / "all_npu_files" / model.npu_directory).string();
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
        model.keep_denoising = (model.shared_programs || id == "flux1-schnell" || id == "flux2-klein-4B" || id == "krea2-turbo" ||
                                id == "z-image-turbo" || id == "flux2-klein-4B-edit" ||
                                id == "qwen-image-2.1-turbo" || id == "qwen-image-2.1-turbo-edit" ||
                                id == "moss-image-sft" || id == "flux3-image-klein" ||
                                id == "seedvr2-3B") &&
                               file_contains(host, "keep_denoising");
        // Image workers with live preview frames (--preview_interval, as Ideogram). Older builds reject the options.
        model.supports_preview = !model.video && !model.upscales && file_contains(host, "preview_interval");
#ifndef _WIN32
        // Image workers that stop on SIGUSR1 (the Stop button), as Ideogram.
        model.supports_cancel = !model.video && !model.upscales && file_contains(host, "Stopped by request");
#endif
        // LTX-Video workers from Beta 9 on take --image (image to video); Beta 8's would reject it.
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
