// Built and run by tools/server/tests/test_paths.py in a temporary template layout.
#include "cli.hpp"
#include "server_config.hpp"
#include <cassert>
#include <filesystem>
#include <string>
#include <iostream>

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    using namespace server::config;
    const fs::path root = fs::path(argv[0]).parent_path().parent_path().parent_path().parent_path();
    try { initialize_default_paths(argv[0]); }
    catch (const std::exception& e) { std::cerr << e.what(); return 2; }
    if (argc == 2 && (std::string(argv[1]) == "--catalog" || std::string(argv[1]) == "--help"))
        return server::parse_cli(argc, argv);
    assert(find_model("demo-v1") && find_model("demo-v1")->default_steps == 8);
    assert(find_model("artist-v1") && find_model("artist-v1")->min_side == 256);
    assert(default_model_id == "krea2-turbo");
    const auto parsed = server::parse_cli(argc, argv);
    assert(parsed == 1);
    make_paths_absolute();

    const auto folders = root / "models";
    const auto weights = folders / "all_model_weights";
    const auto programs = folders / "all_npu_files";
    for (const auto& model : models) {
        const std::string id = model.id;
        const auto directory = folders / model.directory;
        assert(model.worker_exe == directory / "run.exe");
        const bool preview = !model.video && !model.upscales;
        assert(model.supports_preview == preview && model.supports_cancel == preview);
        if (model.video) assert(model.image_to_video);
        if (argc > 1 && &model == &default_model()) {
            assert(model.weights_path == root / "override_weights");
            assert(model.npu_files_path == root / "override_programs");
        } else if (model.is_ideogram()) {
            assert(model.weights_path.empty() && model.npu_files_path.empty());
        } else if (id == "minimax-h3") {
            assert(model.npu_files_path == directory / "npu");
            assert(worker_issue(model).find("text_encoder") != std::string::npos);
            continue;
        } else if (id == "ltx-video-2B") {
            const auto shared = weights / model.directory;
            assert(model.weights_path == (fs::exists(shared) ? shared : directory / "weights"));
            assert(model.npu_files_path == programs / model.directory);
        } else if (id == "kandinsky-imagesr-2.0") {
            assert(model.native_references && model.edits_image && model.upscales);
            assert(model.default_steps == 1 && model.fixed_steps == 1 && model.max_references == 1);
            assert(model.weights_path == weights / "kandinsky_image_sr");
            assert(model.npu_files_path == root / "lib/npu_programs");
            auto missing = model;
            missing.weights_path = weights / "krea2_turbo";
            assert(worker_issue(missing).find("transformer_bfp16") != std::string::npos);
        } else if (model.shared_programs || id == "krea2-turbo" || id == "moss-image-sft") {
            assert(model.weights_path == weights / model.directory);
            assert(model.npu_files_path == root / "lib/npu_programs");
        } else {
            assert(model.weights_path == weights / model.weights_directory);
            assert(model.npu_files_path == programs / model.npu_directory);
        }
        assert(worker_issue(model).empty());
    }
    for (const char* id : {"flux2-klein-4B", "flux3-image-klein", "qwen-image-2.1-turbo"}) {
        const auto* generation = find_model(id);
        const auto* edit = find_model(std::string(id) + "-edit");
        assert(generation && edit && generation->weights_path == edit->weights_path);
    }
    assert(find_model("flux2-klein-4B-edit")->worker_exe == find_model("flux2-klein-4B")->worker_exe);
    assert(find_model("flux2-klein-4B-edit")->npu_files_path == programs / "flux2_klein_4B");
    assert(find_model("flux3-image-klein-edit")->npu_files_path == programs / "flux3_image_klein/base");
    assert(find_model("qwen-image-2.1-turbo-edit")->npu_files_path == programs / "qwen_image_21/edit");
}
