// Opens the NPU programs. An xclbin holds the array configuration, and an instruction file holds one
// matrix shape. npu_designs/ has the sources.
#include "npu_programs.hpp"

#include "model.hpp"
#include "pipeline.hpp"
#include "runtime/ops/rows_app.hpp"

namespace fs = std::filesystem;

Tokenizers load_tokenizers(const fs::path& text_weights_path) {
    return {qwen3::load_tokenizer(text_weights_path / "tokenizer.json")};
}

void HostNpu::load_text_weights() {
    text.load(NUM_TEXT_LAYERS, text_weights_path.parent_path() / model::packed_text_weights, text_weights_path);
}

HostNpu open_npu_programs(const HostOptions& options, lora_bfp::Lora*, const fs::path& text_weights_path,
                          const fs::path&) {
    const fs::path programs = options.npu_files_path, denoising = programs / "denoising_files";
    HostNpu npu;
    npu.text_weights_path = text_weights_path;
    npu.manager = std::make_unique<npu_manager>(npu_device::device_npu2);
    if (VERBOSE >= 1) {
        npu.manager->get_npu_power(true);
        npu.manager->print_npu_info();
    }
    const auto open_app = [&](const char* xclbin, const std::string& name) {
        npu_app_desc desc;
        desc.xclbin_name = (denoising / "xclbins" / xclbin).string();
        desc.app_name = name;
        return npu.manager->create_app(desc);
    };

    // ---------- Text encoder ----------
    npu.text.open(*npu.manager, programs / "text_files");

    // ---------- Projections and modulation ----------
    const auto projection = [&](const std::string& insts) {
        npu_app app = open_app("projection.xclbin", insts);
        app.instr_seq->from_file((denoising / "insts" / (insts + ".txt")).string());
        return app;
    };
    const size_t image_tokens = size_t(options.image_H / 16) * (options.image_W / 16);
    npu.time_embed1 = projection("proj_M256_K256_N1024");
    npu.time_embed2 = projection("proj_M256_K1024_N512");
    npu.block_modulation = projection("proj_M256_K256_N15360");
    npu.final_modulation = projection("proj_M256_K256_N4096");
    npu.caption_input = projection("proj_M512_K2560_N4096");
    npu.image_input = std::make_unique<runtime_shapes::RowChunks>(projection("proj_M4096_K64_N4096"), image_tokens, 64, 4096);
    npu.final_projection = std::make_unique<runtime_shapes::RowChunks>(projection("proj_M4096_K3840_N512"), image_tokens, 3840, 512);

    // ---------- Blocks ----------
    // The number of rows depends on the image size, so the host writes it into the instructions.
    const auto block = [&](const std::string& name, size_t tokens) {
        const size_t rows = (tokens + 511) / 512 * 512;
        const auto gemm = [&](const std::string& part, size_t k, size_t n) {
            npu_app app = open_app("mm_nk512.xclbin", name + part);
            const std::string insts = "mm_nk512_M4608_K" + std::to_string(k) + "_N" + std::to_string(n) + ".txt";
            runtime_shapes::rows(app, (denoising / "insts" / insts).string(), 4608, k, n, rows);
            return app;
        };
        return BlockPrograms{tokens, rows, gemm("_qkvo", 4096, 4096), gemm("_up", 4096, 10240), gemm("_down", 10240, 4096),
                             std::make_unique<runtime_shapes::Attention24>(*npu.manager, tokens, tokens, 0,
                                                                           programs / "attention_runtime_files", 30,
                                                                           name + "_attention")};
    };
    npu.caption = block("caption", HostNpu::CAPTION);
    npu.image = block("image", image_tokens);
    npu.joint = block("joint", image_tokens + HostNpu::CAPTION);

    npu.load_text_weights();
    return npu;
}
