// Opens the NPU programs. An xclbin holds the array configuration, and an instruction file or a
// generated instruction sequence holds one matrix shape. npu_designs/ has the sources.
#include "npu_programs.hpp"

#include <algorithm>

#include "denoiser/atb_instructions.hpp"
#include "pipeline.hpp"

namespace fs = std::filesystem;

Tokenizers load_tokenizers(const fs::path& text_weights_path) {
    return {qwen3::load_tokenizer(text_weights_path / "other/tokenizer.json")};
}

static TokenRows token_rows(const std::vector<ImageSize>& sizes) {
    TokenRows rows;
    rows.output = sizes.front().tokens();
    for (const ImageSize& size : sizes) rows.image += size.tokens();
    rows.live = TokenRows::text + rows.image;
    rows.attention = TokenRows::text + (rows.image + 511) / 512 * 512;
    rows.image_gemm = std::max<size_t>(1536, atb::padded_rows(rows.image));
    rows.joint_gemm = atb::padded_rows(rows.attention);
    return rows;
}

// Opening a name again returns the same slot, so new instructions replace the old ones.
static npu_app open_app(npu_manager& manager, const fs::path& xclbin, const std::string& name) {
    npu_app_desc desc;
    desc.xclbin_name = xclbin.string();
    desc.app_name = name;
    return manager.create_app(desc);
}
static npu_app open_file(npu_manager& manager, const fs::path& folder, const char* xclbin, const std::string& insts) {
    npu_app app = open_app(manager, folder / "xclbins" / xclbin, insts);
    app.instr_seq->from_file((folder / "insts" / (insts + ".txt")).string());
    return app;
}

HostNpu open_npu_programs(const HostOptions& options, lora_bfp::Lora*, const fs::path& text_weights_path,
                          const fs::path&) {
    HostNpu npu;
    npu.text_weights_path = text_weights_path;
    npu.programs_path = options.npu_files_path;
    npu.manager = std::make_unique<npu_manager>(npu_device::device_npu2);
    if (VERBOSE >= 1) {
        npu.manager->get_npu_power(true);
        npu.manager->print_npu_info();
    }
    const auto open_projection = [&](const char* insts) {
        return open_file(*npu.manager, npu.programs_path / "denoising_files", "projection.xclbin", insts);
    };

    npu.text.open(*npu.manager, npu.programs_path / "text_files");

    // ---------- Projections and modulation ----------
    npu.text_input = open_projection("proj_M512_K7680_N3072");
    npu.time_embed1 = open_projection("proj_M256_K256_N3072");
    npu.time_embed2 = open_projection("proj_M256_K3072_N3072");
    npu.double_modulation = open_projection("proj_M256_K3072_N18432");
    npu.single_modulation = open_projection("proj_M256_K3072_N9216");
    npu.final_modulation = open_projection("proj_M256_K3072_N6144");

    npu.load_text_weights();
    return npu;
}

void HostNpu::open_image_programs(const std::vector<ImageSize>& sizes) {
    if (sizes == image_sizes) return;
    image_sizes = sizes;
    rows = token_rows(sizes);
    const fs::path denoising = programs_path / "denoising_files";

    image_input = std::make_unique<runtime_shapes::RowChunks>(
        open_file(*manager, denoising, "projection.xclbin", "proj_M4096_K128_N3072"), rows.image, 128, 3072);
    final_projection = std::make_unique<runtime_shapes::RowChunks>(
        open_file(*manager, denoising, "MM4_new.xclbin", "final_fc_new"), rows.output, 3072, 512);

    // ---------- Blocks ----------
    // The number of rows depends on the image sizes, so the ATB instructions are written here. The
    // compiled files give the header and prove that build() writes what the compiler writes.
    const auto insts = [&](const char* name) { return (denoising / "insts" / name).string(); };
    const atb::Program resident(insts("resident_M4608_K3072_N3072.bin"), 4608, 3072, 3072, true);
    const atb::Program streamed(insts("streamed_M4608_K12288_N3072.bin"), 4608, 12288, 3072, false);
    // Rows [row0, row0 + m) of an A and a C with m_total rows.
    const auto gemm = [&](const std::string& name, size_t m, size_t k, size_t n, size_t row0 = 0, size_t m_total = 0) {
        const bool keep_b = k == 3072;
        npu_app app = open_app(*manager, denoising / "xclbins" / (keep_b ? "atb_resident.xclbin" : "atb_streamed.xclbin"), name);
        app.instr_seq->from_words((keep_b ? resident : streamed).build(m, k, n, row0, m_total));
        return app;
    };
    const auto split_gemm = [&](const std::string& name, size_t m, size_t k, size_t n, size_t split) {
        if (split == m) return SplitGemm{gemm(name, m, k, n), {}, m};
        return SplitGemm{gemm(name + "_0", split, k, n, 0, m), gemm(name + "_1", m - split, k, n, split, m), split};
    };

    // Image MLP: first part 5/8 of the rows. Resident B needs 1536 rows in each part.
    const size_t image_m = rows.image_gemm;
    size_t split = (image_m * 5 / 8 + atb::kRowBlock / 2) / atb::kRowBlock * atb::kRowBlock;
    if (split < 1536 || image_m - split < 1536 || split >= rows.image) split = image_m;
    image_qkvo = gemm("image_qkvo", image_m, 3072, 3072);
    image_up = split_gemm("image_up", image_m, 3072, 18432, split);
    image_down = split_gemm("image_down", image_m, 9216, 3072, split);
    text_qkvo = gemm("text_qkvo", rows.text_gemm, 3072, 3072);
    text_up = gemm("text_up", rows.text_gemm, 3072, 18432);
    text_down = gemm("text_down", rows.text_down, 9216, 3072);

    // Single-stream output: first part 3/4 of the rows.
    const size_t joint_m = rows.joint_gemm;
    size_t joint_split = joint_m * 3 / 4 / atb::kRowBlock * atb::kRowBlock;
    if (joint_split == 0 || joint_split >= rows.live) joint_split = joint_m;
    joint_qkv = gemm("joint_qkv", joint_m, 3072, 3072);
    joint_up = gemm("joint_up", joint_m, 3072, 18432);
    joint_out = split_gemm("joint_out", joint_m, 12288, 3072, joint_split);

    attention = std::make_unique<runtime_shapes::Attention24>(
        *manager, rows.attention, rows.live, rows.attention, programs_path / "attention_runtime_files");
}
