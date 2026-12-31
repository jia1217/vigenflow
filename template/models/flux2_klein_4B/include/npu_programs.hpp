#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "ops/launch.hpp"
#include "ops/typedef.hpp"
#include "runtime/npu_utils.hpp"
#include "runtime/ops/attention24.hpp"
#include "runtime/ops/row_chunks.hpp"
#include "text_encoder/qwen3_encoder.hpp"
#include "worker/lora_bfp_merge.hpp"
#include "worker/options.hpp"
#include "worker/reference_images.hpp"

// One ATB GEMM of M rows. A large one runs as two launches, rows [0, split) and [split, M), so the
// CPU can finish the first rows while the NPU computes the others. split == M: one launch.
struct SplitGemm {
    npu_app first, second;
    size_t split = 0;

    template <class During>
    void run_first(buffer<uint8_t>& a, buffer<uint8_t>& b, buffer<uint8_t>& c, const char* name, During&& during) {
        launch(first, a, b, c, name, during);
    }
    template <class During>
    void run_second(buffer<uint8_t>& a, buffer<uint8_t>& b, buffer<uint8_t>& c, const char* name, During&& during) {
        if (second.instr_seq) launch(second, a, b, c, name, during);
        else during();
    }
};

// The denoiser's row counts. GEMM rows are padded to whole 768-row steps.
struct TokenRows {
    static constexpr size_t text = 512;
    size_t output = 0;        // tokens of the output image, one per 16 x 16 pixels
    size_t image = 0;         // tokens of all images: the output, then the references of an edit
    size_t live = 0;          // text + image
    size_t attention = 0;     // text + image padded to a multiple of 512
    size_t image_gemm = 0;    // rows of the image GEMMs in the double-stream blocks
    size_t text_gemm = 1536;  // rows of the text GEMMs. A resident B needs two steps
    size_t text_down = 768;   // rows of the text MLP output, on the streamed-B program
    size_t joint_gemm = 0;    // rows of the single-stream GEMMs
};

// NPU programs and resident text weights opened once, then reused by the stages.
struct HostNpu {
    static constexpr int NUM_TEXT_LAYERS = 27;  // the text features come from layers 9, 18 and 27

    std::unique_ptr<npu_manager> manager;

    std::filesystem::path programs_path;

    qwen3::Model text;  // text encoder, mm_nk512.xclbin
    std::filesystem::path text_weights_path;

    // Projections and modulation, projection.xclbin.
    npu_app text_input, time_embed1, time_embed2, double_modulation, single_modulation, final_modulation;

    // The programs below depend on the image sizes, and open_image_programs() writes them.
    std::vector<ImageSize> image_sizes;  // the output, then the references
    TokenRows rows;
    std::unique_ptr<runtime_shapes::RowChunks> image_input;       // projection.xclbin
    std::unique_ptr<runtime_shapes::RowChunks> final_projection;  // MM4_new.xclbin
    // Blocks. K = 3072 runs on atb_resident.xclbin, the larger K on atb_streamed.xclbin.
    npu_app image_qkvo, text_qkvo, text_up, text_down;
    SplitGemm image_up, image_down;
    npu_app joint_qkv, joint_up;
    SplitGemm joint_out;
    std::unique_ptr<runtime_shapes::Attention24> attention;

    // Does nothing when the sizes are the ones of the last call.
    void open_image_programs(const std::vector<ImageSize>& sizes);
    void load_text_weights() { text.load(NUM_TEXT_LAYERS, text_weights_path, text_weights_path); }
};

HostNpu open_npu_programs(const HostOptions& options, lora_bfp::Lora* lora,
                          const std::filesystem::path& text_weights_path,
                          const std::filesystem::path& denoising_weights_path);
