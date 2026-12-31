#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "runtime/ops/attention24.hpp"
#include "runtime/ops/row_chunks.hpp"
#include "text_encoder/clip_nk256_gemm.hpp"
#include "text_encoder/mod_bfp_gemm.hpp"
#include "runtime/npu_utils.hpp"
#include "text_encoder/t5_bfp_gemm.hpp"
#include "text_encoder/t5_clip_lib.hpp"
#include "ops/typedef.hpp"
#include "worker/options.hpp"

// NPU programs and resident text weights opened once, then reused by the stages.
struct HostNpu {
    std::unique_ptr<npu_manager> manager;
    std::string text_npu_dir;
    std::string denoise_npu_dir;
    size_t attn_kv_rows = 0;

    npu_app app_txt_input;
    std::unique_ptr<runtime_shapes::RowChunks> app_img_input;
    std::unique_ptr<runtime_shapes::RowChunks> app_final_fc;
    std::unique_ptr<runtime_shapes::Attention24> app_attn_dit;

    npu_app app_0_vec_clip;
    npu_app app_1_vec_clip;
    npu_app app_0_vec_num;
    npu_app app_1_vec_num;
    buffer<float> seq_0_vec_clip;
    buffer<float> seq_1_vec_clip;
    buffer<float> seq_0_vec_num;
    buffer<float> seq_1_vec_num;

    std::unique_ptr<ClipNk256Gemms> clip_mm;
    std::unique_ptr<T5BfpGemms> t5_mm;
    std::unique_ptr<ModBfpGemm> mod_mm_9216;
    std::unique_ptr<ModBfpGemm> mod_mm_6144;
    std::unique_ptr<te::T5Weights> t5_weights;
    std::unique_ptr<te::ClipTextWeights> clip_weights;

    std::filesystem::path text_weights_path;
    std::vector<ModPart> mod_parts;

    void load_text_weights();
};

HostNpu open_npu_programs(const HostOptions& options, lora_bfp::Lora* lora,
                          const std::filesystem::path& text_weights_path,
                          const std::filesystem::path& denoising_weights_path);
