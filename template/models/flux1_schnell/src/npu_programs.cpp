#include "npu_programs.hpp"
#include "pipeline.hpp"
#include "weights.hpp"

#include <iostream>
#include <stdexcept>

#include "worker/lora_bfp_merge.hpp"

Tokenizers load_tokenizers(const std::filesystem::path& text_weights_path) {
    const auto load = [&](const char* folder) {
        return std::async(std::launch::async, te::load_tokenizer_json,
                          (text_weights_path / folder / "tokenizer.json").string()).share();
    };
    return {load("text_encoder_2"), load("text_encoder")};
}

void HostNpu::load_text_weights() {
    t5_weights = std::make_unique<te::T5Weights>(text_weights_path / "text_encoder_2");
    t5_mm->preload_bfp_weights(*t5_weights, text_weights_path / "text_encoder_2_BFP", 4);
    auto mod_readers = preload_mod_parts(mod_parts, 4);
    t5_mm->wait_resident();
    for (auto& reader : mod_readers) reader.join();
}

HostNpu open_npu_programs(const HostOptions& options, lora_bfp::Lora* lora,
                          const std::filesystem::path& text_weights_path,
                          const std::filesystem::path& denoising_weights_path) {
    const std::string& npu_files_path = options.npu_files_path;
    const int image_H = options.image_H, image_W = options.image_W;
    namespace fs = std::filesystem;
    HostNpu npu;
    npu.text_weights_path = text_weights_path;
    npu.manager = std::make_unique<npu_manager>(npu_device::device_npu2);
    if (VERBOSE >= 1) {
        npu.manager->get_npu_power(true);
        npu.manager->print_npu_info();
    }

    // text_files/ holds CLIP-L and T5. denoising_files/ holds the DiT GEMMs,
    // embedders, and modulation. A flat bundle keeps xclbins/ and insts/ at the root.
    npu.text_npu_dir = fs::is_directory(fs::path(npu_files_path) / "text_files")
        ? (fs::path(npu_files_path) / "text_files").string() : npu_files_path;
    npu.denoise_npu_dir = fs::is_directory(fs::path(npu_files_path) / "denoising_files")
        ? (fs::path(npu_files_path) / "denoising_files").string() : npu_files_path;

    auto load_app = [&](const char* xclbin, const char* name, const char* insts) {
        npu_app_desc desc;
        desc.xclbin_name = npu.denoise_npu_dir + "/xclbins/" + xclbin;
        desc.app_name = name;
        auto app = npu.manager->create_app(desc);
        app.instr_seq->from_file(npu.denoise_npu_dir + "/insts/" + insts);
        return app;
    };

    npu.app_txt_input = load_app("MM2.xclbin", "dev_t5", "t5_input.txt");
    npu.app_img_input = std::make_unique<runtime_shapes::RowChunks>(
        load_app("MM3.xclbin", "img_mm_input", "img_input.txt"),
        size_t(image_H / 16) * (image_W / 16), 64, 3072);
    npu.app_final_fc = std::make_unique<runtime_shapes::RowChunks>(
        load_app("MM4_new.xclbin", "final_fc_new", "final_fc_new.txt"),
        size_t(image_H / 16) * (image_W / 16), 3072, 512);

    // Attention uses 4352 real tokens at 1024x1024: 256 text + 4096 image.
    // K/V stops there. The older 4608-token sequence let padding into the softmax.
    const size_t attn_tokens = 256 + size_t(image_H / 16) * (image_W / 16);
    npu.attn_kv_rows = 2 * ((attn_tokens + 127) / 128 * 128);
    const fs::path attention_npu_dir = fs::is_directory(fs::path(npu_files_path) / "attention_runtime_files")
        ? fs::path(npu_files_path) / "attention_runtime_files"
        : fs::path("build/attention_runtime_files");
    npu.app_attn_dit = std::make_unique<runtime_shapes::Attention24>(
        *npu.manager, attn_tokens, attn_tokens, npu.attn_kv_rows / 2, attention_npu_dir);

    const std::string xclbin_clip_vector = npu.denoise_npu_dir + "/xclbins/mv_clip.xclbin";
    npu_app_desc accel_desc_0_vec_clip, accel_desc_1_vec_clip;
    accel_desc_0_vec_clip.xclbin_name = xclbin_clip_vector;
    accel_desc_0_vec_clip.app_name = "vec_clip_first";
    accel_desc_1_vec_clip.xclbin_name = xclbin_clip_vector;
    accel_desc_1_vec_clip.app_name = "vec_clip_second";
    npu.app_0_vec_clip = npu.manager->create_app(accel_desc_0_vec_clip);
    npu.app_1_vec_clip = npu.manager->create_app(accel_desc_1_vec_clip);
    npu.app_0_vec_clip.instr_seq->from_file(npu.denoise_npu_dir + "/insts/mvb16_first_clip.txt");
    npu.app_1_vec_clip.instr_seq->from_file(npu.denoise_npu_dir + "/insts/mvb16_clip.txt");
    npu.seq_0_vec_clip = npu.app_0_vec_clip.instr_seq->dump().cast_to<float>();
    npu.seq_1_vec_clip = npu.app_1_vec_clip.instr_seq->dump().cast_to<float>();

    const std::string xclbin_num_vector = npu.denoise_npu_dir + "/xclbins/mvb16_num.xclbin";
    npu_app_desc accel_desc_0_vec_num, accel_desc_1_vec_num;
    accel_desc_0_vec_num.xclbin_name = xclbin_num_vector;
    accel_desc_0_vec_num.app_name = "vec_num_first";
    accel_desc_1_vec_num.xclbin_name = xclbin_num_vector;
    accel_desc_1_vec_num.app_name = "vec_num_second";
    npu.app_0_vec_num = npu.manager->create_app(accel_desc_0_vec_num);
    npu.app_1_vec_num = npu.manager->create_app(accel_desc_1_vec_num);
    npu.app_0_vec_num.instr_seq->from_file(npu.denoise_npu_dir + "/insts/mvb16_first_num.txt");
    npu.app_1_vec_num.instr_seq->from_file(npu.denoise_npu_dir + "/insts/mvb16_num.txt");
    npu.seq_0_vec_num = npu.app_0_vec_num.instr_seq->dump().cast_to<float>();
    npu.seq_1_vec_num = npu.app_1_vec_num.instr_seq->dump().cast_to<float>();

    npu.clip_mm = std::make_unique<ClipNk256Gemms>(*npu.manager, npu.text_npu_dir);
    // A later worker image runs T5 after other kernels, so T5 takes a fresh context per run.
    npu.t5_mm = std::make_unique<T5BfpGemms>(*npu.manager, npu.text_npu_dir, kT5DesignM128R2, options.keep_denoising);
    npu.mod_mm_9216 = std::make_unique<ModBfpGemm>(*npu.manager, 9216, npu.denoise_npu_dir, kT5DesignM128R2);
    npu.mod_mm_6144 = std::make_unique<ModBfpGemm>(*npu.manager, 6144, npu.denoise_npu_dir, kT5DesignM128R2);

    // Preload T5 and modulation weights only after every NPU app exists.
    // Starting the reads while ModBfpGemm apps were still being created changed the T5 output.
    npu.clip_mm->set_lora(lora);
    npu.t5_mm->set_lora(lora, 3);
    npu.mod_parts = flux_mod_parts(*npu.mod_mm_9216, *npu.mod_mm_6144,
                                   denoising_weights_path / "transformer_BFP",
                                   HostWeights::NUM_LAYERS, HostWeights::NUM_DIT);
    npu.mod_mm_9216->set_lora(lora, 3);
    npu.mod_mm_6144->set_lora(lora, 3);

    npu.load_text_weights();
    npu.clip_weights = std::make_unique<te::ClipTextWeights>(text_weights_path / "text_encoder");
    npu.clip_mm->use_bfp_weights(*npu.clip_weights, text_weights_path / "text_encoder_BFP");
    return npu;
}
