// The denoiser: predict the velocity with the transformer, then move the latent one step.
//
//   setup      GEMM programs, attention buffers, weights, one warm-up run
//   each step  1. image tokens to 3072 channels          MM3.xclbin
//              2. 19 double-stream blocks                mm_bias.xclbin, attention.xclbin
//              3. 38 single-stream blocks                mm_bias.xclbin, attention.xclbin
//              4. final layer: velocity                  MM4_new.xclbin
//              5. Euler update of the latent             CPU
//
// Normalization, modulation, RoPE, GELU and residuals run on the CPU while the NPU works.
// denoising_bfp.hpp wraps the block GEMM and denoising_fused.hpp has the CPU steps.
#include "pipeline.hpp"

#include "ops/apply_rope.hpp"
#include "denoiser/attn_bfp_pack.hpp"
#include "ops/copy_data.hpp"
#include "denoiser/denoising_bfp.hpp"
#include "denoiser/gelu.hpp"
#include "ops/layernorm.hpp"
#include "worker/lora_bfp_merge.hpp"
#include "denoiser/modulate.hpp"
#include "ops/pad_qk.hpp"
#include "denoiser/rms_norm.hpp"
#include "ops/silu.hpp"
#include "ops/utils.hpp"
#include "denoiser/denoising_fused.hpp"
#include "worker/preview.hpp"
#include "worker/vgf_live_preview.hpp"

#include <cstring>
#include <fstream>

namespace fs = std::filesystem;

void run_denoising(HostRun& run) {
    HostOptions& options = *run.options;
    HostNpu& npu = *run.npu;
    HostWeights& weights = *run.weights;
    ResidentResources& text_resources = *run.text_resources;
    ResidentResources& denoise_resources = *run.denoise_resources;

    std::string& my_prompt = options.prompt;
    int& num_steps = options.num_steps;
    int& image_H = options.image_H;
    int& image_W = options.image_W;
    const bool keep_denoising_weights = run.keep_denoising;
    const fs::path& denoising_weights_path = run.denoising_weights_path;
    lora_bfp::Lora* lora = run.lora;
    npu_manager& npu_instance = *npu.manager;
    const std::string& denoise_npu_dir = npu.denoise_npu_dir;
    const size_t attn_kv_rows = npu.attn_kv_rows;
    auto& app_img_input = *npu.app_img_input;
    auto& app_final_fc = *npu.app_final_fc;
    auto& app_attn_dit = *npu.app_attn_dit;
    auto& u16_w_img0 = weights.u16_w_img0;
    auto& u16_bias_img0 = weights.u16_bias_img0;
    auto& ln = weights.ln;
    auto& dn = weights.dn;
    auto& fn = weights.fn;
    constexpr int NUM_LAYERS = HostWeights::NUM_LAYERS;
    constexpr int NUM_DIT = HostWeights::NUM_DIT;
    auto& current_img = run.current_img;
    double& denoise_wall_ms = run.denoise_wall_ms;
    auto& text_cleanup = run.text_cleanup;

    auto& p = text_resources.get<PreparedText>("prepared", [] { return std::make_shared<PreparedText>(); });
    auto& txt_result_buffers = text_resources.get<std::array<buffer<dtype_in>, 20>>("txt_result_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 20>>();
    });
    auto& img_result_buffers = text_resources.get<std::array<buffer<dtype_in>, 2>>("img_result_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 2>>();
    });
    auto& all_img_result_buffers = text_resources.get<std::array<buffer<dtype_in>, 2>>("all_img_result_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 2>>();
    });
    auto& mm_dit_buffers = text_resources.get<std::vector<bo_mmdit_buffer_struct>>("mm_dit_buffers", [&] {
        return std::make_shared<std::vector<bo_mmdit_buffer_struct>>(NUM_LAYERS);
    });
    auto& dit_buffers = text_resources.get<std::vector<bo_dit_buffer_struct>>("dit_buffers", [&] {
        return std::make_shared<std::vector<bo_dit_buffer_struct>>(NUM_DIT);
    });
    auto& final_modulations = text_resources.get<std::array<buffer<dtype_out>, 4>>("final_modulations", [] {
        return std::make_shared<std::array<buffer<dtype_out>, 4>>();
    });
    const size_t image_tokens = size_t(image_H / 16) * (image_W / 16);
    const int L_all = 256 + int(image_tokens);
    auto& pos_c_all = text_resources.get<buffer<float>>("pos_c_all", [&] { return std::make_shared<buffer<float>>(L_all * 128); });
    auto& pos_s_all = text_resources.get<buffer<float>>("pos_s_all", [&] { return std::make_shared<buffer<float>>(L_all * 128); });

    // The GEMM reads packed BFP16 A and B and returns row-major BF16 C with the bias added.
    // GELU, RMSNorm, LayerNorm, modulation, RoPE and residuals remain CPU operations
    // (denoising_fused.hpp): each writes straight into the packed A of the GEMM that reads it,
    // or straight into packed BFP attention Q/KV BOs. Each GEMM input
    // is packed and synced once for all of its projections.
    // 1024x1024: 64x64 = 4096 image tokens, so the image GEMMs (M=4096), the x_embedder / final
    // projection BOs and the 4352 attention query slots are all filled with real tokens.
    const size_t IMG_ROWS=size_t(image_H/16)*(image_W/16),TXT_ROWS=256,ALL_ROWS=IMG_ROWS+TXT_ROWS;
    const size_t IMG_M=(IMG_ROWS+511)/512*512,ALL_M=(ALL_ROWS+511)/512*512;
    constexpr size_t HIDDEN = 3072, FF = 4 * HIDDEN;
    const auto denoising_setup_start = time_utils::now();
    // Per-operation runtime for each block/step, plus the cumulative summary.
    OpProfile den_prof;
    auto time_cpu = [&](const std::string& name, auto&& op) { den_prof.time(OpKind::CPU, name, op); };
    auto time_npu = [&](const std::string& name, auto&& op) { den_prof.time(OpKind::NPU, name, op); };
    auto time_sync = [&](const std::string& name, auto&& op) { den_prof.time(OpKind::SYNC, name, op); };
    auto time_io = [&](const std::string& name, auto&& op) { den_prof.time(OpKind::IO, name, op); };

    // ---------- Setup: one GEMM object per layer shape ----------
    const fs::path bfp_weights = denoising_weights_path / "transformer_BFP";
    auto& img_mm = denoise_resources.get<DenoisingBfpGemm>("img_mm", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, IMG_M, HIDDEN, HIDDEN, denoise_npu_dir, /*double_buffer_output=*/true);
    });
    auto& txt_mm = denoise_resources.get<DenoisingBfpGemm>("txt_mm", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, 512, HIDDEN, HIDDEN, denoise_npu_dir, /*double_buffer_output=*/true);
    });
    const size_t IMG_HALF = IMG_M;
    auto& img_up = denoise_resources.get<DenoisingBfpGemm>("img_up", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, IMG_HALF, HIDDEN, FF, denoise_npu_dir, false, /*banks=*/1);
    });
    auto& txt_up = denoise_resources.get<DenoisingBfpGemm>("txt_up", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, 512, HIDDEN, FF, denoise_npu_dir);
    });
    auto& img_down = denoise_resources.get<DenoisingBfpGemm>("img_down", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, IMG_HALF, FF, HIDDEN, denoise_npu_dir, false, /*banks=*/1);
    });
    auto& txt_down = denoise_resources.get<DenoisingBfpGemm>("txt_down", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, 512, FF, HIDDEN, denoise_npu_dir);
    });
    auto& dit_mm = denoise_resources.get<DenoisingBfpGemm>("dit_mm", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, ALL_M, HIDDEN, HIDDEN, denoise_npu_dir, /*double_buffer_output=*/true);
    });
    auto& dit_up = denoise_resources.get<DenoisingBfpGemm>("dit_up", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, ALL_M, HIDDEN, FF, denoise_npu_dir);
    });
    auto& dit_down = denoise_resources.get<DenoisingBfpGemm>("dit_down", [&] {
        return std::make_shared<DenoisingBfpGemm>(npu_instance, ALL_M, 5 * HIDDEN, HIDDEN, denoise_npu_dir);
    });
    // MLP GELU: CPU gelu+pack by default. SCHNELL_NPU_GELU=1 fuses it into the up projections on the NPU
    // (act RTP, aie::tanh) and the CPU only packs - experimental: latent step 1 cos ~0.9868 vs 0.9934939 with
    // the CPU GELU (aie::tanh is the error source), and no wall-time gain (the CPU GELU is already hidden).
    const bool npu_gelu = std::getenv("SCHNELL_NPU_GELU") != nullptr;
    for (auto* up : {&img_up, &txt_up, &dit_up}) up->set_act(npu_gelu ? MmAct::GELU : MmAct::None);
    img_mm.profile_into(den_prof, "img_mm");
    txt_mm.profile_into(den_prof, "txt_mm");
    img_up.profile_into(den_prof, "img mlp0");
    txt_up.profile_into(den_prof, "txt mlp0");
    img_down.profile_into(den_prof, "img mlp1");
    txt_down.profile_into(den_prof, "txt mlp1");
    dit_mm.profile_into(den_prof, "dit_mm");
    dit_up.profile_into(den_prof, "dit mlp0");
    dit_down.profile_into(den_prof, "dit concat projection");
    auto weight = [&](const std::string& stem) { return bfp_weights / (stem + "_weight_BFP.bin"); };
    for (auto* mm : {&img_mm, &txt_mm, &img_up, &txt_up, &img_down, &txt_down, &dit_mm, &dit_up, &dit_down})
        mm->set_lora(lora);

    auto& A_img = denoise_resources.get<decltype(app_img_input.create_bo_buffer<dtype_in>(IMG_ROWS * 64, 3))>("A_img", [&] {
        return std::make_shared<decltype(app_img_input.create_bo_buffer<dtype_in>(IMG_ROWS * 64, 3))>(app_img_input.create_bo_buffer<dtype_in>(IMG_ROWS * 64, 3));
    });
    auto& B_img = denoise_resources.get<decltype(app_img_input.create_bo_buffer<dtype_in>(64 * HIDDEN, 4))>("B_img", [&] {
        return std::make_shared<decltype(app_img_input.create_bo_buffer<dtype_in>(64 * HIDDEN, 4))>(app_img_input.create_bo_buffer<dtype_in>(64 * HIDDEN, 4));
    });
    auto& C_img = denoise_resources.get<decltype(app_img_input.create_bo_buffer<dtype_out>(IMG_ROWS * HIDDEN, 5))>("C_img", [&] {
        return std::make_shared<decltype(app_img_input.create_bo_buffer<dtype_out>(IMG_ROWS * HIDDEN, 5))>(app_img_input.create_bo_buffer<dtype_out>(IMG_ROWS * HIDDEN, 5));
    });
    copy_u16_to_bf16_avx512(u16_w_img0.data(), B_img.data(), B_img.size());
    B_img.sync_to_device();
    auto& img_bias = denoise_resources.get<buffer<dtype_out>>("img_bias", [&] { return std::make_shared<buffer<dtype_out>>(HIDDEN); });
    copy_u16_to_bf16_avx512(u16_bias_img0.data(), img_bias.data(), HIDDEN);

    auto& A_final = denoise_resources.get<decltype(app_final_fc.create_bo_buffer<dtype_in>(IMG_ROWS * HIDDEN, 3))>("A_final", [&] {
        return std::make_shared<decltype(app_final_fc.create_bo_buffer<dtype_in>(IMG_ROWS * HIDDEN, 3))>(app_final_fc.create_bo_buffer<dtype_in>(IMG_ROWS * HIDDEN, 3));
    });
    auto& B_final = denoise_resources.get<decltype(app_final_fc.create_bo_buffer<dtype_in>(HIDDEN * 512, 4))>("B_final", [&] {
        return std::make_shared<decltype(app_final_fc.create_bo_buffer<dtype_in>(HIDDEN * 512, 4))>(app_final_fc.create_bo_buffer<dtype_in>(HIDDEN * 512, 4));
    });
    auto& C_final = denoise_resources.get<decltype(app_final_fc.create_bo_buffer<dtype_out>(IMG_ROWS * 512, 5))>("C_final", [&] {
        return std::make_shared<decltype(app_final_fc.create_bo_buffer<dtype_out>(IMG_ROWS * 512, 5))>(app_final_fc.create_bo_buffer<dtype_out>(IMG_ROWS * 512, 5));
    });
    std::memset(B_final.data(), 0, B_final.size() * sizeof(dtype_in));
    copy_into_B_u16_to_bf16(fn[0].u16_B_img2.data(), B_final.data(), HIDDEN, 64, 512, false);
    B_final.sync_to_device();

    // Flux2 BFP all-attn (atten_fv_bfp_opt): 144 Q tiles x 32 = 4608 Q rows, 72 KV tiles x 128 =
    // 9216 interleaved K/V rows. Schnell only fills the first 4352 tokens; the extra 256 stay zero.
    // Q keeps the kernel's 96 x 48 = 4608 rows (the 256 padding rows' outputs are never read); K/V holds
    // exactly the 4352 real tokens (npu_programs.cpp attn_kv_rows), so nothing needs masking.
    const size_t ATTN_Q_ROWS=(ALL_ROWS+1535)/1536*1536,ATTN_KV_ROWS=attn_kv_rows;
    const size_t ATTN_Q_ELEMS = ATTN_Q_ROWS * HIDDEN, ATTN_KV_ELEMS = ATTN_KV_ROWS * HIDDEN;
    auto& q_attn_bfp = denoise_resources.get<decltype(app_attn_dit.create_bo_buffer<uint8_t>(ATTN_Q_ELEMS / 8 * 9, 3))>("q_attn_bfp", [&] {
        return std::make_shared<decltype(app_attn_dit.create_bo_buffer<uint8_t>(ATTN_Q_ELEMS / 8 * 9, 3))>(app_attn_dit.create_bo_buffer<uint8_t>(ATTN_Q_ELEMS / 8 * 9, 3));
    });
    auto& kv_attn_bfp = denoise_resources.get<decltype(app_attn_dit.create_bo_buffer<uint8_t>(ATTN_KV_ELEMS / 8 * 9, 4))>("kv_attn_bfp", [&] {
        return std::make_shared<decltype(app_attn_dit.create_bo_buffer<uint8_t>(ATTN_KV_ELEMS / 8 * 9, 4))>(app_attn_dit.create_bo_buffer<uint8_t>(ATTN_KV_ELEMS / 8 * 9, 4));
    });
    auto& out_attn = denoise_resources.get<decltype(app_attn_dit.create_bo_buffer<dtype_out>(ATTN_Q_ELEMS, 5))>("out_attn", [&] {
        return std::make_shared<decltype(app_attn_dit.create_bo_buffer<dtype_out>(ATTN_Q_ELEMS, 5))>(app_attn_dit.create_bo_buffer<dtype_out>(ATTN_Q_ELEMS, 5));
    });
    // Zero BFP blocks represent zero; padded Q rows stay untouched for all steps.
    std::memset(q_attn_bfp.data(), 0, q_attn_bfp.size());
    std::memset(kv_attn_bfp.data(), 0, kv_attn_bfp.size());
    auto& norm = denoise_resources.get<buffer<dtype_out>>("norm", [&] { return std::make_shared<buffer<dtype_out>>(IMG_ROWS * HIDDEN); });  // final layer only
    current_img = buffer<dtype_out>(IMG_ROWS * 64);  // kept in HostRun: the VAE decoder reads it
    auto& velocity = denoise_resources.get<buffer<dtype_out>>("velocity", [&] { return std::make_shared<buffer<dtype_out>>(IMG_ROWS * 64); });
    std::memcpy(current_img.data(), p.img.data(), current_img.size() * sizeof(dtype_out));
    // First touch of these would otherwise fault 25 MB of fresh pages inside step 0.
    std::memset(norm.data(), 0, norm.size() * sizeof(dtype_out));
    std::memset(velocity.data(), 0, velocity.size() * sizeof(dtype_out));

    // One NPU B buffer per projection, loaded and synced once. ~9.5 GB / 418 BOs; T5 is
    // already unmapped. Timed separately so it is not part of the denoising wall.
    OpProfile weight_io_prof;
    size_t weight_bytes = 0, weight_ok = 0, weight_attempted = 0;
    auto preload = [&](DenoisingBfpGemm& mm, const std::string& stem) {
        ++weight_attempted;
        if (const size_t n = mm.preload_weight(weight(stem), &weight_io_prof)) {
            weight_bytes += n;
            ++weight_ok;
        }
    };
    for (int layer = 0; layer < NUM_LAYERS; ++layer) {
        const auto prefix = "transformer_blocks_" + std::to_string(layer);
        preload(img_mm, prefix + "_attn_to_q");
        preload(img_mm, prefix + "_attn_to_k");
        preload(img_mm, prefix + "_attn_to_v");
        preload(img_mm, prefix + "_attn_to_out_0");
        preload(txt_mm, prefix + "_attn_add_q_proj");
        preload(txt_mm, prefix + "_attn_add_k_proj");
        preload(txt_mm, prefix + "_attn_add_v_proj");
        preload(txt_mm, prefix + "_attn_to_add_out");
        preload(img_up, prefix + "_ff_net_0_proj");
        preload(txt_up, prefix + "_ff_context_net_0_proj");
        preload(img_down, prefix + "_ff_net_2");
        preload(txt_down, prefix + "_ff_context_net_2");
    }
    for (int layer = 0; layer < NUM_DIT; ++layer) {
        const auto prefix = "single_transformer_blocks_" + std::to_string(layer);
        preload(dit_mm, prefix + "_attn_to_q");
        preload(dit_mm, prefix + "_attn_to_k");
        preload(dit_mm, prefix + "_attn_to_v");
        preload(dit_up, prefix + "_proj_mlp");
        preload(dit_down, prefix + "_proj_out");
    }
    if (keep_denoising_weights) {
        for (auto* mm : {&img_mm, &txt_mm, &img_up, &txt_up, &img_down, &txt_down, &dit_mm, &dit_up, &dit_down})
            mm->require_resident_weights();
    }
    if (lora) std::cout << lora->applied_summary() << "\n";
    const double weight_read_ms = weight_io_prof.total(OpKind::IO);
    const double weight_sync_ms = weight_io_prof.total(OpKind::SYNC);
    if (text_cleanup.joinable()) text_cleanup.join();  // freeing the text stage's resident BOs overlapped the weight preload above
    const double denoising_setup_ms = time_utils::duration_us(denoising_setup_start, time_utils::now()).first / 1000;

    // Q/K normalize, rotate and pack while the next projection runs. V is packed
    // under an independent GEMM where possible. No full BF16 attention tensors.
    auto project_qkv = [&](DenoisingBfpGemm& mm, const std::string& tag, size_t rows, size_t t0,
                           const std::string& q_stem, const std::vector<uint16_t>& q_bias,
                           const std::string& k_stem, const std::vector<uint16_t>& k_bias,
                           const std::string& v_stem, const std::vector<uint16_t>& v_bias,
                           const std::vector<uint16_t>& q_gamma, const std::vector<uint16_t>& k_gamma,
                           bool pack_v = true, const std::function<void()>& extra_q = {}) {
        const std::string cpu = tag == "dit" ? "" : tag + " ";
        mm.profile_into(den_prof, tag + " q");
        mm.run(rows, weight(q_stem), q_bias, [&] { if (extra_q) extra_q(); });
        const dtype_out* q_out = mm.output();
        mm.profile_into(den_prof, tag + " k");
        mm.run(rows, weight(k_stem), k_bias, [&] {
            time_cpu(cpu + "q rmsnorm+rope+pack", [&] {
                rmsnorm_rope_pack_attention(q_out, rows, t0, q_gamma.data(), pos_c_all.data(), pos_s_all.data(),
                                             q_attn_bfp.data(), false, ATTN_Q_ROWS);
            });
        });
        const dtype_out* k_out = mm.output();
        mm.profile_into(den_prof, tag + " v");
        mm.run(rows, weight(v_stem), v_bias, [&] {
            time_cpu(cpu + "k rmsnorm+rope+pack", [&] {
                rmsnorm_rope_pack_attention(k_out, rows, t0, k_gamma.data(), pos_c_all.data(), pos_s_all.data(),
                                             kv_attn_bfp.data(), true, ATTN_KV_ROWS/2);
            });
        });
        if (pack_v)
            time_cpu(cpu + "v pack", [&] {
                pack_v_into_attention(mm.output(), rows, t0, kv_attn_bfp.data(), ATTN_KV_ROWS/2);
            });
    };
    auto sync_attention_inputs = [&] {
        time_sync("attention q/kv sync_to_device", [&] {
            q_attn_bfp.sync_to_device();
            kv_attn_bfp.sync_to_device();
        });
    };
    // NPU time in the profile is submission + exposed wait: CPU work handed in as cpu_work is not counted.
    // The MMDiT label has no cpu_work, so it is the full call; the DiT one hides GELU+pack.
    auto attention = [&](const std::string& label, auto&& cpu_work) {
        run_denoising_npu(app_attn_dit.create_run(q_attn_bfp, kv_attn_bfp, out_attn), &den_prof,
                          label, std::forward<decltype(cpu_work)>(cpu_work));
        time_sync("attention out sync_from_device", [&] { out_attn.sync_from_device(); });
    };
    // MMDiT attention output of one stream, packed into that stream's GEMM input.
    auto pack_attn_output = [&](bool image) {
        const size_t rows = image ? IMG_ROWS : TXT_ROWS, t0 = image ? TXT_ROWS : 0;
        auto& mm = image ? img_mm : txt_mm;
        time_cpu(std::string(image ? "img" : "txt") + " attn output pack", [&] {
            pack_bf16_rows_bfp16(out_attn.data() + t0 * HIDDEN, rows, HIDDEN, mm.input_bfp(), HIDDEN);
        });
    };
    auto timestep = [&](size_t s) { return 1.0f - float(s) / float(num_steps); };  // 1 -> 0, no shift

    // ---------- Setup: warm-up ----------
    // The first submission to each xclbin pays a one-off load/context cost: measured 141.6 ms for
    // app_img_input against 3.7 ms steady state. Spend it here, outside the denoising wall, on zeroed
    // A buffers (which also pre-faults those BO pages). C_img / C_final are fully overwritten by step 0.
    const auto warmup_start = time_utils::now();
    std::memset(A_img.data(), 0, A_img.size() * sizeof(dtype_in));
    std::memset(A_final.data(), 0, A_final.size() * sizeof(dtype_in));
    A_img.sync_to_device();
    A_final.sync_to_device();
    app_img_input(A_img, B_img, C_img);
    app_final_fc(A_final, B_final, C_final);
    const double warmup_ms = time_utils::duration_us(warmup_start, time_utils::now()).first / 1000;

    const auto denoising_start = time_utils::now();
    vgf_preview::seconds() = 0;
    const size_t steps_to_run = size_t(num_steps);
    for (size_t step = 0; step < steps_to_run; ++step) {
        // ---------- 1. Image tokens to 3072 channels ----------
        // current_img covers all of A_img (both are IMG_ROWS x 64), so there is nothing to clear.
        time_cpu("x_embedder A fill", [&] {
            std::memcpy(A_img.data(), current_img.data(), current_img.size() * sizeof(dtype_in));
        });
        time_sync("x_embedder A sync_to_device", [&] { A_img.sync_to_device(); });
        time_npu("x_embedder img_in", [&] { app_img_input(A_img, B_img, C_img); });
        time_sync("x_embedder C sync_from_device", [&] { C_img.sync_from_device(); });
        time_cpu("x_embedder bias add", [&] {
            add_bias_rows_bf16_avx512(C_img.data(), img_bias.data(), img_result_buffers[0].data(), IMG_ROWS, HIDDEN);
        });

        // ---------- 2. 19 double-stream blocks: separate text and image layers, joint attention ----------
        // Set when a block's fused gate + residual already packed the next block's attention input.
        bool img_input_packed = false, dit_input_packed = false;
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            const auto prefix = "transformer_blocks_" + std::to_string(layer);
            auto& w = ln[layer];
            // Q, K and V of both streams. Image first: pack its V output during text Q. Both streams write
            // disjoint packed token blocks, preserving CPU/NPU overlap.
            for (int stream = 0; stream < 2; ++stream) {
                const bool image = stream == 0;
                const std::string tag = image ? "img" : "txt";
                const size_t rows = image ? IMG_ROWS : TXT_ROWS;
                const size_t t0 = image ? TXT_ROWS : 0;
                auto& state = image ? img_result_buffers[layer % 2] : txt_result_buffers[layer];
                const auto* md = mm_dit_buffers[layer].C_out[step + (image ? 4 : 0)].data();
                auto& mm = image ? img_mm : txt_mm;
                if (!(image && img_input_packed))
                    time_cpu(tag + " attn layernorm+modulation+pack", [&] {
                        layernorm_modulate_pack_bfp16(state.data(), rows, HIDDEN, md + HIDDEN, md, mm.input_bfp());
                    });
                if (image) img_input_packed = false;
                mm.input_ready(rows);
                project_qkv(mm, tag, rows, t0,
                            prefix + (image ? "_attn_to_q" : "_attn_add_q_proj"), image ? w.u16_fbias_img_q : w.u16_fbias_txt_q,
                            prefix + (image ? "_attn_to_k" : "_attn_add_k_proj"), image ? w.u16_fbias_img_k : w.u16_fbias_txt_k,
                            prefix + (image ? "_attn_to_v" : "_attn_add_v_proj"), image ? w.u16_fbias_img_v : w.u16_fbias_txt_v,
                            image ? w.u16_scale_q : w.u16_scale_q_txt, image ? w.u16_scale_k : w.u16_scale_k_txt,
                            /*pack_v=*/!image,
                            image ? std::function<void()>{} : [&] {
                                time_cpu("img v pack", [&] {
                                    pack_v_into_attention(img_mm.output(), IMG_ROWS, TXT_ROWS, kv_attn_bfp.data(), ATTN_KV_ROWS/2);
                                });
                            });
            }
            sync_attention_inputs();
            attention("attention 24 heads (MMDiT, no overlap)", [] {});
            // Attention output and MLP. The text and image chains from the attention output through the MLP are entirely
            // independent, so run them staggered rather than one stream fully after the other: each
            // GEMM carries the other stream's (or the other image half's) next CPU step as cpu_work.
            // Every input_ready stays outside a run window, and every cpu_work touches only buffers the
            // in-flight run does not own.
            {
                const auto* md_txt = mm_dit_buffers[layer].C_out[step].data();
                const auto* md_img = mm_dit_buffers[layer].C_out[step + 4].data();
                auto txt_attn_gate = [&] {
                    time_cpu("txt attn gate + residual", [&] {
                        apply_add_gate_avx512<dtype_out>(txt_mm.output(), md_txt + 2 * HIDDEN,
                                                         txt_result_buffers[layer].data(),
                                                         txt_result_buffers[layer + 1].data(), TXT_ROWS, HIDDEN);
                    });
                };
                auto txt_mlp_ln_pack = [&] {
                    time_cpu("txt mlp layernorm+modulation+pack", [&] {
                        layernorm_modulate_pack_bfp16(txt_result_buffers[layer + 1].data(), TXT_ROWS, HIDDEN,
                                                      md_txt + 4 * HIDDEN, md_txt + 3 * HIDDEN, txt_up.input_bfp());
                    });
                };
                auto txt_gelu_pack = [&] {
                    if (npu_gelu)
                        time_cpu("txt pack (GELU on NPU)", [&] {
                            pack_bf16_rows_bfp16(txt_up.output(), TXT_ROWS, FF, txt_down.input_bfp(), FF, 0);
                        });
                    else
                        time_cpu("txt gelu+pack", [&] {
                            gelu_pack_bfp16(txt_up.output(), TXT_ROWS, FF, txt_down.input_bfp(), FF);
                        });
                };
                auto txt_mlp_gate = [&] {
                    // In place: the gate helper loads each 16-lane chunk before storing it.
                    time_cpu("txt mlp gate + residual", [&] {
                        auto& next = txt_result_buffers[layer + 1];
                        apply_add_gate_avx512<dtype_out>(txt_down.output(), md_txt + 5 * HIDDEN, next.data(),
                                                         next.data(), TXT_ROWS, HIDDEN);
                    });
                };

                pack_attn_output(false);
                txt_mm.input_ready(TXT_ROWS);
                txt_mm.profile_into(den_prof, "txt attn output");
                txt_mm.run(TXT_ROWS, weight(prefix + "_attn_to_add_out"), w.u16_bias_txt2,
                           [&] { pack_attn_output(true); });

                img_mm.input_ready(IMG_ROWS);
                img_mm.profile_into(den_prof, "img attn output");
                img_mm.run(IMG_ROWS, weight(prefix + "_attn_to_out_0"), w.u16_bias_img2,
                           [&] { txt_attn_gate(); txt_mlp_ln_pack(); });

                txt_up.input_ready(TXT_ROWS);
                txt_up.run(TXT_ROWS, weight(prefix + "_ff_context_net_0_proj"), w.u16_txt_mlp0_bias);
                txt_gelu_pack();
                auto* next = img_result_buffers[(layer + 1) % 2].data();
                gate_residual_layernorm_modulate_pack_bfp16(img_mm.output(), md_img + 2 * HIDDEN,
                    img_result_buffers[layer % 2].data(), next, IMG_ROWS, HIDDEN, md_img + 4 * HIDDEN, md_img + 3 * HIDDEN,
                    img_up.input_bfp());
                img_up.input_ready(IMG_ROWS);
                img_up.run(IMG_ROWS, weight(prefix + "_ff_net_0_proj"), w.u16_img_mlp0_bias);
                if (npu_gelu) pack_bf16_rows_bfp16(img_up.output(), IMG_ROWS, FF, img_down.input_bfp(), FF, 0);
                else gelu_pack_bfp16(img_up.output(), IMG_ROWS, FF, img_down.input_bfp(), FF);
                img_down.input_ready(IMG_ROWS);
                img_down.run(IMG_ROWS, weight(prefix + "_ff_net_2"), w.u16_img_mlp1_bias);
                txt_down.input_ready(TXT_ROWS);
                txt_down.run(TXT_ROWS, weight(prefix + "_ff_context_net_2"), w.u16_txt_mlp1_bias);
                txt_mlp_gate();
                apply_add_gate_avx512<dtype_out>(img_down.output(), md_img + 5 * HIDDEN, next, next, IMG_ROWS, HIDDEN);
                img_input_packed = false;

            }
        }
        // ---------- 3. 38 single-stream blocks: text and image tokens in one sequence ----------
        time_cpu("concat txt+img", [&] {
            concat_2d_bf16(txt_result_buffers[NUM_LAYERS], img_result_buffers[NUM_LAYERS % 2],
                           all_img_result_buffers[0], TXT_ROWS, IMG_ROWS, HIDDEN);
        });
        for (int layer = 0; layer < NUM_DIT; ++layer) {
            const auto prefix = "single_transformer_blocks_" + std::to_string(layer);
            auto& w = dn[layer];
            const auto* md = dit_buffers[layer].C_out_dit[step].data();
            // Q/K/V and the MLP-up projection read the same modulated input: pack it into both GEMMs once.
            if (!dit_input_packed)  // else the previous block's fused gate + residual packed it
                time_cpu("layernorm+modulation+pack", [&] {
                    layernorm_modulate_pack_bfp16(all_img_result_buffers[layer % 2].data(), ALL_ROWS, HIDDEN, md + HIDDEN,
                                                  md, dit_mm.input_bfp(), dit_up.input_bfp());
                });
            dit_input_packed = false;
            dit_mm.input_ready(ALL_ROWS);
            dit_up.input_ready(ALL_ROWS);
            project_qkv(dit_mm, "dit", ALL_ROWS, 0,
                        prefix + "_attn_to_q", w.u16_fbias_img_q, prefix + "_attn_to_k", w.u16_fbias_img_k,
                        prefix + "_attn_to_v", w.u16_fbias_img_v, w.u16_scale_q, w.u16_scale_k, /*pack_v=*/false);
            // The MLP and attention branches share only their read-only input.
            // Pack V and sync attention inputs while MLP-up runs; then pack GELU
            // into dit_down's A while attention writes its separate output BO.
            dit_up.profile_into(den_prof, "dit mlp0");
            dit_up.run(ALL_ROWS, weight(prefix + "_proj_mlp"), w.u16_bias_img2, [&] {
                time_cpu("v pack", [&] {
                    pack_v_into_attention(dit_mm.output(), ALL_ROWS, 0, kv_attn_bfp.data(), ATTN_KV_ROWS/2);
                });
                sync_attention_inputs();
            });
            attention("attention 24 heads (DiT, GELU+pack overlapped)", [&] {
                if (npu_gelu)
                    time_cpu("pack (GELU on NPU)", [&] {
                        pack_bf16_rows_bfp16(dit_up.output(), ALL_ROWS, FF, dit_down.input_bfp(), 5 * HIDDEN, HIDDEN);
                    });
                else
                    time_cpu("gelu+pack", [&] {
                        gelu_pack_bfp16(dit_up.output(), ALL_ROWS, FF, dit_down.input_bfp(), 5 * HIDDEN, HIDDEN);
                    });
            });
            // The output projection reads [attention | GELU(mlp)]; both halves are packed in place.
            time_cpu("attention output pack", [&] {
                pack_bf16_rows_bfp16(out_attn.data(), ALL_ROWS, HIDDEN, dit_down.input_bfp(), 5 * HIDDEN, 0);
            });
            dit_down.input_ready(ALL_ROWS);
            dit_down.profile_into(den_prof, "dit concat projection");
            dit_down.run(ALL_ROWS, weight(prefix + "_proj_out"), w.u16_bias_concat);
            if (layer + 1 < NUM_DIT) {
                // Fused with the next block's layernorm + modulation + pack (its GEMM inputs are idle now).
                const auto* md_next = dit_buffers[layer + 1].C_out_dit[step].data();
                time_cpu("gate + residual + next layernorm+modulation+pack", [&] {
                    gate_residual_layernorm_modulate_pack_bfp16(
                        dit_down.output(), md + 2 * HIDDEN, all_img_result_buffers[layer % 2].data(),
                        all_img_result_buffers[(layer + 1) % 2].data(), ALL_ROWS, HIDDEN, md_next + HIDDEN, md_next,
                        dit_mm.input_bfp(), dit_up.input_bfp());
                });
                dit_input_packed = true;
            } else {
                time_cpu("gate + residual", [&] {
                    apply_add_gate_avx512<dtype_out>(dit_down.output(), md + 2 * HIDDEN,
                        all_img_result_buffers[layer % 2].data(), all_img_result_buffers[(layer + 1) % 2].data(), ALL_ROWS, HIDDEN);
                });
            }
        }
        // ---------- 4. Final layer: predict the velocity ----------
        buffer<dtype_out> final_img(all_img_result_buffers[NUM_DIT % 2].data() + TXT_ROWS * HIDDEN, IMG_ROWS * HIDDEN);
        time_cpu("layernorm", [&] { layernorm_bf16_avx512_noaffine(final_img, norm, IMG_ROWS, HIDDEN, 1e-6); });
        const auto* md = final_modulations[step].data(); // norm_out linear stores [scale, shift]
        // scale_shift writes all IMG_ROWS x HIDDEN elements of A_final, so there is nothing to clear.
        time_cpu("final A fill (scale+shift)", [&] {
            scale_shift_bf16_avx512(norm.data(), A_final.data(), md, md + HIDDEN, IMG_ROWS);
        });
        time_sync("final A sync_to_device", [&] { A_final.sync_to_device(); });
        time_npu("final_layer proj_out", [&] { app_final_fc(A_final, B_final, C_final); });
        time_sync("final C sync_from_device", [&] { C_final.sync_from_device(); });
        time_cpu("final bias add", [&] {
            add_bias_final_bf16_avx512(C_final.data(), reinterpret_cast<const dtype_out*>(fn[0].u16_bias_img2.data()),
                                       velocity.data(), IMG_ROWS, 512);
        });
        // ---------- 5. Euler update ----------
        time_cpu("euler update", [&] {
            buffer<dtype_out> updated(IMG_ROWS * 64);
            bf16_axpy_into(updated, current_img, velocity, timestep(step + 1), timestep(step));
            current_img = std::move(updated);
        });
        // Live preview (off unless requested): x0 = x_next - t_next * v.
        // Stop button (kept worker): step_done returns true when a stop was asked; the loop ends after this step.
        const bool stop = model_preview::step_done(int(step) + 1, int(steps_to_run), reinterpret_cast<const uint16_t*>(current_img.data()),
                                 reinterpret_cast<const uint16_t*>(velocity.data()), timestep(step + 1),
                                 image_H / 16, image_W / 16);
        const double elapsed_ms = time_utils::duration_us(denoising_start, time_utils::now()).first / 1000.0
                                - den_prof.total(OpKind::IO);
        print_progress_bar("Denoising", int(step), int(steps_to_run),
                           std::chrono::duration<double>(elapsed_ms / 1000.0));
        if (stop) break;
    }
    const double denoising_ms = time_utils::duration_us(denoising_start, time_utils::now()).first / 1000;
    const double denoise_io_ms = den_prof.total(OpKind::IO);
    denoise_wall_ms = denoising_ms - denoise_io_ms - vgf_preview::seconds() * 1000.0;
    std::cout << std::endl;

}
