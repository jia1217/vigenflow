// The text encoder: everything the denoiser needs that does not change with the latent.
//
//   1. tokenize the prompt, draw the starting noise       CPU
//   2. CLIP-L -> pooled vector                            mm_nk256.xclbin
//   3. MLPs of the pooled vector and the timesteps        mv_clip.xclbin, mvb16_num.xclbin
//   4. T5-XXL -> 256 text tokens                          mm_bias_m128r2.xclbin
//   5. modulation: shift, scale and gate of every block   mm_bias_m128r2.xclbin
//   6. text tokens to 3072 channels                       MM2.xclbin
//   7. rotary position tables                             CPU
//
// Attention, normalization and activations of both encoders run on the CPU (t5_clip_lib.hpp).
#include "pipeline.hpp"

#include "ops/apply_rope.hpp"
#include "ops/copy_data.hpp"
#include "runtime/debug_utils.hpp"
#include "text_encoder/mod_bfp_gemm.hpp"
#include "text_encoder/packet_vector.hpp"
#include "ops/pad_qk.hpp"
#include "text_encoder/rope.hpp"
#include "ops/silu.hpp"
#include "text_encoder/time_embedding.hpp"
#include "ops/utils.hpp"

#include <cstring>
#include <fstream>
#include <random>

namespace fs = std::filesystem;

void run_text_encoder(HostRun& run) {
    const auto stage_start = time_utils::now();
    HostOptions& options = *run.options;
    HostNpu& npu = *run.npu;
    HostWeights& weights = *run.weights;
    ResidentResources& text_resources = *run.text_resources;

    std::string& my_prompt = options.prompt;
    std::string& noise_path = options.noise_path;
    int& seed = options.seed;
    int& num_steps = options.num_steps;
    int& image_H = options.image_H;
    int& image_W = options.image_W;
    const bool reuse_text = run.reuse_text;
    const fs::path& text_weights_path = run.text_weights_path;
    const fs::path& denoising_weights_path = run.denoising_weights_path;
    auto& t5_tokenizer = run.tokenizers.t5;
    auto& clip_tokenizer = run.tokenizers.clip;
    auto& t5_weights = npu.t5_weights;
    auto& clip_weights = npu.clip_weights;
    auto& clip_mm = *npu.clip_mm;
    auto& t5_mm = *npu.t5_mm;
    auto& mod_mm_9216 = *npu.mod_mm_9216;
    auto& mod_mm_6144 = *npu.mod_mm_6144;
    npu_app& app_txt_input = npu.app_txt_input;
    npu_app& app_0_vec_clip = npu.app_0_vec_clip;
    npu_app& app_1_vec_clip = npu.app_1_vec_clip;
    npu_app& app_0_vec_num = npu.app_0_vec_num;
    npu_app& app_1_vec_num = npu.app_1_vec_num;
    auto& u16_w_clip_vector = weights.u16_w_clip_vector;
    auto& u16_w2_clip_vector = weights.u16_w2_clip_vector;
    auto& u16_bias_clip_vector = weights.u16_bias_clip_vector;
    auto& u16_bias2_clip_vector = weights.u16_bias2_clip_vector;
    auto& u16_w_num_vector = weights.u16_w_num_vector;
    auto& u16_w2_num_vector = weights.u16_w2_num_vector;
    auto& u16_bias_num_vector = weights.u16_bias_num_vector;
    auto& u16_bias2_num_vector = weights.u16_bias2_num_vector;
    auto& u16_w_t50 = weights.u16_w_t50;
    auto& u16_bias_t50 = weights.u16_bias_t50;
    auto& ln = weights.ln;
    auto& dn = weights.dn;
    auto& fn = weights.fn;
    constexpr int NUM_LAYERS = HostWeights::NUM_LAYERS;
    constexpr int NUM_DIT = HostWeights::NUM_DIT;
    auto& text_cleanup = run.text_cleanup;

    constexpr size_t Ntxt = 256 * 3072;
    const size_t image_tokens=size_t(image_H/16)*(image_W/16);
    const size_t Nimg=image_tokens*3072;

    auto& txt_result_buffers = text_resources.get<std::array<buffer<dtype_in>, 20>>("txt_result_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 20>>();
    });
    // Only adjacent layer outputs are live; text buffer 0 stays immutable across timesteps.
    auto& img_result_buffers = text_resources.get<std::array<buffer<dtype_in>, 2>>("img_result_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 2>>();
    });

    for (auto& b : txt_result_buffers) if (!b.size()) b = buffer<dtype_in>(Ntxt);
    for (auto& b : img_result_buffers) if (!b.size()) b = buffer<dtype_in>(Nimg);

    auto& vec_silu_buffers = text_resources.get<std::array<buffer<dtype_in>, 4>>("vec_silu_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 4>>();
    });
    for (auto& b : vec_silu_buffers) if (!b.size()) b = buffer<dtype_in>(3072);

    const size_t N_img_all=(256+image_tokens)*3072;  // 256 text + 4096 image tokens (1024x1024)
    auto& all_img_result_buffers = text_resources.get<std::array<buffer<dtype_in>, 2>>("all_img_result_buffers", [] {
        return std::make_shared<std::array<buffer<dtype_in>, 2>>();
    });
    for (auto& b : all_img_result_buffers) if (!b.size()) b = buffer<dtype_in>(N_img_all);
    time_utils::time_point start_all = time_utils::now();
    // ---------- 1. Tokens and starting noise ----------
    // T5-XXL linears (q/k/v/o/wi_0/wi_1/wo) run on the NPU through t5_mm; CLIP-L linears
    // (q/k/v/out/fc1/fc2) through clip_mm. Attention, norms, GELU and residuals stay on the CPU.
    const fs::path text_dir = text_weights_path;  // my_prompt comes from --prompt
    te::Profile t5_prof, clip_prof;   // one per thread: te::Profile is not thread-safe
    t5_prof.trace_tag = "T5";
    clip_prof.trace_tag = "CLIP";

    std::vector<int32_t> t5_ids, clip_ids;
    // Kept alive to the end of main: freeing a tokenizer costs ~10-15 ms.
    const auto& t5_tok = t5_tokenizer.get();
    const auto& clip_tok = clip_tokenizer.get();  // loaded by session.cpp
    t5_prof.time("tokenize_t5", [&] {
        t5_ids = te::tokenize_t5_cpu(my_prompt, *t5_tok, 256);
    });
    clip_prof.time("tokenize_clip", [&] {
        clip_ids = te::tokenize_clip_cpu(my_prompt, *clip_tok, 77);
    });

    time_utils::time_point start_t5, end_t5;
    time_utils::time_point start_clip_load, start_clip, end_clip;
    auto t5_pos_bias = te::make_aligned<uint16_t>(te::T5Weights::kHeads * 256 * 256);

    // Same fields as prepare() in flux/sampling.py, without torch.
    auto& p = text_resources.get<PreparedText>("prepared", [] { return std::make_shared<PreparedText>(); });
    const size_t latent_C=16,latent_H=image_H/8,latent_W=image_W/8;      // get_noise(1, 1024, 1024)
    const size_t img_h = latent_H / 2, img_w = latent_W / 2;         // 64 x 64 = 4096 tokens
    std::exception_ptr t5_thread_ex;

    // thread for T5 (weights mapped and B preloaded by npu_programs.cpp): build the position bias and draw the starting noise (none depend
    // on the text) while CLIP runs; the T5 forward runs in worker_prepare below
    std::thread t5_thread([&] {
        try {
            start_t5 = time_utils::now();
            if (!reuse_text)
                t5_prof.time("t5_position_bias", [&] { te::t5_position_bias_bf16(*t5_weights, 256, t5_pos_bias.get()); });
            // --seed draws the noise with mt19937_64 and std::normal_distribution (the same generator as
            // the other VigenFlow models: mt19937_64 +
            // normal_distribution, not torch.randn). --noise starts from a saved latent instead.
            t5_prof.time("noise_load_pack", [&] {
                std::vector<uint16_t> noise(latent_C * latent_H * latent_W);
                if (!noise_path.empty()) {
                    noise = te::read_raw<uint16_t>(noise_path, noise.size());
                } else {
                    std::mt19937_64 gen(seed);
                    std::normal_distribution<float> dist(0.0f, 1.0f);
                    for (auto& value : noise) value = std::bit_cast<uint16_t>(std::bfloat16_t(dist(gen)));
                }
                if (!p.img.size()) p.img = buffer<dtype_out>(image_tokens * 64);
                std::memset(p.img.data(), 0, image_tokens * 64 * sizeof(dtype_out));
                te::pack_latents_bf16(noise.data(), latent_C, latent_H, latent_W, reinterpret_cast<uint16_t*>(p.img.data()));
                if (!p.img_ids.size()) p.img_ids = buffer<float>(img_h * img_w * 3);
                te::make_img_ids(img_h, img_w, p.img_ids.data());
                if (!p.txt_ids.size()) p.txt_ids = buffer<float>(256 * 3);
                std::memset(p.txt_ids.data(), 0, 256 * 3 * sizeof(float));
            });
            end_t5 = time_utils::now();
        } catch (...) {
            t5_thread_ex = std::current_exception();
        }
    });
    auto& clip_vec = text_resources.get<buffer<dtype_out>>("clip_vec", [&] { return std::make_shared<buffer<dtype_out>>(3072); });
    auto& clip_last_hidden = text_resources.get<buffer<dtype_out>>("clip_last_hidden", [&] { return std::make_shared<buffer<dtype_out>>(77 * 768); });
    // ---------- 2. CLIP-L, on its own thread ----------
    std::thread clip_thread([&] {
        start_clip_load = time_utils::now();
        if (reuse_text) { start_clip = end_clip = start_clip_load; return; }  // clip_vec, vec_silu_buffers kept

        {
            start_clip = time_utils::now();
            auto npu_linear = [&](const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias,
                                  size_t in, size_t out, uint16_t* y) {
                clip_mm.linear(x, T, W, bias, in, out, y);
            };
            te::clip_text_forward(*clip_weights, clip_ids, reinterpret_cast<uint16_t*>(clip_vec.data()), clip_prof,
                                  reinterpret_cast<uint16_t*>(clip_last_hidden.data()), {}, npu_linear);
        }
        // ---------- 3. MLPs of the pooled CLIP vector and the timesteps ----------
        time_utils::time_point start_clip_vector = time_utils::now();
        auto& w0_clip = text_resources.get<buffer<dtype_out>>("w0_clip", [&] { return std::make_shared<buffer<dtype_out>>(3072*768); });
        auto& w0_clip_reorder = text_resources.get<buffer<dtype_out>>("w0_clip_reorder", [&] { return std::make_shared<buffer<dtype_out>>(3072*768); });
        auto& w1_clip = text_resources.get<buffer<dtype_out>>("w1_clip", [&] { return std::make_shared<buffer<dtype_out>>(3072*3072); });
        auto& w1_clip_reorder = text_resources.get<buffer<dtype_out>>("w1_clip_reorder", [&] { return std::make_shared<buffer<dtype_out>>(3072*3072); });

        copy_u16_to_bf16_avx512(u16_w_clip_vector.data(), w0_clip.data(), 3072*768);
        copy_u16_to_bf16_avx512(u16_w2_clip_vector.data(), w1_clip.data(), 3072*3072);
        reorder(w0_clip, 3072, 768, w0_clip_reorder);
        reorder(w1_clip, 3072, 3072, w1_clip_reorder);

        uint32_t packetId   = 0;   /* any value 0..31 */
        uint32_t packetId_2 = 1;   /* any value 0..31 */
        uint32_t packetId_3 = 4;   /* any value 0..31 */
        uint32_t packetId_4 = 5;   /* any value 0..31 */
        uint32_t packetType = 0;    /* any value 0..7  */
        uint32_t sourceRow  = 0;   /* any value 0..31 */
        uint32_t sourceCol  = 0;   /* any value 0..127 */
        int M = 3072;
        int K = 768;
        int K_2 = 3072;
        int m = 64;
        int k_2 = 4;
        int k = 64;
        int m_x_k = m * k;
        int sub_block_1 = M*K/m_x_k;
        int sub_block_2 = M*K_2/m_x_k;
        int Y_VOLUME = M * 1;
        int X_VOLUME = 4096 ;
        int W_VOLUME = M * K + sub_block_1*2;
        int W_VOLUME_2 = M * K_2 + sub_block_2*2;

        auto& clip_w0 = text_resources.get<buffer<dtype_in>>("clip_w0", [&] {
            return std::make_shared<buffer<dtype_in>>(app_0_vec_clip.create_bo_buffer<dtype_in>(W_VOLUME, 3));
        });
        auto& clip_x0 = text_resources.get<buffer<dtype_in>>("clip_x0", [&] {
            return std::make_shared<buffer<dtype_in>>(app_0_vec_clip.create_bo_buffer<dtype_in>(4096, 4));
        });
        auto& clip_y0 = text_resources.get<buffer<dtype_out>>("clip_y0", [&] {
            return std::make_shared<buffer<dtype_out>>(app_0_vec_clip.create_bo_buffer<dtype_out>(3072, 5));
        });

        auto& clip_w1 = text_resources.get<buffer<dtype_in>>("clip_w1", [&] {
            return std::make_shared<buffer<dtype_in>>(app_1_vec_clip.create_bo_buffer<dtype_in>(W_VOLUME_2, 3));
        });
        auto& clip_x1 = text_resources.get<buffer<dtype_in>>("clip_x1", [&] {
            return std::make_shared<buffer<dtype_in>>(app_1_vec_clip.create_bo_buffer<dtype_in>(4096, 4));
        });
        auto& clip_y1 = text_resources.get<buffer<dtype_out>>("clip_y1", [&] {
            return std::make_shared<buffer<dtype_out>>(app_1_vec_clip.create_bo_buffer<dtype_out>(3072, 5));
        });

        dtype_in a0, b0, a1, b1, a2, b2, a3, b3;
        time_utils::time_point start_header = time_utils::now();
        create_header(packetId, packetType, sourceRow, sourceCol, &b0, &a0);
        create_header(packetId_2, packetType, sourceRow, sourceCol, &b1, &a1);
        create_header(packetId_3, packetType, sourceRow, sourceCol, &b2, &a2);
        create_header(packetId_4, packetType, sourceRow, sourceCol, &b3, &a3);
        int base_index = m_x_k+2;
        add_header(sub_block_1, base_index, m_x_k, w0_clip_reorder, clip_w0, &a0, &b0, &a1, &b1);
        add_header(sub_block_2, base_index, m_x_k, w1_clip_reorder, clip_w1, &a2, &b2, &a3, &b3);
        for (size_t j = 0; j < 1; j++){
            for (size_t i = 0; i < K; ++i) {
                clip_x0[j*X_VOLUME+i] = clip_vec[i];
            }
            for(size_t i = K; i < M + K; i++){
                clip_x0[j*X_VOLUME+i] = std::bit_cast<std::bfloat16_t>(u16_bias_clip_vector[i-K]);
            }
            for(size_t i = M + K; i < X_VOLUME; i++){
                clip_x0[j*X_VOLUME+i] = 0;
            }
        }
        clip_x0.sync_to_device();
        clip_w0.sync_to_device();
        app_0_vec_clip(clip_w0, clip_x0, clip_y0);
        clip_y0.sync_from_device();

        for (size_t j = 0; j < 1; j++){
            for (size_t i = 0; i < K_2; ++i) {
                clip_x1[j*X_VOLUME+i] = clip_y0[j*Y_VOLUME+i];
            }
            for(size_t i = K_2; i < X_VOLUME; i++){
                clip_x1[j*X_VOLUME+i] = 0;
            }
        }
        clip_x1.sync_to_device();
        clip_w1.sync_to_device();
        app_1_vec_clip(clip_w1, clip_x1, clip_y1);
        clip_y1.sync_from_device();

        for(size_t j = 0; j< 1; j++){
            for(size_t i = 0; i < M; i++){
                clip_y1[j*Y_VOLUME+i] = clip_y1[j*Y_VOLUME+i] + std::bit_cast<std::bfloat16_t>(u16_bias2_clip_vector[i]);
            }
        }
        int M_num = 3072;
        int K_num = 256;
        int K_2_num = 3072;
        int m_num = 64;
        int k_2_num = 4;
        int k_num = 64;
        int m_x_k_num = m_num * k_num;
        int sub_block_1_num = M_num*K_num/m_x_k_num;
        int sub_block_2_num = M_num*K_2_num/m_x_k_num;
        int Y_VOLUME_num = M_num * 1;
        int X_VOLUME_num = 4096 ;
        int W_VOLUME_num = M_num * K_num + sub_block_1_num*2;
        int W_VOLUME_2_num = M_num * K_2_num + sub_block_2_num*2;

        auto& num_w0 = text_resources.get<buffer<dtype_in>>("num_w0", [&] {
            return std::make_shared<buffer<dtype_in>>(app_0_vec_num.create_bo_buffer<dtype_in>(W_VOLUME_num, 3));
        });
        auto& num_x0 = text_resources.get<buffer<dtype_in>>("num_x0", [&] {
            return std::make_shared<buffer<dtype_in>>(app_0_vec_num.create_bo_buffer<dtype_in>(4096*20, 4));
        });
        auto& num_y0 = text_resources.get<buffer<dtype_out>>("num_y0", [&] {
            return std::make_shared<buffer<dtype_out>>(app_0_vec_num.create_bo_buffer<dtype_out>(3072*20, 5));
        });

        auto& num_w1 = text_resources.get<buffer<dtype_in>>("num_w1", [&] {
            return std::make_shared<buffer<dtype_in>>(app_1_vec_num.create_bo_buffer<dtype_in>(W_VOLUME_2_num, 3));
        });
        auto& num_x1 = text_resources.get<buffer<dtype_in>>("num_x1", [&] {
            return std::make_shared<buffer<dtype_in>>(app_1_vec_num.create_bo_buffer<dtype_in>(4096*20, 4));
        });
        auto& num_y1 = text_resources.get<buffer<dtype_out>>("num_y1", [&] {
            return std::make_shared<buffer<dtype_out>>(app_1_vec_num.create_bo_buffer<dtype_out>(3072*20, 5));
        });

        auto& w0_num = text_resources.get<buffer<dtype_out>>("w0_num", [&] { return std::make_shared<buffer<dtype_out>>(3072*256); });
        auto& w0_num_reorder = text_resources.get<buffer<dtype_out>>("w0_num_reorder", [&] { return std::make_shared<buffer<dtype_out>>(3072*256); });
        auto& w1_num = text_resources.get<buffer<dtype_out>>("w1_num", [&] { return std::make_shared<buffer<dtype_out>>(3072*3072); });
        auto& w1_num_reorder = text_resources.get<buffer<dtype_out>>("w1_num_reorder", [&] { return std::make_shared<buffer<dtype_out>>(3072*3072); });
        copy_u16_to_bf16_avx512(u16_w_num_vector.data(), w0_num.data(), 3072*256);
        copy_u16_to_bf16_avx512(u16_w2_num_vector.data(), w1_num.data(), 3072*3072);
        reorder(w0_num, 3072, 256, w0_num_reorder);
        reorder(w1_num, 3072, 3072, w1_num_reorder);
        uint32_t packetId_num   = 0;   /* any value 0..31 */
        uint32_t packetId_2_num = 1;   /* any value 0..31 */
        uint32_t packetId_3_num = 2;   /* any value 0..31 */
        uint32_t packetId_4_num = 3;   /* any value 0..31 */
        uint32_t packetType_num = 0;    /* any value 0..7  */
        uint32_t sourceRow_num = 0;   /* any value 0..31 */
        uint32_t sourceCol_num = 0;   /* any value 0..127 */
        dtype_in num_a0, num_b0, num_a1, num_b1, num_a2, num_b2, num_a3, num_b3;
        create_header(packetId_num, packetType_num, sourceRow_num, sourceCol_num, &num_b0, &num_a0);
        create_header(packetId_2_num, packetType_num, sourceRow_num, sourceCol_num, &num_b1, &num_a1);
        create_header(packetId_3_num, packetType_num, sourceRow_num, sourceCol_num, &num_b2, &num_a2);
        create_header(packetId_4_num, packetType_num, sourceRow_num, sourceCol_num, &num_b3, &num_a3);
        int base_index_num = m_x_k_num+2;
        add_header(sub_block_1_num, base_index_num, m_x_k_num, w0_num_reorder, num_w0, &num_a0, &num_b0, &num_a1, &num_b1);
        add_header(sub_block_2_num, base_index_num, m_x_k_num, w1_num_reorder, num_w1, &num_a2, &num_b2, &num_a3, &num_b3);
        // Schnell samples t = 1, 1 - 1/steps, ... (no shift); slots past --steps stay 0 and are unused.
        float t[4] = {};
        for (int s = 0; s < num_steps; ++s) t[s] = 1.0f - float(s) / float(num_steps);
        float *emb = new float[4 * 256];
        timestep_embedding(t, 4, 256, emb, 10000.0f, 1000.0f);
        for (size_t j = 0; j < 4; j++){
            for (size_t i = 0; i < K_num; ++i) {
                num_x0[j*X_VOLUME_num+i] = static_cast<dtype_in>(emb[j*K_num+i]);
            }
            for(size_t i = K_num; i < M_num + K_num; i++){
                num_x0[j*X_VOLUME_num+i] = std::bit_cast<std::bfloat16_t>(u16_bias_num_vector[i-K_num]);

            }
            for(size_t i = M_num + K_num; i < X_VOLUME_num; i++){
                num_x0[j*X_VOLUME_num+i] = 0;
            }
        }
        delete[] emb;
        num_x0.sync_to_device();
        num_w0.sync_to_device();
        app_0_vec_num(num_w0, num_x0, num_y0);
        num_y0.sync_from_device();

        for (size_t j = 0; j < 4; j++){
            for (size_t i = 0; i < K_2_num; ++i) {
                num_x1[j*X_VOLUME_num+i] = num_y0[j*Y_VOLUME_num+i];

            }
            for(size_t i = K_2_num; i < X_VOLUME_num; i++){
                num_x1[j*X_VOLUME_num+i] = 0;
            }
        }

        num_x1.sync_to_device();
        num_w1.sync_to_device();
        app_1_vec_num(num_w1, num_x1, num_y1);
        num_y1.sync_from_device();
        for(size_t j = 0; j< 4; j++){
            for(size_t i = 0; i < M_num; i++){
                num_y1[j*Y_VOLUME_num+i] = num_y1[j*Y_VOLUME_num+i] + std::bit_cast<std::bfloat16_t>(u16_bias2_num_vector[i]);
            }
        }
        auto& vec_result_buffers_bf16 = text_resources.get<buffer<dtype_out>>("vec_result_buffers_bf16", [&] { return std::make_shared<buffer<dtype_out>>(3072); });
        for(size_t i = 0; i < 4; i++){
            for(size_t j = 0; j < 3072; j++){
                vec_result_buffers_bf16[j] = num_y1[i*Y_VOLUME_num+j] + clip_y1[j];
            }
            silu_bf16_avx512_noexp(vec_result_buffers_bf16, vec_silu_buffers[i], 3072);
        }
        end_clip = time_utils::now();
    });

    // wait for both
    t5_thread.join();
    clip_thread.join();
    if (t5_thread_ex) std::rethrow_exception(t5_thread_ex);
    time_utils::time_point end_all = time_utils::now();

    // Only one row of each conditioning GEMM is needed at each of the four steps.
    auto& mm_dit_buffers = text_resources.get<std::vector<bo_mmdit_buffer_struct>>("mm_dit_buffers", [&] { return std::make_shared<std::vector<bo_mmdit_buffer_struct>>(NUM_LAYERS); });
    auto& dit_buffers = text_resources.get<std::vector<bo_dit_buffer_struct>>("dit_buffers", [&] { return std::make_shared<std::vector<bo_dit_buffer_struct>>(NUM_DIT); });
    for (auto& layer : mm_dit_buffers)
        for (auto& out : layer.C_out) if (!out.size()) out = buffer<dtype_out>(3072 * 6);
    for (auto& layer : dit_buffers)
        for (auto& out : layer.C_out_dit) if (!out.size()) out = buffer<dtype_out>(3072 * 3);
    auto& final_modulations = text_resources.get<std::array<buffer<dtype_out>, 4>>("final_modulations", [] {
        return std::make_shared<std::array<buffer<dtype_out>, 4>>();
    });
    for (auto& out : final_modulations) if (!out.size()) out = buffer<dtype_out>(3072 * 2);

    std::exception_ptr prep_ex;
    std::exception_ptr mm_ex;

    // ---------- 4. T5-XXL ----------
    auto worker_prepare = [&]() {
        try {
            if (!p.txt.size()) p.txt = buffer<dtype_out>(256 * 4096);
            auto t5_npu_linear = [&](const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias,
                                     size_t in, size_t out, uint16_t* y) {
                t5_mm.linear(x, T, W, bias, in, out, y);
            };
            // B is resident: t5_mm.preload_bfp_weights in npu_programs.cpp put every converted weight on its own BO
            te::t5_encoder_forward(*t5_weights, t5_ids, reinterpret_cast<uint16_t*>(p.txt.data()), t5_prof, {},
                                   t5_npu_linear, t5_pos_bias.get());
            if (!p.vec.size()) p.vec = buffer<dtype_out>(768);
            std::memcpy(p.vec.data(), clip_vec.data(), 768 * sizeof(dtype_out));
        } catch (...) {
            prep_ex = std::current_exception();
        }
    };

    // ---------- 5. Modulation ----------
    // Modulation linears (vec -> shift/scale/gate): 19 x 2 double-block (18432 out, run as two 9216 parts),
    // 38 single-block (9216), 1 final (6144), on the BFP16 m128r2 GEMM with fused bias from the converted
    // transformer_BFP files. A rows 0..num_steps-1 hold the per-step SiLU(vec), so one NPU run gives every
    // step. The next part's B is read + synced on a helper thread while the NPU runs the current one
    // (two B buffers per GEMM).
    struct mm_timing { double fill = 0, fill_wait = 0, npu = 0, sync = 0; int runs = 0; } mm_times;
    auto worker_mm = [&]() {
        try {
            const fs::path bfp_dir = denoising_weights_path / "transformer_BFP";
            std::array<ModBfpGemm*, 2> gemms{&mod_mm_9216, &mod_mm_6144};
            std::vector<const dtype_out*> steps;
            for (int step = 0; step < num_steps; ++step) steps.push_back(vec_silu_buffers[step].data());
            for (auto* g : gemms) g->set_input(steps);

            struct Job {
                ModBfpGemm* g;
                fs::path file;
                size_t file_N, part;
                const uint16_t* bias;                          // this part's N bias values
                std::function<dtype_out*(size_t)> dest;        // step -> this part's output columns
                int slot = 0;
            };
            std::vector<Job> jobs;
            std::array<int, 2> uses{};
            auto add = [&](int gi, const std::string& name, size_t file_N, const std::vector<uint16_t>& bias,
                           std::function<buffer<dtype_out>&(size_t)> out) {
                ModBfpGemm* g = gemms[gi];
                for (size_t part = 0; part < file_N / g->N(); ++part) {
                    jobs.push_back({g, bfp_dir / (name + "_weight_BFP.bin"), file_N, part, bias.data() + part * g->N(),
                                    [out, part, n = g->N()](size_t s) { return out(s).data() + part * n; },
                                    uses[gi]++ % 2});
                    // Preloaded in npu_programs.cpp: run from its resident slot, nothing to read.
                    if (const int r = g->resident_slot(jobs.back().file, part); r >= 0) jobs.back().slot = r;
                }
            };
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const std::string b = "transformer_blocks_" + std::to_string(i);
                add(0, b + "_norm1_context_linear", 3072 * 6, ln[i].bias, [&, i](size_t s) -> auto& { return mm_dit_buffers[i].C_out[s]; });
                add(0, b + "_norm1_linear", 3072 * 6, ln[i].bias_img, [&, i](size_t s) -> auto& { return mm_dit_buffers[i].C_out[s + 4]; });
            }
            for (int i = 0; i < NUM_DIT; ++i)
                add(0, "single_transformer_blocks_" + std::to_string(i) + "_norm_linear", 3072 * 3, dn[i].u16_bias_img,
                    [&, i](size_t s) -> auto& { return dit_buffers[i].C_out_dit[s]; });
            add(1, "norm_out_linear", 3072 * 2, fn[0].u16_bias_img, [&](size_t s) -> auto& { return final_modulations[s]; });

            using clock = std::chrono::steady_clock;
            auto ms = [](clock::time_point a, clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            auto fill = [&](const Job& j) {  // runs on the helper thread
                if (j.slot >= 2) return 0.0;  // resident
                const auto t0 = clock::now();
                j.g->load_b(j.slot, j.file, j.file_N, j.part);
                return ms(t0, clock::now());
            };
            std::future<double> next_fill = std::async(std::launch::async, fill, std::cref(jobs[0]));
            for (size_t k = 0; k < jobs.size(); ++k) {
                const Job& j = jobs[k];
                const auto t0 = clock::now();
                mm_times.fill += next_fill.get();
                const auto t1 = clock::now();
                // Next job's B slot is free: that GEMM's previous run on it finished before this loop step.
                if (k + 1 < jobs.size()) next_fill = std::async(std::launch::async, fill, std::cref(jobs[k + 1]));
                const dtype_out* c = j.g->run(j.slot, j.bias);
                const auto t2 = clock::now();
                for (size_t step = 0; step < size_t(num_steps); ++step)
                    std::memcpy(j.dest(step), c + step * j.g->N(), j.g->N() * sizeof(dtype_out));
                const auto t3 = clock::now();
                mm_times.fill_wait += ms(t0, t1);
                mm_times.npu += ms(t1, t2);  // bias patch + run + C sync
                mm_times.sync += ms(t2, t3);
                ++mm_times.runs;
            }
        } catch (...) {
            mm_ex = std::current_exception();
        }
    };

    // Run both serially on the calling thread, preserving its OpenMP settings.
    // T5, then the modulation linears. Their weights are resident (npu_programs.cpp), so worker_mm is ~115
    // back-to-back NPU runs on the same mm_bias_m128r2 GEMM as T5: in parallel they only take turns on
    // the NPU (mm_bias_run_mutex), which slowed T5 by 0.4-0.7 s and made its output vary run to run.
    time_utils::time_point start_time_mm = time_utils::now();
    // reuse_text: p.txt, p.vec and the modulation outputs are still in text_resources from the last request.
    if (!reuse_text) worker_prepare();
    time_utils::time_point end_time_prepare = time_utils::now();
    if (!reuse_text) worker_mm();
    time_utils::time_point end_time_mm = time_utils::now();
    // rethrow exceptions if any
    if (prep_ex) std::rethrow_exception(prep_ex);
    if (mm_ex)   std::rethrow_exception(mm_ex);
    time_utils::time_point end_time_prepare_mm = time_utils::now();

    // Free the resident T5 (4.9 GB) and modulation (3.5 GB) B BOs and unmap the 8.9 GB of T5 weights on a
    // helper thread (~340 ms): it overlaps the denoising setup, which joins it before its own weight preload.
    if (!reuse_text) text_cleanup = std::jthread([&] {
        t5_mm.release_resident();
        mod_mm_9216.release_resident();
        mod_mm_6144.release_resident();
        t5_weights.reset();
    });

    // ---------- 6. Text tokens to 3072 channels ----------
    auto& A_t5 = text_resources.get<buffer<dtype_out>>("A_t5", [&] {
        return std::make_shared<buffer<dtype_out>>(app_txt_input.create_bo_buffer<dtype_out>(256*4096, 3));
    });
    auto& B_t5 = text_resources.get<buffer<dtype_out>>("B_t5", [&] {
        return std::make_shared<buffer<dtype_out>>(app_txt_input.create_bo_buffer<dtype_out>(4096*3072, 4));
    });
    auto& C_t5 = text_resources.get<buffer<dtype_out>>("C_t5", [&] {
        return std::make_shared<buffer<dtype_out>>(app_txt_input.create_bo_buffer<dtype_out>(256*3072, 5));
    });
    auto& t5_bias = text_resources.get<buffer<dtype_out>>("t5_bias", [&] { return std::make_shared<buffer<dtype_out>>(3072); });
    copy_bf16_avx512(p.txt.data(), A_t5.data(), 256*4096);
    copy_u16_to_bf16_avx512(u16_w_t50.data(), B_t5.data(), 4096*3072);
    copy_u16_to_bf16_avx512(u16_bias_t50.data(), t5_bias.data(), 3072);
    A_t5.sync_to_device();
    B_t5.sync_to_device();
    app_txt_input(A_t5, B_t5, C_t5);
    C_t5.sync_from_device();

    for(int i = 0; i < 256; i++){
        for(int j = 0; j < 3072; j++){
            txt_result_buffers[0][i * 3072 + j] = C_t5[i * 3072 + j] + t5_bias[j];
        }
    }

    // ---------- 7. Rotary position tables ----------
    int L_all = 256+image_tokens;  // 256 text + 4096 image tokens (1024x1024)
    int ids_dim = 3;
    int axes_dim[3] = {16, 56, 56};
    float theta = 10000.0;

    size_t chunk0 = L_all * (axes_dim[0]/2) * 4;
    size_t chunk1 = L_all * (axes_dim[1]/2) * 4;
    size_t chunk2 = L_all * (axes_dim[2]/2) * 4;
    size_t total_size = chunk0 + chunk1 + chunk2;

    buffer<float> pos_data;
    pos_data.resize(p.txt_ids.size() + p.img_ids.size());

    std::memcpy(pos_data.data(),
                p.txt_ids.data(),
                p.txt_ids.size() * sizeof(float));

    std::memcpy(pos_data.data() + p.txt_ids.size(),
                p.img_ids.data(),
                p.img_ids.size() * sizeof(float));
    std::vector<float> pos_0(L_all);
    std::vector<float> pos_1(L_all);
    std::vector<float> pos_2(L_all);
    std::vector<float> pos_all_0(L_all * (axes_dim[0]/2) * 4);
    std::vector<float> pos_all_1(L_all * (axes_dim[1]/2) * 4);
    std::vector<float> pos_all_2(L_all * (axes_dim[2]/2) * 4);

    time_utils::time_point start_pos = time_utils::now();
    size_t offset = 0;
    for(int i = 0; i < L_all; ++i) {
        pos_0[i] = pos_data[3*i + 0];
        pos_1[i] = pos_data[3*i + 1];
        pos_2[i] = pos_data[3*i + 2];
    }
    rope_avx(pos_0, L_all, axes_dim[0], theta, pos_all_0);
    rope_avx(pos_1, L_all, axes_dim[1], theta, pos_all_1);
    rope_avx(pos_2, L_all, axes_dim[2], theta, pos_all_2);

    auto& pos_all = text_resources.get<buffer<float>>("pos_all", [&] { return std::make_shared<buffer<float>>(L_all*512); });
    const int L=L_all;
    constexpr int D0  =  32;
    constexpr int D1  = 112;
    constexpr int D2  = 112;
    constexpr int D   = D0 + D1 + D2; //
    for(int i = 0; i < L; ++i) {
        for(int j = 0; j < D0; ++j)  pos_all[i*D + j]        = pos_all_0[i*D0 + j];
        for(int j = 0; j < D1; ++j)  pos_all[i*D + D0 + j]   = pos_all_1[i*D1 + j];
        for(int j = 0; j < D2; ++j)  pos_all[i*D + D0 + D1 + j] = pos_all_2[i*D2 + j];
    }

    auto& pos_c_all = text_resources.get<buffer<float>>("pos_c_all", [&] { return std::make_shared<buffer<float>>(L_all*128); });
    auto& pos_s_all = text_resources.get<buffer<float>>("pos_s_all", [&] { return std::make_shared<buffer<float>>(L_all*128); });

    build_pos_cs_from_pos_all(pos_all, pos_c_all, pos_s_all, L_all, 128);
    time_utils::time_point end_pos = time_utils::now();

    run.text_wall_ms = time_utils::duration_us(stage_start, time_utils::now()).first / 1000.0;
    print_progress_bar("Text Encoder", 0, 1, std::chrono::duration<double>(run.text_wall_ms / 1000.0));
    std::cout << std::endl;
}
