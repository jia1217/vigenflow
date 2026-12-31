// The denoiser: predict the velocity with the transformer, then move the latent one step.
//
//   setup      weights, modulation tables, buffers (denoiser_setup.cpp, modulation.cpp)
//   once       caption to 3840 channels, 2 caption blocks
//   each step  1. image tokens to 3840 channels       projection.xclbin
//              2. 2 blocks on the image tokens        mm_nk512.xclbin, attention.xclbin
//              3. 30 blocks on image and caption      mm_nk512.xclbin, attention.xclbin
//              4. final layer: output velocity        projection.xclbin
//              5. Euler update of the latent          CPU
//
// launch(app, A, B, C, name, during) starts one NPU run and does `during` on the CPU meanwhile.
// Normalization, modulation, rotary embedding, SwiGLU and residuals run there. They read the BF16 C
// of one GEMM and write the packed BFP16 A of the next.
#include "pipeline.hpp"

#include <algorithm>
#include <cstring>

#include "denoiser/attention_pack.hpp"
#include "denoiser/denoiser_setup.hpp"
#include "denoiser/latent.hpp"
#include "denoiser/norm.hpp"
#include "denoiser/swiglu.hpp"
#include "ops/bf16.hpp"
#include "ops/bfp16.hpp"
#include "ops/utils.hpp"
#include "worker/preview.hpp"
#include "worker/vgf_live_preview.hpp"

namespace {
constexpr size_t CAPTION = HostNpu::CAPTION, FF = 10240;

// norm * modulation, or the norm alone for the caption blocks.
std::vector<float> scaled(const std::vector<float>& norm, const dtype_out* modulation) {
    std::vector<float> result = norm;
    if (modulation)
        for (size_t i = 0; i < result.size(); ++i) result[i] *= float(modulation[i]);
    return result;
}

// One kind of block: its programs, attention buffers, and the tokens that it updates.
struct Tokens {
    BlockPrograms& npu;
    DenoiserSetup::Attention& attention;
    dtype_out* state;                     // [tokens][3840]
    const float *rope_cos, *rope_sin;     // [tokens][128]
};

//   NPU          CPU at the same time
//   Q
//   K            RMSNorm and rotary embedding of Q
//   V            RMSNorm and rotary embedding of K
//   attention
//   output
//   MLP up
//   MLP gate     download up
//   MLP down
void run_block(DenoiserSetup& s, Tokens& t, BlockWeights& w, const BlockNorms& norms, const BlockModulation& mod) {
    BlockPrograms& npu = t.npu;
    const size_t tokens = npu.tokens, rows = npu.gemm_rows;
    // The buffers have room for the joint blocks. Only the rows of this block move.
    const auto upload = [&](buffer<uint8_t>& a, size_t cols) { a.sync_to_device(bfp_bytes(rows * cols), 0); };
    const auto download = [&](buffer<dtype_out>& c, size_t cols) {
        c.sync_from_device(tokens * cols * sizeof(dtype_out), 0);
    };

    // ---------- Q, K and V ----------
    rmsnorm_scale_pack(t.state, scaled(norms.attention_in, mod.attention_scale).data(), s.a.data(), tokens);
    upload(s.a, GEMM_WIDTH);
    launch(npu.qkvo, s.a, w.q, s.c, "Q");
    download(s.c, GEMM_WIDTH);
    launch(npu.qkvo, s.a, w.k, s.k, "K", [&] {
        pack_q(s.c.data(), norms.q.data(), t.rope_cos, t.rope_sin, tokens, t.attention.q.data());
    });
    download(s.k, GEMM_WIDTH);
    launch(npu.qkvo, s.a, w.v, s.c, "V", [&] {
        pack_k(s.k.data(), norms.k.data(), t.rope_cos, t.rope_sin, tokens, t.attention.kv.data(), t.attention.capacity);
    });
    download(s.c, GEMM_WIDTH);
    pack_v(s.c.data(), tokens, t.attention.kv.data(), t.attention.capacity);

    // ---------- Attention and its output projection ----------
    t.attention.q.sync_to_device();
    t.attention.kv.sync_to_device();
    launch(*npu.attention, t.attention.q, t.attention.kv, t.attention.out, "attention");
    t.attention.out.sync_from_device();
    pack_a_bfp16_avx512_geom(t.attention.out.data(), s.a.data(), tokens, HIDDEN, a_bfp_geom(GEMM_WIDTH));
    upload(s.a, GEMM_WIDTH);
    launch(npu.qkvo, s.a, w.o, s.c, "output");
    download(s.c, GEMM_WIDTH);

    // ---------- MLP ----------
    residual_norm_pack(s.c.data(), scaled(norms.attention_out, mod.attention_gate).data(), t.state,
                       scaled(norms.mlp_in, mod.mlp_scale).data(), s.a.data(), tokens);
    upload(s.a, GEMM_WIDTH);
    launch(npu.up, s.a, w.up, s.up, "MLP up");
    launch(npu.up, s.a, w.gate, s.gate, "MLP gate", [&] { download(s.up, FF); });
    download(s.gate, FF);
    swiglu_pack(s.gate.data(), s.up.data(), s.down_in.data(), tokens, FF);
    upload(s.down_in, FF);
    launch(npu.down, s.down_in, w.down, s.c, "MLP down");
    download(s.c, GEMM_WIDTH);
    add_rmsnorm(s.c.data(), scaled(norms.mlp_out, mod.mlp_gate).data(), t.state, tokens);
}

// out[rows][n] = c[rows][n_pad] + bias, without the padding.
void add_bias(const buffer<dtype_out>& c, const buffer<dtype_out>& bias, dtype_out* out, size_t rows, size_t n, size_t n_pad) {
    #pragma omp parallel for schedule(static)
    for (size_t row = 0; row < rows; ++row)
        for (size_t i = 0; i < n; i += 16)
            f32_to_bf16_rn_16(reinterpret_cast<uint16_t*>(out + row * n + i),
                              _mm512_add_ps(bf16_load16_to_f32(c.data() + row * n_pad + i), bf16_load16_to_f32(bias.data() + i)));
}

// The caption's hidden states. They do not depend on the noise level, so one pass serves every step.
void encode_caption(HostRun& run, DenoiserSetup& s, Tokens& caption) {
    HostNpu& npu = *run.npu;
    const TextFeatures& features = text_features(*run.text_resources);
    #pragma omp parallel for schedule(static)
    for (size_t row = 0; row < CAPTION; ++row) {
        alignas(64) float values[2560];
        convert_bf16_to_f32_avx2(features.values.data() + row * 2560, values, 2560);
        rmsnorm_avx2(values, 2560);
        mul_and_store_bf16_avx2(values, s.caption_norm.data(), s.caption_in.data() + row * 2560, 2560);
    }
    s.caption_in.sync_to_device();
    launch(npu.caption_input, s.caption_in, s.caption_weight, s.caption_out, "caption input");
    s.caption_out.sync_from_device();
    add_bias(s.caption_out, s.caption_bias, caption.state, features.tokens, HIDDEN, GEMM_WIDTH);
    for (size_t row = features.tokens; row < CAPTION; ++row)
        std::memcpy(caption.state + row * HIDDEN, s.caption_padding.data(), HIDDEN * sizeof(dtype_out));
    for (int i = 0; i < HostWeights::NUM_CAPTION; ++i) run_block(s, caption, s.caption[i], run.weights->caption[i], {});
}
}  // namespace

void run_denoising(HostRun& run) {
    HostNpu& npu = *run.npu;
    const HostOptions& options = *run.options;
    const int h16 = options.image_H / 16, w16 = options.image_W / 16;
    const int steps = options.num_steps;
    const size_t image_tokens = npu.image.tokens;

    // ---------- Setup ----------
    DenoiserSetup& s = run.denoise_resources->get<DenoiserSetup>("denoiser", [&] { return make_denoiser_setup(run); });
    if (run.text_cleanup.joinable()) run.text_cleanup.join();
    std::vector<float> latent = make_noise(h16, w16, uint64_t(options.seed));

    dtype_out* const state = s.state.data();
    const float *cos = s.rope_cos.data(), *sin = s.rope_sin.data();
    Tokens caption{npu.caption, s.caption_attention, s.caption_state.data(), cos + image_tokens * HEAD, sin + image_tokens * HEAD};
    Tokens image{npu.image, s.image_attention, state, cos, sin};
    Tokens joint{npu.joint, s.joint_attention, state, cos, sin};

    const auto denoising_start = time_utils::now();
    vgf_preview::seconds() = 0;
    encode_caption(run, s, caption);

    buffer<dtype_out> velocity(image_tokens * TOKEN);
    for (int step = 0; step < steps; ++step) {
        const float level = sigma(steps, step), next_level = sigma(steps, step + 1);

        // ---------- 1. Image tokens to 3840 channels ----------
        for (size_t i = 0; i < latent.size(); i += 16) f32_store16_to_bf16_rne(s.image_in.data() + i, _mm512_loadu_ps(&latent[i]));
        (*npu.image_input)(s.image_in, s.image_weight, s.image_out);
        add_bias(s.image_out, s.image_bias, state, image_tokens, HIDDEN, GEMM_WIDTH);
        copy_bf16_to_bf16_avx512(s.caption_state.data(), state + image_tokens * HIDDEN, CAPTION * HIDDEN);

        // ---------- 2. Blocks on the image tokens ----------
        for (int i = 0; i < HostWeights::NUM_IMAGE; ++i)
            run_block(s, image, s.image[i], run.weights->image[i], s.modulation.block(i, steps, step));

        // ---------- 3. Blocks on image and caption ----------
        for (int i = 0; i < HostWeights::NUM_JOINT; ++i)
            run_block(s, joint, s.joint[i], run.weights->joint[i], s.modulation.block(HostWeights::NUM_IMAGE + i, steps, step));

        // ---------- 4. Final layer: predict the velocity ----------
        layernorm_scale(state, s.modulation.final_scale.data() + ModulationTables::row(steps, step) * HIDDEN,
                        s.final_in.data(), image_tokens);
        (*npu.final_projection)(s.final_in, s.final_weight, s.final_out);
        add_bias(s.final_out, s.final_bias, velocity.data(), image_tokens, TOKEN, 512);

        // Live preview (off unless requested), and true when a stop was asked.
        const auto preview_latent = channels_first(latent.data(), image_tokens);
        const auto preview_velocity = channels_first(velocity.data(), image_tokens);
        const bool stop = model_preview::step_done(step + 1, steps, reinterpret_cast<const uint16_t*>(preview_latent.data()),
                                                   reinterpret_cast<const uint16_t*>(preview_velocity.data()), level, h16, w16);

        // ---------- 5. Euler update ----------
        for (size_t i = 0; i < latent.size(); ++i) latent[i] += float(velocity[i]) * (level - next_level);

        const double elapsed_s = time_utils::duration_us(denoising_start, time_utils::now()).first / 1e6;
        print_progress_bar("Denoising", step, steps, std::chrono::duration<double>(elapsed_s - vgf_preview::seconds()));
        if (stop) break;
    }
    run.current_img = channels_first(latent.data(), image_tokens);
    run.denoise_wall_ms = time_utils::duration_us(denoising_start, time_utils::now()).first / 1000.0 - vgf_preview::seconds() * 1000.0;
    std::cout << std::endl;
}
