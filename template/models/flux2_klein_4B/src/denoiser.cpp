// The denoiser: predict the velocity with the transformer, then move the latent one step.
//
//   setup      weights, modulation tables, buffers (denoiser_setup.cpp, modulation.cpp)
//   each step  1. image tokens to 3072 channels    projection.xclbin
//              2. 5 double-stream blocks            atb_resident, atb_streamed, attention.xclbin
//              3. 20 single-stream blocks           atb_resident, atb_streamed, attention.xclbin
//              4. final layer: output velocity      MM4_new.xclbin
//              5. Euler update of the latent        CPU
//
// launch(app, A, B, C, name, during) starts one NPU run and does `during` on the CPU meanwhile.
// Normalization, modulation, rotary embedding, SwiGLU and residuals run there. They read the packed
// C of one GEMM and write the packed A of the next (atb_layout.hpp).
#include "pipeline.hpp"

#include <algorithm>
#include <cstring>

#include "denoiser/atb_layout.hpp"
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
constexpr size_t HIDDEN = 3072, TEXT = TokenRows::text;
constexpr int HEADS = 24, HEAD = 128;

// Rows of one 192-row tile are interleaved in A, so an upload covers whole tiles.
size_t whole_tiles(size_t rows) { return (rows + 191) / 192 * 192; }

void upload_rows(buffer<uint8_t>& a, size_t cols, size_t begin, size_t end) {
    if (begin < end) a.sync_to_device(bfp_bytes((end - begin) * cols), bfp_bytes(begin * cols));
}
// C is stored one column of tiles after the other. m: rows of the whole C.
void download_rows(buffer<uint8_t>& c, size_t m, size_t cols, size_t begin, size_t end) {
    if (begin >= end) return;
    for (size_t column = 0; column < cols / 96; ++column)
        c.sync_from_device(bfp_bytes((end - begin) * 96), bfp_bytes((column * m + begin) * 96));
}

// One image. The blocks share the buffers of the setup and the hidden state in `s.state`.
class Transformer {
    HostNpu& npu;
    const HostWeights& weights;
    DenoiserSetup& s;
    const TokenRows& rows;
    const atb::ABlocks a3072{HIDDEN}, a12288{4 * HIDDEN};
    dtype_out* const text_state = s.state.data();
    dtype_out* const image_state = s.state.data() + TEXT * HIDDEN;

public:
    Transformer(HostRun& run, DenoiserSetup& setup)
        : npu(*run.npu), weights(*run.weights), s(setup), rows(npu.rows) {}

    void double_block(int layer, const ModulationTables::Step& mod);
    void single_blocks(const Modulation& mod);

private:
    void double_attention(int layer, const ModulationTables::Step& mod);
    void double_mlp(int layer, const ModulationTables::Step& mod);

    // RMSNorm and rotary embedding of Q and K, into rows [first, first + count) of the attention input.
    void pack_qk(const DenoiserSetup::Stream& from, size_t gemm_rows, const QkNorm& norm, size_t first, size_t count) {
        #pragma omp parallel
        {
            std::vector<uint16_t> q(HIDDEN), k(HIDDEN);
            #pragma omp for schedule(static)
            for (size_t row = 0; row < count; ++row) {
                decode_c_bfp16_row_bf16(from.q.data(), gemm_rows, HIDDEN, row, 192, 96, q.data());
                decode_c_bfp16_row_bf16(from.k.data(), gemm_rows, HIDDEN, row, 192, 96, k.data());
                const size_t token = first + row;
                qk_rmsnorm_rope_row(reinterpret_cast<const dtype_in*>(q.data()), reinterpret_cast<const dtype_in*>(k.data()),
                                    norm.q.data(), norm.k.data(),
                                    s.rope_cos.data() + token * HEAD, s.rope_sin.data() + token * HEAD, HEADS, HEAD,
                                    s.attention_q.data(), s.attention_kv.data(), token, rows.attention);
            }
        }
    }
    void pack_v(const buffer<uint8_t>& v, size_t gemm_rows, size_t first, size_t count) {
        pack_v_attn_from_c_bfp16(v.data(), gemm_rows, s.attention_kv.data(), int(count), HEADS, HEAD, rows.attention, first);
    }
};

void Transformer::double_block(int layer, const ModulationTables::Step& mod) {
    double_attention(layer, mod);
    double_mlp(layer, mod);
}

// Text and image have their own projections and share one attention over all tokens.
void Transformer::double_attention(int layer, const ModulationTables::Step& mod) {
    auto& w = s.double_blocks[layer];
    auto &text = s.text, &image = s.image;

    // ---------- Q, K and V ----------
    layernorm_scale_shift_and_pack(image_state, image.a.data(), mod.image[0].scale.data(), mod.image[0].shift.data(),
                                   rows.image, HIDDEN, a3072);
    layernorm_scale_shift_and_pack(text_state, text.a.data(), mod.text[0].scale.data(), mod.text[0].shift.data(),
                                   TEXT, HIDDEN, a3072);
    image.a.sync_to_device();
    launch(npu.image_qkvo, image.a, w.image.q, image.q, "image Q");
    launch(npu.image_qkvo, image.a, w.image.k, image.k, "image K", [&] { image.q.sync_from_device(); });
    launch(npu.image_qkvo, image.a, w.image.v, image.c, "image V", [&] {
        image.k.sync_from_device();
        pack_qk(image, rows.image_gemm, weights.double_image[layer], TEXT, rows.image);
    });
    text.a.sync_to_device();
    launch(npu.text_qkvo, text.a, w.text.q, text.q, "text Q", [&] {
        image.c.sync_from_device();
        pack_v(image.c, rows.image_gemm, TEXT, rows.image);
    });
    launch(npu.text_qkvo, text.a, w.text.k, text.k, "text K", [&] { text.q.sync_from_device(); });
    launch(npu.text_qkvo, text.a, w.text.v, text.c, "text V", [&] {
        text.k.sync_from_device();
        pack_qk(text, rows.text_gemm, weights.double_text[layer], 0, TEXT);
    });
    text.c.sync_from_device();
    pack_v(text.c, rows.text_gemm, 0, TEXT);

    // ---------- Attention ----------
    s.attention_q.sync_to_device();
    s.attention_kv.sync_to_device();
    launch(*npu.attention, s.attention_q, s.attention_kv, s.attention_out, "double-stream attention");
    s.attention_out.sync_from_device();

    // ---------- Output projections ----------
    pack_a_bfp16_avx512_geom(s.attention_out.data(), text.a.data(), TEXT, HIDDEN, a3072);
    pack_a_bfp16_avx512_geom(s.attention_out.data() + TEXT * HIDDEN, image.a.data(), rows.image, HIDDEN, a3072);
    text.a.sync_to_device();
    launch(npu.text_qkvo, text.a, w.text.o, text.c, "text output");
    image.a.sync_to_device();
    launch(npu.image_qkvo, image.a, w.image.o, image.c, "image output", [&] { text.c.sync_from_device(); });
    image.c.sync_from_device();
}

// Residual of the attention, then the SwiGLU MLP. The image runs as rows [0, split) and
// [split, M), and the text GEMMs go in between:
//
//   NPU                    CPU at the same time
//   image up,   part 1     residual and layer norm of the image rows of part 2
//   text up                download image up, part 1
//   image up,   part 2     SwiGLU of image part 1 and of the text
//   image down, part 1     SwiGLU of image part 2
//   text down              download image down, part 1
//   image down, part 2     residual of image part 1 and of the text
void Transformer::double_mlp(int layer, const ModulationTables::Step& mod) {
    auto& w = s.double_blocks[layer];
    auto &text = s.text, &image = s.image;
    const size_t M = rows.image_gemm, split = npu.image_up.split;
    const size_t head = std::min(split, rows.image);  // image tokens in part 1
    const size_t end = whole_tiles(rows.image);
    const auto &attention = mod.image[0], &mlp = mod.image[1], &text_attention = mod.text[0], &text_mlp = mod.text[1];

    const auto image_residual_and_norm = [&](size_t begin, size_t stop) {
        add_gate_ln_from_c(image.c.data(), M, attention.gate.data(), image_state, image_state, image.a.data(),
                           mlp.scale.data(), mlp.shift.data(), stop, HIDDEN, a3072, 1e-6f, begin);
    };
    const auto image_swiglu = [&](size_t begin, size_t stop) {
        swiglu_to_mlp_out_range(image.up.data(), M, 6 * HIDDEN, image.down_in.data(), 3 * HIDDEN, 0, begin, stop);
    };
    const auto image_residual = [&](size_t begin, size_t stop) {
        add_gate_rows_from_c(image.down.data(), M, mlp.gate.data(), image_state, image_state, stop, HIDDEN, begin);
    };

    image_residual_and_norm(0, head);
    add_gate_ln_from_c(text.c.data(), rows.text_gemm, text_attention.gate.data(), text_state, text_state, text.a.data(),
                       text_mlp.scale.data(), text_mlp.shift.data(), TEXT, HIDDEN, a3072, 1e-6f, 0);
    upload_rows(image.a, HIDDEN, 0, std::min(split, end));
    text.a.sync_to_device();
    npu.image_up.run_first(image.a, w.image.up, image.up, "image MLP up 1", [&] {
        if (head == rows.image) return;
        image_residual_and_norm(split, rows.image);
        upload_rows(image.a, HIDDEN, split, end);
    });
    launch(npu.text_up, text.a, w.text.up, text.up, "text MLP up", [&] { download_rows(image.up, M, 6 * HIDDEN, 0, split); });
    npu.image_up.run_second(image.a, w.image.up, image.up, "image MLP up 2", [&] {
        image_swiglu(0, head);
        upload_rows(image.down_in, 3 * HIDDEN, 0, std::min(split, end));
        text.up.sync_from_device();
        swiglu_to_mlp_out_range(text.up.data(), rows.text_gemm, 6 * HIDDEN, text.down_in.data(), 3 * HIDDEN, 0, 0, TEXT);
        text.down_in.sync_to_device();
    });
    npu.image_down.run_first(image.down_in, w.image.down, image.down, "image MLP down 1", [&] {
        if (head == rows.image) return;
        download_rows(image.up, M, 6 * HIDDEN, split, M);
        image_swiglu(split, rows.image);
        upload_rows(image.down_in, 3 * HIDDEN, split, end);
    });
    launch(npu.text_down, text.down_in, w.text.down, text.down, "text MLP down",
           [&] { download_rows(image.down, M, HIDDEN, 0, split); });
    npu.image_down.run_second(image.down_in, w.image.down, image.down, "image MLP down 2", [&] {
        image_residual(0, head);
        text.down.sync_from_device();
        add_gate_rows_from_c(text.down.data(), rows.text_down, text_mlp.gate.data(), text_state, text_state, TEXT, HIDDEN, 0);
    });
    if (head == rows.image) return;
    download_rows(image.down, M, HIDDEN, split, M);
    image_residual(split, rows.image);
}

// Attention and MLP read the same normalized input, and one GEMM projects both results:
//
//   NPU               CPU at the same time
//   V
//   Q                 pack V
//   K                 download Q
//   MLP up            RMSNorm and rotary embedding of Q and K
//   attention         SwiGLU
//   output, part 1    pack the attention output of part 2
//   output, part 2    residual of part 1, and layer norm of part 1 for the next block
void Transformer::single_blocks(const Modulation& mod) {
    auto& joint = s.joint;
    const size_t M = rows.joint_gemm, live = rows.live, end = whole_tiles(live), split = npu.joint_out.split;
    const size_t head = std::min(split, live);
    dtype_out* const state = s.state.data();

    const auto norm = [&](size_t begin, size_t stop) {
        layernorm_scale_shift_and_pack(state + begin * HIDDEN, joint.a.data() + bfp_bytes(begin * HIDDEN),
                                       mod.scale.data(), mod.shift.data(), stop - begin, HIDDEN, a3072);
        upload_rows(joint.a, HIDDEN, begin, whole_tiles(stop));
    };
    const auto pack_attention = [&](size_t begin, size_t stop) {
        pack_a_bfp16_avx512_geom(s.attention_out.data() + begin * HIDDEN, joint.down_in.data() + bfp_bytes(begin * 4 * HIDDEN),
                                 stop - begin, HIDDEN, a12288);
        upload_rows(joint.down_in, 4 * HIDDEN, begin, whole_tiles(stop));
    };
    const auto residual = [&](size_t begin, size_t stop) {
        download_rows(joint.down, M, HIDDEN, begin, whole_tiles(stop));
        add_gate_rows_from_c(joint.down.data(), M, mod.gate.data(), state, state, stop, HIDDEN, begin);
    };

    norm(0, live);
    for (int layer = 0; layer < HostWeights::NUM_SINGLE; ++layer) {
        auto& w = s.single_blocks[layer];
        const bool more = layer + 1 < HostWeights::NUM_SINGLE;
        // ---------- Q, K, V and MLP up ----------
        launch(npu.joint_qkv, joint.a, w.v, joint.c, "V");
        launch(npu.joint_qkv, joint.a, w.q, joint.q, "Q", [&] {
            joint.c.sync_from_device();
            pack_v(joint.c, M, 0, live);
        });
        launch(npu.joint_qkv, joint.a, w.k, joint.k, "K", [&] { joint.q.sync_from_device(); });
        launch(npu.joint_up, joint.a, w.up, joint.up, "MLP up", [&] {
            joint.k.sync_from_device();
            pack_qk(joint, M, weights.single[layer], 0, live);
            s.attention_q.sync_to_device();
            s.attention_kv.sync_to_device();
        });
        // ---------- Attention, and SwiGLU into columns 3072.. of the output projection ----------
        launch(*npu.attention, s.attention_q, s.attention_kv, s.attention_out, "single-stream attention", [&] {
            joint.up.sync_from_device();
            swiglu_to_mlp_out_range(joint.up.data(), M, 6 * HIDDEN, joint.down_in.data(), 4 * HIDDEN, HIDDEN, 0, live);
        });
        s.attention_out.sync_from_device();
        // ---------- Output projection and residual ----------
        pack_attention(0, head);
        npu.joint_out.run_first(joint.down_in, w.out, joint.down, "output 1", [&] {
            if (head < live) pack_attention(split, live);
        });
        npu.joint_out.run_second(joint.down_in, w.out, joint.down, "output 2", [&] {
            residual(0, head);
            if (more) norm(0, head);
        });
        if (head < live) {
            residual(split, live);
            if (more) norm(split, live);
        }
    }
}
}  // namespace

void run_denoising(HostRun& run) {
    HostNpu& npu = *run.npu;
    const HostOptions& options = *run.options;
    const int h16 = options.image_H / 16, w16 = options.image_W / 16;
    constexpr int STEPS = ModulationTables::STEPS;
    constexpr auto& timesteps = ModulationTables::timesteps;

    // ---------- Setup ----------
    std::vector<ImageSize> sizes = {{options.image_H, options.image_W}};
    sizes.insert(sizes.end(), run.references.sizes.begin(), run.references.sizes.end());
    npu.open_image_programs(sizes);
    DenoiserSetup& s = run.denoise_resources->get<DenoiserSetup>("denoiser", [&] { return load_denoiser_weights(run); });
    make_denoiser_buffers(s, npu);
    const size_t image_tokens = npu.rows.image, output_tokens = npu.rows.output;
    if (run.text_cleanup.joinable()) run.text_cleanup.join();
    load_preview_affine(run.vae_weights_path);

    // The noise is drawn as [128][H/16][W/16]. A token is one position with its 128 channels.
    buffer<dtype_in> noise;
    get_noise_3d_cpp(128, h16, w16, uint64_t(options.seed), noise);
    run.current_img = buffer<dtype_out>(output_tokens * 128);
    prc_img_c(noise.data(), run.current_img.data(), 128, h16, w16);

    const auto denoising_start = time_utils::now();
    vgf_preview::seconds() = 0;

    // Text features to 3072 channels, once per image.
    const buffer<dtype_out>& features = text_features(*run.text_resources);
    copy_bf16_to_bf16_avx512(features.data(), s.text_in.data(), TEXT * 7680);
    s.text_in.sync_to_device();
    launch(npu.text_input, s.text_in, s.text_weight, s.text_out, "text input");
    s.text_out.sync_from_device();

    // The reference tokens stay as they are. Only the output's tokens change from step to step.
    if (image_tokens > output_tokens)
        copy_bf16_to_bf16_avx512(run.references.tokens.data(), s.image_in.data() + output_tokens * 128,
                                 (image_tokens - output_tokens) * 128);

    Transformer transformer(run, s);
    buffer<dtype_out> normed(output_tokens * HIDDEN), velocity(output_tokens * 128);
    for (int step = 0; step < STEPS; ++step) {
        const ModulationTables::Step& mod = s.modulation.step[step];
        // ---------- 1. Image tokens to 3072 channels ----------
        copy_bf16_to_bf16_avx512(run.current_img.data(), s.image_in.data(), output_tokens * 128);
        (*npu.image_input)(s.image_in, s.image_weight, s.image_out);
        copy_bf16_to_bf16_avx512(s.text_out.data(), s.state.data(), TEXT * HIDDEN);
        copy_bf16_to_bf16_avx512(s.image_out.data(), s.state.data() + TEXT * HIDDEN, image_tokens * HIDDEN);

        // ---------- 2. Double-stream blocks ----------
        for (int layer = 0; layer < HostWeights::NUM_DOUBLE; ++layer) transformer.double_block(layer, mod);

        // ---------- 3. Single-stream blocks ----------
        transformer.single_blocks(mod.single);

        // ---------- 4. Final layer: predict the velocity ----------
        layernorm_bf16_avx512_noaffine(s.state.data() + TEXT * HIDDEN, normed.data(), output_tokens, HIDDEN);
        scale_shift_bf16_avx512(normed.data(), s.final_in.data(), mod.final.scale.data(), mod.final.shift.data(), output_tokens);
        (*npu.final_projection)(s.final_in, s.final_weight, s.final_out);
        for (size_t i = 0; i < output_tokens; ++i)
            std::memcpy(velocity.data() + i * 128, s.final_out.data() + i * 512, 128 * sizeof(dtype_out));

        // Live preview (off unless requested), and true when a stop was asked.
        const bool stop = model_preview::step_done(step + 1, STEPS, reinterpret_cast<const uint16_t*>(run.current_img.data()),
                                                   reinterpret_cast<const uint16_t*>(velocity.data()), timesteps[step], h16, w16);

        // ---------- 5. Euler update ----------
        buffer<dtype_out> updated(output_tokens * 128);
        bf16_axpy_into(updated, run.current_img, velocity, timesteps[step + 1], timesteps[step]);
        run.current_img = std::move(updated);

        const double elapsed_s = time_utils::duration_us(denoising_start, time_utils::now()).first / 1e6;
        print_progress_bar("Denoising", step, STEPS, std::chrono::duration<double>(elapsed_s - vgf_preview::seconds()));
        if (stop) break;
    }
    run.denoise_wall_ms = time_utils::duration_us(denoising_start, time_utils::now()).first / 1000.0 - vgf_preview::seconds() * 1000.0;
    std::cout << std::endl;
}
