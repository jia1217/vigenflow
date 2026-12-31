// Loads the denoiser weights and creates its buffers. Nothing here depends on the prompt or the seed.
#include "denoiser/denoiser_setup.hpp"

#include <cstring>

#include "denoiser/rope.hpp"
#include "ops/bfp16.hpp"
#include "ops/weight_files.hpp"

namespace {
constexpr size_t HIDDEN = 3840, WIDTH = 4096, FF = 10240, CAPTION = HostNpu::CAPTION;
constexpr int IN = 3, WEIGHT = 4, OUT = 5;  // kernel arguments of A, B and C

// Cosine and sine tables of the rotary embedding, [image + caption tokens][128].
void make_rope(DenoiserBuffers& s, int h16, int w16) {
    // A position has three axes: the place in the caption, then row and column in the image. The caption
    // has the places 1 to 512, and the image the next one.
    const int tokens = h16 * w16 + int(CAPTION);
    std::vector<int> ids(size_t(tokens) * 3, 0);
    int* id = ids.data();
    for (int y = 0; y < h16; ++y)
        for (int x = 0; x < w16; ++x, id += 3) id[0] = int(CAPTION) + 1, id[1] = y, id[2] = x;
    for (int i = 0; i < int(CAPTION); ++i, id += 3) id[0] = i + 1;
    std::vector<float> table(size_t(tokens) * 256);
    compute_rope_embeddings(ids.data(), tokens, {32, 48, 48}, 256.0f, table.data());
    s.rope_cos = buffer<float>(size_t(tokens) * 128);
    s.rope_sin = buffer<float>(size_t(tokens) * 128);
    for (size_t i = 0; i < size_t(tokens) * 128; ++i) {
        s.rope_cos[i] = table[i / 2 * 4];
        s.rope_sin[i] = table[i / 2 * 4 + 2];
    }
}

void load_weights(HostRun& run, DenoiserWeights& s) {
    HostNpu& npu = *run.npu;
    const std::filesystem::path &packed = run.denoising_weights_path, plain = plain_weights(packed);

    // ---------- Blocks ----------
    const auto blocks = [&](BlockPrograms& programs, const char* prefix, int count) {
        std::vector<BlockWeights> result;
        for (int i = 0; i < count; ++i) {
            const auto load = [&](npu_app& app, const char* name, size_t k, size_t n) {
                const auto path = layer_file(packed, prefix, i, std::string(name) + "_weight_BFP.bin");
                auto weight = app.create_bo_buffer<uint8_t>(bfp_bytes(k * n), WEIGHT);
                read_file(path, weight.data(), weight.size());
                if (run.lora) run.lora->merge(path, weight.data(), k, n);
                weight.sync_to_device();
                return weight;
            };
            result.push_back({load(programs.qkvo, "_attention_to_q", WIDTH, WIDTH),
                              load(programs.qkvo, "_attention_to_k", WIDTH, WIDTH),
                              load(programs.qkvo, "_attention_to_v", WIDTH, WIDTH),
                              load(programs.qkvo, "_attention_to_out_0", WIDTH, WIDTH),
                              load(programs.up, "_feed_forward_w3", WIDTH, FF),
                              load(programs.up, "_feed_forward_w1", WIDTH, FF),
                              load(programs.down, "_feed_forward_w2", FF, WIDTH)});
        }
        return result;
    };
    s.caption = blocks(npu.caption, "context_refiner_", HostWeights::NUM_CAPTION);
    s.image = blocks(npu.image, "noise_refiner_", HostWeights::NUM_IMAGE);
    s.joint = blocks(npu.joint, "layers_", HostWeights::NUM_JOINT);

    // ---------- Projections ----------
    // n_pad: N in the GEMM. The columns after n are zero.
    const auto weight = [&](auto& app, const std::string& name, size_t k, size_t n, size_t n_pad) {
        const auto values = read_bf16(plain / (name + "_weight_bf16_u16.bin"), k * n);
        auto b = app.template create_bo_buffer<dtype_out>(k * n_pad, WEIGHT);
        b.memset(0);
        for (size_t row = 0; row < k; ++row)
            std::memcpy(b.data() + row * n_pad, values.data() + row * n, n * sizeof(dtype_out));
        b.sync_to_device();
        return b;
    };
    s.caption_weight = weight(npu.caption_input, "cap_embedder_1", 2560, HIDDEN, WIDTH);
    s.image_weight = weight(*npu.image_input, "all_x_embedder_2-1", 64, HIDDEN, WIDTH);
    s.final_weight = weight(*npu.final_projection, "all_final_layer_2-1_linear", HIDDEN, 64, 512);
    s.caption_bias = read_bf16(plain / "cap_embedder_1_bias_bf16_u16.bin", HIDDEN);
    s.image_bias = read_bf16(plain / "all_x_embedder_2-1_bias_bf16_u16.bin", HIDDEN);
    s.final_bias = read_bf16(plain / "all_final_layer_2-1_linear_bias_bf16_u16.bin", 64);
    const auto norm = read_bf16(plain / "cap_embedder_0_weight_bf16_u16.bin", 2560);
    s.caption_norm.assign(norm.data(), norm.data() + norm.size());
    s.caption_padding = read_bf16(plain / "cap_pad_token_bf16_u16.bin", HIDDEN);

    s.modulation = make_modulation(npu, plain, run.lora);
    if (run.lora) run.lora->require_applied();
}

void make_buffers(HostNpu& npu, DenoiserBuffers& s) {
    // ---------- Projections ----------
    const size_t image_tokens = npu.image.tokens;
    s.caption_in = npu.caption_input.create_bo_buffer<dtype_out>(CAPTION * 2560, IN);
    s.caption_out = npu.caption_input.create_bo_buffer<dtype_out>(CAPTION * WIDTH, OUT);
    s.image_in = npu.image_input->create_bo_buffer<dtype_out>(image_tokens * 64, IN);
    s.image_out = npu.image_input->create_bo_buffer<dtype_out>(image_tokens * WIDTH, OUT);
    s.final_in = npu.final_projection->create_bo_buffer<dtype_out>(image_tokens * HIDDEN, IN);
    s.final_out = npu.final_projection->create_bo_buffer<dtype_out>(image_tokens * 512, OUT);

    // ---------- Blocks ----------
    BlockPrograms& joint = npu.joint;
    const size_t m = joint.gemm_rows;
    s.a = joint.qkvo.create_bo_buffer<uint8_t>(bfp_bytes(m * WIDTH), IN);
    s.c = joint.qkvo.create_bo_buffer<dtype_out>(m * WIDTH, OUT);
    s.k = joint.qkvo.create_bo_buffer<dtype_out>(m * WIDTH, OUT);
    s.up = joint.up.create_bo_buffer<dtype_out>(m * FF, OUT);
    s.gate = joint.up.create_bo_buffer<dtype_out>(m * FF, OUT);
    s.down_in = joint.down.create_bo_buffer<uint8_t>(bfp_bytes(m * FF), IN);
    s.a.memset(0);
    s.down_in.memset(0);

    // ---------- Attention ----------
    // Queries are padded to a multiple of 1536 rows, keys and values to 128. The padding stays zero.
    const auto attention = [](BlockPrograms& programs) {
        const size_t query_rows = (programs.tokens + 1535) / 1536 * 1536, capacity = (programs.tokens + 127) / 128 * 128;
        DenoiserBuffers::Attention b{capacity,
                                     programs.attention->create_bo_buffer<uint8_t>(bfp_bytes(query_rows * HIDDEN), IN),
                                     programs.attention->create_bo_buffer<uint8_t>(bfp_bytes(2 * capacity * HIDDEN), WEIGHT),
                                     programs.attention->create_bo_buffer<dtype_out>(query_rows * HIDDEN, OUT)};
        b.q.memset(0);
        b.kv.memset(0);
        return b;
    };
    s.caption_attention = attention(npu.caption);
    s.image_attention = attention(npu.image);
    s.joint_attention = attention(npu.joint);

    s.state = buffer<dtype_out>(joint.tokens * HIDDEN);
    s.caption_state = buffer<dtype_out>(CAPTION * HIDDEN);
}
}  // namespace

std::shared_ptr<DenoiserSetup> make_denoiser_setup(HostRun& run) {
    auto setup = std::make_shared<DenoiserSetup>();
    load_weights(run, *setup);
    make_buffers(*run.npu, *setup);
    make_rope(*setup, run.options->image_H / 16, run.options->image_W / 16);
    return setup;
}
