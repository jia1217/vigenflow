#pragma once
// The Qwen3-4B text encoder of FLUX.2 klein and Z-Image, on 512 tokens.
//
//   each layer  1. RMSNorm, then Q, K and V                    mm_nk512.xclbin
//               2. RMSNorm of Q and K, rotary embedding, attention   CPU
//               3. output projection, residual                 mm_nk512.xclbin
//               4. RMSNorm, then up * SiLU(gate), down, residual     mm_nk512.xclbin
//
// The GEMMs read packed BFP16 A and B and return row-major BF16 C. The models differ in the number of
// layers and in the layers whose output they use.
#include <algorithm>
#include <filesystem>
#include <memory>
#include <vector>

#include "ops/bf16.hpp"
#include "ops/bfp16.hpp"
#include "ops/launch.hpp"
#include "ops/weight_files.hpp"
#include "runtime/npu_utils.hpp"
#include "text_encoder/qwen3_ops.hpp"
#include "text_encoder/qwen3_tokenizer.hpp"
#include "text_encoder/weight_layout.hpp"

namespace qwen3 {
inline constexpr size_t TOKENS = 512, HIDDEN = 2560, HEADS = 32, KV_HEADS = 8, HEAD = 128;
inline constexpr size_t Q_COLS = HEADS * HEAD, KV_COLS = KV_HEADS * HEAD, FF = 9728, VOCABULARY = 151936;
// N of the GEMMs whose real width (2560 or 9728) is not a multiple of 1024.
inline constexpr size_t HIDDEN_PAD = 3072, FF_PAD = 10240;

// The NPU programs, and the weights while they are loaded.
struct Model {
    struct Layer {
        buffer<uint8_t> q, k, v, o, up, gate, down;  // in NPU buffers
        buffer<dtype_out> input_norm, q_norm, k_norm, post_attention_norm;
    };
    npu_app q, kv, o, up, gate, down;  // one instruction file per shape (M = 512)
    std::vector<Layer> layers;
    std::vector<uint16_t> embed_tokens;

    // programs: the folder with xclbins/ and insts/.
    void open(npu_manager& manager, const std::filesystem::path& programs) {
        const auto program = [&](const std::string& insts) {
            npu_app_desc desc;
            desc.xclbin_name = (programs / "xclbins/mm_nk512.xclbin").string();
            desc.app_name = insts;
            npu_app app = manager.create_app(desc);
            app.instr_seq->from_file((programs / "insts" / (insts + ".txt")).string());
            return app;
        };
        q = program("mm_nk512_M512_K2560_N4096");
        kv = program("mm_nk512_M512_K2560_N1024");
        o = program("mm_nk512_M512_K4096_N3072");
        up = program("mm_nk512_M512_K2560_N10240");
        gate = program("mm_nk512_M512_K2560_N10240_silu");  // SiLU on the NPU
        down = program("mm_nk512_M512_K9728_N3072");
    }

    // packed: the folder with the BFP16 matrices. plain: the folder with the embedding and the norms.
    void load(int count, const std::filesystem::path& packed, const std::filesystem::path& plain) {
        // The buffers are created here one at a time, and their files are read in parallel below.
        layers = std::vector<Layer>(count);
        std::vector<BfpWeightFill> fills;
        for (int i = 0; i < count; ++i) {
            Layer& layer = layers[i];
            // n_pad: N in the GEMM. Its output is n_pad columns wide, and the CPU reads the first n.
            const auto matrix = [&](npu_app& app, buffer<uint8_t>& dst, const std::string& name, int k, int n, int n_pad) {
                const auto file = layer_file(packed, "layers_", i, name + "_weight_BFP.bin");
                const size_t bytes = bfp_bytes(size_t(k) * n_pad);
                dst = app.create_bo_buffer<uint8_t>(bytes, 4);
                if (n == n_pad) {
                    fills.push_back({file, dst.data(), bytes, 0, 0, 0});
                    return;
                }
                const auto ready = layer_file(packed, "layers_", i, name + "_weight_BFP_npu.bin");
                std::error_code error;
                if (std::filesystem::file_size(ready, error) == bytes && !error)
                    fills.push_back({ready, dst.data(), bytes, 0, 0, 0});
                else fills.push_back({file, dst.data(), 0, k, n, n_pad});
            };
            matrix(q, layer.q, "_self_attn_q_proj", 2560, 4096, 4096);
            matrix(kv, layer.k, "_self_attn_k_proj", 2560, 1024, 1024);
            matrix(kv, layer.v, "_self_attn_v_proj", 2560, 1024, 1024);
            matrix(o, layer.o, "_self_attn_o_proj", 4096, 2560, 3072);
            matrix(up, layer.up, "_mlp_up_proj", 2560, 9728, 10240);
            matrix(gate, layer.gate, "_mlp_gate_proj", 2560, 9728, 10240);
            matrix(down, layer.down, "_mlp_down_proj", 9728, 2560, 3072);
            const auto norm = [&](const char* name, size_t size) {
                return read_bf16(layer_file(plain, "layers_", i, std::string(name) + "_weight_bf16_u16.bin"), size);
            };
            layer.input_norm = norm("_input_layernorm", HIDDEN);
            layer.q_norm = norm("_self_attn_q_norm", HEAD);
            layer.k_norm = norm("_self_attn_k_norm", HEAD);
            layer.post_attention_norm = norm("_post_attention_layernorm", HIDDEN);
        }
        fill_bfp_weights(fills);
        for (Layer& layer : layers)
            for (auto* weight : {&layer.q, &layer.k, &layer.v, &layer.o, &layer.up, &layer.gate, &layer.down})
                weight->sync_to_device();

        embed_tokens.resize(VOCABULARY * HIDDEN);
        read_file(plain / "embed_tokens_weight_bf16_u16.bin", embed_tokens.data(), embed_tokens.size() * 2);
    }
    void free() {
        layers = {};
        embed_tokens = {};
    }
};

// The buffers of one run. They are created before the run starts, so its timer leaves them out.
class Encoder {
    Model& npu;
    buffer<uint8_t> qkv_in = npu.q.create_bo_buffer<uint8_t>(bfp_bytes(TOKENS * HIDDEN), 3);
    buffer<dtype_out> q_out = npu.q.create_bo_buffer<dtype_out>(TOKENS * Q_COLS, 5);
    buffer<dtype_out> k_out = npu.kv.create_bo_buffer<dtype_out>(TOKENS * KV_COLS, 5);
    buffer<dtype_out> v_out = npu.kv.create_bo_buffer<dtype_out>(TOKENS * KV_COLS, 5);
    buffer<uint8_t> o_in = npu.o.create_bo_buffer<uint8_t>(bfp_bytes(TOKENS * Q_COLS), 3);
    buffer<dtype_out> o_out = npu.o.create_bo_buffer<dtype_out>(TOKENS * HIDDEN_PAD, 5);
    buffer<uint8_t> mlp_in = npu.up.create_bo_buffer<uint8_t>(bfp_bytes(TOKENS * HIDDEN), 3);
    buffer<dtype_out> up_out = npu.up.create_bo_buffer<dtype_out>(TOKENS * FF_PAD, 5);
    buffer<dtype_out> gate_out = npu.gate.create_bo_buffer<dtype_out>(TOKENS * FF_PAD, 5);
    buffer<uint8_t> down_in = npu.down.create_bo_buffer<uint8_t>(bfp_bytes(TOKENS * FF), 3);
    buffer<dtype_out> down_out = npu.down.create_bo_buffer<dtype_out>(TOKENS * HIDDEN_PAD, 5);

    buffer<dtype_out> state{TOKENS * HIDDEN}, residual{TOKENS * HIDDEN}, normed{TOKENS * HIDDEN};
    buffer<dtype_out> q{TOKENS * Q_COLS}, q_heads{TOKENS * Q_COLS}, k{TOKENS * KV_COLS}, kv_heads{TOKENS * KV_COLS};
    buffer<dtype_out> k_all{TOKENS * Q_COLS}, v_all{TOKENS * Q_COLS};
    buffer<dtype_out> attention{TOKENS * Q_COLS}, attention_rows{TOKENS * Q_COLS}, mlp{TOKENS * FF};

    static bfloat16_t* bits(buffer<dtype_out>& b) { return reinterpret_cast<bfloat16_t*>(b.data()); }

    // One GEMM whose A is already on the NPU.
    static void project(npu_app& app, buffer<uint8_t>& a, buffer<uint8_t>& weight, buffer<dtype_out>& c, const char* name) {
        launch(app, a, weight, c, name);
        c.sync_from_device();
    }

public:
    explicit Encoder(Model& model) : npu(model) {}

    // after_layer(i, state) reads the output of layer i (from 1), [512][2560].
    template <class AfterLayer>
    void run(const Tokens& tokens, AfterLayer&& after_layer) {
        // ---------- Tokens, positions, attention mask ----------
        const size_t num_real = tokens.real();
        embed_tokens_forward(tokens.ids.data(), int(TOKENS), npu.embed_tokens.data(), VOCABULARY, int(HIDDEN), 0, bits(state), 1);

        std::vector<int> positions(TOKENS);
        for (size_t i = 0; i < TOKENS; ++i) positions[i] = int(i);
        buffer<dtype_out> cos_table(TOKENS * HEAD), sin_table(TOKENS * HEAD);
        compute_rope_embeddings_bf16(positions.data(), 1, TOKENS, HEAD, 1000000.0, 1.0, bits(cos_table), bits(sin_table));

        // A token reads the real tokens up to itself.
        const auto mask = std::make_unique<bool[]>(TOKENS * TOKENS);
        for (size_t i = 0; i < TOKENS; ++i)
            for (size_t j = 0; j < TOKENS; ++j) mask[i * TOKENS + j] = j <= i && j < num_real;

        for (size_t i = 0; i < npu.layers.size(); ++i) {
            Model::Layer& layer = npu.layers[i];
            // ---------- 1. Q, K and V ----------
            qwen3_rmsnorm_avx512(bits(state), bits(layer.input_norm), bits(normed), TOKENS, HIDDEN, 1e-6f);
            pack_a_bfp16_avx512(normed.data(), qkv_in.data(), TOKENS, HIDDEN);
            qkv_in.sync_to_device();
            project(npu.q, qkv_in, layer.q, q_out, "text Q");
            project(npu.kv, qkv_in, layer.k, k_out, "text K");
            project(npu.kv, qkv_in, layer.v, v_out, "text V");

            // ---------- 2. Attention: 32 query heads, 8 key and value heads ----------
            qwen3_rmsnorm_head_avx512(bits(q_out), bits(layer.q_norm), bits(q), TOKENS, Q_COLS, HEAD, 1e-6f);
            reshape_q(bits(q), bits(q_heads), TOKENS, HEADS, HEAD);
            apply_rope_avx512(bits(q_heads), bits(cos_table), bits(sin_table), bits(q), HEADS, TOKENS, HEAD);
            qwen3_rmsnorm_head_avx512(bits(k_out), bits(layer.k_norm), bits(k), TOKENS, KV_COLS, HEAD, 1e-6f);
            reshape_q(bits(k), bits(kv_heads), TOKENS, KV_HEADS, HEAD);
            apply_rope_avx512(bits(kv_heads), bits(cos_table), bits(sin_table), bits(k), KV_HEADS, TOKENS, HEAD);
            repeat_kv_only(bits(k), bits(k_all), TOKENS, HEADS, KV_HEADS, HEAD);
            reshape_q(bits(v_out), bits(kv_heads), TOKENS, KV_HEADS, HEAD);
            repeat_kv_only(bits(kv_heads), bits(v_all), TOKENS, HEADS, KV_HEADS, HEAD);
            scaled_dot_product_attention_omp(bits(q), bits(k_all), bits(v_all), mask.get(), bits(attention), 1, HEADS,
                                             TOKENS, HEAD);
            reshape_attention_out(bits(attention), bits(attention_rows), TOKENS, HEADS, HEAD);

            // ---------- 3. Output projection ----------
            pack_a_bfp16_avx512(attention_rows.data(), o_in.data(), TOKENS, Q_COLS);
            o_in.sync_to_device();
            project(npu.o, o_in, layer.o, o_out, "text output");
            add_avx512_bf16_pitched(state.data(), o_out.data(), residual.data(), TOKENS, HIDDEN, HIDDEN, HIDDEN_PAD);

            // ---------- 4. MLP ----------
            qwen3_rmsnorm_avx512(bits(residual), bits(layer.post_attention_norm), bits(normed), TOKENS, HIDDEN, 1e-6f);
            pack_a_bfp16_avx512(normed.data(), mlp_in.data(), TOKENS, HIDDEN);
            mlp_in.sync_to_device();
            project(npu.up, mlp_in, layer.up, up_out, "text MLP up");
            project(npu.gate, mlp_in, layer.gate, gate_out, "text MLP gate");
            for (size_t row = 0; row < TOKENS; ++row)
                bf16_mul_avx512(bits(mlp) + row * FF, bits(up_out) + row * FF_PAD, bits(gate_out) + row * FF_PAD, FF);
            pack_a_bfp16_avx512(mlp.data(), down_in.data(), TOKENS, FF);
            down_in.sync_to_device();
            project(npu.down, down_in, layer.down, down_out, "text MLP down");
            add_avx512_bf16_pitched(residual.data(), down_out.data(), state.data(), TOKENS, HIDDEN, HIDDEN, HIDDEN_PAD);

            after_layer(i + 1, std::as_const(state));
        }
    }
};
}  // namespace qwen3
