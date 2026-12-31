// Loads the denoiser weights and creates its buffers. Nothing here depends on the prompt or the seed,
// and only the buffers depend on the image sizes.
#include "denoiser/denoiser_setup.hpp"

#include <cstring>

#include "denoiser/atb_layout.hpp"
#include "denoiser/latent.hpp"
#include "denoiser/rope.hpp"
#include "ops/bfp16.hpp"
#include "ops/weight_files.hpp"

namespace {
constexpr size_t HIDDEN = 3072, TEXT = TokenRows::text;

// BFP16 weights for the ATB GEMMs: read the file, merge the LoRA, reorder the blocks, upload.
class BlockWeights {
    const std::filesystem::path& dir_;
    lora_bfp::Lora* lora_;
    std::vector<uint8_t> file_;
public:
    BlockWeights(const std::filesystem::path& dir, lora_bfp::Lora* lora) : dir_(dir), lora_(lora) {}
    buffer<uint8_t> load(npu_app& app, const std::string& name, size_t k, size_t n) {
        const auto path = dir_ / (name + "_weight_BFP.bin");
        file_.resize(bfp_bytes(k * n));
        read_file(path, file_.data(), file_.size());
        if (lora_) lora_->merge(path, file_.data(), k, n);
        auto weight = app.create_bo_buffer<uint8_t>(file_.size(), 4);
        atb::retile_b(file_.data(), weight.data(), k, n);
        weight.sync_to_device();
        return weight;
    }
};

// Cosine and sine tables of the rotary embedding, [512 + image tokens][128].
void make_rope(DenoiserBuffers& s, const std::vector<ImageSize>& images, int live) {
    // A position has four axes: image number, row, column, text position.
    std::vector<int> ids(size_t(live) * 4, 0);
    int* id = ids.data();
    for (int i = 0; i < int(TEXT); ++i, id += 4) id[3] = i;
    for (size_t i = 0; i < images.size(); ++i)  // the output is image 0, the references 10, 20, ...
        for (int y = 0; y < images[i].h / 16; ++y)
            for (int x = 0; x < images[i].w / 16; ++x, id += 4) id[0] = int(i) * 10, id[1] = y, id[2] = x;
    std::vector<float> table(size_t(live) * 256);
    compute_rope_embeddings(ids.data(), live, {32, 32, 32, 32}, 2000.0f, table.data());
    s.rope_cos = buffer<float>(size_t(live) * 128);
    s.rope_sin = buffer<float>(size_t(live) * 128);
    build_pos_cs_from_pos_all_128(table.data(), s.rope_cos.data(), s.rope_sin.data(), live, 128);
}

buffer<uint8_t> packed(npu_app& app, size_t rows, size_t cols, int group) {
    auto b = app.create_bo_buffer<uint8_t>(bfp_bytes(rows * cols), group);
    b.memset(0);
    b.sync_to_device();  // or the CPU cache can write these zeros over the first result of the NPU
    return b;
}
constexpr int IN = 3, OUT = 5;  // kernel arguments of A and C
}  // namespace

std::shared_ptr<DenoiserSetup> load_denoiser_weights(HostRun& run) {
    HostNpu& npu = *run.npu;
    const std::filesystem::path& dir = run.denoising_weights_path;
    auto result = std::make_shared<DenoiserSetup>();
    DenoiserSetup& s = *result;

    // ---------- Block weights ----------
    BlockWeights weights(dir, run.lora);
    for (int i = 0; i < HostWeights::NUM_DOUBLE; ++i) {
        const std::string block = "transformer_blocks_" + std::to_string(i);
        DoubleStreamWeights w;
        w.text.q = weights.load(npu.text_qkvo, block + "_attn_add_q_proj", HIDDEN, HIDDEN);
        w.text.k = weights.load(npu.text_qkvo, block + "_attn_add_k_proj", HIDDEN, HIDDEN);
        w.text.v = weights.load(npu.text_qkvo, block + "_attn_add_v_proj", HIDDEN, HIDDEN);
        w.text.o = weights.load(npu.text_qkvo, block + "_attn_to_add_out", HIDDEN, HIDDEN);
        w.text.up = weights.load(npu.text_up, block + "_ff_context_linear_in", HIDDEN, 6 * HIDDEN);
        w.text.down = weights.load(npu.text_down, block + "_ff_context_linear_out", 3 * HIDDEN, HIDDEN);
        w.image.q = weights.load(npu.image_qkvo, block + "_attn_to_q", HIDDEN, HIDDEN);
        w.image.k = weights.load(npu.image_qkvo, block + "_attn_to_k", HIDDEN, HIDDEN);
        w.image.v = weights.load(npu.image_qkvo, block + "_attn_to_v", HIDDEN, HIDDEN);
        w.image.o = weights.load(npu.image_qkvo, block + "_attn_to_out_0", HIDDEN, HIDDEN);
        w.image.up = weights.load(npu.image_up.first, block + "_ff_linear_in", HIDDEN, 6 * HIDDEN);
        w.image.down = weights.load(npu.image_down.first, block + "_ff_linear_out", 3 * HIDDEN, HIDDEN);
        s.double_blocks.push_back(std::move(w));
    }
    for (int i = 0; i < HostWeights::NUM_SINGLE; ++i) {
        const std::string block = "single_transformer_blocks_" + std::to_string(i);
        SingleStreamWeights w;
        w.q = weights.load(npu.joint_qkv, block + "_attn_to_q", HIDDEN, HIDDEN);
        w.k = weights.load(npu.joint_qkv, block + "_attn_to_k", HIDDEN, HIDDEN);
        w.v = weights.load(npu.joint_qkv, block + "_attn_to_v", HIDDEN, HIDDEN);
        w.up = weights.load(npu.joint_up, block + "_attn_to_qkv_mlp_proj", HIDDEN, 6 * HIDDEN);
        w.out = weights.load(npu.joint_out.first, block + "_attn_to_out", 4 * HIDDEN, HIDDEN);
        s.single_blocks.push_back(std::move(w));
    }
    if (run.lora) run.lora->require_applied();

    // ---------- Input projections and final layer ----------
    const auto weight = [&](auto& app, const char* name, size_t count) {
        auto b = app.template create_bo_buffer<dtype_out>(count, 4);
        read_bf16(dir / (std::string(name) + "_weight_bf16_u16.bin"), b, count);
        b.sync_to_device();
        return b;
    };
    s.text_weight = weight(npu.text_input, "context_embedder", 7680 * HIDDEN);
    s.image_weight = weight(*npu.image_input, "x_embedder", 128 * HIDDEN);
    // The final GEMM has 512 columns. The weight fills the first 128, and the others are zero.
    const auto final_weight = read_bf16(dir / "final_layer_linear_weight_bf16_u16.bin", HIDDEN * 128);
    s.final_weight = npu.final_projection->create_bo_buffer<dtype_out>(HIDDEN * 512, 4);
    s.final_weight.memset(0);
    for (size_t k = 0; k < HIDDEN; ++k)
        std::memcpy(s.final_weight.data() + k * 512, final_weight.data() + k * 128, 128 * sizeof(dtype_out));
    s.final_weight.sync_to_device();

    s.modulation = make_modulation(npu, dir);
    return result;
}

void make_denoiser_buffers(DenoiserSetup& s, HostNpu& npu) {
    if (s.image_sizes == npu.image_sizes) return;
    static_cast<DenoiserBuffers&>(s) = {};  // free the old ones first
    s.image_sizes = npu.image_sizes;
    const TokenRows& rows = npu.rows;
    make_rope(s, npu.image_sizes, int(rows.live));

    // ---------- Input projections and final layer ----------
    s.text_in = npu.text_input.create_bo_buffer<dtype_out>(TEXT * 7680, IN);
    s.text_out = npu.text_input.create_bo_buffer<dtype_out>(TEXT * HIDDEN, OUT);
    s.image_in = npu.image_input->create_bo_buffer<dtype_out>(rows.image * 128, IN);
    s.image_out = npu.image_input->create_bo_buffer<dtype_out>(rows.image * HIDDEN, OUT);
    s.final_in = npu.final_projection->create_bo_buffer<dtype_out>(rows.output * HIDDEN, IN);
    s.final_out = npu.final_projection->create_bo_buffer<dtype_out>(rows.output * 512, OUT);

    // ---------- Block buffers ----------
    const auto stream = [&](npu_app& qkvo, npu_app& up, npu_app& down, size_t m, size_t down_m, size_t down_k) {
        return DenoiserSetup::Stream{packed(qkvo, m, HIDDEN, IN), packed(qkvo, m, HIDDEN, OUT),
                                     packed(qkvo, m, HIDDEN, OUT), packed(qkvo, m, HIDDEN, OUT),
                                     packed(up, m, 6 * HIDDEN, OUT), packed(down, down_m, down_k, IN),
                                     packed(down, down_m, HIDDEN, OUT)};
    };
    s.text = stream(npu.text_qkvo, npu.text_up, npu.text_down, rows.text_gemm, rows.text_down, 3 * HIDDEN);
    s.image = stream(npu.image_qkvo, npu.image_up.first, npu.image_down.first, rows.image_gemm, rows.image_gemm, 3 * HIDDEN);
    s.joint = stream(npu.joint_qkv, npu.joint_up, npu.joint_out.first, rows.joint_gemm, rows.joint_gemm, 4 * HIDDEN);

    // Queries are padded to a multiple of 1536 rows. Keys and values share one buffer.
    const size_t query_rows = (rows.attention + 1535) / 1536 * 1536;
    s.attention_q = npu.attention->create_bo_buffer<uint8_t>(bfp_bytes(query_rows * HIDDEN), 3);
    s.attention_kv = npu.attention->create_bo_buffer<uint8_t>(bfp_bytes(2 * rows.attention * HIDDEN), 4);
    s.attention_out = npu.attention->create_bo_buffer<dtype_out>(query_rows * HIDDEN, 5);
    s.attention_q.memset(0);
    s.attention_kv.memset(0);

    s.state = buffer<dtype_out>(rows.live * HIDDEN);
}
