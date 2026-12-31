#include "weights.hpp"

#include "ops/weight_files.hpp"

HostWeights load_host_weights(const std::filesystem::path& dir) {
    const auto norm = [&](const char* prefix, int layer, const char* q, const char* k) {
        return QkNorm{read_bf16(layer_file(dir, prefix, layer, std::string(q) + "_weight_bf16_u16.bin"), 128),
                      read_bf16(layer_file(dir, prefix, layer, std::string(k) + "_weight_bf16_u16.bin"), 128)};
    };
    HostWeights weights;
    for (int i = 0; i < HostWeights::NUM_DOUBLE; ++i) {
        weights.double_text.push_back(norm("transformer_blocks_", i, "_attn_norm_added_q", "_attn_norm_added_k"));
        weights.double_image.push_back(norm("transformer_blocks_", i, "_attn_norm_q", "_attn_norm_k"));
    }
    for (int i = 0; i < HostWeights::NUM_SINGLE; ++i)
        weights.single.push_back(norm("single_transformer_blocks_", i, "_attn_norm_q", "_attn_norm_k"));
    return weights;
}
