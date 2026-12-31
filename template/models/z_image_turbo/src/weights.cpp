#include "weights.hpp"

#include "model.hpp"
#include "ops/weight_files.hpp"

std::filesystem::path plain_weights(const std::filesystem::path& denoising_weights_path) {
    return denoising_weights_path.parent_path() / model::plain_denoising_weights;
}

HostWeights load_host_weights(const std::filesystem::path& denoising_weights_path) {
    const std::filesystem::path dir = plain_weights(denoising_weights_path);
    const auto blocks = [&](const char* prefix, int count) {
        std::vector<BlockNorms> result;
        for (int i = 0; i < count; ++i) {
            const auto read = [&](const std::string& name, size_t size) {
                const auto values = read_bf16(layer_file(dir, prefix, i, name + "_weight_bf16_u16.bin"), size);
                return std::vector<float>(values.data(), values.data() + size);
            };
            result.push_back({read("_attention_norm1", 3840), read("_attention_norm2", 3840),
                              read("_ffn_norm1", 3840), read("_ffn_norm2", 3840),
                              read("_attention_norm_q", 128), read("_attention_norm_k", 128)});
        }
        return result;
    };
    return {blocks("context_refiner_", HostWeights::NUM_CAPTION), blocks("noise_refiner_", HostWeights::NUM_IMAGE),
            blocks("layers_", HostWeights::NUM_JOINT)};
}
