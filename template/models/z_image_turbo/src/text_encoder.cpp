// The text encoder: the first 35 of the 36 layers of Qwen3-4B on 512 tokens.
//
// models/common/include/text_encoder/qwen3_encoder.hpp has the layers. The result is the output of
// layer 35, [512][2560], and the number of real tokens.
#include "pipeline.hpp"

#include <cstring>

#include "ops/utils.hpp"
#include "text_encoder/qwen3_encoder.hpp"

static std::string apply_chat_template(const std::string& prompt) {
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

void run_text_encoder(HostRun& run) {
    if (run.reuse_text) return;  // the same prompt again: its features are still in text_resources
    HostNpu& npu = *run.npu;
    TextFeatures& features = text_features(*run.text_resources);
    qwen3::Encoder encoder(npu.text);

    const auto stage_start = time_utils::now();
    const qwen3::Tokens tokens = qwen3::tokenize(*run.tokenizers.qwen.get(), apply_chat_template(run.options->prompt));
    features.tokens = tokens.real();
    encoder.run(tokens, [&](size_t layer, const buffer<dtype_out>& state) {
        if (layer == HostNpu::NUM_TEXT_LAYERS)
            std::memcpy(features.values.data(), state.data(), features.values.size() * sizeof(dtype_out));
    });
    run.text_wall_ms = time_utils::duration_us(stage_start, time_utils::now()).first / 1000.0;
    print_progress_bar("Text Encoder", 0, 1, std::chrono::duration<double>(run.text_wall_ms / 1000.0));
    std::cout << std::endl;

    // Free the text weights while the denoiser loads its own.
    run.text_cleanup = std::jthread([&npu] { npu.text.free(); });
}
