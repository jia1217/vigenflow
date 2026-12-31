// The text encoder: the first 27 layers of Qwen3-4B on 512 tokens.
//
// models/common/include/text_encoder/qwen3_encoder.hpp has the layers. The result is the outputs of
// layers 9, 18 and 27 side by side: [512][7680].
#include "pipeline.hpp"

#include "ops/bf16.hpp"
#include "ops/utils.hpp"
#include "text_encoder/qwen3_encoder.hpp"

// The official FLUX.2 Klein encoder applies the Qwen3 template with enable_thinking=False,
// which ends the text with an empty think block.
static std::string apply_chat_template(const std::string& prompt) {
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

void run_text_encoder(HostRun& run) {
    if (run.reuse_text) return;  // the same prompt again: its features are still in text_resources
    HostNpu& npu = *run.npu;
    buffer<dtype_out>& features = text_features(*run.text_resources);
    qwen3::Encoder encoder(npu.text);

    const auto stage_start = time_utils::now();
    const qwen3::Tokens tokens = qwen3::tokenize(*run.tokenizers.qwen.get(), apply_chat_template(run.options->prompt));
    encoder.run(tokens, [&](size_t layer, const buffer<dtype_out>& state) {
        if (layer % 9 != 0) return;
        constexpr size_t HIDDEN = qwen3::HIDDEN;
        for (size_t row = 0; row < qwen3::TOKENS; ++row)
            copy_bf16_to_bf16_avx512(state.data() + row * HIDDEN,
                                     features.data() + row * 3 * HIDDEN + (layer / 9 - 1) * HIDDEN, HIDDEN);
    });
    run.text_wall_ms = time_utils::duration_us(stage_start, time_utils::now()).first / 1000.0;
    print_progress_bar("Text Encoder", 0, 1, std::chrono::duration<double>(run.text_wall_ms / 1000.0));
    std::cout << std::endl;

    // Free 4.4 GB of text weights while the denoiser loads its own.
    run.text_cleanup = std::jthread([&npu] { npu.text.free(); });
}
