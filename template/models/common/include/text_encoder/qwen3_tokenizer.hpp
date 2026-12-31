#pragma once
// Text to 512 token IDs for Qwen3. Each model wraps the prompt in its own chat template first.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "tokenizers_cpp.h"

namespace qwen3 {
struct Tokens {
    std::vector<int32_t> ids;   // 512, the padding after the real tokens
    std::vector<int32_t> mask;  // 1 for a real token
    size_t real() const { return size_t(std::count(mask.begin(), mask.end(), 1)); }
};

// Reads tokenizer.json on its own thread.
inline std::shared_future<std::unique_ptr<tokenizers::Tokenizer>> load_tokenizer(const std::filesystem::path& file) {
    return std::async(std::launch::async, [file] {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("Cannot open " + file.string());
        const std::string blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        return tokenizers::Tokenizer::FromBlobJSON(blob);
    }).share();
}

// Cuts the text after 512 tokens.
inline Tokens tokenize(tokenizers::Tokenizer& tokenizer, const std::string& text) {
    constexpr size_t length = 512;
    constexpr int32_t padding = 151643, limit = 151669;  // the special tokens (151644, ...) are below the limit too
    Tokens tokens;
    for (const int32_t id : tokenizer.Encode(text)) {
        if (tokens.ids.size() == length) break;
        tokens.ids.push_back(id < 0 || id >= limit ? padding : id);
        tokens.mask.push_back(1);
    }
    tokens.ids.resize(length, padding);
    tokens.mask.resize(length, 0);
    return tokens;
}
}  // namespace qwen3
