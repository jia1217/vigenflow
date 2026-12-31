#pragma once
// Weight files: one BF16 tensor per *_bf16_u16.bin, one packed BFP16 matrix per *_BFP.bin.
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include "ops/typedef.hpp"

// <folder>/<prefix><layer><suffix>
inline std::filesystem::path layer_file(const std::filesystem::path& folder, const char* prefix, int layer,
                                        const std::string& suffix) {
    return folder / (prefix + std::to_string(layer) + suffix);
}

inline void read_file(const std::filesystem::path& path, void* dst, size_t bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    in.read(static_cast<char*>(dst), std::streamsize(bytes));
    if (size_t(in.gcount()) != bytes) throw std::runtime_error("Short read: " + path.string());
}

inline void read_bf16(const std::filesystem::path& path, buffer<dtype_out>& dst, size_t count) {
    if (count > dst.size()) throw std::runtime_error("Weight does not fit its buffer: " + path.string());
    read_file(path, dst.data(), count * sizeof(dtype_out));
}

inline buffer<dtype_out> read_bf16(const std::filesystem::path& path, size_t count) {
    buffer<dtype_out> values(count);
    read_bf16(path, values, count);
    return values;
}
