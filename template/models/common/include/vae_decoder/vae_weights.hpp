#pragma once
// VAE weights: read the packed files and lay them out for the NPU arrays.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "vae_decoder/latent_format.hpp"
namespace runtime_shapes {
inline float fp(uint16_t v) {
    return std::bit_cast<float>(uint32_t(v) << 16);
}
inline uint16_t bf(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <typename T>
std::vector<T> read_values(const std::filesystem::path& path, size_t count = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot read " + path.string());
    size_t bytes = f.tellg();
    if (bytes % sizeof(T) || (count && bytes != count * sizeof(T)))
        throw std::runtime_error("Wrong weight size: " + path.string());
    std::vector<T> result(bytes / sizeof(T));
    f.seekg(0);
    if (!f.read((char*)result.data(), bytes)) throw std::runtime_error("Short weight read: " + path.string());
    return result;
}
inline void encode8(const uint16_t* bits, uint8_t* out) {
    int maximum = 0;
    for (int j = 0; j < 8; ++j) maximum = std::max(maximum, (bits[j] >> 7) & 255);
    out[0] = maximum;
    for (int j = 0; j < 8; ++j) {
        int e = (bits[j] >> 7) & 255, s = (bits[j] & 127) | (e ? 128 : 0),
            shift = maximum == 0 ? 0 : maximum - std::max(e, 1) + 1;
        int m = shift > 8 ? 0 : s >> shift;
        if (shift > 0 && shift <= 8) {
            int rem = s & ((1 << shift) - 1), half = 1 << (shift - 1);
            m += rem > half || (rem == half && (m & 1));
        }
        out[j + 1] = uint8_t(int8_t(bits[j] & 0x8000 ? -std::min(m, 128) : std::min(m, 127)));
    }
}
// Lay the packed weights out for the NPU arrays, in memory. BFP16 layers are only
// reordered. Raw BF16 layers are quantized to the nearest even value first.
struct PreparedVaeWeights {
    nlohmann::json manifest;
    std::map<std::string, std::vector<uint8_t>> files;
};
enum class VaePart { decoder, encoder };  // the encoder is FLUX.2's
inline PreparedVaeWeights prepare_vae_weights(const std::filesystem::path& source, LatentFormat format,
                                              VaePart part = VaePart::decoder) {
    PreparedVaeWeights out;
    out.manifest = {{"layers", nlohmann::json::object()}, {"normalizations", nlohmann::json::object()}};
    auto& layers = out.manifest["layers"];
    auto& norms = out.manifest["normalizations"];
    auto underscored = [](std::string s) {
        std::replace(s.begin(), s.end(), '.', '_');
        return s;
    };
    // blocks: [n][k/8] records of 9 bytes, stored in pack() order (column, N1024, K64, N16, K8, row).
    auto layer = [&](const std::string& name, int ci, int co, int ks, const std::string& bias,
                     const std::vector<uint8_t>& blocks, int k, int n) {
        std::vector<uint8_t> data(blocks.size());
#pragma omp parallel for collapse(2) schedule(static)
        for (int nt = 0; nt < n / 16; ++nt)
            for (int kt = 0; kt < k / 64; ++kt) {
                int first = nt * 16, col = (first % 1024) / 128, group = first / 1024, sub = (first % 128) / 16;
                for (int kb = 0; kb < 8; ++kb)
                    for (int row = 0; row < 16; ++row) {
                        size_t offset =
                            (((((size_t(col) * (n / 1024) + group) * (k / 64) + kt) * 8 + sub) * 8 + kb) * 16 + row) *
                            9;
                        std::memcpy(data.data() + offset,
                                    blocks.data() + (size_t(first + row) * (k / 8) + kt * 8 + kb) * 9, 9);
                    }
            }
        const std::string file = underscored(name) + ".bfp";
        out.files[file] = std::move(data);
        layers[name] = {{"input_channels", ci}, {"output_channels", co}, {"kernel", ks}, {"k", k}, {"n", n},
                        {"weight", file},       {"bias", bias}};
    };
    // value(o,i,tap) of a [co][ci][ks*ks] BF16 weight; K runs tap-major, as raw_blocks().
    auto raw_layer = [&](const std::string& name, int ci, int co, int ks, const std::string& bias, auto value) {
        const int k = (ci * ks * ks + 511) / 512 * 512, n = (co + 1023) / 1024 * 1024;
        std::vector<uint8_t> blocks(size_t(n) * k / 8 * 9);
#pragma omp parallel for schedule(static)
        for (int o = 0; o < n; ++o)
            for (int b = 0; b < k / 8; ++b) {
                uint16_t bits[8];
                for (int j = 0; j < 8; ++j) {
                    const int c = b * 8 + j;
                    bits[j] = o < co && c < ci * ks * ks ? value(o, c % ci, c / ci) : 0;
                }
                encode8(bits, blocks.data() + (size_t(o) * (k / 8) + b) * 9);
            }
        layer(name, ci, co, ks, bias, blocks, k, n);
    };
    // BFP16 files hold [rows/128][tiles][8][8][16] records of 9 bytes. rows and source_k: the size in the file.
    auto bfp_layer = [&](const std::string& name, int ci, int co, int ks, const std::string& bias,
                         const std::string& file, int rows, int source_k) {
        const int k = (ci * ks * ks + 511) / 512 * 512, n = (co + 1023) / 1024 * 1024;
        const int tiles = source_k / 64 * ks * ks;
        const auto packed = read_values<uint8_t>(source / file, size_t(rows / 128) * tiles * 8 * 8 * 16 * 9);
        std::vector<uint8_t> blocks(size_t(n) * k / 8 * 9);
        for (int p = 0; p < rows / 128; ++p)
            for (int t = 0; t < tiles; ++t) {
                const int chunk = t / (ks * ks), tap = t % (ks * ks), logical = (tap * source_k + chunk * 64) / 8;
                if (p * 128 >= co || logical >= ci * ks * ks / 8) continue;
                for (int r = 0; r < std::min(128, co - p * 128); ++r)
                    for (int y = 0; y < 8; ++y)
                        std::memcpy(
                            blocks.data() + (size_t(p * 128 + r) * (k / 8) + logical + y) * 9,
                            packed.data() + ((((size_t(p) * tiles + t) * 8 + r / 16) * 8 + y) * 16 + r % 16) * 9, 9);
            }
        layer(name, ci, co, ks, bias, blocks, k, n);
    };
    auto flux_file = [&](const std::string& name) -> std::string {
        const std::string up2 = "decoder.up_blocks.2.resnets.", up3 = "decoder.up_blocks.3.resnets.";
        if (name.starts_with(up2) && name != up2 + "0.conv1")
            return "updecoder2_resnet" + name.substr(up2.size(), 1) + "_conv" + name.back() + "_chw1.bin";
        if (name == "decoder.up_blocks.2.upsamplers.0.conv") return "updecoder2_upsample_weights_BFP_chw1.bin";
        if (name == up3 + "0.conv1") return "updecoder3_resnet0_conv1_weight_BFP_chw1.bin";
        if (name == up3 + "0.conv2") return "updecoder3_resnet0_conv2_weight_BFP_no_padding_chw1.bin";
        if (name.starts_with(up3)) return underscored(name) + "_weight_BFP_1536_chw1.bin";
        return underscored(name) + "_weight_BFP_chw1.bin";
    };
    // Z-Image: no "decoder." and dashes for dots. Its packed weights are in the folder vae_bfp beside this one.
    const bool z_image = format == LatentFormat::z_image;
    auto file_prefix = [&](std::string name) {
        if (!z_image) return underscored(name);
        if (name.starts_with("decoder.")) name.erase(0, 8);
        std::replace(name.begin(), name.end(), '.', '-');
        return name;
    };
    const std::string raw_weight = z_image ? "-weight_u16.bin" : "_weight_bf16_u16.bin",
                      raw_bias = z_image ? "-bias_u16.bin" : "_bias_bf16_u16.bin";
    auto conv = [&](const std::string& name, int ci, int co, int ks) {
        const std::string prefix = file_prefix(name), raw = prefix + raw_weight, bias = prefix + raw_bias;
        const std::string packed = z_image   ? "../vae_bfp/" + prefix + "-weight_BFP_chw1.bin"
                                   : ks == 1 ? prefix + "_weight_BFP.bin"
                                             : flux_file(name);
        if (std::filesystem::exists(source / raw)) {
            const auto bits = read_values<uint16_t>(source / raw, size_t(co) * ci * ks * ks);
            raw_layer(name, ci, co, ks, bias,
                      [&](int o, int i, int tap) { return bits[(size_t(o) * ci + i) * ks * ks + tap]; });
        } else if (z_image)
            bfp_layer(name, ci, co, ks, bias, packed, (co + 127) / 128 * 128, ci);
        else
            bfp_layer(name, ci, co, ks, bias, packed, ks == 3 ? std::max(128, co) : 512, ks == 3 ? ci : 512);
        layers[name]["packed_weight"] = packed;  // the shortcut array reads the file as it is
    };
    auto norm = [&](const std::string& name) {
        const auto p = file_prefix(name);
        norms[name] = {{"weight", p + raw_weight}, {"bias", p + raw_bias}};
    };
    if (part == VaePart::encoder) {
        // The first convolution has 3 input channels and runs on the CPU (vae_encoder.hpp).
        const int widths[4] = {128, 256, 512, 512};
        int ci = 128;
        for (int b = 0; b < 4; ++b) {
            const std::string block = "encoder.down_blocks." + std::to_string(b);
            for (int r = 0; r < 2; ++r) {
                const auto name = block + ".resnets." + std::to_string(r);
                conv(name + ".conv1", ci, widths[b], 3);
                conv(name + ".conv2", widths[b], widths[b], 3);
                norm(name + ".norm1");
                norm(name + ".norm2");
                if (ci != widths[b]) conv(name + ".conv_shortcut", ci, widths[b], 1);
                ci = widths[b];
            }
            if (b < 3) conv(block + ".downsamplers.0.conv", ci, ci, 3);
        }
        for (int r = 0; r < 2; ++r)
            for (int c = 1; c <= 2; ++c) {
                const auto name = "encoder.mid_block.resnets." + std::to_string(r);
                conv(name + ".conv" + std::to_string(c), 512, 512, 3);
                norm(name + ".norm" + std::to_string(c));
            }
        const std::string attention = "encoder.mid_block.attentions.0";
        norm(attention + ".group_norm");
        for (const char qkvo : {'q', 'k', 'v', 'o'}) {
            const std::string name = attention + (qkvo == 'o' ? ".to_out.0" : std::string(".to_") + qkvo);
            const auto bits = read_values<uint16_t>(
                source / (std::string("encoder_mid_b1_attn_") + qkvo + "_weights_transposed.bin"), 512 * 512);
            raw_layer(name, 512, 512, 1, underscored(name) + "_bias_bf16_u16.bin",
                      [&](int o, int i, int) { return bits[size_t(o) * 512 + i]; });
        }
        norm("encoder.conv_norm_out");
        conv("encoder.conv_out", 512, 64, 3);
        conv("quant_conv", 64, 64, 1);
        return out;
    }
    int ci = format == LatentFormat::flux2 ? 32 : 16;
    if (format == LatentFormat::flux2) conv("post_quant_conv", 32, 32, 1);
    conv("decoder.conv_in", ci, 512, 3);
    for (int r = 0; r < 2; ++r)
        for (int c = 1; c <= 2; ++c) {
            const auto name = "decoder.mid_block.resnets." + std::to_string(r);
            conv(name + ".conv" + std::to_string(c), 512, 512, 3);
            norm(name + ".norm" + std::to_string(c));
        }
    ci = 512;
    const int widths[4] = {512, 512, 256, 128};
    for (int b = 0; b < 4; ++b) {
        const int co = widths[b];
        for (int r = 0; r < 3; ++r) {
            const auto name = "decoder.up_blocks." + std::to_string(b) + ".resnets." + std::to_string(r);
            conv(name + ".conv1", ci, co, 3);
            conv(name + ".conv2", co, co, 3);
            norm(name + ".norm1");
            norm(name + ".norm2");
            if (ci != co) conv(name + ".conv_shortcut", ci, co, 1);
            ci = co;
        }
        if (b < 3) conv("decoder.up_blocks." + std::to_string(b) + ".upsamplers.0.conv", co, co, 3);
    }
    norm("decoder.conv_norm_out");
    conv("decoder.conv_out", 128, 3, 3);
    if (z_image) return out;
    const std::string attn = "decoder.mid_block.attentions.0";
    norm(attn + ".group_norm");
    for (const char qkv : {'q', 'k', 'v'}) {
        // Row 0 is the bias; rows 512.. hold the transposed weight.
        const auto v = read_values<uint16_t>(source / (std::string("vae_mid_b1_attn1_") + qkv + "_weights_packed.bin"),
                                             1024 * 512);
        const std::string bias = std::string("attention_") + qkv + "_bias.bin";
        out.files[bias].assign(reinterpret_cast<const uint8_t*>(v.data()),
                               reinterpret_cast<const uint8_t*>(v.data() + 512));
        raw_layer(attn + ".to_" + qkv, 512, 512, 1, "@" + bias,
                  [&](int o, int i, int) { return v[size_t(512 + i) * 512 + o]; });
    }
    const auto proj = read_values<uint16_t>(source / "vae_mid_b1_attn1_out_weights_transposed.bin", 512 * 512);
    raw_layer(attn + ".to_out.0", 512, 512, 1, underscored(attn) + "_to_out_0_bias_bf16_u16.bin",
              [&](int o, int i, int) { return proj[size_t(o) * 512 + i]; });
    return out;
}
}  // namespace runtime_shapes
