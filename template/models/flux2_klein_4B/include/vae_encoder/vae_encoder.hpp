#pragma once
// The VAE encoder: a reference image -> denoiser tokens. It runs on the decoder's convolution arrays,
// plus a 512-channel array that also takes 256 input channels and three arrays for stride 2.
#include <immintrin.h>

#include "vae_decoder/vae_layers.hpp"

namespace runtime_shapes {
class VaeEncoder : VaeLayers {
public:
    // Every program and buffer for a height x width image is set up here.
    VaeEncoder(npu_manager& manager, const std::filesystem::path& weights, const std::filesystem::path& decoder_programs,
               const std::filesystem::path& programs, int height, int width)
        : VaeLayers(manager, weights, decoder_programs,
                    prepare_vae_weights(weights, LatentFormat::flux2, VaePart::encoder)) {
        spatial_ = std::make_unique<SpatialConv>(manager_, decoder_programs, programs);
        spatial_->prepare_encoder(height, width, programs);
    }

    // rgb: height * width * 3 bytes. The result has 64 channels at 1/8 of the size: 32 means, 32 variances.
    Tensor encode(const uint8_t* rgb, int height, int width) {
        auto p = own(conv_in(rgb, height, width));
        // GroupNorm and SiLU run on the cores with the convolution, except at the latent size.
        for (int block = 0; block < 4; ++block) {
            const std::string prefix = "encoder.down_blocks." + std::to_string(block);
            for (int r = 0; r < 2; ++r)
                p = resnet(std::move(p), prefix + ".resnets." + std::to_string(r), block < 3);
            if (block < 3) p = downsample_layer(p, prefix + ".downsamplers.0.conv");
        }
        p = resnet(std::move(p), "encoder.mid_block.resnets.0", false);
        p = own(attention(materialize(p), "encoder.mid_block.attentions.0"));
        p = resnet(std::move(p), "encoder.mid_block.resnets.1", false);
        return conv(conv(norm(materialize(p), "encoder.conv_norm_out", true), "encoder.conv_out"), "quant_conv");
    }

    // One token of 128 channels per 2x2 latent pixels, from the means, normalized with the statistics
    // of a batch norm (in the decoder's weight folder). The decoder's flux2_latent() undoes this.
    static void tokens(const Tensor& encoded, const std::filesystem::path& decoder_weights, uint16_t* out) {
        constexpr int channels = 32;
        const auto mean = read_values<uint16_t>(decoder_weights / "bn_running_mean_bf16_u16.bin", channels * 4);
        const auto var = read_values<uint16_t>(decoder_weights / "bn_running_var_bf16_u16.bin", channels * 4);
        const int h = encoded.h / 2, w = encoded.w / 2;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < channels; ++c)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) {
                            const int cc = c * 4 + dy * 2 + dx;
                            const float value =
                                fp(encoded.data[(size_t(y * 2 + dy) * encoded.w + x * 2 + dx) * 64 + c]);
                            out[(size_t(y) * w + x) * channels * 4 + cc] =
                                bf((value - fp(mean[cc])) / std::sqrt(fp(var[cc]) + 1e-4f));
                        }
    }

private:
    // The first convolution, 3 -> 128 channels, on the CPU. The arrays need 128 input channels or more.
    Tensor conv_in(const uint8_t* rgb, int height, int width) {
        constexpr int in = 3, out = 128;
        const auto weight = source("encoder_conv_in_weight_bf16_u16.bin", size_t(out) * in * 9);  // [out][in][3][3]
        const auto bias = source("encoder_conv_in_bias_bf16_u16.bin", out);
        alignas(64) float w[in][3][3][out], b[out], pixel[256];
        for (int o = 0; o < out; ++o) {
            b[o] = fp(bias[o]);
            for (int i = 0; i < in * 9; ++i) w[i / 9][i / 3 % 3][i % 3][o] = fp(weight[size_t(o) * in * 9 + i]);
        }
        // 0..255 to -1..1. One rounding, written out so that every compiler gives the same BF16 values.
        for (int v = 0; v < 256; ++v) pixel[v] = fp(bf(std::fma(float(v), 1 / 127.5f, -1.f)));

        Tensor result(height, width, out);
#pragma omp parallel for schedule(static)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                __m512 sum[out / 16];
                for (int v = 0; v < out / 16; ++v) sum[v] = _mm512_load_ps(b + v * 16);
                for (int i = 0; i < in; ++i)
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            const int yy = y + ky - 1, xx = x + kx - 1;
                            if (yy < 0 || yy >= height || xx < 0 || xx >= width) continue;
                            const __m512 value = _mm512_set1_ps(pixel[rgb[(size_t(yy) * width + xx) * in + i]]);
                            for (int v = 0; v < out / 16; ++v)
                                sum[v] = _mm512_fmadd_ps(value, _mm512_load_ps(w[i][ky][kx] + v * 16), sum[v]);
                        }
                uint16_t* row = result.data.data() + (size_t(y) * width + x) * out;
                for (int v = 0; v < out / 16; ++v)
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + v * 16), __m256i(_mm512_cvtneps_pbh(sum[v])));
            }
        return result;
    }
    // A 3x3 convolution with stride 2.
    Pending downsample_layer(const Pending& x, const std::string& name) {
        const auto& layer = manifest_.at("layers").at(name);
        const int co = layer.at("output_channels");
        const auto& native = native_weight(packed_weight(layer), x.c, co, 3, layer.at("k"), layer.at("n"), co);
        const auto bias = source(layer.at("bias"), co);
        const auto l = spatial_->begin_downsample(x.h, x.w, x.c);
        const uint16_t* residual = x.residual ? x.residual->data.data() : nullptr;
        const size_t line = size_t(x.w) * x.c;
#pragma omp parallel for schedule(static)
        for (int y = 0; y < x.h; ++y) {
            const uint16_t* src = x.values + y * x.row;
            auto* dst = l.image + y * l.row;
            if (!residual) {
                std::memcpy(dst, src, line * 2);
                continue;
            }
            const uint16_t* r = residual + y * line;
#pragma omp simd
            for (size_t i = 0; i < line; ++i) dst[i] = bf(fp(src[i]) + fp(r[i]));
        }
        spatial_->finish(l, native, bias);
        return result(l, co);
    }
};
}  // namespace runtime_shapes
