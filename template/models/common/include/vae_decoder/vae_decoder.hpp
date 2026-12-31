#pragma once
// The VAE decoder: latent -> image. One decoder serves every size.
#include "vae_decoder/shortcut_instructions.hpp"
#include "vae_decoder/vae_layers.hpp"
namespace runtime_shapes {
class VaeDecoder : VaeLayers {
public:
    // weights: the VAE folder. bundle: the folder with the VAE's xclbins/ and insts/.
    // keep_skip_input: see below. Every program and buffer for the image size is set up here.
    VaeDecoder(npu_manager& manager, const std::filesystem::path& weights, const std::filesystem::path& bundle,
               int height, int width, bool keep_skip_input, LatentFormat format)
        : VaeLayers(manager, weights, bundle, prepare_vae_weights(weights, format)) {
        format_ = format;
        keep_skip_input_ = keep_skip_input;
        spatial_ = std::make_unique<SpatialConv>(manager_, bundle);
        spatial_->prepare_fused(height, width);
        prepare_skips(bundle, height, width);
    }
    // Freeing the skip GEMMs' fourth-argument buffer (skip_in_) after its launches made the process's later
    // NPU work fail (CREATE_CTX 22, EXEC_CMD 114 or 2, in whatever ran next) in a worker that built and
    // freed one decoder per image. With keep_skip_input, a destroyed decoder hands that buffer on to the
    // next one of the same size instead (kept until the process exits).
    ~VaeDecoder() {
        if (keep_skip_input_ && skip_in_.size()) kept_skip_inputs().push_back(std::move(skip_in_));
    }

private:
    // The two 1x1 shortcuts run on their own array (fused_skip.xclbin): C = x * W + bias + conv2.
    // The host sets the number of rows M.
    struct SkipGemm {
        npu_app app;
        buffer<uint16_t> a, c, skip;
        buffer<uint8_t> b;
        size_t m;
    };
    struct SkipLayer {
        int ci, co, w;
        size_t pixels, chunk;
        std::unique_ptr<SkipGemm> full, tail;
        std::vector<uint16_t> bias;
    };
    std::map<std::string, SkipLayer> skip_layers_;
    // The two shortcut layers run at different times, so their A, C and Skip are one set,
    // sized for the larger layer; each launch writes its own bias rows first.
    buffer<uint16_t> skip_a_, skip_c_, skip_in_;
    bool keep_skip_input_ = false;
    LatentFormat format_ = LatentFormat::flux1;
    // Never destroyed: freed only at process exit, after the NPU device (see keep_skip_input).
    static std::vector<buffer<uint16_t>>& kept_skip_inputs() {
        static auto* kept = new std::vector<buffer<uint16_t>>;
        return *kept;
    }
    static constexpr size_t kSkipBias = 2048, kSkipABytes = 640ull << 20;  // A per launch at most 640 MiB
    void prepare_skips(const std::filesystem::path& bundle, int height, int width) {
        const size_t a_elems = std::max(skip_chunk(size_t(height / 2) * (width / 2), 512) * 512,
                                        skip_chunk(size_t(height) * width, 256) * 256) +
                               kSkipBias;
        const size_t c_elems = std::max(skip_chunk(size_t(height / 2) * (width / 2), 512) * 256,
                                        skip_chunk(size_t(height) * width, 256) * 128);
        prepare_skip(bundle, "decoder.up_blocks.2.resnets.0", height / 2, width / 2, 512, 256, "skip_256.txt", 262144,
                     a_elems, c_elems);
        prepare_skip(bundle, "decoder.up_blocks.3.resnets.0", height, width, 256, 128, "skip_128.txt", 1048576, a_elems,
                     c_elems);
    }
    static size_t skip_chunk(size_t pixels, int ci) {
        return std::min((pixels + 2047) / 2048 * 2048, kSkipABytes / (size_t(ci) * 2) / 2048 * 2048);
    }
    void prepare_skip(const std::filesystem::path& bundle, const std::string& name, int h, int w, int ci, int co,
                      const char* insts, size_t source_m, size_t a_elems, size_t c_elems) {
        const auto& layer = manifest_.at("layers").at(name + ".conv_shortcut");
        if (int(layer.at("input_channels")) != ci || int(layer.at("output_channels")) != co)
            throw std::runtime_error("VAE skip layer shape: " + name);
        const skip_runtime::Program program((bundle / "insts" / insts).string(), source_m, size_t(ci), size_t(co));
        std::vector<uint8_t> weight(size_t(ci) * co / 8 * 9);
        std::ifstream f(weights_ / layer.at("packed_weight").get<std::string>(), std::ios::binary);
        if (!f || !f.read(reinterpret_cast<char*>(weight.data()), std::streamsize(weight.size())))
            throw std::runtime_error("Missing VAE skip weight: " + name);
        const auto raw = source(layer.at("bias"), size_t(co));
        // Bias rows: per 128-wide panel, 8 copies; panels beyond N are zero.
        std::vector<uint16_t> bias(kSkipBias, 0);
        for (int panel = 0; panel < co / 128; ++panel)
            for (int r = 0; r < 8; ++r)
                std::memcpy(bias.data() + (size_t(panel) * 8 + r) * 128, raw.data() + size_t(panel) * 128, 256);
        SkipLayer layer_state{ci, co, w, size_t(h) * w, 0, nullptr, nullptr, bias};
        const size_t padded = (layer_state.pixels + 2047) / 2048 * 2048;
        layer_state.chunk = skip_chunk(layer_state.pixels, ci);
        auto make = [&](size_t m) {
            auto g = std::make_unique<SkipGemm>();
            g->m = m;
            npu_app_desc desc{(bundle / "xclbins/fused_skip.xclbin").string(),
                              "vae_skip_" + std::to_string(co) + "_" + std::to_string(m)};
            g->app = manager_.create_app(desc);
            g->app.fresh_context_per_run = true;
            g->app.instr_seq->from_words(program.build(m));
            if (skip_a_.size() == 0) {
                skip_a_ = g->app.create_bo_buffer<uint16_t>(a_elems, 3);
                skip_c_ = g->app.create_bo_buffer<uint16_t>(c_elems, 5);
                auto& kept = kept_skip_inputs();
                auto reuse = keep_skip_input_
                                 ? std::find_if(kept.begin(), kept.end(), [&](auto& b) { return b.size() == c_elems; })
                                 : kept.end();
                if (reuse != kept.end()) {
                    skip_in_ = std::move(*reuse);
                    kept.erase(reuse);
                } else
                    skip_in_ = g->app.create_bo_buffer<uint16_t>(c_elems, 6);
                std::memset(skip_a_.data(), 0, skip_a_.size() * 2);
                std::memset(skip_in_.data(), 0, skip_in_.size() * 2);
            }
            g->a = skip_a_;
            g->c = skip_c_;
            g->skip = skip_in_;
            g->b = g->app.create_bo_buffer<uint8_t>(weight.size(), 4);
            std::memcpy(g->b.data(), weight.data(), weight.size());
            g->b.sync_to_device();
            return g;
        };
        layer_state.full = make(layer_state.chunk);
        if (padded > layer_state.chunk && padded % layer_state.chunk)
            layer_state.tail = make(padded % layer_state.chunk);
        skip_layers_.emplace(name, std::move(layer_state));
    }
    // Rows past the layer's pixels only produce discarded outputs, so stale data there is harmless.
    void skip_launch(const SkipLayer& s, SkipGemm& g) {
        rt_profile::Scope _n("skip: syncs + NPU run");
        std::memcpy(g.a.data(), s.bias.data(), kSkipBias * 2);
        g.a.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, (g.m * s.ci + kSkipBias) * 2, 0);
        g.skip.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, g.m * s.co * 2, 0);
        g.app.instr_seq->sync();
        auto run = g.app.create_run(g.a, g.b, g.c, g.skip);
        run.start();
        if (run.wait() != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("VAE skip GEMM failed");
        g.c.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, g.m * s.co * 2, 0);
        _mm_mfence();  // see buffer.hpp sync_from_device()
    }
    // sum = keep * W + bias + conv2, in chunks of whole programs. keep is the block input
    // (dense), conv2 the block's second convolution (its C, possibly panel-strided).
    Tensor npu_skip(SkipLayer& s, const Tensor& keep, const uint16_t* conv2, size_t conv2_row, int conv2_physical,
                    int h, int w) {
        rt_profile::Scope _t("resnet: shortcut on skip design");
        Tensor sum(h, w, s.co);
        for (size_t first = 0; first < s.pixels;) {
            SkipGemm& g = (s.tail && s.pixels - first < s.chunk) ? *s.tail : *s.full;
            const size_t live = std::min(g.m, s.pixels - first);
#pragma omp parallel for schedule(static)
            for (size_t p = 0; p < live; ++p) {
                const size_t pixel = first + p, y = pixel / size_t(s.w), x = pixel % size_t(s.w);
                std::memcpy(g.a.data() + kSkipBias + p * s.ci, keep.data.data() + pixel * s.ci, size_t(s.ci) * 2);
                std::memcpy(g.skip.data() + p * s.co, conv2 + y * conv2_row + x * size_t(conv2_physical),
                            size_t(s.co) * 2);
            }
            skip_launch(s, g);
            std::memcpy(sum.data.data() + first * s.co, g.c.data(), live * s.co * 2);
            first += live;
        }
        return sum;
    }
    // Frees the pool's kept storage except blocks the size of x, the tensor size the next
    // block allocates (its residual copy), so a 2048² decode does not hold idle gigabytes.
    static void release_unused(const Pending& x) {
        TensorPool::instance().keep_only(PoolAllocator<uint16_t>::rounded(size_t(x.h) * x.w * x.c));
    }
    // Nearest 2x straight into A, then the plain 3x3. Past 64 rows per lane it runs in tiles.
    Pending upsample_layer(Pending x, const std::string& convolution) {
        const auto& layer = manifest_.at("layers").at(convolution);
        const int co = layer.at("output_channels"), k = layer.at("k"), n = layer.at("n");
        const int h = x.h * 2, w = x.w * 2;
        if (!spatial_->fits(h, co, false)) {
            Tensor up(h, w, x.c);
            // The input and its small copy are dead once up is filled: free them (and every
            // kept block but the output's size) before the convolution allocates its output.
            {
                auto small = materialize(x);
                x = Pending{};
#pragma omp parallel for schedule(static)
                for (int y = 0; y < up.h; ++y)
                    for (int col = 0; col < up.w; ++col)
                        std::memcpy(up.data.data() + (size_t(y) * up.w + col) * up.c,
                                    small.data.data() + (size_t(y / 2) * small.w + col / 2) * small.c, small.c * 2);
            }
            TensorPool::instance().keep_only(PoolAllocator<uint16_t>::rounded(size_t(h) * w * co));
            return own(conv(up, convolution));
        }
        const auto& packed = packed_weight(layer);
        const auto& native = native_weight(packed, x.c, co, 3, k, n);
        auto bias = source(layer.at("bias"), co);
        auto l = spatial_->begin(h, w, x.c, co, false);
        const uint16_t* residual = x.residual ? x.residual->data.data() : nullptr;
        const size_t line = size_t(x.w) * x.c;
        std::optional<rt_profile::Scope> _u;
        _u.emplace("upsample: CPU 2x into A");
#pragma omp parallel
        {
            std::vector<uint16_t> sum(line);
#pragma omp for schedule(static)
            for (int y = 0; y < x.h; ++y) {
                const uint16_t* src = x.values + y * x.row;
                if (residual) {
                    const uint16_t* r = residual + y * line;
#pragma omp simd
                    for (size_t i = 0; i < line; ++i) sum[i] = bf(fp(src[i]) + fp(r[i]));
                    src = sum.data();
                }
                auto* a = l.image + size_t(y * 2) * l.row;
                for (int p = 0; p < x.w; ++p) {
                    std::memcpy(a + size_t(p * 2) * x.c, src + size_t(p) * x.c, x.c * 2);
                    std::memcpy(a + size_t(p * 2 + 1) * x.c, src + size_t(p) * x.c, x.c * 2);
                }
                std::memcpy(a + l.row, a, size_t(w) * x.c * 2);
            }
        }
        _u.reset();
        spatial_->finish(l, native, bias);
        return result(l, co);
    }
    Pending decoder_resnet(Pending x, const std::string& name, bool fused) {
        // A shortcut that fits one skip launch: norm1's pass writes the block input
        // straight into the skip A, and the sum stays in the skip C for the next layer.
        if (auto skip = skip_layers_.find(name);
            skip != skip_layers_.end() && skip->second.pixels <= skip->second.chunk) {
            auto& s = skip->second;
            auto& g = *s.full;
            auto first = norm_layer(x, name + ".norm1", name + ".conv1", g.a.data() + kSkipBias, fused);
            x = Pending{};
            auto out = norm_layer(first, name + ".norm2", name + ".conv2", nullptr, fused);
            rt_profile::Scope _t("resnet: shortcut on skip design (one launch)");
            {
                rt_profile::Scope _c("skip: conv2 into Skip");
#pragma omp parallel for schedule(static)
                for (size_t p = 0; p < s.pixels; ++p) {
                    const size_t y = p / size_t(s.w), xx = p % size_t(s.w);
                    std::memcpy(g.skip.data() + p * s.co, out.values + y * out.row + xx * size_t(out.physical),
                                size_t(s.co) * 2);
                }
            }
            skip_launch(s, g);
            Pending p;
            p.values = g.c.data();
            p.h = out.h;
            p.w = out.w;
            p.c = s.co;
            p.physical = s.co;
            p.row = size_t(out.w) * s.co;
            return p;
        }
        if (auto skip = skip_layers_.find(name); skip != skip_layers_.end()) {
            Tensor keep(x.h, x.w, x.c);
            auto first = norm_layer(x, name + ".norm1", name + ".conv1", keep.data.data(), fused);
            x = Pending{};
            auto out = norm_layer(first, name + ".norm2", name + ".conv2", nullptr, fused);
            return own(npu_skip(skip->second, keep, out.values, out.row, out.physical, out.h, out.w));
        }
        return resnet(std::move(x), name, fused);
    }

public:
    // The decoder, layer by layer. GroupNorm and SiLU run on the cores with the convolution, except
    // at the latent size (before the first upsampling).
    Tensor decode(Tensor x) {
        const auto t_decode0 = std::chrono::steady_clock::now();
        if (format_ == LatentFormat::flux2) x = conv(x, "post_quant_conv");
        std::optional<rt_profile::Scope> _ci;
        _ci.emplace("decode: conv_in");
        auto p = own(conv(x, "decoder.conv_in"));
        _ci.reset();
        p = decoder_resnet(std::move(p), "decoder.mid_block.resnets.0", false);
        if (format_ != LatentFormat::z_image) p = own(attention(materialize(p), "decoder.mid_block.attentions.0"));
        p = decoder_resnet(std::move(p), "decoder.mid_block.resnets.1", false);
        for (int block = 0; block < 4; ++block) {
            const std::string prefix = "decoder.up_blocks." + std::to_string(block);
            for (int r = 0; r < 3; ++r) {
                p = decoder_resnet(std::move(p), prefix + ".resnets." + std::to_string(r), block > 0);
                release_unused(p);
            }
            if (block < 3) {
                p = upsample_layer(std::move(p), prefix + ".upsamplers.0.conv");
                release_unused(p);
            }
        }
        std::optional<rt_profile::Scope> _fo;
        _fo.emplace("decode: conv_norm_out+conv_out");
        auto final_out = materialize(norm_layer(p, "decoder.conv_norm_out", "decoder.conv_out", nullptr, true));
        _fo.reset();
        p = Pending{};
        TensorPool::instance().keep_only(0);
        rt_profile::dump(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count());
        return final_out;
    }
    // The denoised tokens hold 2x2 latent pixels each. Undo that, then the scale and shift of the latent.
    Tensor latent(const uint16_t* tokens, int height, int width) {
        if (format_ == LatentFormat::flux2) return flux2_latent(tokens, height, width);
        constexpr int channels = 16;
        Tensor x(height / 8, width / 8, channels);
        for (int y = 0; y < x.h; ++y)
            for (int col = 0; col < x.w; ++col)
                for (int c = 0; c < channels; ++c) {
                    int cc = c * 4 + (y % 2) * 2 + col % 2;
                    float value = fp(tokens[(size_t(y / 2) * (x.w / 2) + col / 2) * channels * 4 + cc]);
                    value = value / 0.3611f + 0.1159f;
                    x.data[(size_t(y) * x.w + col) * channels + c] = bf(value);
                }
        return x;
    }

private:
    // FLUX.2 normalizes its 128 packed channels with the statistics of a batch norm.
    Tensor flux2_latent(const uint16_t* tokens, int height, int width) {
        constexpr int channels = 32;
        const auto mean = source("bn_running_mean_bf16_u16.bin", channels * 4);
        const auto var = source("bn_running_var_bf16_u16.bin", channels * 4);
        Tensor x(height / 8, width / 8, channels);
        for (int y = 0; y < x.h; ++y)
            for (int col = 0; col < x.w; ++col)
                for (int c = 0; c < channels; ++c) {
                    int cc = c * 4 + (y % 2) * 2 + col % 2;
                    float value = fp(tokens[(size_t(y / 2) * (x.w / 2) + col / 2) * channels * 4 + cc]);
                    value = value * std::sqrt(fp(var[cc]) + 1e-4f) + fp(mean[cc]);
                    x.data[(size_t(y) * x.w + col) * channels + c] = bf(value);
                }
        return x;
    }
};
inline std::vector<uint8_t> image_bytes(const Tensor& x) {
    for (auto v : x.data)
        if ((v & 0x7f80) == 0x7f80) throw std::runtime_error("VAE produced a non-finite pixel");
    std::vector<uint8_t> out(x.data.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = uint8_t(std::nearbyint(std::clamp(fp(x.data[i]) * 0.5f + 0.5f, 0.f, 1.f) * 255));
    return out;
}
}  // namespace runtime_shapes
