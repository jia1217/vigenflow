#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <nlohmann/json.hpp>
#include "runtime/npu_utils.hpp"
#include "vae_decoder/pointwise_instructions.hpp"
#include "vae_decoder/conv_arrays.hpp"
#include "vae_decoder/vae_weights.hpp"
#include "vae_decoder/step_profile.hpp"
namespace runtime_shapes {
inline float silu(float v) {
    if (v < 0) {
        float e = std::exp(v);
        return v * e / (1 + e);
    }
    return v / (1 + std::exp(-v));
}
inline const std::array<uint32_t, 65536>& silu_bf16_table() {
    static const auto table = []() {
        std::array<uint32_t, 65536> a{};
        for (size_t i = 0; i < a.size(); ++i) a[i] = bf(silu(fp(uint16_t(i))));
        return a;
    }();
    return table;
}
struct Tensor {
    int h, w, c;
    TensorStorage data;
    Tensor(int h_, int w_, int c_) : h(h_), w(w_), c(c_), data(size_t(h) * w * c) {}
    Tensor(int h_, int w_, int c_, TensorStorage&& values) : h(h_), w(w_), c(c_), data(std::move(values)) {}
    size_t pixels() const { return size_t(h) * w; }
};
inline void group_statistics(const Tensor& in, double* means, double* inv) {
    constexpr int groups = 32;
    const int group_ch = in.c / groups;
    // Keep all 32 groups of a pixel block in cache instead of
    // sweeping the complete image separately for every group.
    constexpr size_t block = 256;
    const size_t blocks = (in.pixels() + block - 1) / block;
    std::vector<std::array<double, groups * 2>> partial(blocks);
#pragma omp parallel for schedule(static)
    for (size_t b = 0; b < blocks; ++b)
        for (int g = 0; g < groups; ++g) {
            double sums[16]{}, squares[16]{};
            for (size_t p = b * block; p < std::min(in.pixels(), (b + 1) * block); ++p) {
#pragma omp simd
                for (int c = 0; c < group_ch; ++c) {
                    double v = fp(in.data[p * in.c + g * group_ch + c]);
                    sums[c] += v;
                    squares[c] += v * v;
                }
            }
            for (int c = 0; c < group_ch; ++c) {
                partial[b][g] += sums[c];
                partial[b][g + groups] += squares[c];
            }
        }
    for (int g = 0; g < groups; ++g) {
        double sum = 0, sq = 0;
        for (const auto& p : partial) {
            sum += p[g];
            sq += p[g + groups];
        }
        double count = double(in.pixels()) * group_ch;
        means[g] = sum / count;
        inv[g] = 1 / std::sqrt(std::max(0., sq / count - means[g] * means[g]) + 1e-6);
    }
}
// Generate B directly in column/N1024/K64/N16/K8/N16 order.
template <class Value>
void pack_matrix(uint8_t* out, int k, int n, Value value) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int nt = 0; nt < n / 16; ++nt)
        for (int kt = 0; kt < k / 64; ++kt) {
            int first = nt * 16, col = (first % 1024) / 128, group = first / 1024, sub = (first % 128) / 16;
            for (int kb = 0; kb < 8; ++kb)
                for (int row = 0; row < 16; ++row) {
                    uint16_t bits[8];
                    for (int j = 0; j < 8; ++j) bits[j] = value(first + row, kt * 64 + kb * 8 + j);
                    size_t offset =
                        (((((size_t(col) * (n / 1024) + group) * (k / 64) + kt) * 8 + sub) * 8 + kb) * 16 + row) * 9;
                    encode8(bits, out + offset);
                }
        }
}
// The layers that the VAE decoder and encoder have in common.
class VaeLayers {
protected:
    using Json = nlohmann::json;
    // First member, so it closes after every other member has been freed.
    TensorPool::Scope reuse_storage_;
    npu_manager& manager_;
    std::filesystem::path weights_;
    Json manifest_;
    vae_matmul_runtime::Template plan_;
    std::string xclbin_;
    struct Gemm {
        npu_app app;
        buffer<uint16_t> a, c;
        buffer<uint8_t> b;
        size_t m, k, n;
        // external_a / external_c: an existing BO of at least m*k / m*n elements instead of a new one.
        Gemm(npu_manager& manager, const std::string& xclbin, const vae_matmul_runtime::Template& plan, size_t m_,
             size_t k_, size_t n_, buffer<uint16_t>* external_a = nullptr, buffer<uint16_t>* external_c = nullptr)
            : m(m_), k(k_), n(n_) {
            npu_app_desc desc{xclbin,
                              "runtime_vae_" + std::to_string(m) + "_" + std::to_string(k) + "_" + std::to_string(n)};
            app = manager.create_app(desc);
            app.fresh_context_per_run = true;
            app.instr_seq->from_words(plan.build(m, k, n));
            if (external_a)
                a = *external_a;
            else {
                a = app.create_bo_buffer<uint16_t>(m * k, 3);
                std::fill(a.data(), a.data() + a.size(), 0);
            }
            b = app.create_bo_buffer<uint8_t>(k * n / 8 * 9, 4);
            c = external_c ? *external_c : app.create_bo_buffer<uint16_t>(m * n, 5);
        }
        std::map<std::string, buffer<uint8_t>> weights;
        void run(buffer<uint8_t>* weights = nullptr) {
            a.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, m * k * 2, 0);
            app.instr_seq->sync();
            auto run = app.create_run(a, weights ? *weights : b, c);
            run.start();
            if (run.wait() != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("VAE GEMM failed");
            c.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, m * n * 2, 0);
            _mm_mfence();
        }  // fence: see buffer.hpp sync_from_device()
    };
    std::map<std::tuple<size_t, size_t, size_t>, std::unique_ptr<Gemm>> gemms_;
    Gemm& gemm(size_t m, size_t k, size_t n) {
        auto key = std::make_tuple(m, k, n);
        auto& ptr = gemms_[key];
        if (!ptr) ptr = std::make_unique<Gemm>(manager_, xclbin_, plan_, m, k, n);
        return *ptr;
    }
    std::vector<uint8_t> bytes_, native_weight_;
    std::map<std::string, std::vector<uint8_t>> prepared_;  // weight file -> bytes, from prepare_vae_weights()
    template <class T>
    std::vector<T> load(const std::filesystem::path& path, size_t count) {
        const auto file = prepared_.find(path.string());
        if (file == prepared_.end()) return read_values<T>(path, count);
        if (file->second.size() % sizeof(T) || (count && file->second.size() != count * sizeof(T)))
            throw std::runtime_error("Wrong weight size: " + path.string());
        std::vector<T> result(file->second.size() / sizeof(T));
        std::memcpy(result.data(), file->second.data(), file->second.size());
        return result;
    }
    // Each holds one layer, until the next call.
    const std::vector<uint8_t>& packed_weight(const nlohmann::json& layer) {
        return bytes_ = load<uint8_t>(layer.at("weight").get<std::string>(),
                                      size_t(layer.at("k")) * size_t(layer.at("n")) / 8 * 9);
    }
    const std::vector<uint8_t>& native_weight(const std::vector<uint8_t>& packed, int ci, int co, int ks, int k, int n,
                                              int physical = 0) {
        return native_weight_ = SpatialConv::pack(packed, ci, co, ks, k, n, physical);
    }
    std::unique_ptr<SpatialConv> spatial_;
    std::vector<uint16_t> source(const std::string& name, size_t count) {
        return load<uint16_t>(name.starts_with('@') ? std::filesystem::path(name.substr(1)) : weights_ / name, count);
    }

    // weights: the folder of the packed weights. bundle: the folder with the decoder's xclbins/ and insts/.
    VaeLayers(npu_manager& manager, const std::filesystem::path& weights, const std::filesystem::path& bundle,
              PreparedVaeWeights prepared)
        : manager_(manager),
          weights_(weights),
          manifest_(std::move(prepared.manifest)),
          plan_((bundle / "insts/m4096_k512_n1024.bin").string()),
          xclbin_((bundle / "xclbins/pointwise.xclbin").string()),
          prepared_(std::move(prepared.files)) {}

    Tensor conv(const Tensor& in, const std::string& name) {
        const auto& entry = manifest_.at("layers").at(name);
        int ci = entry.at("input_channels"), co = entry.at("output_channels"), ks = entry.at("kernel"),
            k = entry.at("k"), n = entry.at("n");
        if (in.c != ci) throw std::runtime_error("VAE input channels: " + name);
        const auto& packed = packed_weight(entry);
        const auto bias = source(entry.at("bias"), co);
        if (ci >= 128 && (ks == 3 || co < 512))
            return Tensor(
                in.h, in.w, co,
                spatial_->conv(in.data.data(), in.h, in.w, ci, co, native_weight(packed, ci, co, ks, k, n), bias));
        // The other layers have a K of 512 after padding (conv_in, the attention's 1x1 layers): the CPU writes
        // each output pixel's inputs into one row of A.
        const size_t pixels = in.pixels();
        const size_t slab = std::min<size_t>(8192, (pixels + 1023) / 1024 * 1024);
        rt_profile::Scope _g("conv1x1 GEMM path (total)");
        auto& mm = [&]() -> Gemm& {
            rt_profile::Scope _c("conv1x1: gemm() lookup/create");
            return gemm(slab, k, n);
        }();
        std::memcpy(mm.b.data(), packed.data(), packed.size());
        mm.b.sync_to_device();
        Tensor out(in.h, in.w, co);
        for (size_t first = 0; first < pixels; first += slab) {
            size_t live = std::min(slab, pixels - first);
            std::fill(mm.a.data(), mm.a.data() + mm.a.size(), 0);
#pragma omp parallel for schedule(static)
            for (size_t row = 0; row < live; ++row) {
                int y = (first + row) / in.w, x = (first + row) % in.w;
                uint16_t* dst = mm.a.data() + row * k;
                for (int ky = 0; ky < ks; ++ky)
                    for (int kx = 0; kx < ks; ++kx) {
                        int yy = y + ky - ks / 2, xx = x + kx - ks / 2;
                        if (yy >= 0 && yy < in.h && xx >= 0 && xx < in.w)
                            std::memcpy(dst + (ky * ks + kx) * ci, in.data.data() + (size_t(yy) * in.w + xx) * ci,
                                        ci * 2);
                    }
            }
            mm.run();
#pragma omp parallel for schedule(static)
            for (size_t row = 0; row < live; ++row)
                for (int ch = 0; ch < co; ++ch)
                    out.data[(first + row) * co + ch] = bf(fp(mm.c.data()[row * n + ch]) + fp(bias[ch]));
        }
        return out;
    }
    // GroupNorm on the CPU, for the attention input. The encoder's output also needs the SiLU.
    Tensor norm(const Tensor& in, const std::string& name, bool activation = false) {
        const auto& entry = manifest_.at("normalizations").at(name);
        const auto gamma = source(entry.at("weight"), in.c), beta = source(entry.at("bias"), in.c);
        Tensor out(in.h, in.w, in.c);
        constexpr int groups = 32;
        const int group_ch = in.c / groups;
        double means[groups]{}, inv[groups]{};
        group_statistics(in, means, inv);
        const auto* table = activation ? &silu_bf16_table() : nullptr;
#pragma omp parallel for schedule(static)
        for (size_t p = 0; p < in.pixels(); ++p)
            for (int c = 0; c < in.c; ++c) {
                float v = float((fp(in.data[p * in.c + c]) - means[c / group_ch]) * inv[c / group_ch]) * fp(gamma[c]) +
                          fp(beta[c]);
                out.data[p * in.c + c] = table ? uint16_t((*table)[bf(v)]) : bf(v);
            }
        return out;
    }
    static void add(Tensor& a, const Tensor& b) {
        if (a.data.size() != b.data.size()) throw std::runtime_error("VAE residual shape mismatch");
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < a.data.size(); ++i) a.data[i] = bf(fp(a.data[i]) + fp(b.data[i]));
    }
    Tensor attention(const Tensor& in, const std::string& prefix) {
        rt_profile::Scope _at("attention (total)");
        std::optional<rt_profile::Scope> _an;
        _an.emplace("attention: GN (CPU)");
        auto normalized = norm(in, prefix + ".group_norm");
        _an.reset();
        const Tensor q = conv(normalized, prefix + ".to_q"), k = conv(normalized, prefix + ".to_k"),
                     v = conv(normalized, prefix + ".to_v");
        const size_t length = in.pixels(), padded = (length + 1023) / 1024 * 1024, dim = (in.c + 511) / 512 * 512;
        // As many queries per QK/PV launch as fit 640 MiB of
        // scores (one launch up to about 18k tokens), a tail program for the rest.
        // Two independent contexts because QK and PV can have identical M/K/N.
        // The scores (QK's C) and probabilities (PV's A) use the spatial
        // convolutions' A and C buffers, which are free during the attention, so the chunk is
        // what fits them and nothing large is allocated per image.
        constexpr size_t kScoreBytes = 640ull << 20;
        size_t chunk = std::min(padded, std::max<size_t>(1024, kScoreBytes / (padded * 2) / 1024 * 1024));
        buffer<uint16_t>*scores = nullptr, *probabilities = nullptr;
        const size_t fit = std::min(spatial_->scratch_c().size(), spatial_->scratch_a().size()) / padded / 1024 * 1024;
        if (fit >= 1024) {
            chunk = std::min(padded, fit);
            scores = &spatial_->scratch_c();
            probabilities = &spatial_->scratch_a();
        }
        const size_t tail_m = padded % chunk;
        std::unique_ptr<Gemm> qk_tail, pv_tail;
        std::optional<rt_profile::Scope> _ag;
        _ag.emplace("attention: create QK/PV GEMMs");
        Gemm qk_full(manager_, xclbin_, plan_, chunk, dim, padded, nullptr, scores);
        Gemm pv_full(manager_, xclbin_, plan_, chunk, padded, 1024, probabilities, nullptr);
        if (tail_m) {
            qk_tail = std::make_unique<Gemm>(manager_, xclbin_, plan_, tail_m, dim, padded, nullptr, scores);
            pv_tail = std::make_unique<Gemm>(manager_, xclbin_, plan_, tail_m, padded, 1024, probabilities, nullptr);
        }
        _ag.reset();
        std::optional<rt_profile::Scope> _ap;
        _ap.emplace("attention: pack K,V + sync");
        pack_matrix(qk_full.b.data(), dim, padded, [&](int n, int c) {
            return n < int(length) && c < in.c ? k.data[size_t(n) * in.c + c] : uint16_t(0);
        });
        pack_matrix(pv_full.b.data(), padded, 1024, [&](int n, int c) {
            return n < in.c && c < int(length) ? v.data[size_t(c) * in.c + n] : uint16_t(0);
        });
        qk_full.b.sync_to_device();
        pv_full.b.sync_to_device();
        _ap.reset();
        Tensor attended(in.h, in.w, in.c);
        const float scale = 1 / std::sqrt(float(in.c));
        for (size_t first = 0; first < length;) {
            const bool use_tail = tail_m && length - first <= tail_m;
            auto& qk = use_tail ? *qk_tail : qk_full;
            auto& pv = use_tail ? *pv_tail : pv_full;
            const size_t live = std::min(qk.m, length - first);
            {
                rt_profile::Scope _qa("attention: Q rows into A");
                std::fill(qk.a.data() + live * dim, qk.a.data() + qk.m * dim, 0);
#pragma omp parallel for schedule(static)
                for (size_t row = 0; row < live; ++row) {
                    std::memcpy(qk.a.data() + row * dim, q.data.data() + (first + row) * in.c, in.c * 2);
                    std::fill(qk.a.data() + row * dim + in.c, qk.a.data() + (row + 1) * dim, 0);
                }
            }
            {
                rt_profile::Scope _q("attention: QK run (sync+NPU)");
                qk.run(use_tail ? &qk_full.b : nullptr);
            }
            std::optional<rt_profile::Scope> _sm;
            _sm.emplace("attention: softmax (CPU)");
            std::fill(pv.a.data() + live * padded, pv.a.data() + pv.m * padded, 0);
// exp is slow on scores that underflow, and far below e^-80 of the maximum a
// key cannot change the output.
#pragma omp parallel
            {
                std::vector<float> weights(length);
#pragma omp for schedule(static)
                for (size_t row = 0; row < live; ++row) {
                    const auto* scores = qk.c.data() + row * padded;
                    auto* probs = pv.a.data() + row * padded;
                    float maximum = -INFINITY;
                    for (size_t j = 0; j < length; ++j) maximum = std::max(maximum, fp(scores[j]) * scale);
                    double sum = 0;
                    for (size_t j = 0; j < length; ++j) {
                        weights[j] = std::exp(std::max(fp(scores[j]) * scale - maximum, -80.f));
                        sum += weights[j];
                    }
                    for (size_t j = 0; j < length; ++j) probs[j] = bf(weights[j] / sum);
                    std::fill(probs + length, probs + padded, 0);
                }
            }
            _sm.reset();
            {
                rt_profile::Scope _p("attention: PV run (sync+NPU)");
                pv.run(use_tail ? &pv_full.b : nullptr);
            }
#pragma omp parallel for schedule(static)
            for (size_t row = 0; row < live; ++row)
                std::memcpy(attended.data.data() + (first + row) * in.c, pv.c.data() + row * 1024, in.c * 2);
            first += live;
        }
        auto out = conv(attended, prefix + ".to_out.0");
        add(out, in);
        return out;
    }
    // A layer's value before it is computed: values, often in the C buffer and then valid
    // until the next launch, plus an optional residual.
    struct Pending {
        const uint16_t* values = nullptr;
        size_t row = 0;
        int h = 0, w = 0, c = 0, physical = 0;
        std::optional<Tensor> owned, residual;
    };
    static Pending own(Tensor&& t) {
        Pending p;
        p.h = t.h;
        p.w = t.w;
        p.c = t.c;
        p.physical = t.c;
        p.row = size_t(t.w) * t.c;
        p.owned.emplace(std::move(t));
        p.values = p.owned->data.data();
        return p;
    }
    static Pending result(const SpatialConv::Launch& l, int co) {
        Pending p;
        p.values = l.c;
        p.row = l.c_row;
        p.h = l.h;
        p.w = l.w;
        p.c = co;
        p.physical = l.physical;
        return p;
    }
    static Tensor materialize(const Pending& x) {
        Tensor out(x.h, x.w, x.c);
        const size_t line = size_t(x.w) * x.c;
        const uint16_t* r = x.residual ? x.residual->data.data() : nullptr;
#pragma omp parallel for schedule(static)
        for (int y = 0; y < x.h; ++y) {
            const uint16_t* src = x.values + y * x.row;
            auto* dst = out.data.data() + y * line;
            if (x.physical == x.c)
                std::memcpy(dst, src, line * 2);
            else
                for (int p = 0; p < x.w; ++p) std::memcpy(dst + size_t(p) * x.c, src + size_t(p) * x.physical, x.c * 2);
            if (r)
                for (size_t i = 0; i < line; ++i) dst[i] = bf(fp(dst[i]) + fp(r[y * line + i]));
        }
        return out;
    }
    // One pass: x = values + residual goes straight into A, and into keep for the block's
    // residual, while its group statistics accumulate.
    static void stage(const Pending& x, const SpatialConv::Launch& l, uint16_t* keep, double* means, double* inv) {
        constexpr int groups = 32;
        const int group_ch = x.c / groups;
        const size_t line = size_t(x.w) * x.c;
        const uint16_t* residual = x.residual ? x.residual->data.data() : nullptr;
        std::vector<std::array<double, groups * 2>> partial(x.h);
#pragma omp parallel for schedule(static)
        for (int y = 0; y < x.h; ++y) {
            const uint16_t* src = x.values + y * x.row;
            auto* dst = l.image + y * l.row;
            if (residual) {
                const uint16_t* r = residual + y * line;
#pragma omp simd
                for (size_t i = 0; i < line; ++i) dst[i] = bf(fp(src[i]) + fp(r[i]));
            } else
                std::memcpy(dst, src, line * 2);
            if (keep) std::memcpy(keep + y * line, dst, line * 2);
            alignas(64) float sums[512]{}, squares[512]{};
            for (int p = 0; p < x.w; ++p) {
                const uint16_t* v = dst + size_t(p) * x.c;
#pragma omp simd
                for (int c = 0; c < x.c; ++c) {
                    const float value = fp(v[c]);
                    sums[c] += value;
                    squares[c] += value * value;
                }
            }
            for (int c = 0; c < x.c; ++c) {
                partial[y][c / group_ch] += sums[c];
                partial[y][c / group_ch + groups] += squares[c];
            }
        }
        for (int g = 0; g < groups; ++g) {
            double sum = 0, sq = 0;
            for (const auto& p : partial) {
                sum += p[g];
                sq += p[g + groups];
            }
            const double count = double(x.h) * x.w * group_ch;
            means[g] = sum / count;
            inv[g] = 1 / std::sqrt(std::max(0., sq / count - means[g] * means[g]) + 1e-6);
        }
    }
    // SiLU(GN(x)) and the 3x3: fused on the cores, or GN and SiLU in A on the CPU.
    Pending norm_layer(const Pending& x, const std::string& normalization, const std::string& convolution,
                       uint16_t* keep, bool fused) {
        const auto& layer = manifest_.at("layers").at(convolution);
        const int co = layer.at("output_channels"), k = layer.at("k"), n = layer.at("n");
        fused = fused && spatial_->can_fuse(x.h, co);
        std::optional<rt_profile::Scope> _wl;
        _wl.emplace("norm_layer: weights load+pack");
        const auto& packed = packed_weight(layer);
        const auto& native = native_weight(packed, x.c, co, 3, k, n, spatial_->physical_for(co, fused));
        auto bias = source(layer.at("bias"), co);
        const auto& entry = manifest_.at("normalizations").at(normalization);
        auto gamma = source(entry.at("weight"), x.c), beta = source(entry.at("bias"), x.c);
        _wl.reset();
        std::optional<rt_profile::Scope> _b;
        _b.emplace("norm_layer: begin (pad clear)");
        auto l = spatial_->begin(x.h, x.w, x.c, co, fused);
        _b.reset();
        double means[32]{}, inv[32]{};
        {
            rt_profile::Scope _st("norm_layer: stage (add+copy+GN stats)");
            stage(x, l, keep, means, inv);
        }
        const int group_ch = x.c / 32;
        if (fused) {
            std::vector<uint16_t> ga(x.c), gb(x.c);
            for (int c = 0; c < x.c; ++c) {
                const int g = c / group_ch;
                const float a = float(inv[g]) * fp(gamma[c]);
                ga[c] = bf(a);
                gb[c] = bf(fp(beta[c]) - float(means[g]) * a);
            }
            spatial_->finish(l, native, bias, &ga, &gb);
        } else {
            rt_profile::Scope _cs("norm_layer: CPU GN+SiLU apply");
            const auto& table = silu_bf16_table();
#pragma omp parallel for schedule(static)
            for (int y = 0; y < x.h; ++y) {
                auto* row = l.image + y * l.row;
                for (int p = 0; p < x.w; ++p)
                    for (int c = 0; c < x.c; ++c) {
                        const int g = c / group_ch;
                        const float v =
                            float((fp(row[size_t(p) * x.c + c]) - means[g]) * inv[g]) * fp(gamma[c]) + fp(beta[c]);
                        row[size_t(p) * x.c + c] = table[bf(v)];
                    }
            }
            spatial_->finish(l, native, bias);
        }
        // The readers of a Pending in C assume its channels fill the array's panels.
        if (l.physical == co) return result(l, co);
        rt_profile::Scope _m("norm_layer: materialize (physical!=co)");
        return own(materialize(result(l, co)));
    }
    // Two rounds of GroupNorm, SiLU and 3x3 convolution, plus the residual.
    Pending resnet(Pending x, const std::string& name, bool fused) {
        std::optional<rt_profile::Scope> _k;
        _k.emplace("resnet: keep alloc");
        Tensor keep(x.h, x.w, x.c);
        _k.reset();
        auto first = norm_layer(x, name + ".norm1", name + ".conv1", keep.data.data(), fused);
        x = Pending{};
        auto out = norm_layer(first, name + ".norm2", name + ".conv2", nullptr, fused);
        if (manifest_.at("layers").contains(name + ".conv_shortcut")) {
            Tensor sum = materialize(out);
            add(sum, conv(keep, name + ".conv_shortcut"));
            return own(std::move(sum));
        }
        out.residual.emplace(std::move(keep));
        return out;
    }
};
}  // namespace runtime_shapes
