#pragma once
#include "vae_decoder/conv_instructions.hpp"
#include "vae_decoder/tensor_pool.hpp"
#include "vae_decoder/step_profile.hpp"
#include <bit>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <tuple>
#include <cstring>
#include "runtime/npu_utils.hpp"
namespace runtime_shapes {
// Dense NHWC transfers to the shipped 512/256/128 convolution arrays.
// Layers run whole up to what the DMA descriptors can address. The 128 array
// keeps fused GN/SiLU, whose padding would not stay zero, so an unaligned side
// uses overlapping real-image regions.
// Tiny inputs use the 256 array's existing preprocessing-bypass RTP instead,
// with zero output panels, keeping padding exact after CPU GN/SiLU.
class SpatialConv {
    struct Run {
        npu_app app;
        buffer<uint8_t> b;
        std::vector<std::pair<size_t, int>> bias_slots, gn_a_slots, gn_b_slots;
        int h, w, ci, co;
        size_t a_size, c_size;
        // npu_manager indexes instruction storage by app_name. GN and plain
        // programs must have separate names when reused across images.
        Run(npu_manager& manager, const std::filesystem::path& xclbin, const vae_spatial_runtime::Template& plan,
            int height, int width, int input, int output, bool fused, bool fresh_context)
            : Run(manager, xclbin, std::string("vae_spatial_") + (fused ? "gn_" : "plain_"),
                  plan.build(height, width, input, output != 128, fused), height, width, input, output,
                  size_t(height + 3) * width * input + output, size_t(height) * width * output, fresh_context) {}
        Run(npu_manager& manager, const std::filesystem::path& xclbin, const std::string& name,
            std::vector<uint32_t> words, int height, int width, int input, int output, size_t a, size_t c,
            bool fresh_context)
            : h(height), w(width), ci(input), co(output), a_size(a), c_size(c) {
            npu_app_desc desc{xclbin.string(), name + std::to_string(ci) + "_" + std::to_string(co) + "_" +
                                                   std::to_string(h) + "_" + std::to_string(w)};
            app = manager.create_app(desc);
            app.fresh_context_per_run = fresh_context;
            // Replace only RTP writes, never integers inside DMA descriptors.
            size_t p = 4;
            while (p < words.size() && words[p] == 0) {
                auto marker = words[p + 4];
                if ((marker & 0xffff0000) == 0x7a550000) bias_slots.push_back({p + 4, int(marker & 0xffff)});
                if ((marker & 0xffff0000) == 0x7a560000) {
                    gn_a_slots.push_back({p + 4, int(marker & 0xffff)});
                    words[p + 4] = 0;
                }
                if ((marker & 0xffff0000) == 0x7a570000) {
                    gn_b_slots.push_back({p + 4, int(marker & 0xffff)});
                    words[p + 4] = 0;
                }
                p += 6;
            }
            if (bias_slots.size() != size_t(32 * co / 2))
                throw std::runtime_error("Invalid spatial VAE bias RTPs");
            app.instr_seq->from_words(words);
            b = app.create_bo_buffer<uint8_t>(size_t(ci) * 9 * co / 8 * 9, 4);
        }
        size_t a_elements() const { return a_size; }
        size_t c_elements() const { return c_size; }
        void execute(buffer<uint16_t>& a, buffer<uint16_t>& c, const std::vector<uint8_t>& weight,
                     const std::vector<uint16_t>& bias, const std::vector<uint16_t>* ga = nullptr,
                     const std::vector<uint16_t>* gb = nullptr) {
            {
                rt_profile::Scope _w("spatial: weight copy+sync");
                std::memcpy(b.data(), weight.data(), weight.size());
                b.sync_to_device();
            }
            for (auto [offset, pair] : bias_slots) {
                uint32_t lo = pair * 2 < int(bias.size()) ? bias[pair * 2] : 0,
                         hi = pair * 2 + 1 < int(bias.size()) ? bias[pair * 2 + 1] : 0;
                app.instr_seq->bo().map<uint32_t*>()[offset] = lo | (hi << 16);
            }
            auto patch_affine = [&](const auto& slots, const std::vector<uint16_t>& values) {
                for (auto [offset, pair] : slots) {
                    uint32_t lo = pair * 2 < int(values.size()) ? values[pair * 2] : 0,
                             hi = pair * 2 + 1 < int(values.size()) ? values[pair * 2 + 1] : 0;
                    app.instr_seq->bo().map<uint32_t*>()[offset] = lo | (hi << 16);
                }
            };
            if (ga && gb) {
                patch_affine(gn_a_slots, *ga);
                patch_affine(gn_b_slots, *gb);
            }
            {
                rt_profile::Scope _s("spatial: A+instr sync");
                a.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, a_elements() * 2, 0);
                app.instr_seq->sync();
            }
            {
                rt_profile::Scope _n("spatial: NPU run");
                auto run = app.create_run(a, b, c);
                run.start();
                if (run.wait() != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("Spatial VAE convolution failed");
            }
            {
                rt_profile::Scope _c("spatial: C sync");
                c.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_elements() * 2, 0);
                _mm_mfence();
            }  // fence: see buffer.hpp sync_from_device()
        }
    };
    npu_manager& manager_;
    std::filesystem::path bundle_, xclbin512_;
    bool fresh_context_ = true;
    vae_spatial_runtime::Template plan512_, plan256_, plan128_;
    // The encoder's convolutions with stride 2, by channels, each for the one size it runs at.
    struct Downsample {
        vae_spatial_runtime::DownsampleTemplate plan;
        std::unique_ptr<Run> run;
    };
    std::map<int, Downsample> downsamples_;
    // Programs are kept per execution shape: layers and tiles return to the same
    // few shapes, and rebuilding one costs far more than running it.
    static constexpr size_t max_kept_runs = 16;
    struct Kept {
        std::unique_ptr<Run> run;
        uint64_t used;
    };
    std::map<std::tuple<int, int, int, int, bool>, Kept> runs_;
    uint64_t clock_ = 0;
    // A and C only matter while a launch runs, so one pair serves every shape. Page
    // faults on a pair per shape would cost more than whole layers save.
    buffer<uint16_t> a_, c_;
    size_t reserve_a_ = 0, reserve_c_ = 0;
    void storage_for(Run& run) {
        if (a_.size() < run.a_elements()) {
            a_ = buffer<uint16_t>();
            a_ = run.app.create_bo_buffer<uint16_t>(std::max(run.a_elements(), reserve_a_), 3);
        }
        if (c_.size() < run.c_elements()) {
            c_ = buffer<uint16_t>();
            c_ = run.app.create_bo_buffer<uint16_t>(std::max(run.c_elements(), reserve_c_), 5);
        }
    }
    Run& run_for(const vae_spatial_runtime::Template& plan, int h, int w, int ci, int co, bool fused = false) {
        const auto key = std::make_tuple(ci, co, h, w, fused);
        if (auto it = runs_.find(key); it != runs_.end()) {
            it->second.used = ++clock_;
            return *it->second.run;
        }
        while (runs_.size() >= max_kept_runs) {
            auto oldest = runs_.begin();
            for (auto it = runs_.begin(); it != runs_.end(); ++it)
                if (it->second.used < oldest->second.used) oldest = it;
            runs_.erase(oldest);
        }
        rt_profile::Scope _r("spatial: create program (run_for)");
        const auto xclbin = co == 512   ? xclbin512_
                            : co == 256 ? bundle_ / "xclbins" / "fused_256_all_gn.xclbin"
                                        : bundle_ / "xclbins" / "fused_128_all_gn.xclbin";
        return *runs_
                    .emplace(key,
                             Kept{std::make_unique<Run>(manager_, xclbin, plan, h, w, ci, co, fused, fresh_context_),
                                  ++clock_})
                    .first->second.run;
    }

public:
    SpatialConv(npu_manager& manager, const std::filesystem::path& bundle)
        : SpatialConv(manager, bundle, bundle / "xclbins/fused_512_all_gn.xclbin",
                      bundle / "insts/fused_128_512_GN.txt") {}
    // For the encoder: its 512 array also takes 256 input channels. The other two are the decoder's.
    SpatialConv(npu_manager& manager, const std::filesystem::path& bundle, const std::filesystem::path& encoder_bundle)
        : SpatialConv(manager, bundle, encoder_bundle / "xclbins/fused_512_all_gn_kloop.xclbin",
                      encoder_bundle / "insts/fused_128_512_GN_kloop.txt") {}

private:
    SpatialConv(npu_manager& manager, const std::filesystem::path& bundle, const std::filesystem::path& xclbin512,
                const std::filesystem::path& insts512)
        : manager_(manager),
          bundle_(bundle),
          xclbin512_(xclbin512),
          plan512_(insts512.string(), 512),
          plan256_((bundle / "insts/fused_512_256_gn.txt").string(), 256),
          plan128_((bundle / "insts/fused_1024_128_gn.txt").string(), 128) {}

public:
    // The largest layer of an h x w output sets the sizes; call before decoding, so
    // that A and C are not allocated again as the layers grow.
    void reserve(int h, int w) {
        reserve_a_ = reserve_c_ = 0;
        auto layer = [&](const vae_spatial_runtime::Template& plan, int physical, int ci, int scale) {
            const int lanes = plan.lanes();
            const size_t eh = std::min((h / scale + lanes - 1) / lanes * lanes, lanes * 64),
                         ew = (w / scale + 127) / 128 * 128;
            reserve_a_ = std::max(reserve_a_, (eh + 3) * ew * ci + physical);
            reserve_c_ = std::max(reserve_c_, eh * ew * physical);
        };
        layer(plan512_, 512, 512, 8);
        layer(plan512_, 512, 512, 4);
        layer(plan512_, 512, 512, 2);
        layer(plan256_, 256, 512, 2);
        layer(plan256_, 256, 256, 2);
        layer(plan256_, 256, 256, 1);
        layer(plan128_, 128, 256, 1);
        layer(plan128_, 128, 128, 1);
    }
    // Setup for fused layers: A and C now, and hardware contexts kept between launches. Reloading
    // one per launch costs about 3 ms and these programs give the same bytes without it.
    void prepare_fused(int h, int w) {
        fresh_context_ = false;
        reserve(h, w);
        storage_for(run_for(plan128_, 32, 128, 128, 128, true));
    }
    // The same for the encoder of an h x w image. Its convolutions with stride 2 share A and C.
    void prepare_encoder(int h, int w, const std::filesystem::path& encoder_bundle) {
        fresh_context_ = false;
        reserve(h, w);
        for (int c : {128, 256, 512}) {
            const std::string name = "stride2_" + std::to_string(c);
            const vae_spatial_runtime::DownsampleTemplate plan((encoder_bundle / "insts" / (name + ".txt")).string(), c);
            const int scale = c / 128;
            const auto [eh, ew] = plan.output_shape(h / scale, w / scale);
            const size_t a = plan.a_prefix() + (size_t(eh) * 2 + 1) * (size_t(ew) * 2 + 1) * c, out = size_t(eh) * ew * c;
            reserve_a_ = std::max(reserve_a_, a);
            reserve_c_ = std::max(reserve_c_, out);
            auto run = std::make_unique<Run>(manager_, encoder_bundle / "xclbins" / (name + ".xclbin"),
                                             std::string("vae_downsample_"), plan.build(eh, ew), eh, ew, c, c, a, out, false);
            downsamples_.insert_or_assign(c, Downsample{plan, std::move(run)});
        }
        storage_for(run_for(plan128_, 32, 128, 128, 128, true));
    }
    // One whole aligned layer in two steps: begin() clears A's padding and gives the image rows
    // to write; finish() runs. The output stays in C until the next launch, so a layer can read
    // the previous one directly. Fused layers run SiLU(GN(x)) on the cores.
    struct Launch {
        Run* run;
        int h, w, ci, physical, eh, ew;
        size_t row;
        uint16_t* image;
        const uint16_t* c;
        size_t c_row;
    };
    int physical_for(int co, bool fused) const { return co > 256 ? 512 : (fused && co <= 128) ? 128 : 256; }
    // Below one row per lane the fused cores give wrong output (seen at 4 rows and width
    // up to 64 on the 512 array; the 128 array never allowed it), so those layers stay on the CPU.
    bool can_fuse(int h, int co) const {
        const int physical = physical_for(co, true);
        return h >= (physical == 512 ? plan512_ : physical == 256 ? plan256_ : plan128_).lanes();
    }
    bool fits(int h, int co, bool fused) const {
        const int physical = physical_for(co, fused);
        const auto& plan = physical == 512 ? plan512_ : physical == 256 ? plan256_ : plan128_;
        return (h + plan.lanes() - 1) / plan.lanes() <= 64;
    }
    Launch begin(int h, int w, int ci, int co, bool fused) {
        const int physical = physical_for(co, fused);
        auto& plan = physical == 512 ? plan512_ : physical == 256 ? plan256_ : plan128_;
        const int eh = (h + plan.lanes() - 1) / plan.lanes() * plan.lanes(), ew = (w + 127) / 128 * 128;
        if (eh > plan.lanes() * 64) throw std::runtime_error("VAE layer exceeds 64 rows per lane");
        auto& run = run_for(plan, eh, ew, ci, physical, fused);
        // Growing C would invalidate the previous layer's output.
        if (a_.size() < run.a_elements() || c_.size() < run.c_elements())
            throw std::runtime_error("VAE layer exceeds prepare_fused()");
        const size_t row = size_t(ew) * ci, used = size_t(w) * ci;
        auto* image = a_.data() + physical + row;
        std::fill(a_.data(), image, 0);
        std::fill(image + size_t(h) * row, a_.data() + run.a_elements(), 0);
        if (ew > w) {
#pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) std::fill(image + size_t(y) * row + used, image + size_t(y + 1) * row, 0);
        }
        return {&run, h, w, ci, physical, eh, ew, row, image, c_.data(), size_t(ew) * physical};
    }
    // A convolution with stride 2 of an h x w input, in the same two steps. The zeros after the last
    // column and row are both its padding and the padding up to the program's size.
    Launch begin_downsample(int h, int w, int c) {
        const Downsample& layer = downsamples_.at(c);
        auto& run = *layer.run;
        const auto [eh, ew] = layer.plan.output_shape(h, w);
        if (eh != run.h || ew != run.w) throw std::runtime_error("VAE layer differs from prepare_encoder()");
        if (a_.size() < run.a_elements() || c_.size() < run.c_elements())
            throw std::runtime_error("VAE layer exceeds prepare_encoder()");
        const size_t row = (size_t(ew) * 2 + 1) * c, used = size_t(w) * c;
        auto* image = a_.data() + layer.plan.a_prefix();
        std::fill(a_.data(), image, 0);
        std::fill(image + size_t(h) * row, a_.data() + run.a_elements(), 0);
#pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) std::fill(image + size_t(y) * row + used, image + size_t(y + 1) * row, 0);
        return {&run, h / 2, w / 2, c, c, eh, ew, row, image, c_.data(), size_t(ew) * c};
    }
    // ga and gb are the fused GroupNorm's x*A+B. The cores zero the program's own top and bottom
    // boundary but activate everything else, so a pad pixel next to real pixels is set to -B/A,
    // which activates to about zero. Pad pixels further out only reach discarded outputs.
    // The shared A and C buffers, free between layers (the VAE attention borrows them).
    buffer<uint16_t>& scratch_a() { return a_; }
    buffer<uint16_t>& scratch_c() { return c_; }
    void finish(const Launch& l, const std::vector<uint8_t>& weight, const std::vector<uint16_t>& bias,
                const std::vector<uint16_t>* ga = nullptr, const std::vector<uint16_t>* gb = nullptr) {
        if (ga && (l.ew > l.w || l.eh > l.h)) {
            auto fp = [](uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); };
            auto bf = [](float v) {
                uint32_t u = std::bit_cast<uint32_t>(v);
                return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
            };
            std::vector<uint16_t> pad(l.ci, 0);
            for (int c = 0; c < l.ci; ++c) {
                const float a = fp((*ga)[c]), b = fp((*gb)[c]);
                if (a != 0) {
                    const float v = -b / a;
                    if (std::fabs(v) < 1e4f) pad[c] = bf(v);
                }
            }
            const size_t used = size_t(l.w) * l.ci;
            if (l.ew > l.w) {
#pragma omp parallel for schedule(static)
                for (int y = 0; y < l.h; ++y) std::memcpy(l.image + size_t(y) * l.row + used, pad.data(), l.ci * 2);
            }
            if (l.eh > l.h)
                for (int x = 0; x < std::min(l.w + 1, l.ew); ++x)
                    std::memcpy(l.image + size_t(l.h) * l.row + size_t(x) * l.ci, pad.data(), l.ci * 2);
        }
        l.run->execute(a_, c_, weight, bias, ga, gb);
    }
    // Byte-preserving change from the GEMM layout to the one of the 3x3 arrays.
    static std::vector<uint8_t> pack(const std::vector<uint8_t>& source, int ci, int co, int ks, int k, int n,
                                     int physical = 0) {
        if (!physical) physical = co > 256 ? 512 : 256;
        std::vector<uint8_t> out(size_t(ci) * 9 * physical / 8 * 9);
#pragma omp parallel for collapse(2) schedule(static)
        for (int c = 0; c < co; ++c)
            for (int chunk = 0; chunk < ci / 64; ++chunk) {
                int col = (c % 1024) / 128, group = c / 1024, sub = (c % 128) / 16, row = c % 16;
                for (int y = 0; y < ks; ++y)
                    for (int x = 0; x < ks; ++x)
                        for (int inner = 0; inner < 8; ++inner) {
                            int tap = ks == 1 ? 4 : y * 3 + x, sk = (y * ks + x) * ci / 8 + chunk * 8 + inner;
                            size_t src =
                                (((((size_t(col) * (n / 1024) + group) * (k / 64) + sk / 8) * 8 + sub) * 8 + sk % 8) *
                                     16 +
                                 row) *
                                9;
                            size_t dst =
                                ((((size_t(c / 128) * (ci / 64 * 9) + chunk * 9 + tap) * 8 + sub) * 8 + inner) * 16 +
                                 row) *
                                9;
                            std::memcpy(out.data() + dst, source.data() + src, 9);
                        }
            }
        return out;
    }
    TensorStorage conv(const uint16_t* input, int h, int w, int ci, int co, const std::vector<uint8_t>& weight,
                       const std::vector<uint16_t>& bias) {
        const int physical = co > 256 ? 512 : 256;
        auto& plan = physical == 512 ? plan512_ : plan256_;
        // Split only past the descriptors' reach: 64 rows per lane and a 20-bit C
        // stride. Halos belong to this one convolution; normalization and residuals
        // always see the full image.
        const int capw = std::min((1 << 20) / (2 * physical) / 128 * 128, (w + 127) / 128 * 128),
                  caph = plan.lanes() * 64;
        const int step_y = h <= caph ? h : caph - 2, step_x = w <= capw ? w : capw - 2;
        TensorStorage output(size_t(h) * w * co);
        for (int oy = 0; oy < h; oy += step_y)
            for (int ox = 0; ox < w; ox += step_x) {
                int liveh = std::min(step_y, h - oy), livew = std::min(step_x, w - ox);
                int y0 = std::max(0, oy - 1), x0 = std::max(0, ox - 1), y1 = std::min(h, oy + liveh + 1),
                    x1 = std::min(w, ox + livew + 1);
                int eh = (y1 - y0 + plan.lanes() - 1) / plan.lanes() * plan.lanes(), ew = (x1 - x0 + 127) / 128 * 128;
                auto& run = run_for(plan, eh, ew, ci, physical);
                storage_for(run);
                // The copy overwrites every image pixel, so only the padding needs clearing.
                const size_t row = size_t(ew) * ci, used = size_t(x1 - x0) * ci;
                std::fill(a_.data(), a_.data() + physical + row, 0);
                std::fill(a_.data() + physical + size_t(y1 - y0 + 1) * row, a_.data() + run.a_elements(), 0);
#pragma omp parallel for schedule(static)
                for (int y = y0; y < y1; ++y) {
                    auto dst = a_.data() + physical + size_t(y - y0 + 1) * row;
                    std::memcpy(dst, input + (size_t(y) * w + x0) * ci, used * 2);
                    std::fill(dst + used, dst + row, 0);
                }
                run.execute(a_, c_, weight, bias);
#pragma omp parallel for schedule(static)
                for (int y = 0; y < liveh; ++y) {
                    auto src = c_.data() + (size_t(y + oy - y0) * ew + ox - x0) * physical;
                    auto dst = output.data() + (size_t(y + oy) * w + ox) * co;
                    if (co == physical)
                        std::memcpy(dst, src, size_t(livew) * co * 2);
                    else
                        for (int x = 0; x < livew; ++x)
                            std::memcpy(dst + size_t(x) * co, src + size_t(x) * physical, co * 2);
                }
            }
        return output;
    }
};
}  // namespace runtime_shapes
