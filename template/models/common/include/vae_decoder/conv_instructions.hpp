#pragma once
// Host-only H/W transactions for the convolution arrays of the VAE.
// No device program or xclbin is generated. A source-shape reconstruction must
// match the shipped transaction byte for byte before any new shape is allowed.
#include <array>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <algorithm>
namespace vae_spatial_runtime {
class DownsampleTemplate;
class Template {
    friend class DownsampleTemplate;
    struct Op {
        size_t p, n;
        uint32_t code;
    };
    struct Block {
        std::vector<uint32_t> w;
        size_t count;
    };
    Block prefix_, prologue_, a_[2], wait_a_, wait_c_;
    int co_, source_ci_, source_h_, source_w_, lanes_;
    bool kloop_ = false;  // the 512 array of the encoder, which also takes 256 input channels
    std::vector<std::array<size_t, 4>> rtp_;
    static void need(bool ok, const char* message) {
        if (!ok) throw std::runtime_error(std::string("Spatial VAE: ") + message);
    }
    static std::vector<Op> parse(const std::vector<uint32_t>& w, size_t p = 0) {
        std::vector<Op> ops;
        while (p < w.size()) {
            size_t n = 0, s = 0;
            switch (w[p]) {
                case 0:
                    n = 6;
                    s = 5;
                    break;
                case 1:
                    n = 12;
                    s = 3;
                    break;
                case 3:
                    n = 7;
                    s = 6;
                    break;
                case 128:
                    n = 4;
                    s = 1;
                    break;
                case 129:
                    n = 12;
                    s = 1;
                    break;
                default:
                    need(false, "unknown opcode");
            }
            need(n <= w.size() - p && w[p + s] == n * 4, "malformed transaction");
            ops.push_back({p, n, w[p]});
            p += n;
        }
        return ops;
    }
    // The parts of a compiled transaction: the RTP writes, then for one block of the width the B and C
    // transfers, the A transfers of two row steps, and the waits for A and C.
    struct Parts {
        Block prefix, prologue, a[2], wait_a, wait_c;
    };
    static Parts split(const std::vector<uint32_t>& w, const std::vector<Op>& ops, int lanes) {
        auto arg = [&](size_t i) { return i < ops.size() && ops[i].code == 1 ? int(w[ops[i + 1].p + 8]) : -1; };
        size_t first = 0;
        while (first < ops.size() && ops[first].code == 0) ++first;
        need(first && first % 32 == 0 && arg(first) == 1, "bad core prefix");
        size_t a0 = first;
        while (a0 < ops.size() && arg(a0) != 0) ++a0;
        auto end = [&](size_t i) {
            while (i < ops.size() && (ops[i].code == 1 || ops[i].code == 129)) ++i;
            while (i < ops.size() && (ops[i].code == 0 || ops[i].code == 3)) ++i;
            return i;
        };
        size_t a1 = end(a0), drain = end(a1), next = drain;
        while (next < ops.size() && arg(next) != 1) ++next;
        need(arg(a1) == 0 && arg(next) == 1 && next >= 8, "incomplete source width block");
        auto block = [&](size_t s, size_t e) { return Block{{w.begin() + ops[s].p, w.begin() + ops[e].p}, e - s}; };
        Parts parts;
        parts.prefix = {{w.begin(), w.begin() + ops[first].p}, first};
        parts.prologue = block(first, a0);
        parts.a[0] = block(a0, a1);
        parts.a[1] = block(a1, drain);
        parts.wait_a = block(drain, drain + lanes / 4);
        parts.wait_c = block(next - 8, next);
        for (auto op : parse(parts.wait_a.w)) need(op.code == 128, "bad A completion");
        for (auto op : parse(parts.wait_c.w)) need(op.code == 128, "bad C completion");
        return parts;
    }
    static uint32_t checked(uint64_t n) {
        need(n <= UINT32_MAX, "DMA offset overflow");
        return uint32_t(n);
    }
    static void field(uint32_t& v, uint32_t mask, uint32_t n) {
        need((n & ~mask) == 0, "DMA field overflow");
        v = (v & ~mask) | n;
    }
    Block patch(const Block& source, int h, int w, int ci, int x, int row) const {
        Block b = source;
        auto& v = b.w;
        auto ops = parse(v);
        int rows = h / lanes_, panels = co_ / 128;
        for (size_t i = 0; i < ops.size(); ++i) {
            size_t p = ops[i].p;
            if (ops[i].code == 1) {
                need(i + 1 < ops.size() && ops[i + 1].code == 129, "missing DDR relocation");
                size_t q = ops[++i].p;
                need(v[q + 6] == v[p + 2] + 4 && v[q + 9] == 0 && v[q + 11] == 0 && v[p + 5] == v[q + 10],
                     "bad DDR relocation");
                int arg = v[q + 8], col = (v[p + 2] >> 25) & 7;
                uint64_t offset = 0;
                if (arg == 0) {
                    offset =
                        (uint64_t(co_) +
                         (uint64_t(col / panels) * 4 * rows * w + uint64_t(row) * 4 * w + (x ? x * 64 - 1 : 0)) * ci) *
                        2;
                    field(v[p + 8], 0xfffff, ci / 2 - 1);
                    field(v[p + 9], 0xfffff, checked(uint64_t(w) * ci / 2 - 1));
                    field(v[p + 10], 0x3f00000, uint32_t(ci / 64 - 1) << 20);
                } else if (arg == 1) {
                    const uint64_t bytes = uint64_t(ci) * 9 * 128 / 8 * 9;
                    offset = uint64_t(v[p + 5]) / (uint64_t(source_ci_) * 9 * 128 / 8 * 9) * bytes;
                    v[p + 4] = checked(bytes / 4);
                } else {
                    need(arg == 2, "unknown argument");
                    offset = ((uint64_t(col / panels) * 4 * rows * w + x * 64) * co_ + (col % panels) * 128) * 2;
                    field(v[p + 9], 0xfffff, checked(uint64_t(w) * co_ / 2 - 1));
                    field(v[p + 10], 0xfffff, rows == 1 ? 0 : checked(uint64_t(4) * w * co_ / 2 - 1));
                    field(v[p + 10], 0x3f00000, uint32_t(rows - 1) << 20);
                }
                v[p + 5] = v[q + 10] = checked(offset);
            } else if (ops[i].code == 0) {
                uint32_t reg = v[p + 2] & 0x1ffffff;
                if (reg == 0x1d21c || reg == 0x1d204)
                    field(v[p + 4], 0xff0000, uint32_t(rows - 1) << 16);
                else {
                    need(reg == 0x1d214, "unknown queue");
                    field(v[p + 4], 0xff0000, uint32_t(ci / 64 - 1) << 16);
                }
            }
        }
        return b;
    }

public:
    static std::vector<uint32_t> read(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot read " + path);
        auto bytes = f.tellg();
        need(bytes >= 16 && bytes % 4 == 0, "bad instruction file");
        std::vector<uint32_t> w(size_t(bytes) / 4);
        f.seekg(0);
        need(bool(f.read((char*)w.data(), bytes)), "short read");
        return w;
    }
    Template(const std::string& path, int co)
        : co_(co),
          source_ci_(co),
          source_h_(co == 512   ? 128
                    : co == 256 ? 512
                                : 1024),
          source_w_(source_h_),
          lanes_(32 / (co / 128)) {
        need(co == 512 || co == 256 || co == 128, "unsupported convolution array");
        auto w = read(path);
        auto ops = parse(w, 4);
        need(w[0] == 0x06040100 && w[1] == 0x108 && w[2] == ops.size() && w[3] == w.size() * 4,
             "bad transaction header");
        const Parts parts = split(w, ops, lanes_);
        prefix_ = parts.prefix;
        prologue_ = parts.prologue;
        a_[0] = parts.a[0];
        a_[1] = parts.a[1];
        wait_a_ = parts.wait_a;
        wait_c_ = parts.wait_c;
        const size_t first = prefix_.count;
        size_t per_core = first / 32;
        // The 256 and 128 arrays, and the encoder's 512 array, have one more RTP: their K loop count.
        kloop_ = co == 512 && per_core == 773;
        const bool k_rtp = co != 512 || kloop_;
        need(per_core == size_t(co == 512 ? 772 + kloop_ : co == 256 ? 645 : 324), "unsupported RTP layout");
        for (size_t i = 0; i < first; i += per_core) {
            size_t p = ops[i].p;
            need(w[p + 4] == uint32_t((source_w_ / 64 - 2) / 2) && w[ops[i + 1].p + 4] == uint32_t(source_h_ / lanes_),
                 "bad shape RTP");
            rtp_.push_back({p + 4, ops[i + 1].p + 4, k_rtp ? ops[i + 2].p + 4 : 0,
                            co == 128 ? 0 : ops[i + (k_rtp ? 3 : 2)].p + 4});
        }
        need(build(source_h_, source_w_, source_ci_, false) == w,
             "source transaction reconstruction differs");
    }
    int lanes() const { return lanes_; }
    std::vector<uint32_t> build(int h, int w, int ci, bool bypass = true, bool fused = false) const {
        need(h > 0 && h % lanes_ == 0 && h / lanes_ <= 64 && w >= 128 && w % 128 == 0, "unaligned execution shape");
        need(ci >= 128 && ci <= 512 && ci % 128 == 0 && (co_ != 512 || ci == 512 || kloop_) && (co_ != 128 || ci <= 256),
             "unsupported input channels");
        auto out = prefix_.w;
        size_t count = prefix_.count;
        const int rows = h / lanes_;
        for (auto r : rtp_) {
            out[r[0]] = (w / 64 - 2) / 2;
            out[r[1]] = rows;
            if (r[2]) out[r[2]] = 3 * (ci / 128);
            if (r[3] && fused)
                out[r[3]] = 0;
            else if (r[3] && bypass)
                out[r[3]] = 1;
        }
        auto append = [&](const Block& b) {
            out.insert(out.end(), b.w.begin(), b.w.end());
            count += b.count;
        };
        for (int x = 0; x < w / 64; ++x) {
            append(patch(prologue_, h, w, ci, x, 0));
            for (int row = 0; row < rows; ++row) {
                append(patch(a_[row % 2], h, w, ci, x, row));
                if (row) append(wait_a_);
            }
            append(wait_a_);
            append(wait_c_);
        }
        out[2] = checked(count);
        out[3] = checked(uint64_t(out.size()) * 4);
        return out;
    }
};
// The same schedule for the encoder's convolutions with stride 2, for an output of h x w pixels.
// A is a prefix, then 2h+1 rows of 2w+1 pixels: the image and a row and a column of zeros, which this
// convolution pads at the bottom and on the right. A lane reads nine rows of 2*tile+1 pixels at a time
// and writes 4 x tile output pixels.
class DownsampleTemplate {
    using T = Template;
    T::Block prefix_, prologue_, a_[2], wait_a_, wait_c_;
    int c_, source_size_, lanes_, tile_;
    size_t a_prefix_ = 0;
    std::vector<std::array<size_t, 2>> rtp_;
    static void need(bool ok, const char* message) { T::need(ok, message); }
    T::Block patch(const T::Block& source, int h, int w, int x, int row) const {
        T::Block b = source;
        auto& v = b.w;
        const auto ops = T::parse(v);
        const int rows = h / lanes_, panels = c_ / 128;
        const uint64_t line = (uint64_t(w) * 2 + 1) * c_;
        for (size_t i = 0; i < ops.size(); ++i) {
            const size_t p = ops[i].p;
            if (ops[i].code == 1) {
                need(i + 1 < ops.size() && ops[i + 1].code == 129, "missing DDR relocation");
                const size_t q = ops[++i].p;
                need(v[q + 6] == v[p + 2] + 4 && v[q + 9] == 0 && v[q + 11] == 0 && v[p + 5] == v[q + 10],
                     "bad DDR relocation");
                const int arg = v[q + 8], col = (v[p + 2] >> 25) & 7;
                if (arg == 0) {
                    const uint64_t first_row = (uint64_t(col / panels) * rows + row) * 8;
                    v[p + 5] = v[q + 10] = T::checked((a_prefix_ + first_row * line + uint64_t(x) * tile_ * 2 * c_) * 2);
                    T::field(v[p + 9], 0xfffff, T::checked(line / 2 - 1));
                } else if (arg == 2) {
                    const uint64_t first = (uint64_t(col / panels) * 4 * rows * w + x * tile_) * c_ + (col % panels) * 128;
                    v[p + 5] = v[q + 10] = T::checked(first * 2);
                    T::field(v[p + 9], 0xfffff, T::checked(uint64_t(w) * c_ / 2 - 1));
                    T::field(v[p + 10], 0xfffff, rows == 1 ? 0 : T::checked(uint64_t(4) * w * c_ / 2 - 1));
                    T::field(v[p + 10], 0x3f00000, uint32_t(rows - 1) << 20);
                } else
                    need(arg == 1, "unknown argument");
            } else if (ops[i].code == 0) {
                const uint32_t reg = v[p + 2] & 0x1ffffff;
                if (reg == 0x1d21c || reg == 0x1d204)
                    T::field(v[p + 4], 0xff0000, uint32_t(rows - 1) << 16);
                else
                    need(reg == 0x1d214, "unknown queue");
            }
        }
        return b;
    }
    uint32_t width_rtp(int w) const { return c_ == 256 ? w / 32 : (w / 64 - 2) / 2; }

public:
    DownsampleTemplate(const std::string& path, int channels)
        : c_(channels),
          source_size_(65536 / channels),
          lanes_(32 / (channels / 128)),
          tile_(channels == 256 ? 32 : 64) {
        need(c_ == 512 || c_ == 256 || c_ == 128, "unsupported downsampling array");
        const auto w = T::read(path);
        const auto ops = T::parse(w, 4);
        need(w[0] == 0x06040100 && w[1] == 0x108 && w[2] == ops.size() && w[3] == w.size() * 4,
             "bad transaction header");
        const T::Parts parts = T::split(w, ops, lanes_);
        prefix_ = parts.prefix;
        prologue_ = parts.prologue;
        a_[0] = parts.a[0];
        a_[1] = parts.a[1];
        wait_a_ = parts.wait_a;
        wait_c_ = parts.wait_c;
        a_prefix_ = a_[0].w[5] / 2;
        const size_t per_core = prefix_.count / 32;
        need(per_core == size_t(c_ == 512 ? 260 : c_ == 256 ? 132 : 324), "unsupported RTP layout");
        for (size_t i = 0; i < prefix_.count; i += per_core) {
            const size_t width = ops[i].p + 4, rows = ops[i + 1].p + 4;
            need(w[width] == width_rtp(source_size_) && w[rows] == uint32_t(source_size_ / lanes_),
                 "bad shape RTP");
            rtp_.push_back({width, rows});
        }
        need(build(source_size_, source_size_) == w, "source transaction reconstruction differs");
    }
    size_t a_prefix() const { return a_prefix_; }
    // The program's output shape for an h x w input: whole lanes and whole width blocks.
    std::array<int, 2> output_shape(int h, int w) const {
        const int align = c_ == 256 ? 32 : 128;
        return {(h / 2 + lanes_ - 1) / lanes_ * lanes_, (w / 2 + align - 1) / align * align};
    }
    std::vector<uint32_t> build(int h, int w) const {
        need(h > 0 && h % lanes_ == 0 && h / lanes_ <= 64 && w > 0 && w % (c_ == 256 ? 32 : 128) == 0,
             "unaligned execution shape");
        auto out = prefix_.w;
        size_t count = prefix_.count;
        const int rows = h / lanes_;
        for (const auto& [width_word, rows_word] : rtp_) {
            out[width_word] = width_rtp(w);
            out[rows_word] = rows;
        }
        auto append = [&](const T::Block& b) {
            out.insert(out.end(), b.w.begin(), b.w.end());
            count += b.count;
        };
        for (int x = 0; x < w / tile_; ++x) {
            append(patch(prologue_, h, w, x, 0));
            for (int row = 0; row < rows; ++row) {
                append(patch(a_[row % 2], h, w, x, row));
                if (row) append(wait_a_);
            }
            append(wait_a_);
            append(wait_c_);
        }
        out[2] = T::checked(count);
        out[3] = T::checked(uint64_t(out.size()) * 4);
        return out;
    }
};
}  // namespace vae_spatial_runtime
