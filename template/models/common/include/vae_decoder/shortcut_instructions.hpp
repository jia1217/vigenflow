#pragma once
// Runtime M for the VAE 1x1 shortcut GEMM (fused_skip.xclbin):
// C = A x B + Skip, A [bias 2048 | M x K] BF16,
// B BFP16, C and Skip [M x N] BF16. skip_256.txt is K=512 N=256 (two N panels),
// skip_128.txt is K=256 N=128 (one panel). M (pixels) only enters the runtime
// sequence: one loop iteration per 2048 rows, num_M = M/1024 in the core RTPs.
//
// The sequence of npu_designs/vae_decoder/shortcut/array.py is replayed with the compiler's BD assignment
// (lowest free id per shim column, returned at dma_free_task). Every constant word
// (RTP prefix, BD geometry, B descriptors) comes from the compiled file, and the
// constructor refuses a file it does not rebuild word for word.
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace skip_runtime {

class Program {
    static constexpr uint64_t kM = 128, kRows = 4, kMtK = 256, kBias = 128 * 8 * 2;
    std::vector<uint32_t> source_;
    uint64_t k_, n_, source_m_;
    int panels_;
    std::vector<size_t> num_m_words_;  // RTP word index of num_M per core
    std::vector<uint32_t> prefix_;     // header + RTP/lock writes
    std::array<uint32_t, 8> bd_bias_{}, bd_a_{}, bd_c_{}, bd_skip_{};
    std::vector<std::array<uint32_t, 8>> bd_b_;  // per panel, offset included
    std::vector<uint32_t> b_patch_;              // per panel, DDR patch offset

    static void need(bool ok, const char* why) {
        if (!ok) throw std::runtime_error(std::string("skip runtime: ") + why);
    }
    static uint32_t tile(uint32_t col) { return col << 25; }

    struct Emit {
        std::vector<uint32_t> w;
        uint32_t ops = 0;
        std::array<uint16_t, 8> used{};
        struct Task {
            uint32_t col, bd;
        };
        uint32_t alloc(uint32_t col) {
            uint32_t bd = 0;
            while (bd < 16 && (used[col] >> bd & 1)) ++bd;
            need(bd < 16, "shim BD ids exhausted");
            used[col] |= uint16_t(1u << bd);
            return bd;
        }
        void free(const Task& t) { used[t.col] &= uint16_t(~(1u << t.bd)); }
        // queue: 0x1d214 MM2S0, 0x1d21c MM2S1, 0x1d204 S2MM0; ctrl: register for the token mask
        Task task(uint32_t col, const std::array<uint32_t, 8>& words, uint32_t arg, uint64_t offset, uint32_t queue,
                  uint32_t ctrl) {
            need(offset <= UINT32_MAX, "offset exceeds 32 bits");
            const uint32_t bd = alloc(col), reg = tile(col) + 0x1d000 + 0x20 * bd;
            w.insert(w.end(), {1u, 0u, reg, 0x30u});
            w.insert(w.end(), words.begin(), words.end());
            w[w.size() - 7] = uint32_t(offset);
            w.insert(w.end(), {0x81u, 0x30u, 0u, 0u, 0u, 0u, reg + 4, 0u, arg, 0u, uint32_t(offset), 0u});
            ops += 2;
            if (ctrl) {
                w.insert(w.end(), {3u, 0u, tile(col) + ctrl, 0u, 0xf00u, 0x1f00u, 0x1cu});
                ++ops;
            }
            w.insert(w.end(), {0u, 0u, tile(col) + queue, 0u, (ctrl ? 0x80000000u : 0u) | bd, 0x18u});
            ++ops;
            return {col, bd};
        }
        void sync(uint32_t col, bool mm2s, uint32_t channel) {
            w.insert(w.end(), {0x80u, 0x10u, col << 16 | (mm2s ? 1u : 0u), channel << 24 | 0x10100u});
            ++ops;
        }
    };

public:
    Program(const std::string& path, uint64_t source_m, uint64_t k, uint64_t n)
        : k_(k), n_(n), source_m_(source_m), panels_(n == 256 ? 2 : 1) {
        need((n == 256 && k == 512) || (n == 128 && k == 256), "unsupported skip shape");
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        need(bool(f), "cannot read instructions");
        const auto bytes = size_t(f.tellg());
        need(bytes >= 16 && bytes % 4 == 0, "bad instruction file");
        source_.resize(bytes / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(source_.data()), std::streamsize(bytes));
        // RTP/lock prefix: write32 records up to the first BD write.
        size_t p = 4;
        while (p < source_.size() && source_[p] == 0) p += 6;
        prefix_.assign(source_.begin(), source_.begin() + p);
        for (size_t q = 4; q + 18 <= p; q += 6)
            if (source_[q + 6 + 2] == source_[q + 2] + 4 && source_[q + 12 + 2] == source_[q + 2] + 8 &&
                source_[q + 18 + 2] == source_[q + 2] + 12 && source_[q + 12 + 4] == source_m / 1024) {
                num_m_words_.push_back(q + 12 + 4);
                q += 18;
            }
        need(num_m_words_.size() == 32, "expected 32 core RTP blocks");
        // BD geometry by kind, from the first record of each: bias (arg 0, Skip column),
        // A (arg 0), B (arg 1, per panel), C (arg 2), Skip (arg 3).
        std::map<int, int> seen;
        for (size_t q = p; q + 24 <= source_.size();) {
            const uint32_t code = source_[q];
            if (code == 1) {
                const uint32_t arg = source_[q + 12 + 8];
                std::array<uint32_t, 8> words;
                std::copy(source_.begin() + q + 4, source_.begin() + q + 12, words.begin());
                // The first 2 x panels descriptors are the bias rows (arg 0 into the skip columns).
                const int kind = seen[10] < 2 * panels_ ? 10 : int(arg);
                if (kind == 10) {
                    if (!seen[10]) bd_bias_ = words;
                    ++seen[10];
                } else if (kind == 0) {
                    if (!seen[0]) bd_a_ = words;
                    ++seen[0];
                } else if (kind == 1) {
                    if (int(bd_b_.size()) < panels_) {
                        bd_b_.push_back(words);
                        b_patch_.push_back(source_[q + 12 + 10]);
                    }
                } else if (kind == 2) {
                    if (!seen[2]) bd_c_ = words;
                    ++seen[2];
                } else if (kind == 3) {
                    if (!seen[3]) bd_skip_ = words;
                    ++seen[3];
                }
                q += 24;
            } else if (code == 0)
                q += 6;
            else if (code == 3)
                q += 7;
            else if (code == 128)
                q += 4;
            else
                need(false, "unexpected opcode");
            if (int(bd_b_.size()) == panels_ && seen[2] && seen[3] && seen[0]) break;
        }
        need(seen[10] == 2 * panels_ && int(bd_b_.size()) == panels_, "unexpected bias/B layout");
        need(build(source_m) == source_, "does not rebuild the compiled file");
    }

    // M: pixels, a positive multiple of 2048.
    std::vector<uint32_t> build(uint64_t m) const {
        need(m > 0 && m % 2048 == 0, "M must be a positive multiple of 2048");
        need((m * k_ + kBias) * 2 <= UINT32_MAX && m * n_ * 2 <= UINT32_MAX, "buffers exceed 32-bit offsets");
        Emit e;
        e.w = prefix_;
        e.ops = uint32_t((prefix_.size() - 4) / 6);
        for (auto i : num_m_words_) e.w[i] = uint32_t(m / 1024);
        const uint32_t q_mm2s0 = 0x1d214, q_mm2s1 = 0x1d21c, q_s2mm0 = 0x1d204;
        const uint32_t ctrl_mm2s1 = 0x1d218, ctrl_s2mm0 = 0x1d200;
        // Bias rows into the skip columns, awaited before the loop.
        std::vector<Emit::Task> bias;
        for (int s = 0; s < 2; ++s)
            for (int p = 0; p < panels_; ++p)
                bias.push_back(e.task(uint32_t(4 + p + 2 * s), bd_bias_, 0, 0, q_mm2s1, ctrl_mm2s1));
        for (auto& t : bias) e.sync(t.col, true, 1);
        for (auto& t : bias) e.free(t);

        const uint64_t n_kt = k_ / kMtK, one_a = kM * k_, one_c = kM * n_, iterations = m / (kM * kRows) / 4;
        std::vector<Emit::Task> A(16 * n_kt), B(2 * panels_), C(4 * panels_), Skip(4 * panels_);
        uint64_t a_offset = 0, c_offset = 0;
        auto start_a = [&](size_t base, uint32_t c0, uint32_t c1, uint64_t extra) {
            for (uint32_t j = c0; j < c1; ++j)
                for (uint64_t kt = 0; kt < n_kt; ++kt)
                    A[base + (j - c0) * n_kt + kt] =
                        e.task(j, bd_a_, 0, (a_offset + (j - c0) * kM * k_ + extra + kt * kMtK) * 2, q_mm2s0, 0);
        };
        auto start_b = [&](size_t base) {
            for (int p = 0; p < panels_; ++p) {
                auto words = bd_b_[size_t(p)];
                B[base + size_t(p)] = e.task(uint32_t(p), words, 1, b_patch_[size_t(p)], q_mm2s1, 0);
            }
        };
        auto start_c = [&](size_t base, uint32_t parity, uint64_t m_off) {
            for (int p = 0; p < panels_; ++p) {
                const uint32_t col = uint32_t(4 + p) + 2 * parity;
                const uint64_t off = (c_offset + m_off + uint64_t(p) * kM) * 2;
                C[base + size_t(p)] = e.task(col, bd_c_, 2, off, q_s2mm0, ctrl_s2mm0);
                Skip[base + size_t(p)] = e.task(col, bd_skip_, 3, off, q_mm2s1, 0);
            }
        };
        auto await_free = [&](size_t a0, size_t a1, size_t b0, size_t b1, size_t c0, size_t c1) {
            for (size_t i = c0; i < c1; ++i) e.sync(C[i].col, false, 0);
            for (size_t i = a0; i < a1; ++i) e.free(A[i]);
            for (size_t i = b0; i < b1; ++i) e.free(B[i]);
            for (size_t i = c0; i < c1; ++i) {
                e.free(C[i]);
                e.free(Skip[i]);
            }
        };
        const size_t np = size_t(panels_), nk = size_t(n_kt);
        for (uint64_t i = 0; i < iterations; ++i) {
            a_offset = i * one_a * kRows * 4 + kBias;
            c_offset = i * one_c * kRows * 4;
            start_a(0, 0, 4, 0);
            start_b(0);
            start_c(0, 0, 0);
            start_a(4 * nk, 4, 8, one_a * kRows);
            start_c(np, 1, one_c * kRows);
            if (i > 0) await_free(8 * nk, 16 * nk, np, 2 * np, 2 * np, 4 * np);
            start_a(8 * nk, 0, 4, one_a * kRows * 2);
            start_b(np);
            start_c(2 * np, 0, one_c * kRows * 2);
            start_a(12 * nk, 4, 8, one_a * kRows * 3);
            start_c(3 * np, 1, one_c * kRows * 3);
            await_free(0, 8 * nk, 0, np, 0, 2 * np);
        }
        await_free(8 * nk, 16 * nk, np, 2 * np, 2 * np, 4 * np);
        e.w[2] = e.ops;
        e.w[3] = uint32_t(e.w.size() * 4);
        return e.w;
    }
};

}  // namespace skip_runtime
