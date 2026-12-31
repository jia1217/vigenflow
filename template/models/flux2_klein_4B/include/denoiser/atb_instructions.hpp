#pragma once
// Instructions of the ATB GEMMs (npu_designs/gemm/atb_acc_bfp16/) for any number of rows.
//
// A tile has 192 x 128 x 96 values, the array has 4 rows and 8 columns of cores, and C comes back
// as packed BFP16. The number of rows M is only in the instructions: the loop counts of the cores,
// the A and C transfers of each step, and how often B is replayed. So one program serves every M
// that is a multiple of 768 (four tiles of 192 rows).
//
// build() writes what the compiler writes: each transfer takes the lowest free descriptor of its
// shim tile and returns it when the transfer has finished. The constructor first rebuilds the
// compiled file at its own M and stops unless every word is the same.
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace atb {

constexpr size_t kTileM = 192, kTileK = 128, kTileN = 96, kCols = 8, kRows = 4;
constexpr size_t kRowBlock = kTileM * kRows;   // 768 rows per M step
constexpr size_t kColGroup = kTileN * kCols;   // 768 columns per N group

inline size_t padded_rows(size_t rows) { return (rows + kRowBlock - 1) / kRowBlock * kRowBlock; }

// Buffer sizes compiled into the two programs (npu_designs/gemm/atb_acc_bfp16/array.py).
struct Hardware {
    size_t res_lo = 20, res_hi = 22;   // resident B tiles, mem tiles 0-3 / 4-7
    size_t stage_lo = 1, stage_hi = 1; // B tiles per streamed stage
    size_t res_chunks = 4;             // resident buffer lock chunks
    uint32_t rtp = 0xed00;             // core RTP buffer
    uint32_t rtp_lock = 0x1f060;       // core lock 6
};

class Program {
    std::array<uint32_t, 2> header_{};
    size_t k_, n_;
    bool resident_;
    Hardware hw_;
    std::vector<uint32_t> source_;

    struct Emit {
        std::vector<uint32_t> w;
        uint32_t ops = 0;
        std::array<uint16_t, kCols> used{};   // shim BD ids in use per column
        static uint32_t tile(size_t col, size_t row) { return uint32_t(col << 25 | row << 20); }
        void write32(uint32_t addr, uint32_t value) { w.insert(w.end(), {0u, 0u, addr, 0u, value, 0x18u}); ++ops; }
        void mask32(uint32_t addr, uint32_t value, uint32_t mask) { w.insert(w.end(), {3u, 0u, addr, 0u, value, mask, 0x1cu}); ++ops; }
        void sync(size_t col) { w.insert(w.end(), {0x80u, 0x10u, uint32_t(col << 16), 0x10100u}); ++ops; }
        struct Task { size_t col; uint32_t bd; };
        enum Channel { mm2s0, mm2s1, s2mm0 };
        // shim_dma_single_bd_task with sizes [repeat+1, 1, 1, len] + dma_start_task.
        Task task(size_t col, Channel ch, uint32_t arg, uint64_t offset_blocks, uint64_t len_blocks, uint32_t repeat) {
            uint32_t bd = 0;
            while (bd < 16 && (used[col] >> bd & 1)) ++bd;
            if (bd == 16) throw std::runtime_error("ATB instructions: shim BD ids exhausted");
            used[col] |= uint16_t(1u << bd);
            const uint64_t offset = offset_blocks * 9, words = len_blocks * 9 / 4;
            if (offset > UINT32_MAX || words > UINT32_MAX || (len_blocks * 9) % 4 || repeat > 255)
                throw std::runtime_error("ATB instructions: transfer exceeds the BD fields");
            const uint32_t reg = tile(col, 0) + 0x1d000 + 0x20 * bd;
            w.insert(w.end(), {1u, 0u, reg, 0x30u, uint32_t(words), uint32_t(offset), 0u, 0u,
                               0xc0000000u, 0x2000000u, 0u, 0x2000000u});
            w.insert(w.end(), {0x81u, 0x30u, 0u, 0u, 0u, 0u, reg + 4, 0u, arg, 0u, uint32_t(offset), 0u});
            ops += 2;
            const uint32_t queue = ch == mm2s0 ? 0x1d214 : ch == mm2s1 ? 0x1d21c : 0x1d204;
            if (ch == s2mm0) mask32(tile(col, 0) + 0x1d200, 0xf00, 0x1f00);
            write32(tile(col, 0) + queue, (ch == s2mm0 ? 0x80000000u : 0u) | repeat << 16 | bd);
            return {col, bd};
        }
        void free(const Task& t) { used[t.col] &= uint16_t(~(1u << t.bd)); }
        // aiex.npu.push_queue on mem tile channel 1 (direction 0 = S2MM, 1 = MM2S).
        void mt_push(size_t col, int direction, uint32_t bd, size_t count) {
            if (count >= 1) write32(tile(col, 1) + (direction ? 0xa063c : 0xa060c), uint32_t(count - 1) << 16 | bd);
        }
    };

public:
    Program(const std::string& path, size_t compiled_m, size_t k, size_t n, bool resident, Hardware hw = {})
        : k_(k), n_(n), resident_(resident), hw_(hw) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot read instructions: " + path);
        const auto bytes = size_t(f.tellg());
        if (bytes < 16 || bytes % 4) throw std::runtime_error("Invalid binary instructions: " + path);
        source_.resize(bytes / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(source_.data()), std::streamsize(bytes));
        if (!f) throw std::runtime_error("Short instruction read: " + path);
        header_ = {source_[0], source_[1]};
        if (build(compiled_m) != source_)
            throw std::runtime_error("ATB instructions do not reproduce " + path +
                                     " (was the design changed?)");
    }

    std::vector<uint32_t> build(size_t m) const { return build(m, k_, n_); }

    // Another shape on the same hardware. N is free on both designs; K is free
    // on streamed B and fixed by the xclbin on resident B.
    // row0 and m_total select a row window [row0, row0 + m) of an A/C pair of
    // m_total rows: A is row-tile-major (rows offset), C is column-tile-major
    // (each column tile spans m_total rows). The defaults are the whole matrix.
    std::vector<uint32_t> build(size_t m, size_t k, size_t n, size_t row0 = 0, size_t m_total = 0) const {
        if (!m_total) m_total = row0 + m;
        if (row0 % kRowBlock || row0 + m > m_total || m_total % kRowBlock)
            throw std::runtime_error("ATB instructions: bad row window");
        if (!m || m % kRowBlock) throw std::runtime_error("ATB row count must be a positive multiple of 768");
        if (k % kTileK || n % kColGroup || (k / kTileK) % 2) throw std::runtime_error("ATB instructions: K or N is not whole tiles");
        if (resident_ && k != k_) throw std::runtime_error("ATB instructions: the resident-B xclbin is compiled for one K");
        const size_t k_ = k, n_ = n;   // shadow the source shape below
        const size_t M_num = m / kRowBlock, N_num = n_ / kColGroup, K_TILES = k_ / kTileK;
        if (M_num > 256) throw std::runtime_error("ATB instructions: M exceeds the queue repeat range");
        if (resident_ && M_num < 2) throw std::runtime_error("ATB instructions: resident B needs M >= 1536");
        const size_t B_size = kTileK * kTileN / 8;            // blocks per B tile
        const size_t MT_C = kTileM * kTileN / 8;              // blocks per C tile
        const size_t B_col = k_ * n_ / 8 / kCols;             // one column's B, all groups
        const size_t B_group = K_TILES * B_size;              // one column's B, one group
        const size_t one_A = kTileM * k_ / 8;
        const size_t M_tiles = m_total / kTileM;   // C column-tile height
        const size_t i0 = row0 / kRowBlock;
        const auto res = [&](size_t c) { return c >= 4 ? hw_.res_hi : hw_.res_lo; };

        Emit e;
        e.w = {header_[0], header_[1], 0, 0};
        for (size_t col = 0; col < kCols; ++col)
            for (size_t row = 0; row < kRows; ++row) {
                const uint32_t t = Emit::tile(col, row + 2);
                e.write32(t + hw_.rtp, uint32_t(K_TILES / 2));
                e.write32(t + hw_.rtp + 4, uint32_t(M_num * N_num));
                e.write32(t + hw_.rtp_lock, 1);
            }

        const size_t steps = M_num * N_num;
        std::vector<std::array<Emit::Task, kCols>> A(steps), C(steps);
        std::vector<std::vector<Emit::Task>> B(N_num);
        size_t awaited = 0;
        auto await_one = [&](size_t s) {
            const size_t g = s / M_num, i = s % M_num;
            for (size_t col = 0; col < kCols; ++col) e.sync(col);
            for (size_t col = 0; col < kCols; ++col) {
                if (col < kRows) e.free(A[s][col]);
                e.free(C[s][col]);
            }
            if (i == M_num - 1) { for (auto& t : B[g]) e.free(t); B[g].clear(); }
        };
        auto await_step = [&](long s) { for (; long(awaited) <= s; ++awaited) await_one(awaited); };
        auto push_ac = [&](size_t s) {
            const size_t g = s / M_num, i = s % M_num;
            for (size_t col = 0; col < kCols; ++col) {
                if (col < kRows)
                    A[s][col] = e.task(col, Emit::mm2s0, 0, ((i0 + i) * kRowBlock + col * kTileM) * k_ / 8, one_A, 0);
                const size_t tc = g * kCols + col;
                C[s][col] = e.task(col, Emit::s2mm0, 2, (tc * M_tiles + (i0 + i) * kRows) * MT_C, kRows * MT_C, 0);
            }
        };

        if (!resident_) {
            for (size_t s = 0; s < steps; ++s) {
                const size_t g = s / M_num, i = s % M_num;
                if (i == 0)
                    for (size_t col = 0; col < kCols; ++col)
                        B[g].push_back(e.task(col, Emit::mm2s1, 1, B_col * col + B_group * g, B_group, uint32_t(M_num - 1)));
                push_ac(s);
                await_step(long(s) - 2);
            }
            await_step(long(steps) - 2);
            await_step(long(steps) - 1);
        } else {
            if (hw_.res_chunks < 2 || (K_TILES - hw_.res_lo) % hw_.stage_lo || (K_TILES - hw_.res_hi) % hw_.stage_hi)
                throw std::runtime_error("ATB instructions: unsupported resident configuration");
            const size_t n_stages = std::max((K_TILES - hw_.res_lo) / hw_.stage_lo, (K_TILES - hw_.res_hi) / hw_.stage_hi);
            const uint32_t bd_fill = 24, bd_s0 = uint32_t(24 + hw_.res_chunks);
            const uint32_t bd_res = uint32_t(bd_s0 + n_stages), bd_res_last = uint32_t(bd_res + hw_.res_chunks + n_stages);
            auto start_group_b = [&](size_t g) {
                for (size_t col = 0; col < kCols; ++col)   // fill F(g)
                    B[g].push_back(e.task(col, Emit::mm2s1, 1, B_col * col + B_group * g, res(col) * B_size, 0));
                for (size_t col = 0; col < kCols; ++col)   // streamed part S(g), once per M step
                    B[g].push_back(e.task(col, Emit::mm2s1, 1, B_col * col + B_group * g + res(col) * B_size,
                                          B_group - res(col) * B_size, uint32_t(M_num - 1)));
                for (size_t col = 0; col < kCols; ++col) {
                    if (g >= 1) e.mt_push(col, 0, bd_fill, 1);
                    e.mt_push(col, 0, bd_s0, M_num - 1);
                    e.mt_push(col, 1, bd_res, M_num - 1 - (g == 0 ? 1 : 0));
                    e.mt_push(col, 1, bd_res_last, 1);
                }
            };
            start_group_b(0);
            for (size_t s = 0; s < steps; ++s) {
                const size_t g = s / M_num, i = s % M_num;
                push_ac(s);
                if (i == M_num - 1 && g + 1 < N_num) { await_step(long(s) - 1); start_group_b(g + 1); }
                await_step(long(s) - 2);
            }
            await_step(long(steps) - 1);
            // Re-arm for the next run: lock state, F(0) and the first output replay.
            const uint32_t ready[] = {0, 31, 32, 33, 34, 35, 36, 37, 38};
            const uint32_t gate[] = {3, 41, 42, 43, 44, 45, 46, 47, 48};
            if (hw_.res_chunks > 9) throw std::runtime_error("ATB instructions: too many resident chunks");
            for (size_t col = 0; col < kCols; ++col) {
                const uint32_t mt = Emit::tile(col, 1) + 0xc0000;
                for (size_t j = 0; j < hw_.res_chunks; ++j) {
                    e.write32(mt + ready[j] * 0x10, 0);
                    e.write32(mt + gate[j] * 0x10, 1);
                }
                e.mt_push(col, 0, bd_fill, 1);
                e.mt_push(col, 1, bd_res, 1);
            }
        }
        e.w[2] = e.ops;
        e.w[3] = uint32_t(e.w.size() * 4);
        return e.w;
    }
};

}  // namespace atb
