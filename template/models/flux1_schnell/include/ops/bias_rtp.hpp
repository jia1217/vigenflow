#pragma once
#include "runtime/npu_utils.hpp"
// Must match npu_designs/gemm/bfp16_acc_bf16/array.py.
constexpr uint32_t kBiasSentinel = 0x7A500000u;
constexpr size_t kAieCols = 8, kCoresPerCol = 4, kPanelN = 128, kColGroupN = 1024;

// Finds the bias RTP placeholders once, then rewrites them with a new bias before
// each call. Placeholder = sentinel | aie_col << 16 | word; word w of column col holds
// bias[t*1024 + col*128 + c] for (t, c) = divmod(2w, 128), two bf16 per i32.
class BiasRtpPatcher {
public:
    // cores_per_col: core rows the design uses (4; 2 for the m128r2 design).
    BiasRtpPatcher(npu_sequence& seq, size_t N, size_t cores_per_col = kCoresPerCol) : seq_(seq), N_(N) {
        const size_t words_per_col = N / kAieCols / 2;
        const uint32_t* insts = seq_.bo().map<uint32_t*>();
        const size_t n = seq_.size() / sizeof(uint32_t);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t v = insts[i];
            if ((v & 0xFFF00000u) != kBiasSentinel) continue;
            const uint32_t col = (v >> 16) & 0xF, word = v & 0xFFFF;
            if (col < kAieCols && word < words_per_col) slots_.push_back({i, col, word});
        }
        const size_t expected = kAieCols * cores_per_col * words_per_col;
        if (slots_.size() != expected)
            throw std::runtime_error("bias RTP placeholders: found " + std::to_string(slots_.size()) + ", expected " +
                                     std::to_string(expected) + " (instructions built for another N?)");
    }

    void patch(const std::vector<uint16_t>& bias) {
        if (bias.size() != N_) throw std::runtime_error("bias size != N");
        uint32_t* insts = seq_.bo().map<uint32_t*>();
        for (const auto& s : slots_) {
            const size_t k = 2 * size_t(s.word), panel = k / kPanelN, c = k % kPanelN;
            const size_t base = panel * kColGroupN + s.col * kPanelN;
            insts[s.index] = uint32_t(bias[base + c]) | (uint32_t(bias[base + c + 1]) << 16);
        }
        seq_.sync();
    }
    size_t slots() const { return slots_.size(); }

private:
    struct Slot {
        size_t index;
        uint32_t col, word;
    };
    npu_sequence& seq_;
    size_t N_;
    std::vector<Slot> slots_;
};


// Activation after the GEMM (config RTP word 3, npu_designs/gemm/bfp16_acc_bf16/array.py): the sequence writes
// kActSentinel | mode, one word per core. set() rewrites the mode in place, so one instruction
// file serves both the plain and the activated GEMM of a shape; call it before a run.
enum class MmAct : uint32_t { None = 0, SiLU = 1, GELU = 2 };
constexpr uint32_t kActSentinel = 0x7AC00000u;

class ActRtpPatcher {
public:
    ActRtpPatcher(npu_sequence& seq, size_t cores = kAieCols * kCoresPerCol) : seq_(seq) {
        const uint32_t* insts = seq_.bo().map<uint32_t*>();
        const size_t n = seq_.size() / sizeof(uint32_t);
        for (size_t i = 0; i < n; ++i)
            if ((insts[i] & 0xFFFFFFF0u) == kActSentinel) slots_.push_back(i);
        // Instructions built before the act RTP have none: they only run as MmAct::None.
        if (!slots_.empty() && slots_.size() != cores)
            throw std::runtime_error("act RTP words: found " + std::to_string(slots_.size()) + ", expected " +
                                     std::to_string(cores));
        current_ = slots_.empty() ? MmAct::None : MmAct(insts[slots_[0]] & 0xFu);
    }

    // Returns true when the words changed (the instruction BO was synced).
    bool set(MmAct act) {
        if (act == current_) return false;
        if (slots_.empty())
            throw std::runtime_error("instructions have no act RTP words (built before GELU/act support); rebuild them");
        uint32_t* insts = seq_.bo().map<uint32_t*>();
        for (size_t i : slots_) insts[i] = kActSentinel | uint32_t(act);
        seq_.sync();
        current_ = act;
        return true;
    }
    MmAct current() const { return current_; }
    size_t slots() const { return slots_.size(); }

private:
    npu_sequence& seq_;
    std::vector<size_t> slots_;
    MmAct current_;
};
