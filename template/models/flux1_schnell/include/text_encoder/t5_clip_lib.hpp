#ifndef T5_CLIP_LIB_HPP
#define T5_CLIP_LIB_HPP
// FLUX.1-schnell text encoders on the CPU, without libtorch:
//   T5-XXL encoder -> txt [256, 4096]  last_hidden_state
//   CLIP-L text    -> vec [768]        pooler_output
//
// Weights: one <name>_bf16_u16.bin per
// tensor, row-major [out, in] (not transposed), memory-mapped read-only.
//
// Numerics follow transformers' bf16 path so the result can be checked against a
// GPU run: each torch op computes
// in fp32 and rounds its result to bf16 (round-to-nearest-even, as
// _mm512_cvtneps_pbh does). T5LayerNorm's variance and the attention softmax stay in
// fp32, as in transformers.

#include <immintrin.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenizers_cpp.h"
#include "ops/op_trace.hpp"

namespace te {

namespace fs = std::filesystem;

// ============================================================================
// bf16 helpers (bf16 == top 16 bits of the fp32 bit pattern)
// ============================================================================
inline float bf16_to_f32(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    u += 0x7FFF + ((u >> 16) & 1);  // round-to-nearest-even on the 16 dropped bits
    return uint16_t(u >> 16);
}

static inline __m512 load_bf16_ps(const uint16_t* p) {
    __m256i v = _mm256_loadu_si256((const __m256i*)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

static inline void store_ps_bf16(uint16_t* p, __m512 x) {
    _mm256_storeu_si256((__m256i*)p, (__m256i)_mm512_cvtneps_pbh(x));
}

// fp32 -> bf16 -> fp32: the value torch sees after an op's result is stored as bf16.
static inline __m512 round_bf16_ps(__m512 x) {
    __m256i r = (__m256i)_mm512_cvtneps_pbh(x);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r), 16));
}

inline float round_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }

struct AlignedFree {
    void operator()(void* p) const { std::free(p); }
};
template <typename T>
using aligned_array = std::unique_ptr<T[], AlignedFree>;

template <typename T>
aligned_array<T> make_aligned(size_t count) {
    size_t bytes = ((count * sizeof(T) + 63) / 64 + 1) * 64;
    T* p = static_cast<T*>(std::aligned_alloc(64, bytes));
    if (!p) throw std::bad_alloc();
    return aligned_array<T>(p);
}

// ============================================================================
// Read-only memory-mapped <name>_bf16_u16.bin (lives in the page cache)
// ============================================================================
class Bf16File {
public:
    Bf16File() = default;
    Bf16File(const fs::path& path, size_t expected_count) : path_(path.string()) {
        int fd = ::open(path_.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("te::Bf16File: cannot open " + path_);
        struct stat st {};
        ::fstat(fd, &st);
        bytes_ = static_cast<size_t>(st.st_size);
        if (bytes_ != expected_count * sizeof(uint16_t)) {
            ::close(fd);
            throw std::runtime_error("te::Bf16File: " + path_ + " has " + std::to_string(bytes_) +
                                     " bytes, expected " + std::to_string(expected_count * sizeof(uint16_t)));
        }
        void* m = ::mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("te::Bf16File: mmap failed for " + path_);
        ::madvise(m, bytes_, MADV_WILLNEED);
        data_ = static_cast<const uint16_t*>(m);
    }
    Bf16File(const Bf16File&) = delete;
    Bf16File& operator=(const Bf16File&) = delete;
    Bf16File(Bf16File&& o) noexcept { swap(o); }
    Bf16File& operator=(Bf16File&& o) noexcept {
        swap(o);
        return *this;
    }
    ~Bf16File() {
        if (data_) ::munmap(const_cast<uint16_t*>(data_), bytes_);
    }
    const uint16_t* data() const { return data_; }
    size_t size() const { return bytes_ / sizeof(uint16_t); }

private:
    void swap(Bf16File& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(bytes_, o.bytes_);
        std::swap(path_, o.path_);
    }
    const uint16_t* data_ = nullptr;
    size_t bytes_ = 0;
    std::string path_;
};

// ============================================================================
// Profiling
// ============================================================================
struct Profile {
    std::map<std::string, double> ms;
    std::map<std::string, int> calls;
    const char* trace_tag = nullptr;  // this profile's label in SCHNELL_OP_TRACE lines ("T5", "CLIP")

    template <typename F>
    void time(const std::string& name, F&& op) {
        const auto t0 = std::chrono::steady_clock::now();
        std::forward<F>(op)();
        const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ms[name] += elapsed;
        ++calls[name];
        if (trace_tag && op_trace_enabled()) op_trace_print(trace_tag, name, elapsed);
    }
    double total() const {
        double s = 0;
        for (auto& [_, v] : ms) s += v;
        return s;
    }
    void print(const std::string& title) const {
        std::vector<std::pair<std::string, double>> items(ms.begin(), ms.end());
        std::sort(items.begin(), items.end(), [](auto& a, auto& b) { return a.second > b.second; });
        std::cout << "==== " << title << " ====\n" << std::fixed << std::setprecision(2);
        for (auto& [name, v] : items) {
            int n = calls.at(name);
            std::cout << "  " << std::left << std::setw(28) << name << ": " << std::right << std::setw(9) << v / n
                      << " ms/call  (n=" << n << ", sum=" << std::setw(9) << v << " ms)\n";
        }
        std::cout << "  " << std::left << std::setw(28) << "TOTAL" << ": " << std::right << std::setw(9) << total()
                  << " ms\n";
    }
};

// ============================================================================
// Tokenization (tokenizers-cpp, as qwen_lib.hpp::tokenize_text_cpu). Encode without
// special tokens, truncate, add specials and pad exactly like
// T5Tokenizer / CLIPTokenizer(truncation=True, padding="max_length").
// ============================================================================
inline std::unique_ptr<tokenizers::Tokenizer> load_tokenizer_json(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("te: cannot open tokenizer " + path);
    std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return tokenizers::Tokenizer::FromBlobJSON(blob);
}

// The overloads taking a loaded tokenizer skip parsing tokenizer.json (~40 ms), e.g. when it was
// loaded in the background (session.cpp); the path versions load it first.
inline std::vector<int32_t> tokenize_t5_cpu(const std::string& prompt, tokenizers::Tokenizer& tokenizer,
                                            int max_len = 256, int32_t pad_id = 0, int32_t eos_id = 1) {
    std::vector<int32_t> ids = tokenizer.Encode(prompt);
    if (static_cast<int>(ids.size()) > max_len - 1) ids.resize(max_len - 1);
    ids.push_back(eos_id);
    ids.resize(max_len, pad_id);
    return ids;
}

inline std::vector<int32_t> tokenize_t5_cpu(const std::string& prompt, const std::string& tokenizer_json_path,
                                            int max_len = 256, int32_t pad_id = 0, int32_t eos_id = 1) {
    return tokenize_t5_cpu(prompt, *load_tokenizer_json(tokenizer_json_path), max_len, pad_id, eos_id);
}

inline std::vector<int32_t> tokenize_clip_cpu(const std::string& prompt, tokenizers::Tokenizer& tokenizer,
                                              int max_len = 77, int32_t bos_id = 49406, int32_t eos_id = 49407,
                                              int32_t pad_id = 49407) {
    std::vector<int32_t> body = tokenizer.Encode(prompt);
    if (static_cast<int>(body.size()) > max_len - 2) body.resize(max_len - 2);
    std::vector<int32_t> ids;
    ids.reserve(max_len);
    ids.push_back(bos_id);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(eos_id);
    ids.resize(max_len, pad_id);
    return ids;
}

inline std::vector<int32_t> tokenize_clip_cpu(const std::string& prompt, const std::string& tokenizer_json_path,
                                              int max_len = 77, int32_t bos_id = 49406, int32_t eos_id = 49407,
                                              int32_t pad_id = 49407) {
    return tokenize_clip_cpu(prompt, *load_tokenizer_json(tokenizer_json_path), max_len, bos_id, eos_id, pad_id);
}

// ============================================================================
// Kernels
// ============================================================================

// Dot product of two bf16 vectors in fp32 (AVX512-BF16 dpbf16 on 32-wide chunks).
static inline float dot_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i va = _mm512_loadu_si512(a + i);
        __m512i vb = _mm512_loadu_si512(b + i);
        acc = _mm512_dpbf16_ps(acc, (__m512bh)va, (__m512bh)vb);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += bf16_to_f32(a[i]) * bf16_to_f32(b[i]);
    return s;
}

// y = x W^T + b   x [T, in], W [out, in], b [out] or nullptr, y [T, out].
// One bf16 rounding, like F.linear/addmm. Parallel over weight rows so each thread
// streams one row of W against all tokens (W is far larger than x).
inline void linear_bf16(const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias, size_t in, size_t out,
                        uint16_t* y) {
    auto acc = make_aligned<float>(out * T);  // [out, T]: threads write disjoint blocks
    #pragma omp parallel for schedule(static)
    for (size_t o = 0; o < out; ++o) {
        const uint16_t* w = W + o * in;
        const float b = bias ? bf16_to_f32(bias[o]) : 0.0f;
        float* dst = acc.get() + o * T;
        for (size_t t = 0; t < T; ++t) dst[t] = dot_bf16(w, x + t * in, in) + b;
    }
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < T; ++t) {
        uint16_t* yr = y + t * out;
        for (size_t o = 0; o < out; ++o) yr[o] = f32_to_bf16(acc[o * T + t]);
    }
}

// Applies f(i_begin, i_end) over [0, n) in parallel chunks.
template <typename F>
inline void parallel_chunks(size_t n, F&& f, size_t chunk = 16384) {
    const long nchunks = static_cast<long>((n + chunk - 1) / chunk);
    #pragma omp parallel for schedule(static)
    for (long c = 0; c < nchunks; ++c) f(size_t(c) * chunk, std::min(n, size_t(c + 1) * chunk));
}

// out = a + b (bf16 add)
inline void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    parallel_chunks(n, [&](size_t i, size_t end) {
        for (; i + 16 <= end; i += 16) store_ps_bf16(out + i, _mm512_add_ps(load_bf16_ps(a + i), load_bf16_ps(b + i)));
        for (; i < end; ++i) out[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    });
}

// out = a * b (bf16 mul)
inline void mul_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    parallel_chunks(n, [&](size_t i, size_t end) {
        for (; i + 16 <= end; i += 16) store_ps_bf16(out + i, _mm512_mul_ps(load_bf16_ps(a + i), load_bf16_ps(b + i)));
        for (; i < end; ++i) out[i] = f32_to_bf16(bf16_to_f32(a[i]) * bf16_to_f32(b[i]));
    });
}

// T5LayerNorm: var = mean(x^2) in fp32; h = bf16(x * rsqrt(var + eps)); y = bf16(w * h).
inline void t5_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* y, size_t T, size_t D, float eps) {
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < T; ++t) {
        const uint16_t* xr = x + t * D;
        uint16_t* yr = y + t * D;
        double ss = 0;
        for (size_t i = 0; i < D; ++i) {
            double v = bf16_to_f32(xr[i]);
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(float(ss / double(D)) + eps);
        const __m512 vinv = _mm512_set1_ps(inv);
        size_t i = 0;
        for (; i + 16 <= D; i += 16) {
            __m512 h = round_bf16_ps(_mm512_mul_ps(load_bf16_ps(xr + i), vinv));
            store_ps_bf16(yr + i, _mm512_mul_ps(load_bf16_ps(w + i), h));
        }
        for (; i < D; ++i) yr[i] = f32_to_bf16(bf16_to_f32(w[i]) * round_bf16(bf16_to_f32(xr[i]) * inv));
    }
}

// nn.LayerNorm (CLIP): y = bf16((x - mean) / sqrt(var + eps) * w + b), stats in fp32.
inline void layernorm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y, size_t T, size_t D,
                           float eps) {
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < T; ++t) {
        const uint16_t* xr = x + t * D;
        uint16_t* yr = y + t * D;
        double s = 0, ss = 0;
        for (size_t i = 0; i < D; ++i) {
            double v = bf16_to_f32(xr[i]);
            s += v;
            ss += v * v;
        }
        const double mean = s / double(D);
        const float inv = 1.0f / std::sqrt(float(ss / double(D) - mean * mean) + eps);
        for (size_t i = 0; i < D; ++i) {
            float v = (bf16_to_f32(xr[i]) - float(mean)) * inv;
            yr[i] = f32_to_bf16(v * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
        }
    }
}

// Activations are elementwise torch expressions, so every op's result is stored as bf16.
// Rounding per op (not once at the end) matches the iGPU on 99.8% (gelu_new) / 100%
// (quick_gelu) of elements, versus 80% / 75% for a single final rounding.

// T5 gated FF: out = bf16(gelu_new(gate) * lin), transformers' NewGELUActivation:
//   0.5 * x * (1.0 + tanh(sqrt(2/pi) * (x + 0.044715 * pow(x, 3.0))))
inline void gelu_new_mul_bf16(const uint16_t* gate, const uint16_t* lin, uint16_t* out, size_t n) {
    const float c = static_cast<float>(std::sqrt(2.0 / std::numbers::pi));
    parallel_chunks(n, [&](size_t i, size_t end) {
        for (; i < end; ++i) {
            const float x = bf16_to_f32(gate[i]);
            const float half_x = round_bf16(0.5f * x);
            const float cube = round_bf16(x * x * x);
            const float inner = round_bf16(x + round_bf16(0.044715f * cube));
            const float th = round_bf16(std::tanh(round_bf16(c * inner)));
            const float g = round_bf16(half_x * round_bf16(1.0f + th));
            out[i] = f32_to_bf16(g * bf16_to_f32(lin[i]));
        }
    });
}

// quick_gelu (CLIP): x * sigmoid(1.702 * x)
inline void quick_gelu_bf16(const uint16_t* x, uint16_t* y, size_t n) {
    parallel_chunks(n, [&](size_t i, size_t end) {
        for (; i < end; ++i) {
            const float v = bf16_to_f32(x[i]);
            const float s = round_bf16(1.0f / (1.0f + std::exp(-round_bf16(1.702f * v))));
            y[i] = f32_to_bf16(v * s);
        }
    });
}

// T5 self-attention (no 1/sqrt(d) scaling), q/k/v/out [T, H*Dh], pos_bias [H, T, T] bf16.
//   scores = bf16(q.k); scores = bf16(scores + bias); w = bf16(softmax_fp32(scores)); out = bf16(w.v)
inline void t5_attention_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* pos_bias,
                              uint16_t* out, size_t T, size_t H, size_t Dh) {
    const size_t D = H * Dh;
    #pragma omp parallel
    {
        auto scores = make_aligned<float>(T);
        auto acc = make_aligned<float>(Dh);
        #pragma omp for collapse(2) schedule(static)
        for (size_t h = 0; h < H; ++h) {
            for (size_t i = 0; i < T; ++i) {
                const uint16_t* qi = q + i * D + h * Dh;
                const uint16_t* bias = pos_bias + (h * T + i) * T;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < T; ++j) {
                    const float s = round_bf16(dot_bf16(qi, k + j * D + h * Dh, Dh));
                    scores[j] = round_bf16(s + bf16_to_f32(bias[j]));
                    mx = std::max(mx, scores[j]);
                }
                double sum = 0;
                for (size_t j = 0; j < T; ++j) {
                    scores[j] = std::exp(scores[j] - mx);
                    sum += scores[j];
                }
                const float inv = float(1.0 / sum);
                std::fill(acc.get(), acc.get() + Dh, 0.0f);
                for (size_t j = 0; j < T; ++j) {
                    const float wj = round_bf16(scores[j] * inv);
                    if (wj == 0.0f) continue;
                    const uint16_t* vj = v + j * D + h * Dh;
                    const __m512 vw = _mm512_set1_ps(wj);
                    size_t d = 0;
                    for (; d + 16 <= Dh; d += 16)
                        _mm512_store_ps(acc.get() + d,
                                        _mm512_fmadd_ps(vw, load_bf16_ps(vj + d), _mm512_load_ps(acc.get() + d)));
                    for (; d < Dh; ++d) acc[d] += wj * bf16_to_f32(vj[d]);
                }
                uint16_t* o = out + i * D + h * Dh;
                for (size_t d = 0; d < Dh; ++d) o[d] = f32_to_bf16(acc[d]);
            }
        }
    }
}

// CLIP causal self-attention (SDPA, scale 1/sqrt(Dh)), q/k/v/out [T, H*Dh]; one bf16 rounding.
inline void clip_attention_causal_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                                       size_t T, size_t H, size_t Dh) {
    const size_t D = H * Dh;
    const float scale = 1.0f / std::sqrt(float(Dh));
    #pragma omp parallel
    {
        auto scores = make_aligned<float>(T);
        auto acc = make_aligned<float>(Dh);
        #pragma omp for collapse(2) schedule(static)
        for (size_t h = 0; h < H; ++h) {
            for (size_t i = 0; i < T; ++i) {
                const uint16_t* qi = q + i * D + h * Dh;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j <= i; ++j) {
                    scores[j] = dot_bf16(qi, k + j * D + h * Dh, Dh) * scale;
                    mx = std::max(mx, scores[j]);
                }
                double sum = 0;
                for (size_t j = 0; j <= i; ++j) {
                    scores[j] = std::exp(scores[j] - mx);
                    sum += scores[j];
                }
                const float inv = float(1.0 / sum);
                std::fill(acc.get(), acc.get() + Dh, 0.0f);
                for (size_t j = 0; j <= i; ++j) {
                    const __m512 vw = _mm512_set1_ps(scores[j] * inv);
                    const uint16_t* vj = v + j * D + h * Dh;
                    size_t d = 0;
                    for (; d + 16 <= Dh; d += 16)
                        _mm512_store_ps(acc.get() + d,
                                        _mm512_fmadd_ps(vw, load_bf16_ps(vj + d), _mm512_load_ps(acc.get() + d)));
                    for (; d < Dh; ++d) acc[d] += scores[j] * inv * bf16_to_f32(vj[d]);
                }
                uint16_t* o = out + i * D + h * Dh;
                for (size_t d = 0; d < Dh; ++d) o[d] = f32_to_bf16(acc[d]);
            }
        }
    }
}

// T5Attention._relative_position_bucket (bidirectional), including its float32 log math.
inline int t5_relative_position_bucket(int relative_position, int num_buckets = 32, int max_distance = 128) {
    int bucket = 0;
    num_buckets /= 2;
    if (relative_position > 0) bucket += num_buckets;
    const int n = std::abs(relative_position);
    const int max_exact = num_buckets / 2;
    if (n < max_exact) return bucket + n;
    const float large = std::log(float(n) / float(max_exact)) / float(std::log(double(max_distance) / max_exact)) *
                        float(num_buckets - max_exact);
    return bucket + std::min(max_exact + static_cast<int>(large), num_buckets - 1);
}

// ============================================================================
// Weights
// ============================================================================
inline Bf16File open_weight(const fs::path& dir, const std::string& name, size_t count) {
    return Bf16File(dir / (name + "_bf16_u16.bin"), count);
}

struct T5Weights {
    static constexpr size_t kD = 4096, kHeads = 64, kHeadDim = 64, kFF = 10240, kLayers = 24, kVocab = 32128;
    static constexpr int kBuckets = 32, kMaxDistance = 128;
    static constexpr float kEps = 1e-6f;

    struct Layer {
        Bf16File ln_attn, q, k, v, o, ln_ff, wi_0, wi_1, wo;
    };
    Bf16File shared, rel_bias, final_ln;
    std::vector<Layer> layers;

    explicit T5Weights(const fs::path& dir) {
        shared = open_weight(dir, "shared_weight", kVocab * kD);
        rel_bias = open_weight(dir, "block_0_layer_0_SelfAttention_relative_attention_bias_weight", kBuckets * kHeads);
        final_ln = open_weight(dir, "final_layer_norm_weight", kD);
        layers.resize(kLayers);
        for (size_t l = 0; l < kLayers; ++l) {
            const std::string p = "block_" + std::to_string(l) + "_layer_";
            Layer& L = layers[l];
            L.ln_attn = open_weight(dir, p + "0_layer_norm_weight", kD);
            L.q = open_weight(dir, p + "0_SelfAttention_q_weight", kD * kD);
            L.k = open_weight(dir, p + "0_SelfAttention_k_weight", kD * kD);
            L.v = open_weight(dir, p + "0_SelfAttention_v_weight", kD * kD);
            L.o = open_weight(dir, p + "0_SelfAttention_o_weight", kD * kD);
            L.ln_ff = open_weight(dir, p + "1_layer_norm_weight", kD);
            L.wi_0 = open_weight(dir, p + "1_DenseReluDense_wi_0_weight", kFF * kD);
            L.wi_1 = open_weight(dir, p + "1_DenseReluDense_wi_1_weight", kFF * kD);
            L.wo = open_weight(dir, p + "1_DenseReluDense_wo_weight", kD * kFF);
        }
    }
};

struct ClipTextWeights {
    static constexpr size_t kD = 768, kHeads = 12, kHeadDim = 64, kFF = 3072, kLayers = 12, kVocab = 49408, kCtx = 77;
    static constexpr float kEps = 1e-5f;

    struct Layer {
        Bf16File ln1_w, ln1_b, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
    };
    Bf16File tok_emb, pos_emb, final_ln_w, final_ln_b;
    std::vector<Layer> layers;

    explicit ClipTextWeights(const fs::path& dir) {
        tok_emb = open_weight(dir, "embeddings_token_embedding_weight", kVocab * kD);
        pos_emb = open_weight(dir, "embeddings_position_embedding_weight", kCtx * kD);
        final_ln_w = open_weight(dir, "final_layer_norm_weight", kD);
        final_ln_b = open_weight(dir, "final_layer_norm_bias", kD);
        layers.resize(kLayers);
        for (size_t l = 0; l < kLayers; ++l) {
            const std::string p = "encoder_layers_" + std::to_string(l) + "_";
            Layer& L = layers[l];
            L.ln1_w = open_weight(dir, p + "layer_norm1_weight", kD);
            L.ln1_b = open_weight(dir, p + "layer_norm1_bias", kD);
            L.q_w = open_weight(dir, p + "self_attn_q_proj_weight", kD * kD);
            L.q_b = open_weight(dir, p + "self_attn_q_proj_bias", kD);
            L.k_w = open_weight(dir, p + "self_attn_k_proj_weight", kD * kD);
            L.k_b = open_weight(dir, p + "self_attn_k_proj_bias", kD);
            L.v_w = open_weight(dir, p + "self_attn_v_proj_weight", kD * kD);
            L.v_b = open_weight(dir, p + "self_attn_v_proj_bias", kD);
            L.o_w = open_weight(dir, p + "self_attn_out_proj_weight", kD * kD);
            L.o_b = open_weight(dir, p + "self_attn_out_proj_bias", kD);
            L.ln2_w = open_weight(dir, p + "layer_norm2_weight", kD);
            L.ln2_b = open_weight(dir, p + "layer_norm2_bias", kD);
            L.fc1_w = open_weight(dir, p + "mlp_fc1_weight", kFF * kD);
            L.fc1_b = open_weight(dir, p + "mlp_fc1_bias", kFF);
            L.fc2_w = open_weight(dir, p + "mlp_fc2_weight", kD * kFF);
            L.fc2_b = open_weight(dir, p + "mlp_fc2_bias", kD);
        }
    }
};

// Optional per-layer observer: (index, hidden [T, D] bf16). T5: index = block.
// CLIP: index 0 = embeddings, i = after encoder layer i-1 (transformers' hidden_states).
using LayerHook = std::function<void(int, const uint16_t*)>;
// Optional replacement for linear_bf16 in CLIP-L (q/k/v/out/fc1/fc2) and T5 (q/k/v/o/wi_0/wi_1/wo). Same contract:
// y = x W^T + b, x [T, in], W [out, in], b [out] or nullptr, y [T, out].
using ClipLinear = std::function<void(const uint16_t* x, size_t T, const uint16_t* W, const uint16_t* bias,
                                      size_t in, size_t out, uint16_t* y)>;

// ============================================================================
// Encoders
// ============================================================================

// Scratch buffers for one T5 block.
struct T5Scratch {
    size_t T;
    aligned_array<uint16_t> n, tmp, q, k, v, attn, gate, lin;
    explicit T5Scratch(size_t tokens)
        : T(tokens),
          n(make_aligned<uint16_t>(tokens * T5Weights::kD)),
          tmp(make_aligned<uint16_t>(tokens * T5Weights::kD)),
          q(make_aligned<uint16_t>(tokens * T5Weights::kD)),
          k(make_aligned<uint16_t>(tokens * T5Weights::kD)),
          v(make_aligned<uint16_t>(tokens * T5Weights::kD)),
          attn(make_aligned<uint16_t>(tokens * T5Weights::kD)),
          gate(make_aligned<uint16_t>(tokens * T5Weights::kFF)),
          lin(make_aligned<uint16_t>(tokens * T5Weights::kFF)) {}
};

// compute_bias: relative_attention_bias(bucket(j - i)) -> [H, T, T], shared by all blocks.
// The bucket depends only on j - i (2T - 1 values), and rows are written contiguously per head.
inline void t5_position_bias_bf16(const T5Weights& W, size_t T, uint16_t* bias) {
    const size_t H = T5Weights::kHeads;
    std::vector<int> bucket(2 * T - 1);  // bucket[j - i + T - 1]
    for (size_t d = 0; d < bucket.size(); ++d)
        bucket[d] = t5_relative_position_bucket(int(d) - int(T - 1), T5Weights::kBuckets, T5Weights::kMaxDistance);
    const uint16_t* table = W.rel_bias.data();  // [buckets, H]
    #pragma omp parallel for schedule(static)
    for (size_t hh = 0; hh < H; ++hh)
        for (size_t i = 0; i < T; ++i) {
            const int* b = bucket.data() + (T - 1 - i);
            uint16_t* row = bias + (hh * T + i) * T;
            for (size_t j = 0; j < T; ++j) row[j] = table[size_t(b[j]) * H + hh];
        }
}

// One T5Block, in place on h [T, 4096]:
//   h += o(attn(rmsnorm(h)));  h += wo(gelu_new(wi_0(n)) * wi_1(n)), n = rmsnorm(h)
inline void t5_block_forward(const T5Weights::Layer& L, const uint16_t* pos_bias, uint16_t* h, T5Scratch& s,
                             Profile& prof, const ClipLinear& linear = {}) {
    const size_t T = s.T, D = T5Weights::kD, FF = T5Weights::kFF;
    auto gemm = [&](const uint16_t* x, size_t tokens, const uint16_t* Ww, const uint16_t* b, size_t in, size_t out,
                    uint16_t* y) {
        if (linear) linear(x, tokens, Ww, b, in, out, y);
        else linear_bf16(x, tokens, Ww, b, in, out, y);
    };
    prof.time("t5_rmsnorm", [&] { t5_rmsnorm_bf16(h, L.ln_attn.data(), s.n.get(), T, D, T5Weights::kEps); });
    prof.time("t5_qkv_proj", [&] {
        gemm(s.n.get(), T, L.q.data(), nullptr, D, D, s.q.get());
        gemm(s.n.get(), T, L.k.data(), nullptr, D, D, s.k.get());
        gemm(s.n.get(), T, L.v.data(), nullptr, D, D, s.v.get());
    });
    prof.time("t5_attention", [&] {
        t5_attention_bf16(s.q.get(), s.k.get(), s.v.get(), pos_bias, s.attn.get(), T, T5Weights::kHeads,
                          T5Weights::kHeadDim);
    });
    prof.time("t5_o_proj", [&] { gemm(s.attn.get(), T, L.o.data(), nullptr, D, D, s.tmp.get()); });
    prof.time("t5_residual", [&] { add_bf16(h, s.tmp.get(), h, T * D); });

    prof.time("t5_rmsnorm", [&] { t5_rmsnorm_bf16(h, L.ln_ff.data(), s.n.get(), T, D, T5Weights::kEps); });
    prof.time("t5_ff_wi_proj", [&] {
        gemm(s.n.get(), T, L.wi_0.data(), nullptr, D, FF, s.gate.get());
        gemm(s.n.get(), T, L.wi_1.data(), nullptr, D, FF, s.lin.get());
    });
    prof.time("t5_gelu_new_mul", [&] { gelu_new_mul_bf16(s.gate.get(), s.lin.get(), s.gate.get(), T * FF); });
    prof.time("t5_ff_wo_proj", [&] { gemm(s.gate.get(), T, L.wo.data(), nullptr, FF, D, s.tmp.get()); });
    prof.time("t5_residual", [&] { add_bf16(h, s.tmp.get(), h, T * D); });
}

// T5EncoderModel(input_ids).last_hidden_state -> out [T, 4096] bf16
// pos_bias: t5_position_bias_bf16(W, T) computed ahead (it does not depend on the prompt), or nullptr.
inline void t5_encoder_forward(const T5Weights& W, const std::vector<int32_t>& ids, uint16_t* out, Profile& prof,
                               const LayerHook& on_layer = {}, const ClipLinear& linear = {},
                               const uint16_t* pos_bias = nullptr) {
    const size_t T = ids.size(), D = T5Weights::kD;
    auto h = make_aligned<uint16_t>(T * D);
    aligned_array<uint16_t> own_bias;
    T5Scratch scratch(T);

    prof.time("t5_embed_tokens", [&] {
        for (size_t t = 0; t < T; ++t) {
            if (ids[t] < 0 || size_t(ids[t]) >= T5Weights::kVocab) throw std::runtime_error("t5: token id out of range");
            std::memcpy(h.get() + t * D, W.shared.data() + size_t(ids[t]) * D, D * sizeof(uint16_t));
        }
    });
    if (!pos_bias) {
        own_bias = make_aligned<uint16_t>(T5Weights::kHeads * T * T);
        prof.time("t5_position_bias", [&] { t5_position_bias_bf16(W, T, own_bias.get()); });
        pos_bias = own_bias.get();
    }
    for (size_t l = 0; l < T5Weights::kLayers; ++l) {
        t5_block_forward(W.layers[l], pos_bias, h.get(), scratch, prof, linear);
        if (on_layer) on_layer(int(l), h.get());
    }
    prof.time("t5_rmsnorm", [&] { t5_rmsnorm_bf16(h.get(), W.final_ln.data(), out, T, D, T5Weights::kEps); });
}

// CLIPTextModel(input_ids).pooler_output -> pooled [768] bf16 (last_hidden [77, 768] optional)
inline void clip_text_forward(const ClipTextWeights& W, const std::vector<int32_t>& ids, uint16_t* pooled,
                              Profile& prof, uint16_t* last_hidden = nullptr, const LayerHook& on_layer = {},
                              const ClipLinear& linear = {}) {
    const size_t T = ids.size(), D = ClipTextWeights::kD, H = ClipTextWeights::kHeads;
    const size_t Dh = ClipTextWeights::kHeadDim, FF = ClipTextWeights::kFF;
    if (T > ClipTextWeights::kCtx) throw std::runtime_error("clip: more than 77 tokens");
    auto h = make_aligned<uint16_t>(T * D), n = make_aligned<uint16_t>(T * D), tmp = make_aligned<uint16_t>(T * D);
    auto q = make_aligned<uint16_t>(T * D), k = make_aligned<uint16_t>(T * D), v = make_aligned<uint16_t>(T * D);
    auto attn = make_aligned<uint16_t>(T * D), ff = make_aligned<uint16_t>(T * FF), act = make_aligned<uint16_t>(T * FF);
    auto fin = make_aligned<uint16_t>(T * D);
    auto gemm = [&](const uint16_t* x, size_t tokens, const uint16_t* Ww, const uint16_t* b, size_t in, size_t out,
                    uint16_t* y) {
        if (linear) linear(x, tokens, Ww, b, in, out, y);
        else linear_bf16(x, tokens, Ww, b, in, out, y);
    };

    prof.time("clip_embeddings", [&] {
        for (size_t t = 0; t < T; ++t) {
            if (ids[t] < 0 || size_t(ids[t]) >= ClipTextWeights::kVocab) throw std::runtime_error("clip: token id out of range");
            add_bf16(W.tok_emb.data() + size_t(ids[t]) * D, W.pos_emb.data() + t * D, h.get() + t * D, D);
        }
    });
    if (on_layer) on_layer(0, h.get());

    for (size_t l = 0; l < ClipTextWeights::kLayers; ++l) {
        const auto& L = W.layers[l];
        prof.time("clip_layernorm", [&] {
            layernorm_bf16(h.get(), L.ln1_w.data(), L.ln1_b.data(), n.get(), T, D, ClipTextWeights::kEps);
        });
        prof.time("clip_qkv_proj", [&] {
            gemm(n.get(), T, L.q_w.data(), L.q_b.data(), D, D, q.get());
            gemm(n.get(), T, L.k_w.data(), L.k_b.data(), D, D, k.get());
            gemm(n.get(), T, L.v_w.data(), L.v_b.data(), D, D, v.get());
        });
        prof.time("clip_attention", [&] { clip_attention_causal_bf16(q.get(), k.get(), v.get(), attn.get(), T, H, Dh); });
        prof.time("clip_out_proj", [&] { gemm(attn.get(), T, L.o_w.data(), L.o_b.data(), D, D, tmp.get()); });
        prof.time("clip_residual", [&] { add_bf16(h.get(), tmp.get(), h.get(), T * D); });

        prof.time("clip_layernorm", [&] {
            layernorm_bf16(h.get(), L.ln2_w.data(), L.ln2_b.data(), n.get(), T, D, ClipTextWeights::kEps);
        });
        prof.time("clip_mlp", [&] {
            gemm(n.get(), T, L.fc1_w.data(), L.fc1_b.data(), D, FF, ff.get());
            quick_gelu_bf16(ff.get(), act.get(), T * FF);
            gemm(act.get(), T, L.fc2_w.data(), L.fc2_b.data(), FF, D, tmp.get());
        });
        prof.time("clip_residual", [&] { add_bf16(h.get(), tmp.get(), h.get(), T * D); });
        if (on_layer) on_layer(int(l) + 1, h.get());
    }
    prof.time("clip_layernorm", [&] {
        layernorm_bf16(h.get(), W.final_ln_w.data(), W.final_ln_b.data(), fin.get(), T, D, ClipTextWeights::kEps);
    });
    // eos_token_id == 2 in this config -> pooled at argmax(input_ids) (the first <|endoftext|>)
    const size_t eos = size_t(std::max_element(ids.begin(), ids.end()) - ids.begin());
    std::memcpy(pooled, fin.get() + eos * D, D * sizeof(uint16_t));
    if (last_hidden) std::memcpy(last_hidden, fin.get(), T * D * sizeof(uint16_t));
}

// ============================================================================
// prepare() pieces that do not need the encoders (flux/sampling.py)
// ============================================================================

// rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2) for b == 1
inline void pack_latents_bf16(const uint16_t* x, size_t C, size_t H, size_t W, uint16_t* out) {
    const size_t h = H / 2, w = W / 2, P = C * 4;
    for (size_t r = 0; r < h; ++r)
        for (size_t c = 0; c < w; ++c)
            for (size_t ch = 0; ch < C; ++ch)
                for (size_t dy = 0; dy < 2; ++dy)
                    for (size_t dx = 0; dx < 2; ++dx)
                        out[(r * w + c) * P + ch * 4 + dy * 2 + dx] = x[(ch * H + 2 * r + dy) * W + 2 * c + dx];
}

// img_ids [h*w, 3] = (0, row, col)
inline void make_img_ids(size_t h, size_t w, float* out) {
    for (size_t r = 0; r < h; ++r)
        for (size_t c = 0; c < w; ++c) {
            float* p = out + (r * w + c) * 3;
            p[0] = 0.0f;
            p[1] = float(r);
            p[2] = float(c);
        }
}

// ============================================================================
// Reference comparison
// ============================================================================
template <typename T>
std::vector<T> read_raw(const fs::path& path, size_t count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("te: cannot open " + path.string());
    const size_t bytes = static_cast<size_t>(f.tellg());
    if (bytes != count * sizeof(T))
        throw std::runtime_error("te: " + path.string() + " has " + std::to_string(bytes) + " bytes, expected " +
                                 std::to_string(count * sizeof(T)));
    std::vector<T> v(count);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(bytes));
    return v;
}

struct Metrics {
    size_t n = 0, exact = 0;
    double cosine = 0, rel_l2 = 0, rmse = 0, max_abs = 0;
};

// Accumulated in double: float sums over millions of elements drift.
template <typename Get>
Metrics compute_metrics_f64(size_t n, Get get) {
    Metrics m;
    m.n = n;
    double dot = 0, rr = 0, oo = 0, dd = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto [r, o] = get(i);
        const double d = double(o) - double(r);
        dot += double(r) * o;
        rr += double(r) * r;
        oo += double(o) * o;
        dd += d * d;
        m.max_abs = std::max(m.max_abs, std::abs(d));
        m.exact += (r == o);
    }
    m.cosine = dot / std::sqrt(rr * oo);
    m.rel_l2 = std::sqrt(dd) / std::sqrt(rr);
    m.rmse = std::sqrt(dd / double(n));
    return m;
}

inline Metrics compare_bf16(const uint16_t* ref, const uint16_t* out, size_t n) {
    return compute_metrics_f64(n, [&](size_t i) { return std::pair{bf16_to_f32(ref[i]), bf16_to_f32(out[i])}; });
}

inline Metrics compare_f32_bf16(const float* ref, const uint16_t* out, size_t n) {
    return compute_metrics_f64(n, [&](size_t i) { return std::pair{ref[i], bf16_to_f32(out[i])}; });
}

inline void print_metrics(const std::string& name, const Metrics& m) {
    std::cout << "  " << std::left << std::setw(26) << name << std::right << std::scientific << std::setprecision(3)
              << " cos=" << std::fixed << std::setprecision(7) << m.cosine << "  relL2=" << std::scientific
              << std::setprecision(3) << m.rel_l2 << "  rmse=" << m.rmse << "  max|d|=" << m.max_abs
              << std::fixed << std::setprecision(2) << "  exact=" << 100.0 * double(m.exact) / double(m.n) << "%\n";
}

}  // namespace te
#endif
