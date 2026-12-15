// MiniMax H3 weights converted on the user's computer from the official checkpoints, into the folder the
// H3 worker reads, with the options the worker uses: text encoder K-chunked (1024) + down-proj delta, DiT with the LightX2V 4-step LoRA
// as a K extension, vision K-chunked (1536), video VAE decoder/encoder and audio decoder as float32.
#include "h3_convert.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

#include "safetensors_reader.hpp"

#include <map>
#include <memory>

namespace prep {

using nlohmann::json;

namespace {

constexpr const char* kRecipe = "minimax_h3";
constexpr int kRecipeVersion = 1;
// LICENSE and tokenizer come from MiniMax's own repo (the Comfy-Org repo has neither).
constexpr const char* kLicenseRepo = "MiniMaxAI/MiniMax-H3";
constexpr const char* kLicenseRevision = "12253298adb81e36757eabebb81d2ba1c0cc70cc";
// The 4-step distillation LoRA, from its authors' repo (Comfy-Org/MiniMax-H3 re-hosts the same file, same sha256).
// Same MiniMax H3 Community License (identical LICENSE).
constexpr const char* kLoraRepo = "lightx2v/Minimax-h3-Turbo";
constexpr const char* kLoraRevision = "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e";

// Where people in the Excluded Territories (US, EU, UK, Korea) apply to MiniMax for a license.
const std::string kApplyUrl = "https://platform.minimax.io/h3-license";

constexpr const char* kTextFile = "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors";
constexpr const char* kDitFile = "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors";
constexpr const char* kLoraFile = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors";
constexpr const char* kVideoVaeFile = "vae/minimax_h3_video_vae_fp16.safetensors";
constexpr const char* kAudioVaeFile = "vae/minimax_h3_audio_vae_fp32.safetensors";

constexpr const char* kNotice =
    "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright \xC2\xA9 2026 MiniMax. "
    "All Rights Reserved.\n\n"
    "The files in this folder were made on this computer by prepare_base.exe from the official MiniMax H3 "
    "checkpoints (Comfy-Org/MiniMax-H3) and the LightX2V 4-step LoRA (lightx2v/Minimax-h3-Turbo, "
    "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16), merged into the DiT files. They are modified: re-encoded and "
    "re-arranged for the NPU. See LICENSE.\n";

// ---- checkpoints: a local file, or a Hugging Face file read by byte ranges without downloading it --------------

std::atomic<uint64_t> g_net_bytes{0};  // read over the network so far (progress lines)

struct Source {
    fs::path local;
    const HfClient* hf = nullptr;  // set: read remotely
    HfSnapshot snap;
    HfFile file;
    bool remote() const { return hf != nullptr; }
    void read(uint64_t off, uint64_t len, char* dst) const {
        if (remote()) {
            hf->read_range(snap, file, off, len, dst);
            g_net_bytes += len;
            return;
        }
        std::ifstream f(local, std::ios::binary);
        f.seekg(std::streamoff(off));
        f.read(dst, std::streamsize(len));
        if (!f) throw std::runtime_error("short read from " + local.filename().string());
    }
};

struct Tensor : TensorInfo {
    std::shared_ptr<const Source> src;
};

// The tensor index of one safetensors checkpoint (its header only is read here).
class Ckpt {
public:
    explicit Ckpt(const Source& s) {
        auto src = std::make_shared<const Source>(s);
        uint64_t header_len = 0;
        src->read(0, 8, reinterpret_cast<char*>(&header_len));
        if (header_len == 0 || header_len > (512ull << 20)) throw std::runtime_error("not a safetensors file");
        std::string header(header_len, '\0');
        src->read(8, header_len, header.data());
        const auto j = json::parse(header);
        for (const auto& [name, v] : j.items()) {
            if (name == "__metadata__") continue;
            Tensor t;
            t.dtype = v.at("dtype").get<std::string>();
            t.shape = v.at("shape").get<std::vector<size_t>>();
            t.begin = 8 + header_len + v.at("data_offsets")[0].get<uint64_t>();
            t.end = 8 + header_len + v.at("data_offsets")[1].get<uint64_t>();
            t.src = src;
            tensors_.emplace(name, std::move(t));
        }
    }
    const std::map<std::string, Tensor>& all() const { return tensors_; }
    const Tensor& info(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }

private:
    std::map<std::string, Tensor> tensors_;
};

// ---- tensors as float32 --------------------------------------------------------------------------------------

float bf16_to_f32(uint16_t h) {
    const uint32_t b = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t b = f16_bits_to_f32_bits(h);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// Rows [row0, row1) of the tensor viewed as [rows, row_elems], exactly as float32.
std::vector<float> read_f32(const Tensor& t, size_t row0, size_t row1) {
    const size_t elem = t.dtype == "F32" ? 4 : (t.dtype == "BF16" || t.dtype == "F16") ? 2 : 0;
    if (!elem) throw std::runtime_error("unsupported dtype " + t.dtype);
    if (t.end - t.begin != uint64_t(t.numel()) * elem) throw std::runtime_error("tensor size does not match its shape");
    row1 = std::min(row1, t.rows());
    const size_t n = (row1 - row0) * t.row_elems();
    std::vector<char> raw(n * elem);
    t.src->read(t.begin + uint64_t(row0) * t.row_elems() * elem, raw.size(), raw.data());
    std::vector<float> out(n);
    if (t.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            out[i] = t.dtype == "BF16" ? bf16_to_f32(h) : f16_to_f32(h);
        }
    }
    return out;
}

std::vector<float> read_all(const Ckpt& st, const std::string& name) {
    const Tensor& t = st.info(name);
    return read_f32(t, 0, t.rows());
}

void write_bytes(const fs::path& target, const void* data, size_t bytes) {
    const fs::path tmp = target.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(static_cast<const char*>(data), std::streamsize(bytes));
        f.close();
        if (!f) throw std::runtime_error("cannot write " + tmp.string());
    }
    rename_retrying(tmp, target);
}

void write_f32(const fs::path& target, const std::vector<float>& v) { write_bytes(target, v.data(), v.size() * 4); }

// ---- BFP16-ebs8 (round to nearest) in the MM_128_bfp16_NK device layout -----------------------------------------

constexpr size_t kBlk = 9;  // shared exponent + 8 int8 mantissas

// rows x K float32 -> rows x K/8 blocks: max exponent of the 8 values, mantissas rint(v * 2^(133 - e)) clipped.
void encode_rows(const float* v, size_t rows, size_t K, uint8_t* out) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < K / 8; ++b) {
            const float* x = v + r * K + b * 8;
            int e = 0;
            for (int i = 0; i < 8; ++i) {
                uint32_t bits;
                std::memcpy(&bits, &x[i], 4);
                const int ei = int((bits >> 23) & 0xFF);
                if (ei == 255) throw std::runtime_error("weight contains inf or nan");
                e = std::max(e, ei);
            }
            uint8_t* o = out + (r * (K / 8) + b) * kBlk;
            o[0] = uint8_t(e);
            const double scale = std::ldexp(1.0, 133 - e);
            for (int i = 0; i < 8; ++i) {
                const double q = std::clamp(std::nearbyint(double(x[i]) * scale), -128.0, 127.0);
                o[1 + i] = uint8_t(int8_t(q));
            }
        }
}

// The K-block range [kb0, kb0 + kbw) of raw [N][KB][9] as one GEMM B operand: shuffleMatrixForBfp16ebs8 + pack by
// AIE column (128-row tiles, 8 columns), appended to f.
void write_layout(std::ofstream& f, const std::vector<uint8_t>& raw, size_t N, size_t KB, size_t kb0, size_t kbw) {
    if (N % 1024 || kbw % 64) throw std::runtime_error("padded shape is not the kernel's");
    const size_t kts = kbw / 8;
    std::vector<uint8_t> out(N * kbw * kBlk);
    uint8_t* o = out.data();
    for (size_t col = 0; col < 8; ++col)
        for (size_t g = 0; g < N / 1024; ++g)
            for (size_t kt = 0; kt < kts; ++kt)
                for (size_t n = 0; n < 128; ++n) {
                    const size_t row = g * 1024 + col * 128 + n;
                    for (size_t q = 0; q < 8; ++q, o += kBlk) {
                        const size_t t = (row % 16) * 8 + q, kk = t / 16, i = t % 16;
                        std::memcpy(o, &raw[(((row / 16) * 16 + i) * KB + kb0 + kt * 8 + kk) * kBlk], kBlk);
                    }
                }
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
}

using RowsFn = std::function<void(size_t r0, size_t r1, float* out)>;  // out: (r1-r0) x K_pad, zeroed

// [n_pad][k_pad] from rows() -> target, cut along K into chunks of kchunk (0 = one chunk; the last may be shorter).
// Returns the BFP blocks (for the down-proj delta).
std::vector<uint8_t> write_gemm(const fs::path& target, size_t n_pad, size_t k_pad, const RowsFn& rows, size_t kchunk) {
    const size_t KB = k_pad / 8;
    std::vector<uint8_t> raw(n_pad * KB * kBlk);
    std::vector<float> vals;
    for (size_t r0 = 0; r0 < n_pad; r0 += 1024) {
        const size_t r1 = std::min(n_pad, r0 + 1024);
        vals.assign((r1 - r0) * k_pad, 0.0f);
        rows(r0, r1, vals.data());
        encode_rows(vals.data(), r1 - r0, k_pad, &raw[r0 * KB * kBlk]);
    }
    const fs::path tmp = target.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const size_t step = kchunk ? kchunk : k_pad;
        for (size_t c = 0; c < k_pad; c += step) write_layout(f, raw, n_pad, KB, c / 8, std::min(step, k_pad - c) / 8);
        f.close();
        if (!f) throw std::runtime_error("cannot write " + tmp.string());
    }
    rename_retrying(tmp, target);
    return raw;
}

size_t bfp_size(size_t n, size_t k) { return n * k / 8 * kBlk; }
size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

// ---- jobs ------------------------------------------------------------------------------------------------------

struct Job {
    std::string name;
    std::vector<std::pair<fs::path, uint64_t>> outputs;  // skipped when all exist with these sizes (a resumed run)
    std::function<void()> run;
};

void run_jobs(const std::string& id, const std::string& what, std::vector<Job>& jobs, unsigned max_threads) {
    std::vector<Job*> todo;
    for (Job& j : jobs) {
        bool have = !j.outputs.empty();
        for (const auto& [p, size] : j.outputs) {
            std::error_code ec;
            if (fs::file_size(p, ec) != size || ec) have = false;
        }
        if (!have) todo.push_back(&j);
    }
    if (todo.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    say(id, "converting ", what, ": ", todo.size(), " steps");
    std::atomic<size_t> next{0}, done{0};
    std::mutex m;
    std::string error;
    auto last = std::chrono::steady_clock::now();
    const unsigned threads = std::max(1u, std::min(max_threads, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < todo.size();) {
                {
                    std::lock_guard<std::mutex> lock(m);
                    if (!error.empty()) return;
                }
                try {
                    todo[i]->run();
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(m);
                    if (error.empty()) error = todo[i]->name + ": " + e.what();
                    return;
                }
                const size_t d = ++done;
                std::lock_guard<std::mutex> lock(m);
                if (std::chrono::steady_clock::now() - last > std::chrono::seconds(10) || d == todo.size()) {
                    last = std::chrono::steady_clock::now();
                    const uint64_t net = g_net_bytes.load();
                    say(id, "converting ", what, ": ", d, "/", todo.size(), net ? ", " + gib(net) + " GiB read from Hugging Face" : std::string());
                }
            }
        });
    for (auto& t : pool) t.join();
    if (!error.empty()) throw std::runtime_error("converting " + what + " failed: " + error);
    say(id, "converted ", what, " in ", std::fixed, std::setprecision(1),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), " s");
}

// Small float32 tensors, written by a few threads (each one is a request when the checkpoint is read remotely).
struct F32Out {
    fs::path path;
    std::function<std::vector<float>()> make;
};

void write_small(std::vector<F32Out>& items) {
    std::atomic<size_t> next{0};
    std::mutex m;
    std::string error;
    std::vector<std::thread> pool;
    for (int t = 0; t < 16; ++t)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < items.size();) {
                try {
                    write_f32(items[i].path, items[i].make());
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(m);
                    if (error.empty()) error = items[i].path.filename().string() + ": " + e.what();
                    return;
                }
            }
        });
    for (auto& t : pool) t.join();
    if (!error.empty()) throw std::runtime_error(error);
}

unsigned job_threads(const Source& s) { return s.remote() ? 12 : 8; }  // more threads hide the request latency

// ---- text encoder (Qwen3-VL-32B LM, 50 layers) + vision encoder ------------------------------------------------

constexpr size_t T_HID = 5120, T_FF = 25600, T_Q = 8192, T_KV = 1024, T_HEAD = 128, T_LAYERS = 50, T_KC = 1024;

void convert_text(const std::string& id, const Source& src, const fs::path& dir) {
    const Ckpt st(src);
    fs::create_directories(dir);
    std::vector<F32Out> small_files;
    for (size_t i = 0; i < T_LAYERS; ++i)
        for (const char* norm : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"}) {
            std::string file = norm;
            std::replace(file.begin(), file.end(), '.', '_');
            const std::string key = "model.layers." + std::to_string(i) + "." + norm + ".weight";
            const size_t n = std::string(norm).find("_norm") != std::string::npos && std::string(norm).starts_with("self_attn") ? T_HEAD : T_HID;
            small_files.push_back({dir / ("layers_" + std::to_string(i) + "_" + file + "_weight_f32.bin"), [&st, key, n] {
                                 auto v = read_all(st, key);
                                 if (v.size() != n) throw std::runtime_error(key + ": unexpected size");
                                 return v;
                             }});
        }
    write_small(small_files);

    std::vector<Job> jobs;
    {
        const Tensor& e = st.info("model.embed_tokens.weight");
        if (e.dtype != "BF16") throw std::runtime_error("embed_tokens is not bf16");
        const fs::path out = dir / "embed_tokens_bf16.bin";
        jobs.push_back({"embed_tokens", {{out, e.end - e.begin}}, [e, out] {
                            const fs::path tmp = out.string() + ".tmp";
                            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                            std::vector<char> buf(64u << 20);
                            for (uint64_t pos = e.begin; pos < e.end;) {
                                const size_t k = size_t(std::min<uint64_t>(e.end - pos, buf.size()));
                                e.src->read(pos, k, buf.data());
                                f.write(buf.data(), std::streamsize(k));
                                pos += k;
                            }
                            f.close();
                            if (!f) throw std::runtime_error("cannot write " + tmp.string());
                            rename_retrying(tmp, out);
                        }});
    }
    for (size_t i = 0; i < T_LAYERS; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".", a = p + "self_attn.", mlp = p + "mlp.";
        struct G { std::string stem; std::vector<std::string> parts; size_t k, n; };
        const std::vector<G> gemms = {
            {"qkv", {a + "q_proj", a + "k_proj", a + "v_proj"}, T_HID, T_Q + 2 * T_KV},
            {"o", {a + "o_proj"}, T_Q, T_HID},
            {"gate_up", {mlp + "gate_proj", mlp + "up_proj"}, T_HID, 2 * T_FF},
            {"down", {mlp + "down_proj"}, T_FF, T_HID},
        };
        for (const G& g : gemms) {
            const std::string stem = "layers_" + std::to_string(i) + "_" + g.stem;
            const fs::path out = dir / (stem + "_kc1024_weight_BFP.bin");
            const bool delta = g.stem == "down";
            const fs::path delta_out = dir / (stem + "_delta_kn_bf16.bin");
            Job j{stem, {{out, bfp_size(g.n, g.k)}}, nullptr};
            if (delta) j.outputs.push_back({delta_out, g.n * g.k * 2});
            j.run = [&st, g, out, delta, delta_out] {
                std::vector<const Tensor*> parts;
                size_t total = 0;
                for (const auto& name : g.parts) {
                    parts.push_back(&st.info(name + ".weight"));
                    if (parts.back()->shape.size() != 2 || parts.back()->shape[1] != g.k) throw std::runtime_error(name + ": unexpected K");
                    total += parts.back()->rows();
                }
                if (total != g.n) throw std::runtime_error("rows do not add up to N");
                // The down projection is read once, whole: its delta below needs the values again.
                const std::vector<float> whole = delta ? read_f32(*parts[0], 0, g.n) : std::vector<float>();
                auto rows = [&](size_t r0, size_t r1, float* dst) {
                    if (delta) {
                        std::memcpy(dst, &whole[r0 * g.k], (r1 - r0) * g.k * 4);
                        return;
                    }
                    size_t base = 0;
                    for (const Tensor* t : parts) {
                        const size_t lo = std::max(r0, base), hi = std::min(r1, base + t->rows());
                        if (lo < hi) {
                            const auto v = read_f32(*t, lo - base, hi - base);
                            std::memcpy(dst + (lo - r0) * g.k, v.data(), v.size() * 4);
                        }
                        base += t->rows();
                    }
                };
                const std::vector<uint8_t> raw = write_gemm(out, g.n, g.k, rows, T_KC);
                if (!delta) return;
                // W - BFP16(W) as bf16, [K][N]: row k = input channel k.
                std::vector<uint16_t> d(g.k * g.n);
                std::vector<float> v(1024 * g.k);
                for (size_t r0 = 0; r0 < g.n; r0 += 1024) {
                    const size_t r1 = std::min(g.n, r0 + 1024);
                    rows(r0, r1, v.data());
                    for (size_t r = r0; r < r1; ++r)
                        for (size_t k = 0; k < g.k; ++k) {
                            const uint8_t* b = &raw[(r * (g.k / 8) + k / 8) * kBlk];
                            const double dec = double(int8_t(b[1 + k % 8])) * std::ldexp(1.0, int(b[0]) - 133);
                            const float x = float(double(v[(r - r0) * g.k + k]) - dec);
                            uint32_t bits;
                            std::memcpy(&bits, &x, 4);
                            d[k * g.n + r] = uint16_t((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                        }
                }
                write_bytes(delta_out, d.data(), d.size() * 2);
            };
            jobs.push_back(std::move(j));
        }
    }
    run_jobs(id, "text encoder", jobs, job_threads(src));
}

void convert_vision(const std::string& id, const Source& src, const fs::path& dir) {
    const Ckpt st(src);
    fs::create_directories(dir);
    static constexpr size_t KC = 1536;
    std::vector<F32Out> small_files;
    std::vector<Job> jobs;
    auto f32 = [&](const std::string& name, const std::string& key) {
        small_files.push_back({dir / (name + "_f32.bin"), [&st, key] { return read_all(st, key); }});
    };
    auto linear = [&](const std::string& name, const std::string& key) {
        const Tensor& t = st.info(key);
        const size_t n = t.rows(), k = t.row_elems();
        size_t kp = round_up(k, 512);
        if (kp % KC) kp = round_up(kp, KC);
        const size_t np = round_up(n, 1024);
        const fs::path out = dir / (name + "_kc1536_weight_BFP.bin");
        jobs.push_back({name, {{out, bfp_size(np, kp)}}, [&st, key, n, k, kp, np, out] {
                            const Tensor& t = st.info(key);
                            write_gemm(out, np, kp, [&](size_t r0, size_t r1, float* dst) {
                                const size_t hi = std::min(r1, n);
                                if (r0 >= hi) return;
                                const auto v = read_f32(t, r0, hi);
                                for (size_t r = r0; r < hi; ++r) std::memcpy(dst + (r - r0) * kp, &v[(r - r0) * k], k * 4);
                            }, KC);
                        }});
    };
    linear("patch_embed", "visual.patch_embed.proj.weight");
    f32("patch_embed_bias", "visual.patch_embed.proj.bias");
    f32("pos_embed", "visual.pos_embed.weight");
    for (int i = 0; i < 27; ++i) {
        const std::string b = "visual.blocks." + std::to_string(i) + ".", o = "blocks_" + std::to_string(i) + "_";
        for (const auto& [s, d] : {std::pair{"attn.qkv", "qkv"}, {"attn.proj", "proj"}, {"mlp.linear_fc1", "fc1"}, {"mlp.linear_fc2", "fc2"}}) {
            linear(o + d, b + s + ".weight");
            f32(o + d + "_bias", b + s + ".bias");
        }
        for (const char* n : {"norm1", "norm2"}) {
            f32(o + n + "_weight", b + n + ".weight");
            f32(o + n + "_bias", b + n + ".bias");
        }
    }
    std::vector<std::pair<std::string, std::string>> mergers = {{"visual.merger.", "merger"}};
    for (int j = 0; j < 3; ++j) mergers.push_back({"visual.deepstack_merger_list." + std::to_string(j) + ".", "deepstack_" + std::to_string(j)});
    for (const auto& [s, d] : mergers) {
        for (const std::string fc : {"fc1", "fc2"}) {
            linear(d + "_" + fc, s + "linear_" + fc + ".weight");
            f32(d + "_" + fc + "_bias", s + "linear_" + fc + ".bias");
        }
        f32(d + "_norm_weight", s + "norm.weight");
        f32(d + "_norm_bias", s + "norm.bias");
    }
    write_small(small_files);
    run_jobs(id, "vision encoder", jobs, job_threads(src));
}

// ---- DiT + LightX2V 4-step LoRA ------------------------------------------------------------------------------

void convert_dit(const std::string& id, const Source& src, const Source& lora_src, const fs::path& dir) {
    const Ckpt st(src), lt(lora_src);
    fs::create_directories(dir);
    struct G { const char* name; const char* module; size_t k, rank, k_pad, n, n_pad; };
    static constexpr G gemms[] = {{"qkv", "attn.qkv_proj", 5376, 768, 6144, 21504, 21504},
                                  {"o", "attn.out_proj", 7168, 256, 7680, 5376, 6144},
                                  {"fc1", "mlp.fc1", 5376, 256, 5632, 28672, 28672},
                                  {"fc2", "mlp.fc2", 14336, 256, 14848, 5376, 6144}};
    std::vector<std::pair<std::string, std::string>> parts;
    for (int i = 0; i < 50; ++i) parts.push_back({"blocks_" + std::to_string(i), "blocks." + std::to_string(i)});
    for (int i = 0; i < 2; ++i) parts.push_back({"refiner_" + std::to_string(i), "token_refiner.blocks." + std::to_string(i)});

    std::vector<F32Out> small_files;
    auto f32 = [&](const std::string& name, const std::string& key) {
        small_files.push_back({dir / (name + "_f32.bin"), [&st, key] { return read_all(st, key); }});
    };
    for (const auto& [prefix, mp] : parts) {
        for (const auto& [n, key] : {std::pair{"norm1", "norm1"}, {"norm2", "norm2"}, {"q_norm", "attn.q_norm"}, {"k_norm", "attn.k_norm"}})
            f32(prefix + "_" + n, mp + "." + key + ".weight");
        if (prefix.starts_with("blocks")) {
            f32(prefix + "_adaln_weight", mp + ".adaln_proj.linear.weight");
            f32(prefix + "_adaln_bias", mp + ".adaln_proj.linear.bias");
        }
    }
    for (const auto& [name, key] : std::vector<std::pair<std::string, std::string>>{
             {"refiner_final_norm", "token_refiner.final_norm.weight"}, {"final_norm", "final_layer.norm.weight"},
             {"final_adaln_weight", "final_layer.adaln_proj.linear.weight"}, {"final_adaln_bias", "final_layer.adaln_proj.linear.bias"},
             {"video_out_weight", "final_layer.video_out.weight"}, {"video_out_bias", "final_layer.video_out.bias"},
             {"audio_out_weight", "final_layer.audio_out.weight"}, {"audio_out_bias", "final_layer.audio_out.bias"},
             {"video_patch_proj_weight", "video_patch_proj.weight"}, {"video_patch_proj_bias", "video_patch_proj.bias"},
             {"audio_patch_proj_weight", "audio_patch_proj.weight"}, {"audio_patch_proj_bias", "audio_patch_proj.bias"},
             {"adaln_t_table", "adaln_t_table"}, {"rope_inv_freq", "rope.inv_freq"}, {"condition_proj_bias", "condition_proj.bias"}})
        f32(name, key);
    write_small(small_files);

    std::vector<Job> jobs;
    {
        const fs::path out = dir / "condition_proj_weight_BFP.bin";
        jobs.push_back({"condition_proj", {{out, bfp_size(6144, 5120)}}, [&st, out] {
                            const Tensor& t = st.info("condition_proj.weight");
                            if (t.shape != std::vector<size_t>{5376, 5120}) throw std::runtime_error("condition_proj: unexpected shape");
                            write_gemm(out, 6144, 5120, [&](size_t r0, size_t r1, float* dst) {
                                const size_t hi = std::min<size_t>(r1, 5376);
                                if (r0 >= hi) return;
                                const auto v = read_f32(t, r0, hi);
                                std::memcpy(dst, v.data(), v.size() * 4);
                            }, 0);
                        }});
    }
    for (const auto& [prefix, mp] : parts)
        for (const G& g : gemms) {
            const fs::path main_out = dir / (prefix + "_" + g.name + "_weight_BFP.bin");
            const fs::path side_out = dir / (prefix + "_" + g.name + "_u_weight_BFP.bin");
            const std::string key = mp + "." + g.module;
            jobs.push_back({prefix + "_" + g.name, {{main_out, bfp_size(g.n_pad, g.k_pad)}, {side_out, bfp_size(1024, g.k_pad)}},
                            [&st, &lt, g, key, main_out, side_out] {
                                const Tensor& w = st.info(key + ".weight");
                                const std::string lk = "diffusion_model." + key;
                                const Tensor& A = lt.info(lk + ".lora_A.weight");
                                const Tensor& B = lt.info(lk + ".lora_B.weight");
                                const size_t r = A.rows();
                                if (w.shape != std::vector<size_t>{g.n, g.k} || r > g.rank || A.shape != std::vector<size_t>{r, g.k} ||
                                    B.shape != std::vector<size_t>{g.n, r})
                                    throw std::runtime_error(key + ": unexpected shapes");
                                const auto alpha = read_all(lt, lk + ".alpha");
                                if (alpha.size() != 1) throw std::runtime_error(lk + ".alpha: not a scalar");
                                const float scale = float(double(alpha[0]) / double(r));
                                // lora_B and lora_A whole, one read each (a request each when remote)
                                const std::vector<float> bv_all = read_f32(B, 0, g.n), av = read_f32(A, 0, r);
                                write_gemm(main_out, g.n_pad, g.k_pad, [&](size_t r0, size_t r1, float* dst) {
                                    const size_t hi = std::min(r1, g.n);
                                    if (r0 >= hi) return;
                                    const auto wv = read_f32(w, r0, hi);
                                    for (size_t i = r0; i < hi; ++i) {
                                        float* o = dst + (i - r0) * g.k_pad;
                                        std::memcpy(o, &wv[(i - r0) * g.k], g.k * 4);
                                        for (size_t j = 0; j < r; ++j) o[g.k + j] = bv_all[i * r + j] * scale;
                                    }
                                }, 0);
                                write_gemm(side_out, 1024, g.k_pad, [&](size_t r0, size_t r1, float* dst) {
                                    const size_t hi = std::min(r1, r);
                                    for (size_t i = r0; i < hi; ++i) std::memcpy(dst + (i - r0) * g.k_pad, &av[i * g.k], g.k * 4);
                                }, 0);
                            }});
        }
    run_jobs(id, "DiT", jobs, job_threads(src));
}

// ---- video VAE (decoder for the NPU, encoder for keyframes) and audio decoder ---------------------------------

std::string key_file(std::string key) {
    std::replace(key.begin(), key.end(), '.', '_');
    return key + "_f32.bin";
}

void convert_video_vae(const std::string& id, const Source& src, const fs::path& dec_dir, const fs::path& enc_dir) {
    const Ckpt st(src);
    fs::create_directories(dec_dir);
    fs::create_directories(enc_dir);
    std::vector<F32Out> small_files;
    std::vector<Job> jobs;
    auto f32 = [&](const std::string& name, const std::string& key) {
        small_files.push_back({dec_dir / (name + "_f32.bin"), [&st, key] { return read_all(st, key); }});
    };
    auto gemm = [&](const std::string& name, const std::string& key) {
        const Tensor& t = st.info(key);
        const size_t n = t.rows(), k = t.row_elems();
        const fs::path out = dec_dir / (name + "_weight_BFP.bin");
        jobs.push_back({name, {{out, bfp_size(n, k)}}, [&t, n, k, out] {
                            write_gemm(out, n, k, [&](size_t r0, size_t r1, float* dst) {
                                const auto v = read_f32(t, r0, r1);
                                std::memcpy(dst, v.data(), v.size() * 4);
                            }, 0);
                        }});
    };
    for (int i = 0; i < 36; ++i) {
        const std::string pre = "decoder.transformer_blocks." + std::to_string(i), o = "blocks_" + std::to_string(i) + "_";
        for (const char* n : {"norm1", "norm2", "scale1", "scale2"})
            f32(o + n, pre + "." + n + (std::string(n).starts_with("norm") ? ".weight" : ""));
        for (const auto& [g, mod] : {std::pair{"qkv", "attn.to_qkv"}, {"o", "attn.to_out"}, {"w1", "ff.w1"}, {"w2", "ff.w2"}}) {
            f32(o + g + "_bias", pre + "." + mod + ".bias");
            gemm(o + g, pre + "." + mod + ".weight");
        }
    }
    gemm("proj_out", "decoder.proj_out.weight");
    for (const auto& [name, key] : std::vector<std::pair<std::string, std::string>>{
             {"proj_out_bias", "decoder.proj_out.bias"}, {"x_embedder_weight", "decoder.x_embedder.weight"},
             {"x_embedder_bias", "decoder.x_embedder.bias"}, {"register_tokens", "decoder.register_tokens"},
             {"norm_out_weight", "decoder.norm_out.weight"}, {"norm_out_bias", "decoder.norm_out.bias"},
             {"post_quant_conv_weight", "post_quant_conv.weight"}, {"post_quant_conv_bias", "post_quant_conv.bias"},
             {"latents_mean", "latents_mean"}, {"latents_std", "latents_std"}})
        f32(name, key);
    // Encoder for one-frame inputs: every causal conv reduces to its last temporal tap, stored [kh][kw][Cin][Cout].
    for (const auto& [key, t] : st.all()) {
        if (!(key.starts_with("encoder.") || key.starts_with("quant_conv.") || key.starts_with("latents_"))) continue;
        small_files.push_back({enc_dir / key_file(key), [&st, key = key] {
                             const Tensor& t = st.info(key);
                             auto v = read_all(st, key);
                             if (t.shape.size() != 5) return v;
                             const size_t co = t.shape[0], ci = t.shape[1], kt = t.shape[2], kh = t.shape[3], kw = t.shape[4];
                             std::vector<float> o(co * ci * kh * kw);
                             for (size_t a = 0; a < co; ++a)
                                 for (size_t b = 0; b < ci; ++b)
                                     for (size_t y = 0; y < kh; ++y)
                                         for (size_t x = 0; x < kw; ++x)
                                             o[((y * kw + x) * ci + b) * co + a] = v[(((a * ci + b) * kt + kt - 1) * kh + y) * kw + x];
                             return o;
                         }});
    }
    write_small(small_files);
    run_jobs(id, "video VAE", jobs, 8);
}

void convert_audio_vae(const std::string& id, const Source& src, const fs::path& dir) {
    const Ckpt st(src);
    fs::create_directories(dir);
    std::optional<std::vector<float>> up, down;
    for (const auto& [key, t] : st.all()) {
        if (t.dtype != "F32") throw std::runtime_error(key + " is not float32");
        const bool is_up = key.ends_with("upsample.filter");
        if (!is_up && !key.ends_with("lowpass.filter")) continue;
        auto& slot = is_up ? up : down;
        auto v = read_all(st, key);
        if (slot && *slot != v) throw std::runtime_error("the anti-alias filters differ between layers");
        slot = std::move(v);
    }
    if (!up || !down) throw std::runtime_error("no anti-alias filters");
    write_f32(dir / "aa_up_filter_f32.bin", *up);
    write_f32(dir / "aa_down_filter_f32.bin", *down);
    for (const auto& [key, t] : st.all()) {
        if (!(key.starts_with("decoder.") || key.starts_with("dec_in_proj.") || key.starts_with("latents_")) || key.ends_with(".filter"))
            continue;
        auto v = read_all(st, key);
        if (key.ends_with(".weight") && t.shape.size() == 3) {  // -> [k][Cin][Cout]
            const size_t d0 = t.shape[0], d1 = t.shape[1], k = t.shape[2];
            const bool transposed = key.find(".ups.") != std::string::npos;  // ConvTranspose1d [Cin][Cout][k]
            std::vector<float> o(v.size());
            for (size_t a = 0; a < d0; ++a)
                for (size_t b = 0; b < d1; ++b)
                    for (size_t x = 0; x < k; ++x)
                        o[transposed ? (x * d0 + a) * d1 + b : (x * d1 + b) * d0 + a] = v[(a * d1 + b) * k + x];
            v = std::move(o);
        }
        write_f32(dir / key_file(key), v);
    }
    say(id, "converted the audio decoder");
}

// ---- sources, steps, manifest ----------------------------------------------------------------------------------

HfFile find_file(const HfSnapshot& s, const std::string& path) {
    for (const HfFile& f : s.files)
        if (f.path == path) return f;
    throw std::runtime_error(s.repo + "@" + s.revision + " has no " + path);
}

void copy_file_to(const fs::path& from, const fs::path& to) {
    const fs::path tmp = to.string() + ".tmp";
    fs::copy_file(from, tmp, fs::copy_options::overwrite_existing);
    rename_retrying(tmp, to);
}

}  // namespace

bool is_minimax_h3(const ModelEntry& m) { return m.id == "minimax_h3" || m.recipe == kRecipe; }

std::string minimax_h3_apply_url() { return kApplyUrl; }

std::string minimax_h3_license_terms() {
    return std::string("MiniMax H3 Community License Agreement (https://huggingface.co/") + kLicenseRepo + "/blob/" + kLicenseRevision +
           "/LICENSE). It grants rights ONLY outside the Excluded Territories: the European Union, the United Kingdom, the "
           "Republic of Korea and the United States of America. Use there is not authorized unless MiniMax grants you a "
           "license.\n"
           "    >>> If you are in the US, the EU, the UK or Korea, apply to MiniMax for a license BEFORE using MiniMax H3: "
           + kApplyUrl + " <<<\n"
           "    Use must follow its Acceptable Use Policy "
           "(Exhibit A); commercial products must show \"MiniMax H3\"; revenue over US$20 million needs MiniMax's written "
           "authorization. VigenFlow does not distribute these weights: they are downloaded from the official "
           "repositories (Comfy-Org/MiniMax-H3, MiniMaxAI/MiniMax-H3, and the LightX2V 4-step LoRA from "
           "lightx2v/Minimax-h3-Turbo, under the same license) and converted on this computer";
}

void convert_minimax_h3(const ModelEntry& m, HfClient& hf, const H3ConvertOptions& opt) {
    const auto t0 = std::chrono::steady_clock::now();
    const fs::path out = opt.weights_root / m.id, stage = opt.weights_root / (m.id + ".partial");
    const auto local = fs::exists(out) ? read_manifest(out) : std::nullopt;
    if (m.source.empty()) throw std::runtime_error("no \"source\" in prepare_models.jsonc");

    say(m.id, "resolving ", m.source, "@", m.revision, ", ", kLicenseRepo, " and ", kLoraRepo);
    HfSnapshot src, lic, lx;
    try {
        src = hf.resolve(m.source, m.revision);
        lic = hf.resolve(kLicenseRepo, kLicenseRevision);
        lx = hf.resolve(kLoraRepo, kLoraRevision);
    } catch (const std::exception& e) {
        if (!opt.force && local && local->value("recipe", "") == kRecipe) {
            say(m.id, "cannot check for updates (", e.what(), "); keeping the existing weights");
            return;
        }
        throw;
    }
    const HfFile f_text = find_file(src, kTextFile), f_dit = find_file(src, kDitFile), f_lora = find_file(lx, kLoraFile),
                 f_vae = find_file(src, kVideoVaeFile), f_audio = find_file(src, kAudioVaeFile);
    const HfFile f_license = find_file(lic, "LICENSE"), f_tok = find_file(lic, "tokenizer/tokenizer.json");
    json blobs;
    for (const HfFile* f : {&f_text, &f_dit, &f_vae, &f_audio}) blobs[m.source + "/" + f->path] = f->blob_id;
    blobs[std::string(kLoraRepo) + "/" + f_lora.path] = f_lora.blob_id;
    for (const HfFile* f : {&f_license, &f_tok}) blobs[std::string(kLicenseRepo) + "/" + f->path] = f->blob_id;

    if (fs::exists(out) && !opt.force) {
        if (!local) {
            say(m.id, "skipped: ", out.string(), " exists but was not made by prepare.exe or prepare_base.exe (use --force)");
            return;
        }
        if (local->value("recipe", "") == kRecipe && local->value("recipe_version", 0) == kRecipeVersion &&
            local->value("sources", json()) == blobs) {
            say(m.id, "up to date");
            return;
        }
        say(m.id, "updating (the sources or the conversion changed)");
    }
    opt.confirm_license();

    // Steps resume: <id>.partial records the steps already finished, valid while the sources are the same.
    const fs::path progress_file = stage / ".prepare_base_progress.json";
    std::set<std::string> done;
    bool resumable = false;
    if (std::ifstream pf{progress_file}) {
        try {
            const json p = json::parse(pf);
            if (p.at("sources") == blobs && p.value("recipe_version", 0) == kRecipeVersion) {
                done = p.at("done").get<std::set<std::string>>();
                resumable = true;
            }
        } catch (const std::exception&) {
        }
    }
    if (!resumable) {  // no valid record: files left in <id>.partial may come from other sources
        std::error_code ec;
        fs::remove_all(stage, ec);
    }
    fs::create_directories(stage);
    if (!done.empty()) say(m.id, "resuming: ", done.size(), " of 5 steps already done");
    auto save_progress = [&] {
        const fs::path tmp = progress_file.string() + ".tmp";
        std::ofstream(tmp) << json{{"sources", blobs}, {"recipe_version", kRecipeVersion}, {"done", done}}.dump() << "\n";
        rename_retrying(tmp, progress_file);
    };
    save_progress();
    const bool keep = opt.keep_sources || m.keep_sources;

    // One step at a time. The text encoder, DiT and LoRA are read straight from Hugging Face by byte ranges (no copy
    // on disk) unless a complete copy is already cached; the small VAE files are downloaded, converted and deleted.
    // So the disk holds little more than the converted folder (about 74 GiB) at any time.
    auto fetch = [&](const HfSnapshot& s, const HfFile& f) {
        const fs::path p = hf.fetch(s, f, [&](uint64_t n, uint64_t total) {
            say(m.id, "download ", f.path, " ", gib(n), total ? "/" + gib(total) : std::string(), " GiB");
        });
        return p;
    };
    auto need_space = [&](uint64_t bytes, const std::string& what) {
        std::error_code ec;
        const auto sp = fs::space(opt.weights_root, ec);
        if (!ec && sp.available < bytes)
            throw std::runtime_error(what + " needs about " + gib(bytes) + " GiB free in " + opt.weights_root.string() + ", " +
                                     gib(sp.available) + " GiB are free");
    };
    auto step = [&](const std::string& name, std::vector<std::pair<const HfSnapshot*, const HfFile*>> files, uint64_t out_bytes,
                    bool stream, const std::function<void(const std::vector<Source>&)>& convert) {
        if (done.count(name)) return;
        uint64_t dl = 0;
        std::vector<Source> sources;
        std::vector<fs::path> downloaded;
        for (const auto& [s, f] : files) {
            if (const auto c = hf.cached(*s, *f)) {
                sources.push_back({*c});
                downloaded.push_back(*c);  // removed afterwards only when it is in our own cache
            } else if (stream) {
                sources.push_back({{}, &hf, *s, *f});
            } else {
                dl += f->size;
                sources.push_back({});
            }
        }
        need_space(dl + out_bytes, "the " + name + " step");
        for (size_t i = 0; i < files.size(); ++i) {
            const auto& [s, f] = files[i];
            if (sources[i].remote()) say(m.id, "reading ", s->repo, "/", f->path, " (", gib(f->size), " GiB) from Hugging Face without downloading it");
            else if (sources[i].local.empty()) {
                sources[i].local = fetch(*s, *f);
                downloaded.push_back(sources[i].local);
            }
        }
        convert(sources);
        done.insert(name);
        save_progress();
        remove_downloads(m.id, downloaded, opt.cache_dir, keep, name + " checkpoint");
    };

    step("license", {{&lic, &f_license}, {&lic, &f_tok}}, 0, false, [&](const std::vector<Source>& p) {
        copy_file_to(p[0].local, stage / "LICENSE");
        copy_file_to(p[1].local, stage / "tokenizer.json");
        write_bytes(stage / "NOTICE", kNotice, std::strlen(kNotice));
    });
    step("text", {{&src, &f_text}}, 43ull << 30, true, [&](const std::vector<Source>& p) {
        convert_text(m.id, p[0], stage / "text_encoder");
        convert_vision(m.id, p[0], stage / "vision");
    });
    step("dit", {{&src, &f_dit}, {&lx, &f_lora}}, 27ull << 30, true,
         [&](const std::vector<Source>& p) { convert_dit(m.id, p[0], p[1], stage / "dit"); });
    step("video_vae", {{&src, &f_vae}}, 3ull << 30, false,
         [&](const std::vector<Source>& p) { convert_video_vae(m.id, p[0], stage / "vae_decoder", stage / "vae_encoder"); });
    step("audio_vae", {{&src, &f_audio}}, 1ull << 30, false,
         [&](const std::vector<Source>& p) { convert_audio_vae(m.id, p[0], stage / "audio_decoder"); });
    fs::remove(progress_file);

    size_t files = 0;
    uint64_t bytes = 0;
    for (const auto& e : fs::recursive_directory_iterator(stage))
        if (e.is_regular_file()) ++files, bytes += e.file_size();
    const json man = {{"id", m.id}, {"recipe", kRecipe}, {"recipe_version", kRecipeVersion}, {"source", m.source},
                      {"commit", src.commit}, {"license_commit", lic.commit}, {"lora_commit", lx.commit}, {"sources", blobs},
                      {"converted_at", utc_stamp()}, {"note", "converted locally; not for redistribution (see LICENSE)"}};
    std::ofstream(stage / kManifest) << man.dump(2) << "\n";
    swap_in(stage, out);
    say(m.id, "ready in ", std::fixed, std::setprecision(1),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), " s: ", files, " files, ", gib(bytes),
        " GiB -> ", out.string());
}

}  // namespace prep
