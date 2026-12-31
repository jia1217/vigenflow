// Qwen3 text-encoder weights in the layout the FLUX.2, Krea 2 and Z-Image workers read (the same bytes a worker makes
// when these files are missing): layers_<i>_<name>_weight_BFP.bin -> layers_<i>_<name>_weight_BFP_npu.bin.
#include "local_convert.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <optional>
#include <thread>

#include "fs_retry.hpp"

namespace prep {

namespace {

constexpr size_t kBlockBytes = 9;  // one shared exponent + 8 values

size_t bfp_bytes(size_t elems) { return elems / 8 * kBlockBytes; }

std::vector<uint8_t> shuffle(size_t width, size_t height, size_t tile_w, size_t tile_h, const std::vector<uint8_t>& m,
                             bool unshuffle) {
    if (width % tile_w || height % tile_h || tile_w % 64 || tile_h % 8 || m.size() != bfp_bytes(width * height))
        throw std::runtime_error("unexpected weight shape");
    const size_t W = width * 9 / 8, TW = tile_w * 9 / 8;
    constexpr size_t SW = kBlockBytes, SH = 16;
    std::vector<uint8_t> res(W * height);
    for (size_t ty = 0; ty < height; ty += tile_h)
        for (size_t tx = 0; tx < W; tx += TW) {
            size_t count = 0;
            for (size_t sy = 0; sy < tile_h; sy += SH)
                for (size_t sx = 0; sx < TW; sx += SW)
                    for (size_t i = 0; i < SH; ++i, count += SW) {
                        const size_t in = (ty + sy + i) * W + tx + sx;
                        const size_t out = (ty + count / TW) * W + tx + count % TW;
                        if (!unshuffle) std::memcpy(&res[out], &m[in], SW);
                        else std::memcpy(&res[in], &m[out], SW);
                    }
        }
    return res;
}

std::vector<uint8_t> pack_columns(const std::vector<uint8_t>& w, size_t K, size_t N) {
    constexpr size_t tile_k = 64, tile_n = 128, cols = 8, per_block = 8;
    if (K % tile_k || N % (tile_n * cols)) throw std::runtime_error("unexpected weight shape");
    const size_t k_blocks = K / per_block, k_blocks_per_tile = tile_k / per_block;
    const size_t n_groups = N / (tile_n * cols), k_tiles = K / tile_k, blocks_per_col = N * k_blocks / cols;
    const size_t bytes_per_k_tile = k_blocks_per_tile * kBlockBytes;
    std::vector<uint8_t> packed(w.size());
    for (size_t col = 0; col < cols; ++col) {
        size_t dst = col * blocks_per_col;
        for (size_t g = 0; g < n_groups; ++g)
            for (size_t kt = 0; kt < k_tiles; ++kt)
                for (size_t n = 0; n < tile_n; ++n) {
                    const size_t src = col * tile_n * k_blocks + g * cols * tile_n * k_blocks + kt * k_blocks_per_tile + n * k_blocks;
                    std::memcpy(packed.data() + dst * kBlockBytes, w.data() + src * kBlockBytes, bytes_per_k_tile);
                    dst += k_blocks_per_tile;
                }
    }
    return packed;
}

std::vector<uint8_t> read_file(const fs::path& p, size_t bytes) {
    std::ifstream f(p, std::ios::binary);
    std::vector<uint8_t> v(bytes);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(bytes));
    if (!f || size_t(f.gcount()) != bytes) throw std::runtime_error("cannot read " + p.filename().string());
    return v;
}

struct Job {
    fs::path in, out;
    size_t k, n, n_pad;
};

void convert(const Job& j) {
    std::vector<uint8_t> raw = shuffle(j.k, j.n, 64, j.n, read_file(j.in, bfp_bytes(j.k * j.n)), true);
    raw.resize(bfp_bytes(j.k * j.n_pad), 0);  // zero padding after the valid rows
    const std::vector<uint8_t> out = pack_columns(shuffle(j.k, j.n_pad, 64, j.n_pad, raw, false), j.k, j.n_pad);
    const fs::path tmp = j.out.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
        f.close();
        if (!f) throw std::runtime_error("cannot write " + tmp.filename().string());
    }
    rename_retrying(tmp, j.out);
}

// Models whose worker reads these files: text folder inside the model folder, and layer count.
struct TextModel { const char* dir; int layers; };
std::optional<TextModel> text_model(const ModelEntry& m) {
    if (m.id == "flux2_klein_4B" || m.recipe == "flux2_klein_4b") return TextModel{"text_packed_weights", 27};
    if (m.id == "krea2_turbo" || m.recipe == "krea2_turbo") return TextModel{"text_encoder", 35};
    if (m.id == "z_image_turbo" || m.recipe == "z_image_turbo") return TextModel{"text_bfp", 35};
    return std::nullopt;
}

constexpr const char* kSuffix = "_weight_BFP_npu.bin";

}  // namespace

bool is_local_file(const std::string& rel) {
    return (rel.starts_with("text_packed_weights/layers_") || rel.starts_with("text_encoder/layers_") ||
            rel.starts_with("text_bfp/layers_")) &&
           rel.ends_with(kSuffix);
}

void make_local_files(const ModelEntry& m, const fs::path& folder) {
    const auto tm = text_model(m);
    if (!tm) return;
    const auto t0 = std::chrono::steady_clock::now();
    const fs::path dir = folder / tm->dir;
    struct Kind { const char* name; size_t k, n, n_pad; };
    static constexpr Kind kinds[] = {{"_self_attn_o_proj", 4096, 2560, 3072}, {"_mlp_down_proj", 9728, 2560, 3072},
                                     {"_mlp_gate_proj", 2560, 9728, 10240}, {"_mlp_up_proj", 2560, 9728, 10240}};
    const int kLayers = tm->layers;
    std::vector<Job> jobs;
    size_t present = 0;
    try {
        for (int layer = 0; layer < kLayers; ++layer)
            for (const Kind& k : kinds) {
                const std::string base = "layers_" + std::to_string(layer) + k.name;
                Job j{dir / (base + "_weight_BFP.bin"), dir / (base + kSuffix), k.k, k.n, k.n_pad};
                std::error_code ec;
                if (fs::file_size(j.out, ec) == bfp_bytes(k.k * k.n_pad) && !ec) {
                    ++present;
                    continue;
                }
                if (fs::file_size(j.in, ec) != bfp_bytes(k.k * k.n) || ec)
                    throw std::runtime_error(j.in.filename().string() + " is missing or has an unexpected size");
                jobs.push_back(std::move(j));
            }
    } catch (const std::exception& e) {
        say(m.id, "text weights not prepared for fast loading (", e.what(), "); the worker converts them at each load");
        return;
    }
    if (jobs.empty()) return;  // all there already

    say(m.id, "preparing ", jobs.size(), " text weight files for fast loading");
    std::atomic<size_t> next{0}, done{0};
    std::mutex err_mutex;
    std::string error;
    const unsigned threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < jobs.size();) {
                try {
                    convert(jobs[i]);
                    ++done;
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(err_mutex);
                    if (error.empty()) error = e.what();
                }
            }
        });
    for (auto& t : pool) t.join();
    for (const Job& j : jobs) {  // a failed conversion leaves no partial file
        std::error_code ec;
        fs::remove(j.out.string() + ".tmp", ec);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!error.empty())
        say(m.id, "prepared ", done.load(), " of ", jobs.size(), " text weight files (", error,
            "); the worker converts the others at each load");
    else
        say(m.id, "prepared ", jobs.size(), " text weight files for fast loading in ", std::fixed, std::setprecision(1), s, " s");
}

}  // namespace prep
