// The noise levels and the modulation tables: the scales and gates of every block, for each step.
//
//   noise level -> 256 cosines and sines -> linear -> SiLU -> linear -> 256 values, then one linear layer each:
//     image and joint blocks   attention scale and gate, MLP scale and gate
//     final layer              scale (after another SiLU)
//
// All of them run on projection.xclbin with M = 256. The rows are the steps of a 4-step run, then of
// a 5-step run, up to 8 steps, so a request with another number of steps needs no new tables.
#include "pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "denoiser/time_embedding.hpp"
#include "ops/weight_files.hpp"

float sigma(int steps, int step) {
    // Evenly spaced times, moved toward the noise by a shift of 3.
    const double t = 1.0 - double(step) / steps;
    return float(3.0 * t / (1.0 + 2.0 * t));
}

ModulationTables make_modulation(HostNpu& npu, const std::filesystem::path& dir, lora_bfp::Lora* lora) {
    constexpr size_t M = 256, ROWS = ModulationTables::ROWS;
    const auto file = [&](const std::string& name, const char* part) { return dir / (name + part + "_bf16_u16.bin"); };

    // C = A * weight + bias. A is [256][k] with the steps in its first rows, and so is the result.
    // n_pad: N in the GEMM. The columns after n are zero.
    const auto linear = [&](npu_app& app, const buffer<dtype_out>& in, const std::string& name, size_t k, size_t n,
                            size_t n_pad) {
        auto a = app.create_bo_buffer<dtype_out>(M * k, 3);
        auto b = app.create_bo_buffer<dtype_out>(k * n_pad, 4);
        auto c = app.create_bo_buffer<dtype_out>(M * n_pad, 5);
        a.memset(0);
        std::memcpy(a.data(), in.data(), ROWS * k * sizeof(dtype_out));
        auto weight = read_bf16(file(name, "_weight"), k * n);
        if (lora) lora->merge_bf16(file(name, "_weight"), reinterpret_cast<uint16_t*>(weight.data()), n, k);
        b.memset(0);
        for (size_t row = 0; row < k; ++row)
            std::memcpy(b.data() + row * n_pad, weight.data() + row * n, n * sizeof(dtype_out));
        a.sync_to_device();
        b.sync_to_device();
        launch(app, a, b, c, name.c_str());
        c.sync_from_device();
        const auto bias = read_bf16(file(name, "_bias"), n);
        buffer<dtype_out> out(ROWS * n);
        for (size_t row = 0; row < ROWS; ++row)
            for (size_t i = 0; i < n; ++i) out[row * n + i] = c[row * n_pad + i] + bias[i];
        return out;
    };

    // ---------- Time embedding ----------
    std::vector<float> times;
    for (int steps = model::min_steps; steps <= model::max_steps; ++steps)
        for (int step = 0; step < steps; ++step) times.push_back(1000.0f - 1000.0f * sigma(steps, step));
    std::vector<float> waves(ROWS * 256);
    timestep_embedding(times.data(), int(ROWS), 256, waves.data(), 10000.0f, 1.0f);
    buffer<dtype_out> embedding(ROWS * 256), activated(ROWS * 1024), final_in(ROWS * 256);
    for (size_t i = 0; i < waves.size(); ++i) embedding[i] = dtype_out(waves[i]);

    auto hidden = linear(npu.time_embed1, embedding, "t_embedder_mlp_0", 256, 1024, 1024);
    silu_bf16_avx512_noexp(hidden, activated, ROWS * 1024);
    hidden = linear(npu.time_embed2, activated, "t_embedder_mlp_2", 1024, 256, 512);

    // ---------- One table per block ----------
    constexpr size_t WIDTH = ModulationTables::WIDTH;
    ModulationTables tables;
    for (int i = 0; i < ModulationTables::BLOCKS; ++i) {
        const std::string block = i < HostWeights::NUM_IMAGE ? "noise_refiner_" + std::to_string(i)
                                                             : "layers_" + std::to_string(i - HostWeights::NUM_IMAGE);
        tables.blocks[i] = linear(npu.block_modulation, hidden, block + "_adaLN_modulation_0", 256, WIDTH, WIDTH);
        // Quarters: attention scale, attention gate, MLP scale, MLP gate.
        dtype_out* values = tables.blocks[i].data();
        for (size_t j = 0; j < ROWS * WIDTH; ++j)
            values[j] = j % WIDTH / 3840 % 2 == 0 ? dtype_out(values[j] + dtype_out(1)) : dtype_out(std::tanh(float(values[j])));
    }
    silu_bf16_avx512_noexp(hidden, final_in, ROWS * 256);
    tables.final_scale = linear(npu.final_modulation, final_in, "all_final_layer_2-1_adaLN_modulation_1", 256, 3840, 4096);
    for (size_t j = 0; j < tables.final_scale.size(); ++j) tables.final_scale[j] = tables.final_scale[j] + dtype_out(1);
    return tables;
}
