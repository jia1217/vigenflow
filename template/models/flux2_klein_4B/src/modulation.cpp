// The modulation tables: shift, scale and gate of every normalization, for each of the four steps.
//
//   time step -> 256 cosines and sines -> linear -> SiLU -> linear -> SiLU -> one linear layer each:
//     double-stream image   2 x (shift, scale, gate)
//     double-stream text    2 x (shift, scale, gate)
//     single-stream         shift, scale, gate
//     final layer           shift, scale
//
// All of them run on projection.xclbin with M = 256. The four steps are the first four rows.
#include "pipeline.hpp"

#include "denoiser/time_embedding.hpp"
#include "ops/bf16.hpp"
#include "ops/weight_files.hpp"

ModulationTables make_modulation(HostNpu& npu, const std::filesystem::path& dir) {
    constexpr size_t M = 256, HIDDEN = 3072, STEPS = ModulationTables::STEPS;
    // C = A * weight. A is [256][k] with the four steps in its first rows, and so is the result.
    const auto linear = [&](npu_app& app, const buffer<dtype_out>& in, const char* name, size_t k, size_t n) {
        auto a = app.create_bo_buffer<dtype_out>(M * k, 3);
        auto b = app.create_bo_buffer<dtype_out>(k * n, 4);
        auto c = app.create_bo_buffer<dtype_out>(M * n, 5);
        a.memset(0);
        copy_bf16_to_bf16_avx512(in.data(), a.data(), STEPS * k);
        read_bf16(dir / (std::string(name) + "_weight_bf16_u16.bin"), b, k * n);
        a.sync_to_device();
        b.sync_to_device();
        launch(app, a, b, c, name);
        c.sync_from_device();
        buffer<dtype_out> out(STEPS * n);
        copy_bf16_to_bf16_avx512(c.data(), out.data(), STEPS * n);
        return out;
    };

    std::vector<float> waves(STEPS * 256);
    timestep_embedding(ModulationTables::timesteps, STEPS, 256, waves.data(), 10000.0f, 1000.0f);
    buffer<dtype_out> embedding(STEPS * 256);
    for (size_t i = 0; i < waves.size(); ++i) embedding[i] = dtype_out(waves[i]);

    auto hidden = linear(npu.time_embed1, embedding, "time_guidance_embed_timestep_embedder_linear_1", 256, HIDDEN);
    buffer<dtype_out> activated(STEPS * HIDDEN);
    silu_bf16_avx512_noexp(hidden, activated, STEPS * HIDDEN);
    hidden = linear(npu.time_embed2, activated, "time_guidance_embed_timestep_embedder_linear_2", HIDDEN, HIDDEN);
    silu_bf16_avx512_noexp(hidden, activated, STEPS * HIDDEN);

    const auto image = linear(npu.double_modulation, activated, "double_stream_modulation_img_linear", HIDDEN, 6 * HIDDEN);
    const auto text = linear(npu.double_modulation, activated, "double_stream_modulation_txt_linear", HIDDEN, 6 * HIDDEN);
    const auto single = linear(npu.single_modulation, activated, "single_stream_modulation_linear", HIDDEN, 3 * HIDDEN);
    const auto final = linear(npu.final_modulation, activated, "final_layer_adaLN_modulation_1", HIDDEN, 2 * HIDDEN);

    // Row `step` of a table with n columns, part `index` of 3072 values.
    const auto part = [&](const buffer<dtype_out>& table, size_t step, size_t n, size_t index) {
        buffer<dtype_out> values(HIDDEN);
        copy_bf16_to_bf16_avx512(table.data() + step * n + index * HIDDEN, values.data(), HIDDEN);
        return values;
    };
    const auto three = [&](const buffer<dtype_out>& table, size_t step, size_t n, size_t first) {
        return Modulation{part(table, step, n, first), part(table, step, n, first + 1), part(table, step, n, first + 2)};
    };
    ModulationTables tables;
    for (size_t s = 0; s < STEPS; ++s) {
        auto& step = tables.step[s];
        for (size_t i = 0; i < 2; ++i) {
            step.image[i] = three(image, s, 6 * HIDDEN, 3 * i);
            step.text[i] = three(text, s, 6 * HIDDEN, 3 * i);
        }
        step.single = three(single, s, 3 * HIDDEN, 0);
        step.final = {part(final, s, 2 * HIDDEN, 0), part(final, s, 2 * HIDDEN, 1), {}};
    }
    return tables;
}
