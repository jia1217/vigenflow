#pragma once
// New M for an app made from a compiled GEMM instruction file (runtime_rows.hpp).
#include <string>
#include "runtime/npu_utils.hpp"
#include "runtime/instructions/runtime_rows.hpp"
namespace runtime_shapes {
inline void rows(npu_app& app, const std::string& file, size_t old_m, size_t k, size_t n, size_t m) {
    app.instr_seq->from_words(runtime_rows::Template(file, old_m, k, n).build(m));
}
}  // namespace runtime_shapes
