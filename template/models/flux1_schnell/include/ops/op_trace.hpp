#pragma once
// SCHNELL_OP_TRACE=1 prints every timed operation's runtime the moment it finishes, in execution
// order, on top of the usual stage summaries: denoising (OpProfile), the T5 / CLIP text encoders
// (te::Profile) and the VAE (its VAE_PROFILE_VERBOSE per-call prints). Each line is a single stream
// write, so the concurrent T5 and CLIP threads never split each other's lines.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

inline bool op_trace_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("SCHNELL_OP_TRACE");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

// "  [NPU ]     3.321 ms  gemm dit q M4608 K3072 N3072"
inline void op_trace_print(const char* tag, const std::string& name, double ms) {
    char head[40];
    std::snprintf(head, sizeof head, "  [%-4s] %9.3f ms  ", tag, ms);
    std::cout << head + name + '\n';
}
