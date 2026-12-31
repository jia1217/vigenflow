#pragma once
// VAE_RT_PROFILE=1: wall time per runtime-VAE step, summed per decode (scoped timers only).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
namespace runtime_shapes::rt_profile {
inline bool on() {
    static const bool v = std::getenv("VAE_RT_PROFILE") != nullptr;
    return v;
}
inline std::map<std::string, std::pair<double, int>>& table() {
    static std::map<std::string, std::pair<double, int>> t;
    return t;
}
struct Scope {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit Scope(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~Scope() {
        if (!on()) return;
        auto& e = table()[name];
        e.first += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++e.second;
    }
};
inline void dump(double total_ms) {
    if (!on()) return;
    std::fprintf(stderr, "VAE runtime profile (ms, calls), decode %.1f ms:\n", total_ms);
    for (auto& [k, v] : table()) std::fprintf(stderr, "  %-34s %9.2f  %5d\n", k.c_str(), v.first, v.second);
    table().clear();
}
}  // namespace runtime_shapes::rt_profile
