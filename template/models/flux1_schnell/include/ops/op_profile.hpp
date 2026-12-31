#pragma once
// Per-operation wall-clock profile:
// one section per kind (CPU / NPU / SYNC / IO), each operation as ms/call, calls and sum,
// then totals and the time not covered by any timed operation.

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ops/op_trace.hpp"

enum class OpKind { CPU, NPU, SYNC, IO };

class OpProfile {
public:
    template <typename F>
    decltype(auto) time(OpKind kind, const std::string& name, F&& op) {
        const auto t0 = std::chrono::steady_clock::now();
        struct Record {
            OpProfile& p;
            OpKind kind;
            const std::string& name;
            std::chrono::steady_clock::time_point t0;
            ~Record() {
                p.add(kind, name, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        } record{*this, kind, name, t0};
        return std::forward<F>(op)();
    }

    void add(OpKind kind, const std::string& name, double ms) {
        auto& e = entries_[{kind, name}];
        e.ms += ms;
        ++e.calls;
        if (op_trace_enabled()) op_trace_print(tag(kind), name, ms);
    }

    static const char* tag(OpKind kind) {
        switch (kind) {
            case OpKind::CPU: return "CPU";
            case OpKind::NPU: return "NPU";
            case OpKind::SYNC: return "SYNC";
            case OpKind::IO: return "IO";
        }
        return "?";
    }

    double total(OpKind kind) const {
        double s = 0;
        for (const auto& [key, e] : entries_)
            if (key.first == kind) s += e.ms;
        return s;
    }

    // A block's timings without resetting the cumulative denoising profile.
    OpProfile since(const OpProfile& before) const {
        OpProfile delta;
        for (const auto& [key, e] : entries_) {
            auto change = e;
            if (const auto old = before.entries_.find(key); old != before.entries_.end()) {
                change.ms -= old->second.ms;
                change.calls -= old->second.calls;
            }
            if (change.calls > 0) delta.entries_[key] = change;
        }
        return delta;
    }

    void print(std::ostream& os, const std::string& title, double wall_ms) const {
        static const std::pair<OpKind, const char*> kinds[] = {
            {OpKind::CPU, "CPU operations:"}, {OpKind::NPU, "NPU operations:"},
            {OpKind::SYNC, "SYNC operations:"}, {OpKind::IO, "IO operations:"}};
        os << std::setfill(' ') << std::fixed << std::setprecision(2) << "==== " << title << " ====\n";
        double timed = 0;
        for (const auto& [kind, header] : kinds) {
            std::vector<std::pair<std::string, Entry>> items;
            for (const auto& [key, e] : entries_)
                if (key.first == kind) items.emplace_back(key.second, e);
            if (items.empty()) continue;
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
            os << header << "\n";
            for (const auto& [name, e] : items)
                os << "  " << std::left << std::setw(28) << name << ": " << std::right << std::setw(9)
                   << e.ms / e.calls << " ms/call  (n=" << e.calls << ", sum=" << std::setw(10) << e.ms << " ms)\n";
            timed += total(kind);
        }
        os << "TOTAL CPU  : " << total(OpKind::CPU) << " ms\n"
           << "TOTAL NPU  : " << total(OpKind::NPU) << " ms\n"
           << "TOTAL SYNC : " << total(OpKind::SYNC) << " ms\n"
           << "TOTAL IO   : " << total(OpKind::IO) << " ms\n"
           << "OTHER      : " << wall_ms - timed << " ms  (untimed gaps)\n"
           << "TOTAL WALL : " << wall_ms << " ms\n";
    }

    void print(const std::string& title, double wall_ms) const { print(std::cout, title, wall_ms); }

private:
    struct Entry {
        double ms = 0;
        long calls = 0;
    };
    std::map<std::pair<OpKind, std::string>, Entry> entries_;
};
