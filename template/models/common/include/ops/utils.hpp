#ifndef __UTILS_HPP__
#define __UTILS_HPP__
#include "ops/typedef.hpp"
#include "runtime/debug_utils.hpp"
#include <chrono>

namespace time_utils {

typedef std::chrono::high_resolution_clock::time_point time_point;
typedef std::pair<float, std::string> time_with_unit;

inline time_point now(){
    return std::chrono::high_resolution_clock::now();
}

inline time_with_unit duration_us(time_point start, time_point stop){
    return std::make_pair(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count(), "us");
}

}

inline void print_progress_bar(const std::string& prefix, int iteration, int total_steps,
                               std::chrono::duration<double> elapsed) {
    if (total_steps <= 0 || iteration < 0 || iteration >= total_steps) return;
    const int completed = iteration + 1;
    const double progress = double(completed) / total_steps;
    const double seconds = std::max(0.0, elapsed.count());
    const double seconds_per_it = seconds / completed;
    const int elapsed_s = int(seconds);
    const int remaining_s = int(seconds_per_it * (total_steps - completed));
    std::ostringstream line;
    line << "\r" << prefix << ": " << std::setw(3) << int(progress * 100) << "%|";
    for (int i = 0; i < 30; ++i) line << (i < int(30 * progress) ? "█" : " ");
    line << "| " << completed << "/" << total_steps << " ["
         << std::setfill('0') << std::setw(2) << elapsed_s / 60 << ":"
         << std::setw(2) << elapsed_s % 60 << "<"
         << std::setw(2) << remaining_s / 60 << ":" << std::setw(2) << remaining_s % 60
         << ", " << std::fixed << std::setprecision(2) << seconds_per_it << "s/it]";
    std::cout << line.str() << std::flush;
}

#endif
