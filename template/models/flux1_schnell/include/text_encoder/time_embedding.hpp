#ifndef TIME_EMBEDDING_HPP
#define TIME_EMBEDDING_HPP

#include <cmath>
#include <cstdlib>
#ifdef _OPENMP
  #include <omp.h>
#endif

inline void timestep_embedding(
    const float *t,
    int          N,
    int          dim,
    float       *out,
    float        max_period,
    float        time_factor
) {
    int half = dim / 2;
    float log_max = std::log(max_period);

    float *freq = (float*)std::malloc(sizeof(float) * half);
    for (int j = 0; j < half; ++j) {
        freq[j] = std::exp(-log_max * (j / float(half)));
    }

    #pragma omp parallel for if(N > 256)
    for (int i = 0; i < N; ++i) {
        float ti = t[i] * time_factor;
        float *row = out + i * dim;
        for (int j = 0; j < half; ++j) {
            float angle = ti * freq[j];
            row[j]         = std::cos(angle);
        }
        for (int j = 0; j < half; ++j) {
            float angle = ti * freq[j];
            row[j + half] = std::sin(angle);
        }
        if (dim & 1) {
            row[dim - 1] = 0.0f;
        }
    }

    std::free(freq);
}

#endif
