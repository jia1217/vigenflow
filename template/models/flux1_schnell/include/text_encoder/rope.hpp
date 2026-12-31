#ifndef ROPE_HPP
#define ROPE_HPP


#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <assert.h>
#pragma GCC target("avx2","fma")
// rope_avx:
//   pos    : input array of length N
//   N      : number of positions
//   dim    : embedding dimension (must be even)
//   theta  : the "theta" parameter from Python
//   out    : output buffer, length = N * (dim/2) * 4
//
// Buffer layout:
//   out[ ((n*(D) + k)*4) + 0 ] =  cos(x)
//   out[ ((n*(D) + k)*4) + 1 ] = -sin(x)
//   out[ ((n*(D) + k)*4) + 2 ] =  sin(x)
//   out[ ((n*(D) + k)*4) + 3 ] =  cos(x)
// where x = pos[n] * omega[k],  D = dim/2.
inline void rope_avx(
    const std::vector<float> &pos,  // u16_pos[4336, 3]
    int N,  // L_all 4336
    int dim, // axes_dim[3] = [16, 56, 56]
    float theta, // theta 10000.0
    std::vector<float> &out // pos[4336, 128]
) {
    assert(dim % 2 == 0);
    int D = dim / 2;
    float *omega = static_cast<float*>(_mm_malloc(sizeof(float) * D, 32)); //meaning 32-byte aligned
    float log_theta = logf(theta);
    for(int k = 0; k < D; ++k) {
        omega[k] = expf(-log_theta * ((float)k / (float)D));
    }
    // --- 2) scratch buffer for pos[n]*omega vector
    float *tmp = static_cast<float*>(_mm_malloc(sizeof(float) * D, 32));

    // --- 3) main loop over positions
    for(int n = 0; n < N; ++n) {
        // broadcast pos[n] into an AVX register
        __m256 pv = _mm256_set1_ps(pos[n]);

        // 3a) vectorize the multiplication: tmp[k] = pos[n] * omega[k]
        int k = 0;
        for(; k + 7 < D; k += 8) {
            __m256 w = _mm256_load_ps(&omega[k]);         // aligned load
            __m256 x = _mm256_mul_ps(pv, w);             // elementwise mul
            _mm256_store_ps(&tmp[k], x);                 // aligned store
        }
        for(; k < D; ++k) {
            tmp[k] = pos[n] * omega[k];\
            // std::cout << "tmp: " << tmp[k] << std::endl;
        }

        // 3b) compute sin/cos and pack into out[]
        k = 0;
        for(; k + 7 < D; k += 8) {
            __m256 x = _mm256_load_ps(&tmp[k]);
            // Replace _mm256_cos_ps and _mm256_sin_ps with scalar implementations
            float cos_vals[8] __attribute__((aligned(32)));
            float sin_vals[8] __attribute__((aligned(32)));
            for(int i = 0; i < 8; ++i){
            cos_vals[i] = cosf(((float*)&x)[i]);
            sin_vals[i] = sinf(((float*)&x)[i]);
            }
            __m256 c = _mm256_load_ps(cos_vals);  // now safe
            __m256 s = _mm256_load_ps(sin_vals);

            // scatter the 8 results
            for(int i = 0; i < 8; ++i) {
                float cc = ((float*)&c)[i];
                float ss = ((float*)&s)[i];
                int base = ((n * D + (k + i)) * 4);
                out[base + 0] =  cc;
                out[base + 1] = -ss;
                out[base + 2] =  ss;
                out[base + 3] =  cc;
            }
        }
        // tail-scalar for any remaining k
        for(; k < D; ++k) {
            float x  = tmp[k];
            float cc = cosf(x);
            float ss = sinf(x);
            int base = ((n * D + k) * 4);
            out[base + 0] =  cc;
            out[base + 1] = -ss;
            out[base + 2] =  ss;
            out[base + 3] =  cc;
        }
    }
    free(tmp);
    free(omega);
}


#endif // ROPE_HPP