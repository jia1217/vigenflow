#ifndef COPY_DATA_HPP
#define COPY_DATA_HPP

#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include "ops/typedef.hpp"

static inline void copy64_u16_to_bf16_avx512(const uint16_t* src_u16,
    std::bfloat16_t* dst_bf16) {
__m512i a = _mm512_loadu_si512((const void*)(src_u16));
__m512i b = _mm512_loadu_si512((const void*)(src_u16 + 32));
_mm512_storeu_si512((void*)(dst_bf16),      a);
_mm512_storeu_si512((void*)(dst_bf16 + 32), b);
}

inline void copy_into_B_u16_to_bf16(const uint16_t*       A_u16,
std::bfloat16_t*      B_out,
size_t rows,
size_t Cin,
size_t Cout,
bool   tile_8x)
{
if (Cin == 64 && Cout == 512) {
for (size_t r = 0; r < rows; ++r) {
const uint16_t*      src = A_u16 + r*Cin;
std::bfloat16_t*     dst = B_out + r*Cout;

if (tile_8x) {
for (int t = 0; t < 8; ++t)
copy64_u16_to_bf16_avx512(src, dst + t*Cin);
} else {
copy64_u16_to_bf16_avx512(src, dst);
std::memset(dst + Cin, 0, (Cout - Cin) * sizeof(std::bfloat16_t));
}
}
return;
}

for (size_t r = 0; r < rows; ++r) {
const uint16_t*      src = A_u16 + r*Cin;
std::bfloat16_t*     dst = B_out + r*Cout;

if (tile_8x && Cout % Cin == 0) {
const size_t reps = Cout / Cin;
for (size_t t = 0; t < reps; ++t)
std::memcpy(dst + t*Cin, src, Cin * sizeof(std::bfloat16_t));
} else {
std::memcpy(dst, src, Cin * sizeof(std::bfloat16_t));
std::memset(dst + Cin, 0, (Cout - Cin) * sizeof(std::bfloat16_t));
}
}
}

#endif
