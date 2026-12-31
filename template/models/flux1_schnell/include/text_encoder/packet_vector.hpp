#ifndef PACKET_VECTOR_HPP
#define PACKET_VECTOR_HPP

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include "ops/typedef.hpp"

static inline dtype_in bits_to_bf16(uint16_t b) {
    dtype_in x; memcpy(&x,&b,2); return x;
}

inline void create_header(uint32_t packetId, uint32_t packetType,  /* 3 bits  → bits [14:12] */
    uint32_t sourceRow,  uint32_t sourceCol, dtype_in *hi, dtype_in *lo){
    packetId   &= 0x1Fu;  /* keep only 5 bits  (0b0001 1111) */
    packetType &= 0x07u;  /* keep only 3 bits  (0b0000 0111) */
    sourceRow  &= 0x1Fu;  /* keep only 5 bits  (0b0001 1111) */
    sourceCol  &= 0x7Fu;  /* keep only 7 bits  (0b0111 1111) */

    /* 2) Pack bits [0..30] (all fields except parity) */
    uint32_t header = 0u;
    header |= (packetId   <<  0);   /* bits [4:0]   = packetId */
    header |= (packetType << 12);   /* bits [14:12] = packetType */
    header |= (sourceRow  << 16);   /* bits [20:16] = sourceRow */
    header |= (sourceCol  << 21);   /* bits [27:21] = sourceCol */
    /* bits [11:5], [15], [30:28] remain zero by construction */

    /* 3) Compute odd‐parity over bits [30:0], all in one loop */
    {
        uint32_t lowBits = header & 0x7FFFFFFFu;  /* clear bit 31 */
        uint32_t count  = 0;
        while (lowBits) {
            count += (lowBits & 1u);
            lowBits >>= 1;
        }
        /* If bits[30:0] contain an even number of 1s, set parityBit=1
         * so that total (#ones in entire 32-bit word) is odd.
         * If bits[30:0] contain an odd number of 1s, parityBit=0
         * to keep total odd. */
        uint32_t parityBit = (count % 2 == 0) ? 1u : 0u;
        header |= (parityBit << 31);
    }

    *hi = bits_to_bf16((uint16_t)(header >> 16));
    *lo = bits_to_bf16((uint16_t)(header & 0xFFFF));

}

inline void add_header(int subblock, int base_index, int m_x_k, buffer<dtype_in>& x, buffer<dtype_in>& y,
     dtype_in *lo, dtype_in *hi, dtype_in *lo_2, dtype_in *hi_2){
   for (int i = 0; i < subblock/2; i++) {
        y[i * base_index] = *lo;
        y[i * base_index + 1] = *hi;
      
        for (int j = 2; j < base_index; j++) {
            y[i * base_index + j] = x[i * m_x_k + j-2];        
        }
    }
    for (int i = subblock/2; i < subblock; i++) {
        y[i * base_index] = *lo_2;
        y[i * base_index + 1] = *hi_2;
     
        for (int j = 2; j < base_index; j++) {
            y[i * base_index + j] = x[i * m_x_k + j-2];
          
        }
    }
}

inline void reorder(buffer<dtype_out>& x_in, int M, int K, buffer<dtype_in>& y_out){

    const size_t m = 64;
    const size_t k_2 = 4;
    const size_t B_r = M / m;   // 3072/64 = 48
    const size_t B_c = K / k_2;   // assume K%k == 0 as well
    // (C) Build the “even‐then‐odd” ordering of [0..B_r-1]:
    std::vector<size_t> row_order;
    row_order.reserve(B_r);
    // buffer<dtype_in> w_ref_1(M*K); 
    // 1) push all even br = 0, 2, 4, …, < B_r
    for (size_t br = 0; br < B_r; br += 2) {
        row_order.push_back(br);
    }
    // 2) push all odd  br = 1, 3, 5, …, < B_r
    for (size_t br = 1; br < B_r; br += 2) {
        row_order.push_back(br);
    }

    // Optional: print out the computed row_order to verify

    for (size_t rr = 0; rr < B_r; ++rr) {
        
        size_t br = row_order[rr];  // either an even index (0,2,4,…) or later an odd (1,3,5,…)
        // std::cout << "rr = " << rr << " br = " << br << "\n";
        for (size_t bc = 0; bc < B_c; ++bc) {
            // Compute the linear “block_id” in [0 .. B_r*B_c - 1]:
            size_t block_id = rr * B_c + bc;

            // Copy all m×k elements of that tile:
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = 0; j < k_2; ++j) {
                    size_t global_row = br * m + i;    // actual row in [0..3071]
                    size_t global_col = bc * k_2 + j;    // actual col in [0..K-1]
                    size_t orig_idx   = global_row * K + global_col;
                    size_t local_off  = i * k_2 + j;     
                    size_t dest_idx   = block_id * (m * k_2) + local_off;
                    y_out[dest_idx] = x_in[orig_idx];
                }
            }
        }
    }   

}

#endif