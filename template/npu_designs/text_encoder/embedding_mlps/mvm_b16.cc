//===- mvm_b16.cc -----------------------------------------*- C++ -*-===//
//
// BF16 matrix-vector products of the embedding MLPs. exp_bf16_func is adapted
// from bf16_exp.cc in AMD mlir-aie.
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2025, Advanced Micro Devices, Inc.
// Modified for VigenFlow. See THIRD_PARTY_NOTICES.md.
//===----------------------------------------------------------------===//

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <aie_api/aie.hpp>


#define VEC_LEN 16
#define log2e -1.44269504089

using namespace aie;


template <const int N>
static inline void exp_bf16_func(bfloat16 *restrict in, bfloat16 *restrict out) {

  auto it_exp_in = aie::cbegin_vector<VEC_LEN>((bfloat16 *)in);
  auto it_exp_out = aie::begin_vector<VEC_LEN>((bfloat16 *)out);
  const int elem_iters = N / VEC_LEN;

  // Calculate the e^(x) function as 2^(log2e * x)
  aie::vector<bfloat16, VEC_LEN> input_bf16;
  aie::accum<accfloat, VEC_LEN> exp_in;
  aie::vector<bfloat16, VEC_LEN> exp_val;
  aie::vector<bfloat16, VEC_LEN> log2e_vec =
      aie::broadcast<bfloat16, VEC_LEN>(log2e);
  event0();
  for (int i = 0; i < elem_iters; i++)
  chess_prepare_for_pipelining     // compiler pragma
     chess_loop_range(16, )  
    {
    input_bf16 = *it_exp_in++;
    exp_in = aie::mul(input_bf16, log2e_vec);
    exp_val = aie::exp2<bfloat16>(exp_in.to_vector<float>()); // e^(x)
    *it_exp_out++ = exp_val;
  }
  event1();
}


#ifndef __chess__
// 1 / x with a bit-level first guess and two refinement steps, all in bf16.
// Chess's aie::inv uses these steps; Peano's aie::inv is the exact scalar
// reciprocal, which gives slightly different SiLU values and images.
static inline aie::vector<bfloat16, 32> approximate_inverse(aie::vector<bfloat16, 32> x) {
    const aie::vector<int16, 32> magic = aie::broadcast<int16, 32>(0x7eb5);
    const aie::vector<bfloat16, 32> scale = aie::broadcast<bfloat16, 32>((bfloat16)1.9395974f);
    aie::accum<accfloat, 32> offset, two;
    offset.from_vector(aie::broadcast<float, 32>(1.436142f));
    two.from_vector(aie::broadcast<float, 32>(2.0f));

    aie::vector<bfloat16, 32> y = aie::sub(magic, x.cast_to<int16>()).cast_to<bfloat16>();
    aie::accum<accfloat, 32> acc = aie::negmul(x, y);
    acc = aie::add(acc, offset);
    acc = aie::mul(acc.to_vector<bfloat16>(), y);
    y = aie::negmul(acc.to_vector<bfloat16>(), scale).to_vector<bfloat16>(); // -y
    acc = aie::mac(two, y, x);
    return aie::negmul(y, acc.to_vector<bfloat16>()).to_vector<bfloat16>();
}
#endif


template <typename T, int W>
static inline void div_aie(T *restrict in0, T *restrict in1,T *restrict out) {
    event0();
    const int vec_factor = 32;

    aie::vector<T, vec_factor> In0; // x
    aie::vector<T, vec_factor> In1; // e^(x) + 1
    aie::vector<T, vec_factor> Out; // 1 / (e^(x) + 1)
    aie::accum<accfloat, vec_factor> acc_out;
    const int F = W / vec_factor;
    for (int i = 0; i < F; i++)
        chess_prepare_for_pipelining chess_loop_range(6, ) { 
            In0 = aie::load_v<vec_factor>(in0); // x
            In1 = aie::load_v<vec_factor>(in1); // e^(x) 
            Out = aie::add(In1, (T)1); // e^(x) + 1
            event0();
#ifdef __chess__
            Out = aie::inv(Out);  // 1 / (e^(x) + 1)
#else
            Out = approximate_inverse(Out);
#endif
            event0();
            acc_out = aie::mul(In0, Out); // x / (e^(x) + 1)
            aie::store_v(out, acc_out.template to_vector<T>());
            in0 += vec_factor;
            in1 += vec_factor;
            out += vec_factor;
        }
    event1();
}

template <typename T, int M>
static inline void zero_vectorized(T *__restrict c) {
    constexpr int r = 256 / (sizeof(T) * 8); // one 256 bit store unit
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    const T *__restrict c_end = c + M;
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}


template <typename T_in, typename T_out, int M>
static inline void pass_vectorized(T_in *__restrict c_in, T_out *__restrict c_out) {
  constexpr int vec_factor = 32;
  
  for (int i = 0; i < M ; i += vec_factor) 
  chess_prepare_for_pipelining chess_loop_range(4, )
  {
    aie::vector<T_in, vec_factor> v = aie::load_v<vec_factor>(c_in);
    c_in += vec_factor;
    aie::accum<accfloat, vec_factor> acc;
    acc.from_vector(v);
    aie::store_v(c_out, acc.template to_vector<T_out>(0));
    c_out += vec_factor;
  }
}



template <typename T, int W>
static inline void add_vectorized(T *__restrict in0, T *__restrict in1, T *__restrict out) {
    event0();
    const int vec_factor = 32;

    aie::vector<T, vec_factor> In0; 
    aie::vector<T, vec_factor> In1; 
    aie::vector<T, vec_factor> Out; 
    const int F = W / vec_factor;
    for (int i = 0; i < F; i++)
        chess_prepare_for_pipelining chess_loop_range(2, ) { 
            In0 = aie::load_v<vec_factor>(in0); // x
            In1 = aie::load_v<vec_factor>(in1); // e^(x) 
            Out = aie::add(In0, In1); // e^(x) + 1
            aie::store_v(out, Out);
            in0 += vec_factor;
            in1 += vec_factor;
            out += vec_factor;
        }
    event1();
}


template <typename T_in, int M>
static inline void kernel_copy(int K, T_in *__restrict c_in, T_in *__restrict c_out) {
    constexpr int vec_factor = 32;
    for (int i = 0; i < K + 3072 ; i += vec_factor) 
     chess_prepare_for_pipelining chess_loop_range(4, )
     {
        event0();
        aie::vector<T_in, vec_factor> v1 = aie::load_v<vec_factor>(c_in); 
        c_in += vec_factor;
        aie::store_v(c_out, v1);
        c_out += vec_factor;     
        
    }
    
    event1();
}

template <typename T, typename T_out, typename T_acc, unsigned m, unsigned k, unsigned r>
void matvec_vectorized_bf16(T *__restrict a, T *__restrict b, T_out *__restrict c) {
    static_assert(m % r == 0 && k % 2 == 0);
    static_assert(std::is_same<T, bfloat16>::value || std::is_same<T, int8_t>::value);

  
    event0();
    T *__restrict a_ptr = a;
    T *__restrict b_ptr = b;
    T_out *__restrict c_ptr = c; // reset to the first row of C output on
    
    for (int row = 0; row < m; row += r)
     chess_prepare_for_pipelining chess_loop_range(1, )
    {
        aie::accum<T_acc, r> c_acc_in;
        c_acc_in.from_vector(aie::load_v<r>(c_ptr));

        a_ptr = a + 4 * row;
        b_ptr = b;
        for (int col = 0; col < k; col += 32) 
         chess_prepare_for_pipelining chess_loop_range(1, )
        {
            aie::vector<T, 32> b_vec = aie::load_v<32>(b_ptr);

            const aie::vector<T, 4 * r> a_vec_0 = aie::load_v<4 * r>(a_ptr);
            const aie::vector<T, 4 * r> a_vec_1 = aie::load_v<4 * r>(a_ptr + 4 * m);
            const aie::vector<T, 4 * r> a_vec_2 = aie::load_v<4 * r>(a_ptr + 8 * m);
            const aie::vector<T, 4 * r> a_vec_3 = aie::load_v<4 * r>(a_ptr + 12 * m);
            const aie::vector<T, 4 * r> a_vec_4 = aie::load_v<4 * r>(a_ptr + 16 * m);
            const aie::vector<T, 4 * r> a_vec_5 = aie::load_v<4 * r>(a_ptr + 20 * m);
            const aie::vector<T, 4 * r> a_vec_6 = aie::load_v<4 * r>(a_ptr + 24 * m);
            const aie::vector<T, 4 * r> a_vec_7 = aie::load_v<4 * r>(a_ptr + 28 * m);

            const aie::vector<T, 2 * r> a_vec_00 = aie::filter_even(a_vec_0, 2);
            const aie::vector<T, 2 * r> a_vec_01 = aie::filter_odd( a_vec_0, 2);
            const aie::vector<T, 2 * r> a_vec_10 = aie::filter_even(a_vec_1, 2);
            const aie::vector<T, 2 * r> a_vec_11 = aie::filter_odd( a_vec_1, 2);
            const aie::vector<T, 2 * r> a_vec_20 = aie::filter_even(a_vec_2, 2);
            const aie::vector<T, 2 * r> a_vec_21 = aie::filter_odd( a_vec_2, 2);
            const aie::vector<T, 2 * r> a_vec_30 = aie::filter_even(a_vec_3, 2);
            const aie::vector<T, 2 * r> a_vec_31 = aie::filter_odd( a_vec_3, 2);
            const aie::vector<T, 2 * r> a_vec_40 = aie::filter_even(a_vec_4, 2);
            const aie::vector<T, 2 * r> a_vec_41 = aie::filter_odd( a_vec_4, 2);
            const aie::vector<T, 2 * r> a_vec_50 = aie::filter_even(a_vec_5, 2);
            const aie::vector<T, 2 * r> a_vec_51 = aie::filter_odd( a_vec_5, 2);
            const aie::vector<T, 2 * r> a_vec_60 = aie::filter_even(a_vec_6, 2);
            const aie::vector<T, 2 * r> a_vec_61 = aie::filter_odd( a_vec_6, 2);
            const aie::vector<T, 2 * r> a_vec_70 = aie::filter_even(a_vec_7, 2);
            const aie::vector<T, 2 * r> a_vec_71 = aie::filter_odd( a_vec_7, 2);

            const aie::vector<T, r> a_vec_0_0 = aie::filter_even(a_vec_00, 1);
            const aie::vector<T, r> a_vec_0_1 = aie::filter_odd(a_vec_00, 1);
            const aie::vector<T, r> a_vec_1_0 = aie::filter_even(a_vec_01, 1);
            const aie::vector<T, r> a_vec_1_1 = aie::filter_odd(a_vec_01, 1);
            const aie::vector<T, r> a_vec_2_0 = aie::filter_even(a_vec_10, 1);
            const aie::vector<T, r> a_vec_2_1 = aie::filter_odd(a_vec_10, 1);
            const aie::vector<T, r> a_vec_3_0 = aie::filter_even(a_vec_11, 1);
            const aie::vector<T, r> a_vec_3_1 = aie::filter_odd(a_vec_11, 1);
            const aie::vector<T, r> a_vec_4_0 = aie::filter_even(a_vec_20, 1);
            const aie::vector<T, r> a_vec_4_1 = aie::filter_odd(a_vec_20, 1);
            const aie::vector<T, r> a_vec_5_0 = aie::filter_even(a_vec_21, 1);
            const aie::vector<T, r> a_vec_5_1 = aie::filter_odd(a_vec_21, 1);
            const aie::vector<T, r> a_vec_6_0 = aie::filter_even(a_vec_30, 1);
            const aie::vector<T, r> a_vec_6_1 = aie::filter_odd(a_vec_30, 1);
            const aie::vector<T, r> a_vec_7_0 = aie::filter_even(a_vec_31, 1);
            const aie::vector<T, r> a_vec_7_1 = aie::filter_odd(a_vec_31, 1);
            const aie::vector<T, r> a_vec_8_0 = aie::filter_even(a_vec_40, 1);
            const aie::vector<T, r> a_vec_8_1 = aie::filter_odd(a_vec_40, 1);
            const aie::vector<T, r> a_vec_9_0 = aie::filter_even(a_vec_41, 1);
            const aie::vector<T, r> a_vec_9_1 = aie::filter_odd(a_vec_41, 1);
            const aie::vector<T, r> a_vec_10_0 = aie::filter_even(a_vec_50, 1);
            const aie::vector<T, r> a_vec_10_1 = aie::filter_odd(a_vec_50, 1);  
            const aie::vector<T, r> a_vec_11_0 = aie::filter_even(a_vec_51, 1);
            const aie::vector<T, r> a_vec_11_1 = aie::filter_odd(a_vec_51, 1);
            const aie::vector<T, r> a_vec_12_0 = aie::filter_even(a_vec_60, 1);
            const aie::vector<T, r> a_vec_12_1 = aie::filter_odd(a_vec_60, 1);
            const aie::vector<T, r> a_vec_13_0 = aie::filter_even(a_vec_61, 1);
            const aie::vector<T, r> a_vec_13_1 = aie::filter_odd(a_vec_61, 1);  
            const aie::vector<T, r> a_vec_14_0 = aie::filter_even(a_vec_70, 1);
            const aie::vector<T, r> a_vec_14_1 = aie::filter_odd(a_vec_70, 1);
            const aie::vector<T, r> a_vec_15_0 = aie::filter_even(a_vec_71, 1);
            const aie::vector<T, r> a_vec_15_1 = aie::filter_odd(a_vec_71, 1);
      

            c_acc_in = aie::accumulate<r>(c_acc_in, b_vec, 0, 
                a_vec_0_0, a_vec_0_1, 
                a_vec_1_0, a_vec_1_1, 
                a_vec_2_0, a_vec_2_1, 
                a_vec_3_0, a_vec_3_1, 
                a_vec_4_0, a_vec_4_1, 
                a_vec_5_0, a_vec_5_1, 
                a_vec_6_0, a_vec_6_1, 
                a_vec_7_0, a_vec_7_1,
                a_vec_8_0, a_vec_8_1, 
                a_vec_9_0, a_vec_9_1, 
                a_vec_10_0, a_vec_10_1, 
                a_vec_11_0, a_vec_11_1, 
                a_vec_12_0, a_vec_12_1, 
                a_vec_13_0, a_vec_13_1, 
                a_vec_14_0, a_vec_14_1, 
                a_vec_15_0, a_vec_15_1
            );
            a_ptr += 32 * m; // Move to next 8 columns of A.
            b_ptr += 32;     // Move to next s (==8) rows of b.
        }
        aie::store_v(c_ptr, c_acc_in.template to_vector<T_out>());
        c_ptr += r;     // Move to next r rows of the same columns in A.
    }
    event1();
}

extern "C" {

#ifndef DIM_M_B16
#define DIM_M_B16 64
#endif

#ifndef DIM_K_B16
#define DIM_K_B16 64
#endif

void exp_bf16_1024(bfloat16 *a_in, bfloat16 *c_out) {
  exp_bf16_func<DIM_M_B16>(a_in, c_out);
}


void add_div_bf16(
        bfloat16 *restrict In0,
        bfloat16 *restrict In1,
        bfloat16 *restrict y
) {
  div_aie<bfloat16, DIM_M_B16>(In0, In1, y);
}
void zero_m_f32(
    float *restrict c
) {
    zero_vectorized<float, DIM_M_B16>(c);
}

void add_m_bf16(
    bfloat16 *restrict in0,
    bfloat16 *restrict in1,
    bfloat16 *restrict out,
    int32_t ith,
    int32_t K
) {
    bfloat16 *__restrict bias_ptr = in1 + ith * DIM_M_B16 + K;
    add_vectorized<bfloat16, DIM_M_B16>(in0, bias_ptr, out);
}

void pass_m_float(
    float *restrict c_in,
    bfloat16 *restrict c_out
) { 
    pass_vectorized<float, bfloat16, DIM_M_B16>(c_in, c_out);
}

void mv_all_bf16(
    bfloat16 *restrict a,
    bfloat16 *restrict b,
    float *restrict c_out,
    int32_t factor
) { 
    bfloat16 *__restrict b_ptr = b + factor * DIM_K_B16 ;
    matvec_vectorized_bf16<bfloat16, float, accfloat, DIM_M_B16, DIM_K_B16, 32>(a, b_ptr, c_out);

}

void kernel_copy_m_bf16(
    bfloat16 *restrict c_in,
    bfloat16 *restrict c_out,
    int32_t factor_K
) {
    kernel_copy<bfloat16, 4096>(factor_K, c_in, c_out);
}


} // extern "C"