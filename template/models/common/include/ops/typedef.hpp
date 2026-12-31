#ifndef __TYPEDEF_H__
#define __TYPEDEF_H__
#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdfloat>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include "runtime/buffer.hpp"

typedef std::bfloat16_t dtype_in;
typedef std::bfloat16_t dtype_out;

// struct bo_mmdit_buffer_struct{
//     buffer<dtype_in> A_in;
//     std::array<buffer<dtype_in>, 2> B_in;
//     // buffer<dtype_out> C_out;
//     std::array<buffer<dtype_in>, 2> C_out;
//     buffer<dtype_in> A_in_1;
//     buffer<dtype_in> A_in_1_v;
//     std::array<buffer<dtype_in>, 3> B_in_1;
//     buffer<dtype_out> B_in_1_v;
//     std::array<buffer<dtype_in>, 3> C_out_1;
//     buffer<dtype_out> C_out_1_v;
//     buffer<dtype_in> A_in_2;
//     buffer<dtype_in> A_in_2_v;
//     std::array<buffer<dtype_in>, 3> B_in_2;
//     buffer<dtype_out> B_in_2_v;
//     std::array<buffer<dtype_in>, 3> C_out_2;
//     buffer<dtype_out> C_out_2_v;
//     ///////////////////////////////////////////////////////////////////////////
//     buffer<dtype_in> A_in_4;
//     buffer<dtype_in> B_in_4;
//     buffer<dtype_out> C_out_4;
//     buffer<dtype_in> A_in_5;
//     buffer<dtype_in> B_in_5;
//     buffer<dtype_out> C_out_5;
//     buffer<dtype_in> A_in_6;
//     buffer<dtype_in> B_in_6;
//     buffer<dtype_out> C_out_6;
//     buffer<dtype_in> A_in_8;
//     buffer<dtype_in> B_in_8;
//     buffer<dtype_out> C_out_8;
//     buffer<dtype_in> A_in_7;
//     buffer<dtype_in> B_in_7;
//     buffer<dtype_out> C_out_7;
//     buffer<dtype_in> A_in_9;
//     buffer<dtype_in> B_in_9;
//     buffer<dtype_out> C_out_9;
// };

#endif
