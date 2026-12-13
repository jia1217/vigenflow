cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "C++ compiler")
project(host_minimax_h3_wrapper LANGUAGES CXX)

set(MODEL_NAME "minimax_h3" CACHE STRING "Executable model output folder name")
include(../standalone_worker.cmake)
