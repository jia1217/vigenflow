cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "C++ compiler")
project(host_wan2_2_5B_wrapper LANGUAGES CXX)

set(MODEL_NAME "wan2_2_5B" CACHE STRING "Executable model output folder name")
include(../standalone_worker.cmake)
