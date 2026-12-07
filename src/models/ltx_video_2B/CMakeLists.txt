cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "C++ compiler")
project(host_ltx_video_2B_wrapper LANGUAGES CXX)

set(MODEL_NAME "ltx_video_2B" CACHE STRING "Executable model output folder name")
include(../standalone_worker.cmake)
