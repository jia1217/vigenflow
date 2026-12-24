cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "C++ compiler")
project(host_ming_image_0_2_wrapper LANGUAGES CXX)

set(MODEL_NAME "ming_image_0_2" CACHE STRING "Executable model output folder name")
include(../standalone_worker.cmake)
