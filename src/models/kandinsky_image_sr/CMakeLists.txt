cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "C++ compiler")
project(host_kandinsky_image_sr_wrapper LANGUAGES CXX)

set(MODEL_NAME "kandinsky_image_sr" CACHE STRING "Executable model output folder name")
include(../standalone_worker.cmake)
