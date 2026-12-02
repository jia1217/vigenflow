cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "C++ compiler")
project(host_flux3_image_klein_edit_wrapper LANGUAGES CXX)

set(MODEL_NAME "flux3_image_klein_edit" CACHE STRING "Executable model output folder name")
include(../standalone_worker.cmake)
