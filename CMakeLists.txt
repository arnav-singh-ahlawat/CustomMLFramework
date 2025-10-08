# =============================================================================
# @file    CMakeLists.txt
# @brief   Top-level build configuration for CustomMLFramework
#
# CustomMLFramework is a lightweight CUDA-based machine learning framework.
# It provides GPU-accelerated implementations of key algorithms such as:
#   - k-Nearest Neighbors (kNN)
#   - Linear Regression
#   - Core primitives (dot product, reduction, memory management)
#
# The framework is written in modern C++17 with CUDA17 kernels and exposes
# a Python API via PyBind11. It also includes a suite of unit tests for
# correctness verification.
#
# Key Features:
#   - C++17 / CUDA17 standard enforced
#   - Separable compilation for device code (enables linking kernels)
#   - cuBLAS integration for BLAS-level linear algebra
#   - Python bindings (pybind11) for high-level API
#   - Unit testing via CTest
# =============================================================================

cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(CustomMLFramework LANGUAGES CXX CUDA)

# -----------------------------
# Language & Compiler Settings
# -----------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# Allow separate compilation of device code, required for non-trivial CUDA projects.
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Compile all code as position-independent (PIC) so it can be linked into shared libs.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------
# External Dependencies
# -----------------------------
find_package(CUDAToolkit REQUIRED)               # CUDA runtime + headers
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)                  # Python binding generator

# -----------------------------
# Source & Header Files
# -----------------------------
# GPU kernels and implementation units.
set(LIB_SRC
        src/lib/memory.cu
        src/lib/reduction.cu
        src/lib/dot_product.cu
        src/lib/linear_regression.cu
        src/lib/linear_regression_kernels.cu
        src/lib/knn.cu
        src/lib/knn_kernels.cu
        src/lib/kernels.cu
)

# Public headers defining the framework interface.
set(HEADERS
        src/lib/memory.cuh
        src/lib/reduction.cuh
        src/lib/dot_product.cuh
        src/lib/linear_regression.cuh
        src/lib/linear_regression_kernels.cuh
        src/lib/knn.cuh
        src/lib/knn_kernels.cuh
        src/lib/kernels.cuh
        src/lib/cuda_utils.cuh
)

# -----------------------------
# Library Target
# -----------------------------
# Build the framework as a static library.
add_library(CustomMLFramework STATIC ${LIB_SRC} ${HEADERS})

target_include_directories(CustomMLFramework
        PUBLIC
        src/lib
        ${CUDAToolkit_INCLUDE_DIRS}
)

# Link against CUDA runtime and cuBLAS (for GEMM operations).
target_link_libraries(CustomMLFramework
        PUBLIC
        CUDA::cudart
        CUDA::cublas
)

# CUDA compile options: enable extended lambdas (useful for device functors).
target_compile_options(CustomMLFramework PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
)

# Ensure the library remains position-independent.
set_target_properties(CustomMLFramework PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Optional CUDA compiler flags:
#   --use_fast_math : trade some precision for performance
#   -lineinfo       : include source line info in device code (debugging/profiling)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -lineinfo")

# -----------------------------
# Unit Tests
# -----------------------------
# Build small test executables for each component, then register them with CTest.
enable_testing()

add_executable(test_memory tests/test_memory.cpp)
target_link_libraries(test_memory PRIVATE CustomMLFramework)
add_test(NAME test_memory COMMAND test_memory)

add_executable(test_reduction tests/test_reduction.cpp)
target_link_libraries(test_reduction PRIVATE CustomMLFramework)
add_test(NAME test_reduction COMMAND test_reduction)

add_executable(test_dot_product tests/test_dot_product.cpp)
target_link_libraries(test_dot_product PRIVATE CustomMLFramework)
add_test(NAME test_dot_product COMMAND test_dot_product)

add_executable(test_linear_regression tests/test_linear_regression.cpp)
target_link_libraries(test_linear_regression PRIVATE CustomMLFramework)
add_test(NAME test_linear_regression COMMAND test_linear_regression)

add_executable(test_knn tests/test_knn.cpp)
target_link_libraries(test_knn PRIVATE CustomMLFramework)
add_test(NAME test_knn COMMAND test_knn)

# -----------------------------
# Python Bindings
# -----------------------------
# Build a Python extension module named `customml_bindings` using PyBind11.
pybind11_add_module(customml_bindings src/bindings/bindings.cpp)

target_link_libraries(customml_bindings
        PRIVATE
        CustomMLFramework
        CUDA::cudart
        CUDA::cublas
)

# Configure output so the Python extension is placed under build/python/.
set_target_properties(customml_bindings PROPERTIES
        OUTPUT_NAME "customml_bindings"
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python
)

# Optionally install Python bindings directly into active site-packages.
install(TARGETS customml_bindings
        LIBRARY DESTINATION ${Python3_SITEARCH}
)