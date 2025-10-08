/**
 * @file    dot_product.cuh
 * @brief   Host API for GPU-accelerated dot product.
 *
 * Declares the templated host wrapper `gpuDotProduct` which computes the
 * dot product of two device arrays (`a` · `b`) using CUDA kernels.
 *
 * - The implementation is provided in `dot_product.cu`.
 * - Supports both `float` and `double` precision (explicitly instantiated).
 * - Uses a two-pass algorithm:
 *      1. Each block computes a partial sum in parallel.
 *      2. Block results are reduced with `gpuReduceSum` (from reduction.cuh).
 *
 * Usage example:
 * @code
 *     float result = gpuDotProduct<float>(d_vecA, d_vecB, N);
 * @endcode
 */

#pragma once

#include <cstddef>
#include <cuda_runtime.h>

/**
 * @brief Compute dot product of two vectors on the GPU.
 *
 * @tparam T       Data type (float or double supported).
 * @param d_a      Device pointer to first vector (length n).
 * @param d_b      Device pointer to second vector (length n).
 * @param n        Number of elements.
 * @param stream   CUDA stream to execute in (default = 0).
 * @return         Scalar dot product result (host-side value).
 *
 * Notes:
 * - Operates entirely on GPU memory (inputs must reside on device).
 * - Performs async kernel launches; final result copied back to host.
 * - If n == 0, returns 0 immediately.
 */
template <typename T>
T gpuDotProduct(const T* d_a, const T* d_b, size_t n, cudaStream_t stream = 0);