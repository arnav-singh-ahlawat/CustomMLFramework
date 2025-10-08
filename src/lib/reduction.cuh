/**
 * @file    reduction.cuh
 * @brief   Device- and host-side primitives for parallel reduction.
 *
 * Provides:
 *   - `warpReduceSum`: warp-level reduction using shuffle intrinsics.
 *   - `reduceBlockKernel`: CUDA kernel for block-level partial sums.
 *   - `gpuReduceSum`: host-side wrapper for recursive global reduction.
 *
 * This module is a fundamental building block for higher-level algorithms
 * such as dot product, matrix operations, and ML kernels.
 *
 * Design notes:
 *   - Relies on warp shuffle (`__shfl_down_sync`) for fast intra-warp comms.
 *   - Block sums stored in global memory for multi-pass reduction.
 *   - Recursive host call ensures arbitrary input size support.
 */

#pragma once

#include <cstddef>
#include "cuda_utils.cuh"
#include <cuda_runtime.h>

// =============================================================================
// Warp-level Reduction
// =============================================================================

/**
 * @brief Perform warp-wide sum reduction using shuffle intrinsics.
 *
 * @tparam T   Value type (float or double).
 * @param val  Input value held by each thread.
 * @return     Reduced sum across all threads in the warp.
 *
 * Notes:
 * - Assumes warpSize = 32 (NVIDIA standard).
 * - Requires Volta+ or Kepler+ architectures with shuffle support.
 */
template <typename T>
__inline__ __device__ T warpReduceSum(T val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// =============================================================================
// Host-Side Wrapper (defined in .cu)
// =============================================================================

/**
 * @brief Compute sum reduction of device array elements.
 *
 * @tparam T       Value type (float or double).
 * @param d_data   Device pointer to input array.
 * @param n        Number of elements.
 * @param stream   CUDA stream to execute in (default = 0).
 * @return         Scalar sum result (host-side).
 *
 * Implementation:
 *   - Launches block-level kernel to produce partial sums.
 *   - Recursively reduces until only one block remains.
 *   - Copies final result back to host.
 */
template <typename T>
T gpuReduceSum(const T* d_data, size_t n, cudaStream_t stream = 0);