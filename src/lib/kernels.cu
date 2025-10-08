/**
 * @file    kernels.cu
 * @brief   Implementation of general-purpose CUDA kernels.
 *
 * Defines device kernels and host-side wrappers for simple utility
 * operations. These can serve both as educational examples and as
 * foundational building blocks for more complex ML computations.
 *
 * Currently implemented:
 *   - Elementwise increment kernel.
 */

#include "kernels.cuh"
#include "cuda_utils.cuh"

// =============================================================================
// Device Kernel
// =============================================================================

/**
 * @brief Increment kernel.
 *
 * Each thread processes one element (if within bounds).
 *
 * @param data Device array [length = n].
 * @param n    Total number of elements.
 */
__global__ void incrementKernel(float* __restrict__ data, size_t n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        data[idx] += 1.0f;
    }
}

// =============================================================================
// Host Launcher
// =============================================================================

/**
 * @brief Host wrapper for incrementKernel.
 *
 * - Computes grid/block configuration.
 * - Launches the kernel on the given stream.
 * - Performs error checking (CUDA_CHECK).
 *
 * @param data   Device pointer to array.
 * @param n      Number of elements.
 * @param stream CUDA stream.
 */
void launchIncrement(float* data, size_t n, cudaStream_t stream) {
    if (n == 0) return;

    int blockSize = 256;
    int gridSize  = (n + blockSize - 1) / blockSize;

    incrementKernel<<<gridSize, blockSize, 0, stream>>>(data, n);
    CUDA_CHECK(cudaPeekAtLastError());
}