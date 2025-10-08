/**
 * @file    dot_product.cu
 * @brief   CUDA implementation of parallel dot product.
 *
 * This module provides:
 *   - A templated CUDA kernel (`dotProductKernel`) to compute partial sums.
 *   - A host wrapper (`gpuDotProduct`) that orchestrates kernel launches
 *     and reduction of block-level sums.
 *
 * Algorithm overview:
 *   1. Each thread processes multiple elements in a strided loop.
 *   2. Intra-warp reduction with `warpReduceSum` (from reduction.cuh).
 *   3. Warp-level results are written to shared memory.
 *   4. A final warp reduces across all warps in the block.
 *   5. Block sums are written to global memory.
 *   6. The host wrapper reduces block sums to produce the final scalar.
 *
 * Design choices:
 *   - Block size fixed at 256 threads for a balance of occupancy & efficiency.
 *   - Grid size capped at 1024 for safety and portability.
 *   - Uses shared memory to reduce intra-block results efficiently.
 */

#include "dot_product.cuh"
#include "cuda_utils.cuh"
#include "reduction.cuh"   // Provides warpReduceSum and gpuReduceSum
#include <cuda_runtime.h>

// =============================================================================
// Kernel: Block-level dot product
// =============================================================================

/**
 * @brief CUDA kernel to compute block-level dot product partial sums.
 *
 * @tparam T        Data type (float or double).
 * @param a         Input vector A (device pointer).
 * @param b         Input vector B (device pointer).
 * @param blockSums Output array of partial sums (size = gridDim.x).
 * @param n         Total number of elements.
 *
 * Each thread processes a strided subset of elements, accumulates its sum,
 * then participates in intra-warp and inter-warp reductions to produce
 * one partial sum per block.
 */
template <typename T>
__global__ void dotProductKernel(const T* __restrict__ a,
                                 const T* __restrict__ b,
                                 T* __restrict__ blockSums,
                                 size_t n) {
    T sum = 0;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;

    // Strided loop to cover all elements
    for (size_t i = idx; i < n; i += stride) {
        sum += a[i] * b[i];
    }

    // Intra-warp reduction (warp-level)
    sum = warpReduceSum(sum);

    // Shared memory for collecting warp results
    __shared__ T shared[32]; // Maximum 32 warps per block
    int lane   = threadIdx.x % warpSize;
    int warpId = threadIdx.x / warpSize;

    if (lane == 0) shared[warpId] = sum;
    __syncthreads();

    // Inter-warp reduction: only first warp participates
    sum = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0;
    if (warpId == 0) sum = warpReduceSum(sum);

    // First thread in block writes block sum
    if (threadIdx.x == 0) {
        blockSums[blockIdx.x] = sum;
    }
}

// =============================================================================
// Host Wrapper
// =============================================================================

/**
 * @brief Compute dot product on the GPU, with reduction of block sums.
 *
 * @tparam T        Data type (float or double).
 * @param d_a       Device pointer to vector A.
 * @param d_b       Device pointer to vector B.
 * @param n         Number of elements.
 * @param stream    CUDA stream to execute in.
 * @return          Scalar dot product result (host-side).
 *
 * Implementation details:
 *   - Launches dotProductKernel with up to 1024 blocks.
 *   - Allocates temporary device buffer for block partial sums.
 *   - Uses gpuReduceSum for final reduction if >1 block.
 *   - Synchronizes stream before returning result to host.
 */
template <typename T>
T gpuDotProduct(const T* d_a, const T* d_b, size_t n, cudaStream_t stream) {
    if (n == 0) return 0;

    int blockSize = 256;
    int gridSize  = (n + blockSize - 1) / blockSize;
    if (gridSize > 1024) gridSize = 1024; // safety cap

    // Allocate space for block partial sums
    T* d_blockSums;
    CUDA_CHECK(cudaMalloc(&d_blockSums, gridSize * sizeof(T)));

    // First pass: compute block sums
    dotProductKernel<T><<<gridSize, blockSize, 0, stream>>>(d_a, d_b, d_blockSums, n);
    CUDA_CHECK(cudaPeekAtLastError());

    // Second pass: reduce block sums
    T result;
    if (gridSize > 1) {
        result = gpuReduceSum(d_blockSums, gridSize, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(&result, d_blockSums,
                                   sizeof(T), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    cudaFree(d_blockSums);
    return result;
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

// Generate compiled versions for float and double precision
template float  gpuDotProduct<float>(const float*,  const float*,  size_t, cudaStream_t);
template double gpuDotProduct<double>(const double*, const double*, size_t, cudaStream_t);