/**
 * @file    reduction.cu
 * @brief   CUDA implementation of recursive parallel reduction.
 *
 * Implements:
 *   - Block-level reduction kernel (`reduceBlockKernel`).
 *   - Host-side recursive wrapper (`gpuReduceSum`).
 *
 * Algorithm overview:
 *   1. Each thread processes a strided subset of the input array.
 *   2. Intra-warp reduction with `warpReduceSum` for efficiency.
 *   3. Warp-level leaders write to shared memory.
 *   4. First warp performs a final reduction across warps in the block.
 *   5. Block sums are written to global memory.
 *   6. Host wrapper either:
 *        - Calls itself recursively if multiple block sums exist.
 *        - Copies final result to host if only one block remains.
 *
 * Performance notes:
 *   - Fixed block size of 256 threads (tuned for occupancy).
 *   - Grid size capped at 1024 for safety and portability.
 *   - Recursive reduction avoids atomics and scales to large arrays.
 */

#include "reduction.cuh"

// =============================================================================
// Block-level Reduction Kernel
// =============================================================================

/**
 * @brief Compute partial sum for one block of data.
 *
 * @tparam T         Data type (float or double).
 * @param data       Input array (device pointer).
 * @param blockSums  Output buffer for per-block sums.
 * @param n          Total number of elements.
 *
 * Each block:
 *   - Uses a strided loop to cover all elements assigned to it.
 *   - Reduces values within each warp using shuffle.
 *   - Stores warp-level sums into shared memory.
 *   - First warp performs final reduction and writes block result.
 */
template <typename T>
__global__ void reduceBlockKernel(const T* __restrict__ data,
                                  T* __restrict__ blockSums,
                                  size_t n) {
    T sum = 0;
    size_t idx    = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;

    // Strided loop: each thread accumulates multiple elements
    for (size_t i = idx; i < n; i += stride) {
        sum += data[i];
    }

    // Intra-warp reduction
    sum = warpReduceSum(sum);

    // Shared memory for warp leaders
    __shared__ T shared[32]; // supports up to 32 warps per block
    int lane   = threadIdx.x % warpSize;
    int warpId = threadIdx.x / warpSize;

    if (lane == 0) shared[warpId] = sum;
    __syncthreads();

    // Inter-warp reduction by first warp
    sum = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0;
    if (warpId == 0) {
        sum = warpReduceSum(sum);
    }

    // First thread in block writes final block sum
    if (threadIdx.x == 0) {
        blockSums[blockIdx.x] = sum;
    }
}

// =============================================================================
// Host-Side Recursive Reduction
// =============================================================================

/**
 * @brief Compute sum reduction over array elements on GPU.
 *
 * @tparam T        Data type (float or double).
 * @param d_data    Input device pointer (length n).
 * @param n         Number of elements to reduce.
 * @param stream    CUDA stream to execute in.
 * @return          Scalar sum (host-side).
 *
 * Implementation details:
 *   - Allocates buffer for block sums.
 *   - Launches reduction kernel with up to 1024 blocks.
 *   - If >1 block remains, calls itself recursively.
 *   - If 1 block, copies result to host.
 *   - Frees intermediate buffer before returning.
 */
template <typename T>
T gpuReduceSum(const T* d_data, size_t n, cudaStream_t stream) {
    if (n == 0) return 0;

    int blockSize = 256;
    int gridSize  = (n + blockSize - 1) / blockSize;
    if (gridSize > 1024) gridSize = 1024; // cap max blocks

    // Allocate device buffer for block sums
    T* d_blockSums;
    CUDA_CHECK(cudaMalloc(&d_blockSums, gridSize * sizeof(T)));

    // First pass: reduce into block sums
    reduceBlockKernel<T><<<gridSize, blockSize, 0, stream>>>(d_data, d_blockSums, n);
    CUDA_CHECK(cudaPeekAtLastError());

    // Recursive reduction or final copy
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

// Ensures compiled versions for float and double are emitted.
template float  gpuReduceSum<float>(const float*, size_t, cudaStream_t);
template double gpuReduceSum<double>(const double*, size_t, cudaStream_t);