/**
 * @file    knn_kernels.cu
 * @brief   Implementation of KNN CUDA helper kernels.
 *
 * Contains device kernels and host-side wrappers for:
 *   - Row-wise squared norm computation.
 *   - Adding norms to complete the Euclidean distance matrix.
 *
 * Memory layout assumptions:
 *   - X is stored row-major (sample-contiguous).
 *   - Distance matrix dist is [n_test × n_train], matching cuBLAS SGEMM output.
 */

#include "knn_kernels.cuh"
#include "cuda_utils.cuh"

// =============================================================================
// Kernel: compute squared norms
// =============================================================================

/**
 * @brief Row-wise squared norm computation kernel.
 *
 * - Each block processes one row of matrix X.
 * - Threads within the block cooperatively sum over features.
 * - Shared memory reduction aggregates results per row.
 *
 * @param X     Input matrix [n × d].
 * @param norms Output buffer [length = n].
 * @param n     Number of rows.
 * @param d     Number of features per row.
 */
__global__ void computeNormsKernel(const float* __restrict__ X,
                                   float* __restrict__ norms,
                                   size_t n, size_t d) {
    extern __shared__ float sdata[];

    int row = blockIdx.x;     // one row per block
    int tid = threadIdx.x;

    float sum = 0.0f;
    // Strided loop: each thread accumulates a chunk of features
    for (size_t j = tid; j < d; j += blockDim.x) {
        float val = X[row * d + j];
        sum += val * val;
    }

    // Shared-memory reduction
    sdata[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        norms[row] = sdata[0];
    }
}

// =============================================================================
// Kernel: add norms to distance matrix
// =============================================================================

/**
 * @brief Add squared norms to distance matrix.
 *
 * - For each pair (i, j), adds normX[i] + normY[j] to dist[i, j].
 *
 * @param dist    Distance matrix [n_test × n_train].
 * @param normX   Test norms [n_test].
 * @param normY   Train norms [n_train].
 * @param n_test  Number of test samples.
 * @param n_train Number of train samples.
 */
__global__ void addNormsKernel(float* __restrict__ dist,
                               const float* __restrict__ normX,
                               const float* __restrict__ normY,
                               size_t n_test, size_t n_train) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; // test index
    int j = blockIdx.y * blockDim.y + threadIdx.y; // train index

    if (i < n_test && j < n_train) {
        dist[j * n_test + i] += normX[i] + normY[j];
    }
}

// =============================================================================
// Host Wrappers
// =============================================================================

/**
 * @brief Compute row-wise squared norms of matrix X.
 *
 * One CUDA block is assigned per row.
 */
void gpuComputeNorms(const float* X, float* norms,
                     size_t n, size_t d, cudaStream_t stream) {
    int blockSize = 256;
    int gridSize  = n;  // one block per row
    size_t sharedMem = blockSize * sizeof(float);

    computeNormsKernel<<<gridSize, blockSize, sharedMem, stream>>>(X, norms, n, d);
    CUDA_CHECK(cudaPeekAtLastError());
}

/**
 * @brief Add norms to distance matrix.
 *
 * Launches a 2D grid where each thread updates one entry in the
 * [n_test × n_train] matrix.
 */
void gpuAddNorms(float* dist, const float* normX, const float* normY,
                 size_t n_test, size_t n_train, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((n_test  + block.x - 1) / block.x,
              (n_train + block.y - 1) / block.y);

    addNormsKernel<<<grid, block, 0, stream>>>(dist, normX, normY, n_test, n_train);
    CUDA_CHECK(cudaPeekAtLastError());
}