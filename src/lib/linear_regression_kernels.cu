/**
 * @file    linear_regression_kernels.cu
 * @brief   Implementation of CUDA kernels for Linear Regression.
 *
 * Implements GPU primitives required by LinearRegression:
 *   - Predict (matrix-vector multiply)
 *   - Residuals computation
 *   - Transpose (optimized with shared memory)
 *
 * These are used in LinearRegression::fit() to compute predictions,
 * gradients, and update weights.
 */

#include "linear_regression_kernels.cuh"
#include "cuda_utils.cuh"
#include <cuda_runtime.h>

// =============================================================================
// Kernel: Predict (ŷ = X · w)
// =============================================================================

/**
 * @brief Matrix-vector multiply kernel (predict step).
 *
 * - Each block handles multiple rows of X.
 * - Weights vector w is loaded into shared memory for reuse.
 * - Each thread computes one prediction ŷ[row].
 *
 * @param X         Feature matrix [n_samples × n_features].
 * @param w         Weight vector [n_features].
 * @param y_hat     Output predictions [n_samples].
 * @param n_samples Number of rows.
 * @param n_features Number of columns.
 */
__global__ void predictKernel(const float* __restrict__ X,
                              const float* __restrict__ w,
                              float* __restrict__ y_hat,
                              size_t n_samples, size_t n_features) {
    extern __shared__ float w_sh[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    // Load weights into shared memory
    for (int j = threadIdx.x; j < n_features; j += blockDim.x) {
        w_sh[j] = w[j];
    }
    __syncthreads();

    // Compute dot product for this row
    if (row < n_samples) {
        float sum = 0.0f;
        const float* x_row = X + row * n_features;
        for (size_t j = 0; j < n_features; j++) {
            sum += x_row[j] * w_sh[j];
        }
        y_hat[row] = sum;
    }
}

// =============================================================================
// Kernel: Residuals (r = ŷ - y)
// =============================================================================

/**
 * @brief Elementwise residuals computation kernel.
 *
 * @param y_hat Predictions [n].
 * @param y     Ground-truth [n].
 * @param r     Residuals buffer [n].
 * @param n     Number of elements.
 */
__global__ void residualsKernel(const float* __restrict__ y_hat,
                                const float* __restrict__ y,
                                float* __restrict__ r,
                                size_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        r[i] = y_hat[i] - y[i];
    }
}

// =============================================================================
// Kernel: Matrix transpose
// =============================================================================

/**
 * @brief Shared-memory tiled transpose kernel.
 *
 * - Uses 16x16 tiles with padding (+1) to avoid shared memory bank conflicts.
 * - Reads from A[row, col], writes to B[col, row].
 *
 * @param A    Input matrix [rows × cols].
 * @param B    Output matrix [cols × rows].
 * @param rows Number of rows in A.
 * @param cols Number of columns in A.
 */
__global__ void transposeKernel(const float* __restrict__ A,
                                float* __restrict__ B,
                                size_t rows, size_t cols) {
    __shared__ float tile[16][16 + 1]; // padded to prevent bank conflicts

    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;

    // Load tile
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = A[y * cols + x];
    }
    __syncthreads();

    // Write transposed tile
    x = blockIdx.y * 16 + threadIdx.x;
    y = blockIdx.x * 16 + threadIdx.y;

    if (x < rows && y < cols) {
        B[y * rows + x] = tile[threadIdx.x][threadIdx.y];
    }
}

// =============================================================================
// Host Wrappers
// =============================================================================

void gpuPredict(const float* d_X, const float* d_w, float* d_y_hat,
                size_t n_samples, size_t n_features, cudaStream_t stream) {
    int blockSize = 256;
    int gridSize = (n_samples + blockSize - 1) / blockSize;
    size_t sharedMemSize = n_features * sizeof(float);

    predictKernel<<<gridSize, blockSize, sharedMemSize, stream>>>(
        d_X, d_w, d_y_hat, n_samples, n_features);
    CUDA_CHECK(cudaPeekAtLastError());
}

void gpuResiduals(const float* d_y_hat, const float* d_y, float* d_r,
                  size_t n, cudaStream_t stream) {
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;

    residualsKernel<<<gridSize, blockSize, 0, stream>>>(d_y_hat, d_y, d_r, n);
    CUDA_CHECK(cudaPeekAtLastError());
}

void gpuTranspose(const float* d_A, float* d_B, size_t rows, size_t cols,
                  cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);

    transposeKernel<<<grid, block, 0, stream>>>(d_A, d_B, rows, cols);
    CUDA_CHECK(cudaPeekAtLastError());
}