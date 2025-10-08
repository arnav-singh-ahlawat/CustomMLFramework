/**
 * @file    linear_regression.cu
 * @brief   CUDA implementation of linear regression training & inference.
 *
 * Implements:
 *   - Kernels for gradient computation and weight updates.
 *   - Host-side `fit` and `predict` methods of LinearRegression class.
 *
 * Algorithm (Batch Gradient Descent):
 *   1. Flatten host input X into row-major format and copy to device.
 *   2. Initialize weights on GPU to zero.
 *   3. For each epoch:
 *        a. Compute predictions: y_hat = X · w
 *        b. Compute residuals: r = y_hat - y
 *        c. Compute gradient: grad = (1/n) * X^T · r
 *        d. Update weights: w = w - lr * grad
 *   4. Copy final weights back to host.
 *
 * Inference:
 *   - Uses GPU to compute y_hat = X · w.
 *   - Copies results back to host for return.
 */

#include "linear_regression.cuh"
#include "linear_regression_kernels.cuh"
#include "dot_product.cuh"
#include "reduction.cuh"
#include "cuda_utils.cuh"
#include <cassert>
#include <iostream>

// =============================================================================
// Constructor
// =============================================================================

LinearRegression::LinearRegression(float lr, int epochs)
    : learningRate(lr), numEpochs(epochs) {}

// =============================================================================
// Gradient Kernel: grad = (1/n) * X^T * r
// =============================================================================

/**
 * @brief CUDA kernel to compute gradient of loss wrt weights.
 *
 * @param X          Input feature matrix (row-major, n_samples × n_features).
 * @param r          Residuals vector (y_hat - y).
 * @param grad       Output gradient vector (length n_features).
 * @param n_samples  Number of training samples.
 * @param n_features Number of features per sample.
 *
 * Each thread computes gradient component for one feature j:
 *   grad[j] = (1/n) * Σ_i (X[i,j] * r[i])
 */
__global__ void computeGradientKernel(const float* __restrict__ X,
                                      const float* __restrict__ r,
                                      float* __restrict__ grad,
                                      size_t n_samples, size_t n_features) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_features) {
        float sum = 0.0f;
        for (size_t i = 0; i < n_samples; i++) {
            sum += X[i * n_features + j] * r[i];
        }
        grad[j] = sum / n_samples;
    }
}

// =============================================================================
// Weight Update Kernel
// =============================================================================

/**
 * @brief CUDA kernel to update weights in-place.
 *
 * @param w          Weight vector (length n_features).
 * @param grad       Gradient vector (length n_features).
 * @param lr         Learning rate.
 * @param n_features Number of features.
 *
 * Update rule (per feature j):
 *   w[j] ← w[j] - lr * grad[j]
 */
__global__ void updateWeightsKernel(float* __restrict__ w,
                                    const float* __restrict__ grad,
                                    float lr, size_t n_features) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_features) {
        w[j] -= lr * grad[j];
    }
}

// =============================================================================
// Fit Method (Training)
// =============================================================================

/**
 * @brief Fit linear regression model using batch gradient descent.
 *
 * @param X Feature matrix (host, row-major).
 * @param y Target labels (host).
 *
 * Flow:
 *   - Flatten host-side X.
 *   - Copy X and y to device.
 *   - Initialize weights to zero.
 *   - Run training loop for numEpochs iterations.
 *   - Copy final weights back to host.
 */
void LinearRegression::fit(const std::vector<std::vector<float>>& X,
                           const std::vector<float>& y) {
    size_t n_samples  = X.size();
    size_t n_features = X[0].size();
    assert(y.size() == n_samples);

    // Initialize host-side weight storage
    weights.assign(n_features, 0.0f);

    // Flatten X into row-major array
    std::vector<float> X_flat(n_samples * n_features);
    for (size_t i = 0; i < n_samples; i++) {
        for (size_t j = 0; j < n_features; j++) {
            X_flat[i * n_features + j] = X[i][j];
        }
    }

    // Allocate device buffers
    GpuBuffer<float> d_X(n_samples * n_features);
    GpuBuffer<float> d_y(n_samples);
    GpuBuffer<float> d_w(n_features);
    GpuBuffer<float> d_y_hat(n_samples);
    GpuBuffer<float> d_r(n_samples);
    GpuBuffer<float> d_grad(n_features);

    d_X.copyFromHost(X_flat.data(), n_samples * n_features);
    d_y.copyFromHost(y.data(), n_samples);
    d_w.memset(0); // initialize weights to zero

    // Training loop
    for (int epoch = 0; epoch < numEpochs; epoch++) {
        // 1. Predictions
        gpuPredict(d_X.data(), d_w.data(), d_y_hat.data(), n_samples, n_features);

        // 2. Residuals
        gpuResiduals(d_y_hat.data(), d_y.data(), d_r.data(), n_samples);

        // 3. Gradient
        {
            int blockSize = 256;
            int gridSize  = (n_features + blockSize - 1) / blockSize;
            computeGradientKernel<<<gridSize, blockSize>>>(
                d_X.data(), d_r.data(), d_grad.data(), n_samples, n_features);
            CUDA_CHECK(cudaPeekAtLastError());
        }

        // 4. Update weights
        {
            int blockSize = 256;
            int gridSize  = (n_features + blockSize - 1) / blockSize;
            updateWeightsKernel<<<gridSize, blockSize>>>(
                d_w.data(), d_grad.data(), learningRate, n_features);
            CUDA_CHECK(cudaPeekAtLastError());
        }
    }

    // Copy final weights back to host
    d_w.copyToHost(weights.data(), n_features);
}

// =============================================================================
// Predict Method (Inference)
// =============================================================================

/**
 * @brief Generate predictions for new samples using trained weights.
 *
 * @param X Input features (host, row-major).
 * @return  Predicted values (host vector).
 *
 * Flow:
 *   - Flatten host X.
 *   - Copy X and weights to device.
 *   - Launch prediction kernel (gpuPredict).
 *   - Copy predictions back to host.
 */
std::vector<float> LinearRegression::predict(const std::vector<std::vector<float>>& X) {
    size_t n_samples  = X.size();
    size_t n_features = X[0].size();
    assert(weights.size() == n_features);

    // Flatten X into row-major
    std::vector<float> X_flat(n_samples * n_features);
    for (size_t i = 0; i < n_samples; i++) {
        for (size_t j = 0; j < n_features; j++) {
            X_flat[i * n_features + j] = X[i][j];
        }
    }

    // Allocate device buffers
    GpuBuffer<float> d_X(n_samples * n_features);
    GpuBuffer<float> d_w(n_features);
    GpuBuffer<float> d_y_hat(n_samples);

    d_X.copyFromHost(X_flat.data(), n_samples * n_features);
    d_w.copyFromHost(weights.data(), n_features);

    // Predict on GPU
    gpuPredict(d_X.data(), d_w.data(), d_y_hat.data(), n_samples, n_features);

    // Copy back predictions
    std::vector<float> preds(n_samples);
    d_y_hat.copyToHost(preds.data(), n_samples);
    return preds;
}