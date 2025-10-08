/**
 * @file    linear_regression_kernels.cuh
 * @brief   CUDA kernels for Linear Regression operations (declarations).
 *
 * Provides GPU functions for:
 *   - Prediction: compute ŷ = X · w
 *   - Residuals: compute r = ŷ - y
 *   - Matrix transpose (optimized with shared memory tiling)
 *
 * These kernels are designed for dense data (row-major) and are
 * invoked from LinearRegression::fit and LinearRegression::predict.
 */

#pragma once
#include <cstddef>
#include <cuda_runtime.h>

/**
 * @brief Compute predictions ŷ = X · w.
 *
 * @param d_X        Device pointer to feature matrix [n_samples × n_features].
 * @param d_w        Device pointer to weight vector [n_features].
 * @param d_y_hat    Device output buffer [n_samples].
 * @param n_samples  Number of samples.
 * @param n_features Number of features.
 * @param stream     CUDA stream (default 0).
 */
void gpuPredict(const float* d_X, const float* d_w, float* d_y_hat,
                size_t n_samples, size_t n_features, cudaStream_t stream = 0);

/**
 * @brief Compute residuals r = ŷ - y.
 *
 * @param d_y_hat Predicted values [n].
 * @param d_y     Ground-truth values [n].
 * @param d_r     Residuals buffer [n].
 * @param n       Number of samples.
 * @param stream  CUDA stream (default 0).
 */
void gpuResiduals(const float* d_y_hat, const float* d_y, float* d_r, size_t n,
                  cudaStream_t stream = 0);

/**
 * @brief Transpose a matrix (optimized with shared memory tiling).
 *
 * @param d_X        Input matrix [n_samples × n_features].
 * @param d_XT       Output matrix [n_features × n_samples].
 * @param n_samples  Number of rows.
 * @param n_features Number of columns.
 * @param stream     CUDA stream (default 0).
 */
void gpuTranspose(const float* d_X, float* d_XT, size_t n_samples, size_t n_features,
                  cudaStream_t stream = 0);