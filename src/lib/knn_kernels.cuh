/**
 * @file    knn_kernels.cuh
 * @brief   CUDA kernels and host wrappers for KNN helper operations.
 *
 * Provides GPU functions for:
 *   - Computing squared L2 norms of matrix rows (for Euclidean distance).
 *   - Adding precomputed norms to a pairwise distance matrix.
 *
 * These helpers are used inside the KNN classifier to efficiently
 * construct the squared Euclidean distance matrix:
 *
 *   d(u, v)^2 = ||u||^2 + ||v||^2 - 2 * (u · v)
 *
 * where the dot product term is computed separately using cuBLAS SGEMM.
 */

#pragma once
#include <cstddef>
#include <cuda_runtime.h>

/**
 * @brief Compute squared norms of rows of matrix X.
 *
 * Each row is treated as one vector (length d).
 *
 * @param X     Device pointer to row-major matrix [n × d].
 * @param norms Device output buffer [length = n].
 * @param n     Number of rows (samples).
 * @param d     Number of features (columns).
 * @param stream CUDA stream (default 0).
 */
void gpuComputeNorms(const float* X, float* norms,
                     size_t n, size_t d, cudaStream_t stream = 0);

/**
 * @brief Add row and column norms to pairwise distance matrix.
 *
 * Used to complete Euclidean distance formula after -2 * X_test · X_train^T.
 *
 * @param dist    Device buffer [n_test × n_train], column-major as cuBLAS writes.
 * @param normX   Norms of test samples [length = n_test].
 * @param normY   Norms of train samples [length = n_train].
 * @param n_test  Number of test samples.
 * @param n_train Number of train samples.
 * @param stream  CUDA stream (default 0).
 */
void gpuAddNorms(float* dist, const float* normX, const float* normY,
                 size_t n_test, size_t n_train, cudaStream_t stream = 0);