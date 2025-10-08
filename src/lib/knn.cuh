/**
 * @file    knn.cuh
 * @brief   GPU-accelerated K-Nearest Neighbors classifier.
 *
 * Provides a host-side class `KNNClassifier` that uses CUDA, cuBLAS, and
 * Thrust to implement the KNN algorithm for classification.
 *
 * Features:
 *   - Stores training dataset in GPU memory.
 *   - Computes pairwise distances efficiently using cuBLAS (matrix multiply).
 *   - Adds L2 norms on GPU via custom kernels.
 *   - Performs Top-K nearest neighbor search and majority voting.
 *   - Hybrid CPU/GPU approach:
 *       * Distance computation on GPU.
 *       * Top-K selection and voting on CPU (for simplicity).
 *
 * Example usage:
 * @code
 *     KNNClassifier knn(5);
 *     knn.fit(X_train, y_train);
 *     auto preds = knn.predict(X_test);
 * @endcode
 */

#pragma once

#include "memory.cuh"
#include <vector>

/**
 * @class KNNClassifier
 * @brief K-Nearest Neighbors classifier with GPU-accelerated distance computation.
 *
 * Design notes:
 *   - Training data is stored as a flattened row-major matrix in device memory.
 *   - Prediction computes all pairwise distances between test and training samples.
 *   - Uses cuBLAS SGEMM to compute the -2 * X_test · X_train^T term.
 *   - Adds squared norms of rows to complete Euclidean distance formula.
 */
class KNNClassifier {
public:
    /**
     * @brief Construct classifier with K.
     *
     * @param k Number of nearest neighbors to consider.
     */
    KNNClassifier(int k);

    /**
     * @brief Store training data on GPU.
     *
     * @param X_train Training features (host, n_train × n_features).
     * @param y_train Training labels (host, length = n_train).
     *
     * Copies X_train into a flattened device buffer; keeps labels in host memory.
     */
    void fit(const std::vector<std::vector<float>>& X_train,
             const std::vector<int>& y_train);

    /**
     * @brief Predict labels for test dataset.
     *
     * @param X_test Test features (host, n_test × n_features).
     * @return Predicted labels (host vector, length = n_test).
     *
     * For each test sample:
     *   1. Compute squared Euclidean distance to all training samples.
     *   2. Select K nearest neighbors.
     *   3. Perform majority vote to assign label.
     */
    std::vector<int> predict(const std::vector<std::vector<float>>& X_test);

private:
    int k;                       ///< Number of nearest neighbors.
    size_t n_train, n_features;  ///< Dataset dimensions.
    GpuBuffer<float> d_X_train;  ///< Training data in device memory.
    std::vector<int> h_y_train;  ///< Training labels in host memory.
};