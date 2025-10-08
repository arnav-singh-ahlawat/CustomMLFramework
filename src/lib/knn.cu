/**
 * @file    knn.cu
 * @brief   CUDA/cuBLAS/Thrust implementation of KNN classifier.
 *
 * Implements:
 *   - `fit`: copy training data into device buffer.
 *   - `predict`: compute pairwise distances, select K neighbors, majority vote.
 *
 * Algorithm (Euclidean distance KNN):
 *   Distance formula between vectors u and v:
 *     d(u, v)^2 = ||u||^2 + ||v||^2 - 2 * (u · v)
 *
 * Steps during prediction:
 *   1. Copy test data to GPU.
 *   2. Compute norms of test and train vectors on GPU.
 *   3. Use cuBLAS SGEMM to compute -2 * X_test · X_train^T.
 *   4. Add norms (gpuAddNorms) to finalize squared distance matrix.
 *   5. For each test sample:
 *        a. Extract distance row.
 *        b. Sort training samples by distance (Thrust).
 *        c. Copy top-K indices back to host.
 *        d. Perform majority voting on host.
 */

#include "knn.cuh"
#include "knn_kernels.cuh"
#include "cuda_utils.cuh"
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <unordered_map>
#include <iostream>

// =============================================================================
// Constructor
// =============================================================================

KNNClassifier::KNNClassifier(int k) : k(k), n_train(0), n_features(0) {}

// =============================================================================
// Fit Method
// =============================================================================

/**
 * @brief Copy training data to device and store labels on host.
 *
 * @param X_train Training features (host).
 * @param y_train Training labels (host).
 *
 * Training data is flattened into row-major format and copied to d_X_train.
 * Labels remain in host memory for use during majority voting.
 */
void KNNClassifier::fit(const std::vector<std::vector<float>>& X_train,
                        const std::vector<int>& y_train) {
    n_train    = X_train.size();
    n_features = X_train[0].size();
    h_y_train  = y_train;

    // Flatten host training matrix
    std::vector<float> flat_train(n_train * n_features);
    for (size_t i = 0; i < n_train; i++)
        for (size_t j = 0; j < n_features; j++)
            flat_train[i * n_features + j] = X_train[i][j];

    // Allocate and copy to device
    d_X_train.allocate(n_train * n_features);
    d_X_train.copyFromHost(flat_train.data(), flat_train.size());
}

// =============================================================================
// Predict Method
// =============================================================================

/**
 * @brief Predict labels for test set using KNN.
 *
 * @param X_test Test features (host).
 * @return       Predicted labels (host).
 *
 * Flow:
 *   - Flatten and copy test set to GPU.
 *   - Compute norms for train/test sets.
 *   - Compute pairwise distances with cuBLAS + gpuAddNorms.
 *   - For each test sample:
 *        • Extract distances.
 *        • Sort to find K nearest neighbors.
 *        • Copy top-K indices to host.
 *        • Majority vote using host-side labels.
 */
std::vector<int> KNNClassifier::predict(const std::vector<std::vector<float>>& X_test) {
    size_t n_test = X_test.size();

    // Flatten test data
    std::vector<float> flat_test(n_test * n_features);
    for (size_t i = 0; i < n_test; i++)
        for (size_t j = 0; j < n_features; j++)
            flat_test[i * n_features + j] = X_test[i][j];

    // Device buffer for test set
    GpuBuffer<float> d_X_test(n_test * n_features);
    d_X_test.copyFromHost(flat_test.data(), flat_test.size());

    // Compute norms
    GpuBuffer<float> d_normTest(n_test);
    GpuBuffer<float> d_normTrain(n_train);
    gpuComputeNorms(d_X_test.data(), d_normTest.data(), n_test, n_features);
    gpuComputeNorms(d_X_train.data(), d_normTrain.data(), n_train, n_features);

    // Distance matrix buffer
    GpuBuffer<float> d_dist(n_test * n_train);

    // --- cuBLAS SGEMM: compute -2 * X_test · X_train^T ---
    cublasHandle_t handle;
    cublasCreate(&handle);

    const float alpha = -2.0f;
    const float beta  = 0.0f;

    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                n_test, n_train, n_features,
                &alpha,
                d_X_test.data(), n_test,
                d_X_train.data(), n_train,
                &beta,
                d_dist.data(), n_test);

    // Add norms to complete squared Euclidean distances
    gpuAddNorms(d_dist.data(), d_normTest.data(), d_normTrain.data(),
                n_test, n_train);

    cublasDestroy(handle);

    // --- Top-K selection ---
    thrust::device_vector<int> d_preds(n_test);

    for (size_t i = 0; i < n_test; i++) {
        // Extract distances for sample i
        thrust::device_vector<float> row(n_train);
        thrust::device_vector<int>   idx(n_train);
        thrust::sequence(idx.begin(), idx.end());

        float* dist_ptr = d_dist.data();

        thrust::transform(
            idx.begin(), idx.end(),
            row.begin(),
            [=] __device__ (int j) {
                return dist_ptr[j * n_test + i];
            }
        );

        // Sort by distance (ascending), keeping indices
        thrust::sort_by_key(row.begin(), row.end(), idx.begin());

        // Copy top-K indices back to host
        std::vector<int> h_idx(k);
        cudaMemcpy(h_idx.data(),
                   thrust::raw_pointer_cast(idx.data()),
                   k * sizeof(int),
                   cudaMemcpyDeviceToHost);

        // Majority voting on CPU
        std::unordered_map<int,int> counts;
        for (int j = 0; j < k; j++) {
            int lbl = h_y_train[h_idx[j]];
            counts[lbl]++;
        }

        int best_label = -1, best_count = -1;
        for (auto& [lbl, c] : counts) {
            if (c > best_count) { best_count = c; best_label = lbl; }
        }

        d_preds[i] = best_label;
    }

    // Copy final predictions to host
    std::vector<int> preds(n_test);
    thrust::copy(d_preds.begin(), d_preds.end(), preds.begin());
    return preds;
}