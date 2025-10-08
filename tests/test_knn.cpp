/**
 * @file    test_knn.cpp
 * @brief   Unit tests for the GPU-accelerated K-Nearest Neighbors classifier.
 *
 * This file validates the correctness of the `KNNClassifier` implementation.
 * It builds a small, clearly separable dataset of two clusters and verifies
 * that the predictions match the expected class labels.
 *
 * Features:
 *   - Two training clusters:
 *       • Cluster 0 around (0,0) with label `0`
 *       • Cluster 1 around (5,5) with label `1`
 *   - Tests on two query points:
 *       • (0.2, 0.1) → expected class `0`
 *       • (5.5, 5.2) → expected class `1`
 *   - Asserts correctness via `assert()`
 *   - Prints predictions for human-readable verification
 *
 * Run:
 *   @code
 *     ./test_knn
 *   @endcode
 *
 * Expected output:
 *   ```
 *   Test 0 predicted class = 0
 *   Test 1 predicted class = 1
 *   ✅ KNN test passed!
 *   ```
 */

#include "../src/lib/knn.cuh"
#include <iostream>
#include <vector>
#include <cassert>

int main() {
    // ------------------------------------------------------
    // Training dataset
    // ------------------------------------------------------
    // Cluster 0: near origin, labeled 0
    // Cluster 1: near (5,5), labeled 1
    std::vector<std::vector<float>> X_train = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, // class 0
        {5.0f, 5.0f}, {5.0f, 6.0f}, {6.0f, 5.0f}, {6.0f, 6.0f}  // class 1
    };
    std::vector<int> y_train = {0,0,0,0, 1,1,1,1};

    // Initialize KNN with k=3
    KNNClassifier knn(3);
    knn.fit(X_train, y_train);

    // ------------------------------------------------------
    // Test dataset
    // ------------------------------------------------------
    std::vector<std::vector<float>> X_test = {
        {0.2f, 0.1f},  // Near cluster 0 → expect class 0
        {5.5f, 5.2f}   // Near cluster 1 → expect class 1
    };

    // Run predictions
    auto preds = knn.predict(X_test);

    // ------------------------------------------------------
    // Verify predictions
    // ------------------------------------------------------
    assert(preds[0] == 0);
    assert(preds[1] == 1);

    // Print results
    for (size_t i = 0; i < preds.size(); i++) {
        std::cout << "Test " << i
                  << " predicted class = " << preds[i]
                  << std::endl;
    }

    std::cout << "✅ KNN test passed!\n";
    return 0;
}