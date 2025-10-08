/**
 * @file    test_linear_regression.cpp
 * @brief   Unit test for the GPU-accelerated Linear Regression model.
 *
 * This test validates the correctness of the `LinearRegression` implementation.
 * It trains the model on a perfectly linear dataset and checks whether the
 * predictions match the expected values within a small tolerance.
 *
 * Dataset:
 *   - y = 3x + 2
 *   - Training samples:
 *       X = {1, 2, 3, 4, 5}
 *       y = {5, 8, 11, 14, 17}
 *
 * Training parameters:
 *   - Learning rate: 0.01
 *   - Epochs: 2000
 *
 * Verification:
 *   - Predictions are compared against true values.
 *   - An absolute error tolerance of `0.5` is used.
 *
 * Run:
 *   @code
 *     ./test_linear_regression
 *   @endcode
 *
 * Expected output:
 *   ```
 *   Pred: 5.0 | True: 5
 *   Pred: 8.0 | True: 8
 *   Pred: 11.0 | True: 11
 *   Pred: 14.0 | True: 14
 *   Pred: 17.0 | True: 17
 *   ✅ Linear Regression test passed!
 *   ```
 */

#include "../src/lib/linear_regression.cuh"
#include <iostream>
#include <vector>
#include <cassert>

int main() {
    // ------------------------------------------------------
    // Training dataset (y = 3x + 2)
    // ------------------------------------------------------
    std::vector<std::vector<float>> X = {
        {1}, {2}, {3}, {4}, {5}
    };
    std::vector<float> y = {5, 8, 11, 14, 17};

    // ------------------------------------------------------
    // Initialize and train the model
    // ------------------------------------------------------
    LinearRegression lr(0.01f, 2000);
    lr.fit(X, y);

    // ------------------------------------------------------
    // Generate predictions
    // ------------------------------------------------------
    auto preds = lr.predict(X);

    // ------------------------------------------------------
    // Verify predictions against ground truth
    // ------------------------------------------------------
    for (size_t i = 0; i < y.size(); i++) {
        std::cout << "Pred: " << preds[i]
                  << " | True: " << y[i] << std::endl;
        assert(std::abs(preds[i] - y[i]) < 0.5f);
    }

    std::cout << "✅ Linear Regression test passed!\n";
    return 0;
}