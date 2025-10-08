/**
 * @file    linear_regression.cuh
 * @brief   Linear Regression model (GPU-accelerated).
 *
 * This class implements **batch gradient descent** training and prediction
 * for linear regression using CUDA kernels.
 *
 * Features:
 *   - GPU-accelerated training loop (matrix-vector multiply, residuals, gradient, weight updates).
 *   - Configurable learning rate and number of epochs.
 *   - Host-side API, with weights persisted in host memory for easy inspection.
 *
 * Dependencies:
 *   - `memory.cuh` for device buffer management.
 *   - `dot_product.cuh`, `reduction.cuh`, and `linear_regression_kernels.cuh`
 *     for GPU math primitives.
 *
 * Example usage:
 * @code
 *     LinearRegression lr(0.01f, 100);
 *     lr.fit(X_train, y_train);
 *     auto preds = lr.predict(X_test);
 * @endcode
 */

#pragma once

#include "memory.cuh"
#include <vector>

/**
 * @class LinearRegression
 * @brief A simple linear regression model trained with batch gradient descent.
 *
 * @details
 *   - Training minimizes mean squared error (MSE).
 *   - Kernels handle matrix-vector multiplication and residual calculation.
 *   - Weight updates are applied directly on GPU memory each epoch.
 */
class LinearRegression {
public:
    /**
     * @brief Construct model with hyperparameters.
     *
     * @param lr     Learning rate (default = 0.01).
     * @param epochs Number of training epochs (default = 1000).
     */
    LinearRegression(float lr = 0.01f, int epochs = 1000);

    /**
     * @brief Fit model parameters to training data.
     *
     * @param X Training feature matrix (row-major, size = n_samples × n_features).
     * @param y Target labels (length = n_samples).
     *
     * @note Input vectors must be dense and same size across rows.
     */
    void fit(const std::vector<std::vector<float>>& X,
             const std::vector<float>& y);

    /**
     * @brief Generate predictions for new inputs.
     *
     * @param X Feature matrix (row-major).
     * @return  Vector of predictions (length = n_samples).
     *
     * @note Requires that model has already been fitted.
     */
    std::vector<float> predict(const std::vector<std::vector<float>>& X);

private:
    float learningRate;          ///< Step size for gradient descent.
    int numEpochs;               ///< Number of training iterations.
    std::vector<float> weights;  ///< Host-side storage of trained weights.
};