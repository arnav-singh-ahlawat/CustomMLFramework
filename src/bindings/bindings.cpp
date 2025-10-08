/**
 * @file    bindings.cpp
 * @brief   Python bindings for the Custom ML Framework (CUDA).
 *
 * Uses pybind11 to expose C++ classes (`LinearRegression`, `KNNClassifier`)
 * to Python. Provides seamless interoperability between Python (NumPy arrays)
 * and CUDA-accelerated C++ implementations.
 *
 * Key features:
 *   - Converts NumPy arrays ↔ std::vector<std::vector<float>> for training/prediction.
 *   - Wraps Linear Regression (fit, predict).
 *   - Wraps KNN Classifier (fit, predict).
 *
 * Example (Python):
 * @code
 *   import customml_bindings as cm
 *
 *   model = cm.LinearRegression(lr=0.05, epochs=500)
 *   model.fit(X_train, y_train)
 *   preds = model.predict(X_test)
 *
 *   knn = cm.KNNClassifier(k=3)
 *   knn.fit(X_train, y_train)
 *   preds = knn.predict(X_test)
 * @endcode
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "linear_regression.cuh"
#include "knn.cuh"

namespace py = pybind11;

// =============================================================================
// Module definition
// =============================================================================

/**
 * @brief Define Python module `customml_bindings`.
 *
 * Exposes:
 *   - LinearRegression (lr, epochs, fit, predict)
 *   - KNNClassifier (k, fit, predict)
 */
PYBIND11_MODULE(customml_bindings, m) {
    m.doc() = "Custom ML Framework (CUDA) Python bindings";

    // -------------------------------------------------------------------------
    // Linear Regression
    // -------------------------------------------------------------------------
    py::class_<LinearRegression>(m, "LinearRegression")
        .def(py::init<float, int>(),
             py::arg("lr") = 0.01f,
             py::arg("epochs") = 1000,
             "Initialize Linear Regression with learning rate and epochs.")
        .def("fit",
             [](LinearRegression& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> X,
                py::array_t<float, py::array::c_style | py::array::forcecast> y) {
                 // Extract shapes
                 auto bufX = X.unchecked<2>();
                 auto bufY = y.unchecked<1>();
                 size_t n_samples = bufX.shape(0);
                 size_t n_features = bufX.shape(1);

                 // Convert NumPy → std::vector<std::vector<float>>
                 std::vector<std::vector<float>> X_vec(n_samples, std::vector<float>(n_features));
                 for (size_t i = 0; i < n_samples; i++)
                     for (size_t j = 0; j < n_features; j++)
                         X_vec[i][j] = bufX(i, j);

                 std::vector<float> y_vec(n_samples);
                 for (size_t i = 0; i < n_samples; i++)
                     y_vec[i] = bufY(i);

                 self.fit(X_vec, y_vec);
             },
             "Fit model on training data (NumPy arrays).")
        .def("predict",
             [](LinearRegression& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> X) {
                 auto bufX = X.unchecked<2>();
                 size_t n_samples = bufX.shape(0);
                 size_t n_features = bufX.shape(1);

                 // Convert NumPy → std::vector<std::vector<float>>
                 std::vector<std::vector<float>> X_vec(n_samples, std::vector<float>(n_features));
                 for (size_t i = 0; i < n_samples; i++)
                     for (size_t j = 0; j < n_features; j++)
                         X_vec[i][j] = bufX(i, j);

                 // Call C++ predict
                 auto preds = self.predict(X_vec);
                 return py::array_t<float>(preds.size(), preds.data());
             },
             "Predict outputs for test data (NumPy arrays).");

    // -------------------------------------------------------------------------
    // KNN Classifier
    // -------------------------------------------------------------------------
    py::class_<KNNClassifier>(m, "KNNClassifier")
        .def(py::init<int>(), py::arg("k"),
             "Initialize KNN with number of neighbors (k).")
        .def("fit",
             [](KNNClassifier& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> X,
                py::array_t<int, py::array::c_style | py::array::forcecast> y) {
                 auto bufX = X.unchecked<2>();
                 size_t n_samples = bufX.shape(0);
                 size_t n_features = bufX.shape(1);

                 // Convert NumPy → std::vector<std::vector<float>>
                 std::vector<std::vector<float>> X_vec(n_samples, std::vector<float>(n_features));
                 for (size_t i = 0; i < n_samples; i++)
                     for (size_t j = 0; j < n_features; j++)
                         X_vec[i][j] = bufX(i, j);

                 auto bufY = y.unchecked<1>();
                 std::vector<int> y_vec(n_samples);
                 for (size_t i = 0; i < n_samples; i++)
                     y_vec[i] = bufY(i);

                 self.fit(X_vec, y_vec);
             },
             "Fit KNN on training data (NumPy arrays).")
        .def("predict",
             [](KNNClassifier& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> X) {
                 auto bufX = X.unchecked<2>();
                 size_t n_samples = bufX.shape(0);
                 size_t n_features = bufX.shape(1);

                 // Convert NumPy → std::vector<std::vector<float>>
                 std::vector<std::vector<float>> X_vec(n_samples, std::vector<float>(n_features));
                 for (size_t i = 0; i < n_samples; i++)
                     for (size_t j = 0; j < n_features; j++)
                         X_vec[i][j] = bufX(i, j);

                 // Call C++ predict
                 auto preds = self.predict(X_vec);
                 return py::array_t<int>(preds.size(), preds.data());
             },
             "Predict labels for test data (NumPy arrays).");
}