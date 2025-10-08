/**
 * @file    test_dot_product.cpp
 * @brief   Unit tests for GPU dot product implementation.
 *
 * This file validates the correctness of the CUDA-accelerated dot product
 * (`gpuDotProduct`) against the CPU baseline (`std::inner_product`).
 *
 * Features:
 *   - Tests multiple input sizes (n = 1, 10, 1000, 100000).
 *   - Randomized input vectors (seeded for reproducibility).
 *   - Asserts numerical closeness (tolerance 1e-3).
 *   - Prints results for human verification.
 *
 * Run:
 *   @code
 *     ./test_dot_product
 *   @endcode
 *
 * Expected output:
 *   ```
 *   n=1 passed (GPU=..., CPU=...)
 *   n=10 passed (GPU=..., CPU=...)
 *   n=1000 passed (GPU=..., CPU=...)
 *   n=100000 passed (GPU=..., CPU=...)
 *   ✅ Dot product tests passed!
 *   ```
 */

#include "../src/lib/memory.cuh"
#include "../src/lib/dot_product.cuh"
#include <vector>
#include <iostream>
#include <numeric>
#include <cassert>
#include <random>

int main() {
    // ------------------------------------------------------
    // CUDA stream setup
    // ------------------------------------------------------
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ------------------------------------------------------
    // Test loop: various vector sizes
    // ------------------------------------------------------
    for (size_t n : {1, 10, 1000, 100000}) {
        std::vector<float> host_a(n), host_b(n);

        // --------------------------------------------------
        // Generate random input (deterministic with seed=42)
        // --------------------------------------------------
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < n; i++) {
            host_a[i] = dist(gen);
            host_b[i] = dist(gen);
        }

        // --------------------------------------------------
        // Allocate device buffers and copy data
        // --------------------------------------------------
        GpuBuffer<float> d_a(n), d_b(n);
        d_a.copyFromHost(host_a.data(), n);
        d_b.copyFromHost(host_b.data(), n);

        // --------------------------------------------------
        // Compute dot product (GPU vs CPU)
        // --------------------------------------------------
        float gpu_dot = gpuDotProduct(d_a.data(), d_b.data(), n, stream);
        float cpu_dot = std::inner_product(host_a.begin(),
                                           host_a.end(),
                                           host_b.begin(),
                                           0.0f);

        // --------------------------------------------------
        // Verify correctness
        // --------------------------------------------------
        assert(std::abs(gpu_dot - cpu_dot) < 1e-3f);

        std::cout << "n=" << n
                  << " passed (GPU=" << gpu_dot
                  << ", CPU=" << cpu_dot << ")\n";
    }

    // ------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------
    cudaStreamDestroy(stream);
    std::cout << "✅ Dot product tests passed!\n";
    return 0;
}