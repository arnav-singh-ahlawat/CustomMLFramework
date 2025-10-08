/**
 * @file    test_reduction.cpp
 * @brief   Unit tests for the GPU reduction (sum) operation.
 *
 * This file verifies correctness of the `gpuReduceSum` implementation,
 * which performs parallel summation of arrays on the GPU using hierarchical
 * block-level reductions.
 *
 * Test strategy:
 *   - Array sizes tested: {1, 10, 1000, 100000}
 *   - Input values: Random floats sampled uniformly from [-1.0, 1.0]
 *   - Comparison:
 *       • GPU result: `gpuReduceSum` on device
 *       • CPU result: `std::accumulate` on host
 *   - Validation:
 *       • Ensure |GPU - CPU| < 1e-3 for all sizes
 *
 * Run:
 *   @code
 *     ./test_reduction
 *   @endcode
 *
 * Example output:
 *   ```
 *   n=1 passed (GPU=0.12, CPU=0.12)
 *   n=10 passed (GPU=-2.37, CPU=-2.37)
 *   n=1000 passed (GPU=4.56, CPU=4.56)
 *   n=100000 passed (GPU=-37.81, CPU=-37.81)
 *   ✅ Reduction tests passed!
 *   ```
 */

#include "../src/lib/memory.cuh"
#include "../src/lib/reduction.cuh"
#include <vector>
#include <iostream>
#include <numeric>
#include <cassert>
#include <random>

int main() {
    // ------------------------------------------------------
    // Create a CUDA stream (used for async operations)
    // ------------------------------------------------------
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ------------------------------------------------------
    // Run tests for multiple array sizes
    // ------------------------------------------------------
    for (size_t n : {1, 10, 1000, 100000}) {
        // Generate random input data
        std::vector<float> host_in(n);
        std::mt19937 gen(42);  // fixed seed for reproducibility
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < n; i++) host_in[i] = dist(gen);

        // Copy to GPU buffer
        GpuBuffer<float> d_in(n);
        d_in.copyFromHost(host_in.data(), n);

        // GPU reduction
        float gpu_sum = gpuReduceSum(d_in.data(), n, stream);

        // CPU reference result
        float cpu_sum = std::accumulate(host_in.begin(), host_in.end(), 0.0f);

        // Validate
        assert(std::abs(gpu_sum - cpu_sum) < 1e-3f);

        std::cout << "n=" << n
                  << " passed (GPU=" << gpu_sum
                  << ", CPU=" << cpu_sum << ")\n";
    }

    // ------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------
    cudaStreamDestroy(stream);

    std::cout << "✅ Reduction tests passed!\n";
    return 0;
}