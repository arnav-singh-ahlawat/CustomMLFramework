/**
 * @file    test_memory.cpp
 * @brief   Unit test for GPU memory management (GpuBuffer) and a simple kernel.
 *
 * This test validates two core components of the framework:
 *   1. **GpuBuffer<T>**: Ensures correct allocation, host↔device data transfer,
 *      and lifetime management of GPU memory.
 *   2. **Increment Kernel**: A minimal CUDA kernel that increments each element
 *      of an array by `+1`. Serves as a smoke test for kernel launching and
 *      integration with the framework.
 *
 * Procedure:
 *   - Allocate host data with values {0, 1, 2, ..., n-1}.
 *   - Copy to device via `GpuBuffer`.
 *   - Launch the increment kernel through `launchIncrement`.
 *   - Copy results back to host.
 *   - Verify that every element has been incremented.
 *
 * Run:
 *   @code
 *     ./test_memory
 *   @endcode
 *
 * Expected output:
 *   ```
 *   ✅ GpuBuffer & increment kernel test passed!
 *   ```
 */

#include "../src/lib/memory.cuh"
#include "../src/lib/kernels.cuh"
#include <cassert>
#include <vector>
#include <iostream>

int main() {
    // ------------------------------------------------------
    // Host setup
    // ------------------------------------------------------
    size_t n = 8;
    std::vector<float> host_in(n);
    for (size_t i = 0; i < n; i++) host_in[i] = static_cast<float>(i);

    // ------------------------------------------------------
    // Allocate and copy to device buffer
    // ------------------------------------------------------
    GpuBuffer<float> d_buf(n);
    d_buf.copyFromHost(host_in.data(), n);

    // ------------------------------------------------------
    // Run increment kernel (via host-side wrapper)
    // ------------------------------------------------------
    launchIncrement(d_buf.data(), n);

    // ------------------------------------------------------
    // Copy results back to host
    // ------------------------------------------------------
    std::vector<float> host_out(n);
    d_buf.copyToHost(host_out.data(), n);

    // ------------------------------------------------------
    // Validate results
    // ------------------------------------------------------
    for (size_t i = 0; i < n; i++) {
        assert(host_out[i] == host_in[i] + 1);
    }

    std::cout << "✅ GpuBuffer & increment kernel test passed!\n";
    return 0;
}