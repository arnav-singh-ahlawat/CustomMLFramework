/**
 * @file    cuda_utils.cuh
 * @brief   Utility macros and helpers for CUDA error checking and kernel launches.
 *
 * This header centralizes common CUDA utilities:
 *   - Error handling via `CUDA_CHECK` (wraps CUDA API calls).
 *   - A unified `CUDA_LAUNCH` macro that behaves differently in Debug vs Release.
 *   - Convenience functions for computing 1D grid/block dimensions.
 *
 * Goals:
 *   - Ensure all CUDA calls are checked consistently.
 *   - Provide predictable kernel launch semantics across build modes.
 *   - Reduce boilerplate in kernels and library source files.
 *
 * Usage example:
 * @code
 *     dim3 block = makeBlock1D(N);
 *     dim3 grid  = makeGrid1D(N);
 *     CUDA_LAUNCH(myKernel, grid, block, d_data, N);
 * @endcode
 */

#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>

// =============================================================================
// Error Handling Utilities
// =============================================================================

/**
 * @def CUDA_CHECK(ans)
 * @brief Macro wrapper for CUDA API calls with error checking.
 *
 * Evaluates the CUDA call and forwards the status code to gpuAssert().
 * In Debug builds, prints detailed error info (string + location).
 * Throws std::runtime_error on failure if `abort = true`.
 */
#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }

/**
 * @brief Assert wrapper for CUDA API return codes.
 *
 * @param code   CUDA error code returned by API call.
 * @param file   Source file where error occurred.
 * @param line   Line number in file.
 * @param abort  If true (default), throw std::runtime_error on error.
 *
 * In Debug builds, prints detailed error messages before throwing.
 */
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
    if (code != cudaSuccess) {
#ifdef DEBUG   // Verbose error reporting only in Debug
        std::cerr << "CUDA Error: " << cudaGetErrorString(code)
                  << " at " << file << ":" << line << std::endl;
#endif
        if (abort) {
            throw std::runtime_error(cudaGetErrorString(code));
        }
    }
}

// =============================================================================
// Kernel Launch Helpers
// =============================================================================

/**
 * @def CUDA_LAUNCH(kernel, grid, block, ...)
 * @brief Macro to launch CUDA kernels with safety checks.
 *
 * Behavior differs by build mode:
 *   - Debug: synchronize after launch to catch runtime errors immediately.
 *   - Release: asynchronous launch, but still checks last error.
 *
 * Example:
 * @code
 *     CUDA_LAUNCH(myKernel, dim3(128), dim3(256), args...);
 * @endcode
 */
#ifdef DEBUG
    #define CUDA_LAUNCH(kernel, grid, block, ...) \
    do { \
        kernel<<<grid, block>>>(__VA_ARGS__); \
        CUDA_CHECK(cudaPeekAtLastError()); \
        CUDA_CHECK(cudaDeviceSynchronize()); \
    } while(0)
#else
    #define CUDA_LAUNCH(kernel, grid, block, ...) \
    do { \
        kernel<<<grid, block>>>(__VA_ARGS__); \
        CUDA_CHECK(cudaPeekAtLastError()); \
    } while(0)
#endif

// =============================================================================
// Grid/Block Dimension Helpers
// =============================================================================

/**
 * @brief Suggest a 1D block size for CUDA kernels.
 *
 * @param n         Problem size (total number of elements).
 * @param blockSize Number of threads per block (default = 256).
 * @return          CUDA `dim3` with configured block size.
 */
inline dim3 makeBlock1D(int n, int blockSize = 256) {
    return dim3(blockSize);
}

/**
 * @brief Suggest a 1D grid size for CUDA kernels.
 *
 * @param n         Problem size (total number of elements).
 * @param blockSize Number of threads per block (default = 256).
 * @return          CUDA `dim3` with configured grid size.
 *
 * Computes ceil(n / blockSize) to cover all elements.
 */
inline dim3 makeGrid1D(int n, int blockSize = 256) {
    return dim3((n + blockSize - 1) / blockSize);
}