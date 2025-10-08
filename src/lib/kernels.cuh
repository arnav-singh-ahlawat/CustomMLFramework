/**
 * @file    kernels.cuh
 * @brief   General-purpose CUDA kernels (declarations).
 *
 * This header declares reusable GPU utility kernels and their host-side
 * wrappers. These are intended as examples or building blocks for
 * higher-level ML operations.
 *
 * Currently implemented:
 *   - `launchIncrement`: Increment all elements of a device array by +1.0f.
 *
 * Usage:
 * @code
 *     GpuBuffer<float> buf(100);
 *     buf.memset(0);
 *     launchIncrement(buf.data(), buf.size());
 * @endcode
 */

#pragma once
#include <cstddef>
#include <cuda_runtime.h>

/**
 * @brief Increment all elements of an array on the GPU.
 *
 * Launches a 1D CUDA grid where each thread updates one element.
 *
 * @param data   Device pointer to array of floats.
 * @param n      Number of elements in the array.
 * @param stream CUDA stream (default = 0).
 */
void launchIncrement(float* data, size_t n, cudaStream_t stream = 0);