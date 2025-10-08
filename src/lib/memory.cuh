/**
 * @file    memory.cuh
 * @brief   RAII-style GPU buffer wrapper for CUDA device memory management.
 *
 * Provides a templated class `GpuBuffer<T>` that owns and manages a block
 * of device memory. Responsibilities include:
 *   - Allocation and release of device memory via cudaMalloc/cudaFree.
 *   - Host ↔ Device copy operations (async with optional CUDA stream).
 *   - Pinned host memory allocation for efficient transfers.
 *   - RAII semantics: memory automatically released in destructor.
 *   - Move-only semantics: avoids accidental double frees.
 *
 * Motivation:
 *   - Reduce boilerplate of manual cudaMalloc/cudaFree calls.
 *   - Provide safer memory management in C++ style.
 *   - Make buffer objects easier to pass around between kernels and host code.
 *
 * Example usage:
 * @code
 *     GpuBuffer<float> buf(1024);
 *     buf.copyFromHost(h_data, 1024);
 *     buf.memset(0);
 *     buf.copyToHost(h_out, 1024);
 * @endcode
 */

#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "cuda_utils.cuh"

/**
 * @class GpuBuffer
 * @brief A move-only RAII wrapper for GPU device memory.
 *
 * @tparam T Element type (e.g., float, double).
 *
 * Features:
 *   - Automatically frees memory in destructor.
 *   - Non-copyable but movable (safe ownership transfer).
 *   - Provides asynchronous copy methods (with optional CUDA streams).
 *   - Includes helper methods for pinned host memory management.
 */
template <typename T>
class GpuBuffer {
public:
    // -----------------------------
    // Constructors & Destructor
    // -----------------------------

    /// Default constructor: no allocation.
    GpuBuffer() = default;

    /// Allocate buffer of size n on construction.
    explicit GpuBuffer(size_t n) { allocate(n); }

    /// Destructor releases device memory if allocated.
    ~GpuBuffer() { release(); }

    // -----------------------------
    // Ownership Semantics
    // -----------------------------

    // Non-copyable (avoid double-free issues).
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    // Movable (safe ownership transfer).
    GpuBuffer(GpuBuffer&& other) noexcept { moveFrom(std::move(other)); }
    GpuBuffer& operator=(GpuBuffer&& other) noexcept {
        if (this != &other) {
            release();
            moveFrom(std::move(other));
        }
        return *this;
    }

    // -----------------------------
    // Allocation
    // -----------------------------

    /**
     * @brief Allocate n elements on the device.
     *
     * Releases previous allocation if present.
     * @param n Number of elements to allocate.
     */
    void allocate(size_t n) {
        release();
        size_ = n;
        if (size_ > 0) {
            CUDA_CHECK(cudaMalloc(&device_ptr_, size_ * sizeof(T)));
        }
    }

    /// Deprecated alias for allocate() for backward compatibility.
    void resize(size_t newSize) { allocate(newSize); }

    /**
     * @brief Free allocated device memory (if any).
     */
    void release() {
        if (device_ptr_) {
            cudaFree(device_ptr_);
            device_ptr_ = nullptr;
            size_ = 0;
        }
    }

    // -----------------------------
    // Host ↔ Device Copies
    // -----------------------------

    /**
     * @brief Copy data from host to device asynchronously.
     *
     * @param host_data Host pointer.
     * @param n         Number of elements to copy.
     * @param stream    CUDA stream (default = 0).
     *
     * Throws std::runtime_error if n > size().
     */
    void copyFromHost(const T* host_data, size_t n, cudaStream_t stream = 0) {
        if (n > size_) throw std::runtime_error("copyFromHost: size mismatch");
        CUDA_CHECK(cudaMemcpyAsync(device_ptr_, host_data,
                                   n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    /**
     * @brief Copy data from device to host asynchronously.
     *
     * @param host_data Destination host pointer.
     * @param n         Number of elements to copy.
     * @param stream    CUDA stream (default = 0).
     *
     * Throws std::runtime_error if n > size().
     */
    void copyToHost(T* host_data, size_t n, cudaStream_t stream = 0) const {
        if (n > size_) throw std::runtime_error("copyToHost: size mismatch");
        CUDA_CHECK(cudaMemcpyAsync(host_data, device_ptr_,
                                   n * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    // -----------------------------
    // Host Pinned Memory Helpers
    // -----------------------------

    /**
     * @brief Allocate pinned (page-locked) host memory.
     *
     * Pinned memory allows faster asynchronous transfers.
     * @param n Number of elements.
     * @return Pointer to host memory.
     */
    static T* mallocHost(size_t n) {
        T* ptr;
        CUDA_CHECK(cudaMallocHost((void**)&ptr, n * sizeof(T)));
        return ptr;
    }

    /**
     * @brief Free pinned host memory allocated by mallocHost().
     */
    static void freeHost(T* ptr) {
        CUDA_CHECK(cudaFreeHost(ptr));
    }

    // -----------------------------
    // Utilities
    // -----------------------------

    /**
     * @brief Set buffer contents to a value (byte-wise).
     *
     * @param value   Byte pattern to set (default = 0).
     * @param stream  CUDA stream for async execution.
     */
    void memset(int value = 0, cudaStream_t stream = 0) {
        CUDA_CHECK(cudaMemsetAsync(device_ptr_, value, size_ * sizeof(T), stream));
    }

    /// @return Number of elements allocated.
    size_t size() const { return size_; }

    /// @return Mutable raw device pointer.
    T* data() { return device_ptr_; }

    /// @return Const raw device pointer.
    const T* data() const { return device_ptr_; }

private:
    // Transfer ownership from another buffer.
    void moveFrom(GpuBuffer&& other) {
        device_ptr_ = other.device_ptr_;
        size_       = other.size_;
        other.device_ptr_ = nullptr;
        other.size_ = 0;
    }

    // Internal state
    T* device_ptr_ = nullptr;  ///< Raw device pointer.
    size_t size_   = 0;        ///< Number of elements allocated.
};