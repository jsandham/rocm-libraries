/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// The one piece of device-memory plumbing shared by the plain tests, the unit
// tests and the benchmarks. It owns a hipMalloc allocation and frees it; it
// does nothing else. There is no host mirror, no implicit transfer and no
// memory-mode template parameter: copying is a visible hipMemcpy.
//
#pragma once

#include "../include/rocsparse_clients_log.hpp"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocsparse_kit
{
    // Throws std::runtime_error naming the failed call. GoogleTest reports
    // what() for an exception that escapes a test body, and the benchmark
    // prints it, so the message is enough to locate the failure.
    inline void throw_on_hip_error(const char* call, hipError_t status)
    {
        if(status == hipSuccess)
        {
            return;
        }
        // Consume the error so that it is not reported again by the next caller.
        (void)hipGetLastError();
        std::ostringstream message;
        message << call << " failed: " << hipGetErrorString(status) << " ("
                << static_cast<int>(status) << ")";
        throw std::runtime_error(message.str());
    }

    // Both constructors throw std::runtime_error if hipMalloc or hipMemcpy fails,
    // so ptr is null only for an empty or moved-from buffer.
    template <typename T>
    struct device_buffer
    {
        T*     ptr = nullptr;
        size_t n   = 0;

        device_buffer() = default;

        // Allocates host.size() elements and copies host into them.
        explicit device_buffer(const std::vector<T>& host)
            : n(host.size())
        {
            throw_on_hip_error("hipMalloc", hipMalloc(&ptr, n * sizeof(T)));
            const hipError_t copy_status
                = hipMemcpy(ptr, host.data(), n * sizeof(T), hipMemcpyHostToDevice);
            if(copy_status != hipSuccess)
            {
                rocsparse_clients_log_hip_error("hipFree", hipFree(ptr));
                ptr = nullptr;
                throw_on_hip_error("hipMemcpy", copy_status);
            }
        }

        // Allocates count elements and leaves them uninitialized.
        explicit device_buffer(size_t count)
            : n(count)
        {
            throw_on_hip_error("hipMalloc", hipMalloc(&ptr, n * sizeof(T)));
        }

        device_buffer(const device_buffer&)            = delete;
        device_buffer& operator=(const device_buffer&) = delete;

        device_buffer(device_buffer&& other) noexcept
            : ptr(other.ptr)
            , n(other.n)
        {
            other.ptr = nullptr;
            other.n   = 0;
        }

        device_buffer& operator=(device_buffer&& other) noexcept
        {
            if(this != &other)
            {
                release();
                ptr       = other.ptr;
                n         = other.n;
                other.ptr = nullptr;
                other.n   = 0;
            }
            return *this;
        }

        ~device_buffer()
        {
            release();
        }

        // Overwrites the buffer with host, which must have exactly n elements.
        void copy_from(const std::vector<T>& host)
        {
            if(host.size() != n)
            {
                throw std::runtime_error("device_buffer::copy_from: size mismatch");
            }
            if(n > 0)
            {
                throw_on_hip_error(
                    "hipMemcpy", hipMemcpy(ptr, host.data(), n * sizeof(T), hipMemcpyHostToDevice));
            }
        }

        operator T*() const
        {
            return ptr;
        }

    private:
        // Destructors must not throw, so a failed hipFree is reported, not raised.
        void release() noexcept
        {
            if(ptr)
            {
                rocsparse_clients_log_hip_error("hipFree", hipFree(ptr));
            }
            ptr = nullptr;
            n   = 0;
        }
    };

    // Copies `count` elements from a device pointer into a host vector.
    template <typename T>
    std::vector<T> to_host(const T* device_ptr, size_t count)
    {
        std::vector<T> host(count);
        if(count > 0 && device_ptr != nullptr)
        {
            throw_on_hip_error(
                "hipMemcpy",
                hipMemcpy(host.data(), device_ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        }
        return host;
    }

    template <typename T>
    std::vector<T> to_host(const device_buffer<T>& d)
    {
        return to_host<T>(d.ptr, d.n);
    }
}
