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
// Timing of rocSPARSE calls for rocsparse-bench, and the row and column
// statistics it prints. Plain C++ and HIP: the routine under test is a callable
// that returns a rocsparse_status.
//
#pragma once

#include "device_buffer.hpp"
#include "handles.hpp"
#include "sparse_types.hpp"

#include "rocsparse.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rocsparse_kit
{
    // Measures the time the device spends between start() and stop() on a
    // stream, with a pair of HIP events.
    class stream_timer
    {
        hipStream_t m_stream;
        hipEvent_t  m_start = nullptr;
        hipEvent_t  m_stop  = nullptr;

    public:
        explicit stream_timer(hipStream_t stream)
            : m_stream(stream)
        {
            throw_on_hip_error("hipEventCreate", hipEventCreate(&m_start));
            const hipError_t status = hipEventCreate(&m_stop);
            if(status != hipSuccess)
            {
                rocsparse_clients_log_hip_error("hipEventDestroy", hipEventDestroy(m_start));
                throw_on_hip_error("hipEventCreate", status);
            }
        }
        stream_timer(const stream_timer&)            = delete;
        stream_timer& operator=(const stream_timer&) = delete;
        ~stream_timer()
        {
            rocsparse_clients_log_hip_error("hipEventDestroy", hipEventDestroy(m_start));
            rocsparse_clients_log_hip_error("hipEventDestroy", hipEventDestroy(m_stop));
        }

        void start()
        {
            throw_on_hip_error("hipEventRecord", hipEventRecord(m_start, m_stream));
        }

        // Waits for the work queued since start() and returns its duration in
        // microseconds.
        double stop()
        {
            float milliseconds = 0.0f;
            throw_on_hip_error("hipEventRecord", hipEventRecord(m_stop, m_stream));
            throw_on_hip_error("hipEventSynchronize", hipEventSynchronize(m_stop));
            throw_on_hip_error("hipEventElapsedTime",
                               hipEventElapsedTime(&milliseconds, m_start, m_stop));
            return static_cast<double>(milliseconds) * 1000.0;
        }
    };

    // How often a benchmark calls the routine: `warmup` calls that are not
    // timed, then `batches` timed batches of `calls_per_batch` calls each.
    // rocsparse-bench fills batches from --iters and calls_per_batch from
    // --iters_inner.
    struct repetitions
    {
        int warmup          = 2;
        int batches         = 10;
        int calls_per_batch = 50;
    };

    // The time of one call of `call` on the stream of `handle`, in microseconds:
    // the median over the batches of (time of the batch / calls in the batch).
    // `call` takes no arguments and returns a rocsparse_status. Throws
    // std::invalid_argument for a count that is not positive and
    // std::runtime_error if a call fails.
    template <typename Call>
    double median_time_us(rocsparse_handle handle, const repetitions& reps, Call&& call)
    {
        if(reps.batches <= 0 || reps.calls_per_batch <= 0)
        {
            throw std::invalid_argument(
                "rocsparse_kit::median_time_us: the iteration counts must be positive");
        }

        hipStream_t stream = nullptr;
        throw_on_rocsparse_error("rocsparse_get_stream", rocsparse_get_stream(handle, &stream));

        for(int i = 0; i < reps.warmup; ++i)
        {
            throw_on_rocsparse_error("warm-up call", call());
        }

        std::vector<double> times(static_cast<size_t>(reps.batches));
        stream_timer        timer(stream);
        for(double& time : times)
        {
            timer.start();
            rocsparse_status batch_status = rocsparse_status_success;
            for(int i = 0; i < reps.calls_per_batch; ++i)
            {
                const rocsparse_status status = call();
                if(status != rocsparse_status_success)
                {
                    batch_status = status;
                }
            }
            // Stop the timer before reporting, so the events stay paired.
            const double batch_time = timer.stop();
            throw_on_rocsparse_error("timed call", batch_status);
            time = batch_time / reps.calls_per_batch;
        }

        std::sort(times.begin(), times.end());
        const size_t mid = times.size() / 2;
        return (times.size() % 2 == 0) ? (times[mid] + times[mid - 1]) / 2 : times[mid];
    }

    // Wall-clock time in microseconds, after the device has finished the work
    // queued so far. For stages that do host work as well, where a stream timer
    // would miss part of the cost.
    inline double wall_time_us()
    {
        throw_on_hip_error("hipDeviceSynchronize", hipDeviceSynchronize());
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        return std::chrono::duration<double, std::micro>(now).count();
    }

    // Smallest, median and largest number of entries per row or per column.
    struct count_statistics
    {
        int64_t min    = 0;
        int64_t median = 0;
        int64_t max    = 0;
    };

    // The median of an even number of counts is the mean of the two middle
    // ones, rounded towards zero. All zero for an empty list.
    inline count_statistics statistics_of(std::vector<int64_t> counts)
    {
        count_statistics s;
        if(counts.empty())
        {
            return s;
        }
        std::sort(counts.begin(), counts.end());
        s.min    = counts.front();
        s.max    = counts.back();
        s.median = counts[counts.size() / 2];
        if(counts.size() % 2 == 0)
        {
            s.median = (s.median + counts[counts.size() / 2 - 1]) / 2;
        }
        return s;
    }

    template <typename I, typename J, typename T>
    count_statistics row_statistics(const csr_matrix<I, J, T>& A)
    {
        std::vector<int64_t> counts(static_cast<size_t>(A.m));
        for(size_t i = 0; i < counts.size(); ++i)
        {
            counts[i] = static_cast<int64_t>(A.row_ptr[i + 1] - A.row_ptr[i]);
        }
        return statistics_of(std::move(counts));
    }

    template <typename I, typename J, typename T>
    count_statistics column_statistics(const csr_matrix<I, J, T>& A)
    {
        std::vector<int64_t> counts(static_cast<size_t>(A.n), 0);
        for(const J col : A.col_ind)
        {
            ++counts[static_cast<size_t>(col - static_cast<J>(A.base))];
        }
        return statistics_of(std::move(counts));
    }
}
