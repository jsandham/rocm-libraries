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
// The GoogleTest side of the kit: the only kit header that includes gtest.
// It adapts the plain results of the other headers to assertions and gives
// rocSPARSE and HIP status codes readable failure messages.
//
//     KIT_ASSERT_SUCCESS(rocsparse_spmv(...));
//     KIT_EXPECT_STATUS(rocsparse_spmv(...), rocsparse_status_invalid_pointer);
//     KIT_ASSERT_HIP_SUCCESS(hipDeviceSynchronize());
//     EXPECT_TRUE(rocsparse_kit::is_near(expected, actual));
//
#pragma once

#include "compare.hpp"

#include "rocsparse.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <vector>

namespace rocsparse_kit
{
    // Element-wise comparison within the default tolerance of T (or a given
    // one). On failure the message has the number of mismatches and the first
    // and the worst one, once, however many elements differ.
    template <typename T>
    ::testing::AssertionResult is_near(const std::vector<T>& expected,
                                       const std::vector<T>& actual,
                                       double tolerance = numeric_traits<T>::tolerance)
    {
        const mismatch_report report = compare_near(expected, actual, tolerance);
        if(report.ok())
        {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure() << report.detail;
    }

    template <typename T>
    ::testing::AssertionResult is_equal(const std::vector<T>& expected,
                                        const std::vector<T>& actual)
    {
        const mismatch_report report = compare_exact(expected, actual);
        if(report.ok())
        {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure() << report.detail;
    }

    inline ::testing::AssertionResult
        has_status(const char* call, rocsparse_status actual, rocsparse_status expected)
    {
        if(actual == expected)
        {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure()
               << call << " returned " << rocsparse_get_status_name(actual) << ", expected "
               << rocsparse_get_status_name(expected);
    }

    inline ::testing::AssertionResult hip_succeeded(const char* call, hipError_t status)
    {
        if(status == hipSuccess)
        {
            return ::testing::AssertionSuccess();
        }
        // Consume the error so that it is not reported again by the next test.
        (void)hipGetLastError();
        return ::testing::AssertionFailure() << call << " failed: " << hipGetErrorString(status);
    }
}

// The names carry a KIT_ prefix because clients/include/rocsparse_test.hpp
// already defines EXPECT_ROCSPARSE_STATUS for the YAML-driven tests.
#define KIT_EXPECT_STATUS(call, expected) \
    EXPECT_TRUE(rocsparse_kit::has_status(#call, (call), (expected)))

#define KIT_ASSERT_STATUS(call, expected) \
    ASSERT_TRUE(rocsparse_kit::has_status(#call, (call), (expected)))

#define KIT_ASSERT_SUCCESS(call) KIT_ASSERT_STATUS(call, rocsparse_status_success)

#define KIT_ASSERT_HIP_SUCCESS(call) ASSERT_TRUE(rocsparse_kit::hip_succeeded(#call, (call)))
