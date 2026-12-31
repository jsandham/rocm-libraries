/*! \file */
/* ************************************************************************
 * Copyright (C) 2021-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#pragma once
#include "csrmm_device_panel.h"

namespace rocsparse
{
    // op(A) = A^T or A^H. A source row contributes to several output
    // rows, so scale C once before this scatter. Effective B and C strides
    // keep all four dense-layout pairs in the same kernel.
    template <typename T, typename I, typename J, typename A, typename C>
    __global__ void csrmm_transpose_kernel(ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                           bool is_host_mode,
                                           bool conj_A,
                                           bool conj_B,
                                           J    m,
                                           J    n,
                                           const I* __restrict__ offsets,
                                           const J* __restrict__ indices,
                                           const A* __restrict__ values,
                                           const A* __restrict__ b,
                                           int64_t b_row,
                                           int64_t b_col,
                                           C* __restrict__ c,
                                           int64_t              c_row,
                                           int64_t              c_col,
                                           int64_t              size_C,
                                           rocsparse_index_base base,
                                           csrmm_batch          strides)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        if(alpha == 0)
        {
            return;
        }
        using index              = std::make_unsigned_t<J>;
        using offset             = std::make_unsigned_t<I>;
        constexpr uint32_t lanes = 8;
        constexpr uint32_t width = 4;
        const uint32_t     rows  = hipBlockDim_x / lanes;
        for(int64_t batch = hipBlockIdx_z; batch < strides.count; batch += hipGridDim_z)
        {
            const I* ptr = offsets + batch * strides.offsets_A;
            for(index row = index(hipBlockIdx_x) * rows + hipThreadIdx_x / lanes; row < index(m);
                row += index(hipGridDim_x) * rows)
            {
                const offset first = ptr[row] - base;
                const offset end   = ptr[row + 1] - base;
                for(index col = index(hipBlockIdx_y) * width; col < index(n);
                    col += index(hipGridDim_y) * width)
                {
                    T panel[width];
#pragma unroll
                    for(uint32_t i = 0; i < width; ++i)
                    {
                        if(col + i < index(n))
                        {
                            panel[i] = rocsparse::conj_val(
                                static_cast<T>(
                                    b[batch * strides.b + row * b_row + (col + i) * b_col]),
                                conj_B);
                        }
                    }
                    for(offset j = first + hipThreadIdx_x % lanes; j < end; j += lanes)
                    {
                        const int64_t p    = batch * strides.entries_A + j;
                        const J       dest = indices[p] - base;
                        const T       val
                            = alpha * rocsparse::conj_val(static_cast<T>(values[p]), conj_A);
#pragma unroll
                        for(uint32_t i = 0; i < width; ++i)
                        {
                            if(col + i < index(n))
                            {
                                // Use the complete allocation for packed atomics:
                                // adjacent odd-length batches can share a word.
                                rocsparse::atomic_add(c,
                                                      batch * strides.c + dest * c_row
                                                          + (col + i) * c_col,
                                                      size_C,
                                                      static_cast<C>(val * panel[i]));
                            }
                        }
                    }
                }
            }
        }
    }
}
