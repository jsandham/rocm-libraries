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
// Host-side sparse matrices for the plain GoogleTest integration tests and the
// benchmarks: structs of std::vector and nothing else. There is no host/device
// duality here. A test that needs the data on the device copies each array into
// a rocsparse_kit::device_buffer (hipMalloc + hipMemcpy) and says so in its body.
//
#pragma once

#include "rocsparse-types.h"

#include <cstdint>
#include <vector>

namespace rocsparse_kit
{
    // I indexes non-zeros (row_ptr), J indexes rows and columns (col_ind), T is
    // the value type. Indices already include `base`.
    template <typename I, typename J, typename T>
    struct csr_matrix
    {
        J                    m{};
        J                    n{};
        I                    nnz{};
        rocsparse_index_base base = rocsparse_index_base_zero;
        std::vector<I>       row_ptr; // m + 1 entries
        std::vector<J>       col_ind; // nnz entries
        std::vector<T>       val; // nnz entries
    };

    template <typename I, typename T>
    struct coo_matrix
    {
        I                    m{};
        I                    n{};
        int64_t              nnz{};
        rocsparse_index_base base = rocsparse_index_base_zero;
        std::vector<I>       row_ind; // nnz entries
        std::vector<I>       col_ind; // nnz entries
        std::vector<T>       val; // nnz entries
    };

    // Row-major order, so the conversion is a walk over the rows.
    template <typename I, typename J, typename T>
    coo_matrix<J, T> to_coo(const csr_matrix<I, J, T>& csr)
    {
        coo_matrix<J, T> coo;
        coo.m       = csr.m;
        coo.n       = csr.n;
        coo.nnz     = static_cast<int64_t>(csr.nnz);
        coo.base    = csr.base;
        coo.col_ind = csr.col_ind;
        coo.val     = csr.val;
        coo.row_ind.resize(csr.col_ind.size());
        for(J i = 0; i < csr.m; ++i)
        {
            for(I k = csr.row_ptr[i] - csr.base; k < csr.row_ptr[i + 1] - csr.base; ++k)
            {
                coo.row_ind[k] = i + static_cast<J>(csr.base);
            }
        }
        return coo;
    }
}
