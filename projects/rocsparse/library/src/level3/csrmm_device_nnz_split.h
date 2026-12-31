/*! \file */
/* ************************************************************************
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "rocsparse_common.hpp"

namespace rocsparse
{
    template <unsigned int BLOCKSIZE, unsigned int NNZ_PER_BLOCK, typename I, typename J>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void csrmmnn_nnz_split_compute_row_limits(J       m,
                                              I       nblocks,
                                              int64_t batches,
                                              int64_t offsets_stride,
                                              int64_t limits_stride,
                                              const I* __restrict__ offsets,
                                              J* __restrict__ limits,
                                              rocsparse_index_base idx_base)
    {
        // grid.x is sized from the 64-bit nblocks and clamped against the hardware
        // limit at the launch site, so grid-stride over the full count and keep the
        // flattened index 64-bit (AISPARSE-672). This kernel has no barriers, so the
        // per-thread bound is harmless; the loop replaces the early return, which
        // would otherwise strand the strided iterations.
        const int64_t stride = static_cast<int64_t>(BLOCKSIZE) * hipGridDim_x;

        for(int64_t batch = hipBlockIdx_y; batch < batches; batch += hipGridDim_y)
        {
            const I* csr_row_ptr = offsets + batch * offsets_stride;
            J*       row_limits  = limits + batch * limits_stride;
            for(int64_t gid = hipThreadIdx_x + static_cast<int64_t>(BLOCKSIZE) * hipBlockIdx_x;
                gid < static_cast<int64_t>(nblocks);
                gid += stride)
            {
                const I s0 = static_cast<I>(NNZ_PER_BLOCK * gid);

                // The owner is the last row starting at or before s0.
                // Search through equal offsets to skip empty rows here,
                // once, rather than on every compute and column panel.
                J left  = 0;
                J right = m;
                while(right - left > 1)
                {
                    const J mid = left + (right - left) / 2;
                    if((csr_row_ptr[mid] - idx_base) <= s0)
                    {
                        left = mid;
                    }
                    else
                    {
                        right = mid;
                    }
                }

                row_limits[gid] = left;
            }
        }
    }
}
