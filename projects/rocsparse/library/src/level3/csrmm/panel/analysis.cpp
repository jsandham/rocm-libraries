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

#include "rocsparse_control.hpp"
#include "rocsparse_grid.hpp"
#include "rocsparse_utility.hpp"

#include "../../csrmm_device_nnz_split.h"
#include "../../rocsparse_csrmm.hpp"
#include "rocsparse_common.h"

namespace rocsparse
{
    // Segmentation depends only on the two index types, not the value or
    // accumulation type. Broadcast A has only one table.
    template <typename I, typename J>
    rocsparse_status csrmm_analysis_template_nnz_split(rocsparse_handle     handle,
                                                       J                    m,
                                                       I                    nnz,
                                                       int64_t              batch_count,
                                                       int64_t              offsets_stride,
                                                       rocsparse_index_base base,
                                                       const I*             offsets,
                                                       void*                temp_buffer)
    {
        ROCSPARSE_ROUTINE_TRACE;
        if(temp_buffer == nullptr)
        {
            RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_invalid_pointer);
        }
        const I            blocks = (nnz - 1) / csrmm_chunk_size + 1;
        constexpr uint32_t block  = 256;
        RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
            (rocsparse::csrmmnn_nnz_split_compute_row_limits<block, csrmm_chunk_size>),
            dim3(get_grid_size_x(handle, rocsparse::ceil_div(blocks, block), block),
                 get_grid_size_y(handle, batch_count)),
            dim3(block),
            0,
            handle->stream,
            m,
            blocks,
            batch_count,
            offsets_stride,
            csrmm_limits_stride(blocks),
            offsets,
            static_cast<J*>(temp_buffer),
            base);
        return rocsparse_status_success;
    }

}

#define INSTANTIATE_ANALYSIS(I, J)                                          \
    template rocsparse_status rocsparse::csrmm_analysis_template_nnz_split( \
        rocsparse_handle, J, I, int64_t, int64_t, rocsparse_index_base, const I*, void*)

INSTANTIATE_ANALYSIS(int32_t, int32_t);
INSTANTIATE_ANALYSIS(int64_t, int32_t);
INSTANTIATE_ANALYSIS(int64_t, int64_t);
#undef INSTANTIATE_ANALYSIS
