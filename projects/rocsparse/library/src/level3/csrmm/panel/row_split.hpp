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

#include "rocsparse_grid.hpp"
#include "rocsparse_utility.hpp"

#include "../../csrmm_device_row_split.h"
#include "../../rocsparse_csrmm.hpp"
#include "rocsparse_common.h"

namespace rocsparse
{
    template <typename T, typename I, typename J, typename A, typename B, typename C>
    rocsparse_status csrmm_template_row_split(rocsparse_handle    handle,
                                              rocsparse_operation trans_A,
                                              rocsparse_operation trans_B,
                                              J                   m,
                                              J                   n,
                                              J                   k,
                                              I                   nnz,
                                              int64_t             offsets_batch_stride_A,
                                              int64_t             columns_values_batch_stride_A,
                                              const T*            alpha_device_host,
                                              const rocsparse_mat_descr descr,
                                              const A*                  csr_val,
                                              const I*                  csr_row_ptr,
                                              const J*                  csr_col_ind,
                                              const B*                  dense_B,
                                              int64_t                   ldb,
                                              int64_t                   batch_stride_B,
                                              rocsparse_order           order_B,
                                              const T*                  beta_device_host,
                                              C*                        dense_C,
                                              int64_t                   ldc,
                                              J                         batch_count_C,
                                              int64_t                   batch_stride_C,
                                              rocsparse_order           order_C,
                                              bool                      force_conj_A,
                                              int64_t                   max_row_nnz)
    {
        ROCSPARSE_ROUTINE_TRACE;

        const bool conj_A   = (trans_A == rocsparse_operation_conjugate_transpose || force_conj_A);
        const bool conj_B   = (trans_B == rocsparse_operation_conjugate_transpose);
        const bool column_B = rocsparse::csrmm_column_B(trans_B, order_B);
        const csrmm_batch batch{batch_count_C,
                                offsets_batch_stride_A,
                                columns_values_batch_stride_A,
                                batch_stride_B,
                                batch_stride_C};
        if(trans_A != rocsparse_operation_none)
        {
            RETURN_IF_ROCSPARSE_ERROR(rocsparse::scale_2d_array(handle,
                                                                k,
                                                                n,
                                                                ldc,
                                                                batch_count_C,
                                                                batch_stride_C,
                                                                beta_device_host,
                                                                dense_C,
                                                                order_C));
            const bool    column_C = order_C == rocsparse_order_column;
            const int64_t c_row    = column_C ? 1 : ldc;
            const int64_t c_col    = column_C ? ldc : 1;
            const int64_t size_C
                = (batch_count_C - 1) * batch_stride_C + (k - 1) * c_row + (n - 1) * c_col + 1;
            constexpr uint32_t block = 256;
            RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                (rocsparse::csrmm_transpose_kernel),
                dim3(get_grid_size_x(handle, rocsparse::ceil_div(m, block / 8), block),
                     get_grid_size_y(handle, rocsparse::ceil_div(n, 4)),
                     get_grid_size_z(handle, batch_count_C)),
                dim3(block),
                0,
                handle->stream,
                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                handle->pointer_mode == rocsparse_pointer_mode_host,
                conj_A,
                conj_B,
                m,
                n,
                csr_row_ptr,
                csr_col_ind,
                csr_val,
                dense_B,
                column_B ? 1 : ldb,
                column_B ? ldb : 1,
                dense_C,
                c_row,
                c_col,
                size_C,
                descr->base,
                batch);
            return rocsparse_status_success;
        }
        auto launch = [&](auto tile, auto layout) {
            return csrmm_panel_launch<decltype(tile)>(handle,
                                                      m,
                                                      n,
                                                      conj_A,
                                                      conj_B,
                                                      alpha_device_host,
                                                      csr_row_ptr,
                                                      csr_col_ind,
                                                      csr_val,
                                                      dense_B,
                                                      ldb,
                                                      beta_device_host,
                                                      dense_C,
                                                      ldc,
                                                      order_C,
                                                      descr->base,
                                                      static_cast<const J*>(nullptr),
                                                      static_cast<const T*>(nullptr),
                                                      layout);
        };
        if constexpr(csrmm_panel_tuned<I, J, A>)
        {
            if(batch_count_C == 1 && rocsparse::csrmm_use_gfx1250_tiles(handle))
            {
                // This is only a tile preference. Never fetch a device
                // scalar on the host; all tiles handle any beta at replay.
                const bool accumulate
                    = handle->pointer_mode == rocsparse_pointer_mode_host && *beta_device_host != 0;
                auto tuned = [&](auto tile) { return launch(tile, std::false_type{}); };
                return csrmm_dispatch_tuned<C>(column_B,
                                               order_C == rocsparse_order_column,
                                               accumulate,
                                               m,
                                               n,
                                               k,
                                               nnz,
                                               max_row_nnz,
                                               tuned);
            }
        }
        return csrmm_dispatch_panel_basic<A>(
            column_B, m, n, nnz, [&](auto tile) { return launch(tile, batch); });
    }
}

#define ROCSPARSE_CSRMM_INSTANTIATE_ROW(TTYPE, ITYPE, JTYPE, ATYPE, BTYPE, CTYPE) \
    template rocsparse_status rocsparse::csrmm_template_row_split(                \
        rocsparse_handle          handle,                                         \
        rocsparse_operation       trans_A,                                        \
        rocsparse_operation       trans_B,                                        \
        JTYPE                     m,                                              \
        JTYPE                     n,                                              \
        JTYPE                     k,                                              \
        ITYPE                     nnz,                                            \
        int64_t                   offsets_batch_stride_A,                         \
        int64_t                   columns_values_batch_stride_A,                  \
        const TTYPE*              alpha_device_host,                              \
        const rocsparse_mat_descr descr,                                          \
        const ATYPE*              csr_val,                                        \
        const ITYPE*              csr_row_ptr,                                    \
        const JTYPE*              csr_col_ind,                                    \
        const BTYPE*              dense_B,                                        \
        int64_t                   ldb,                                            \
        int64_t                   batch_stride_B,                                 \
        rocsparse_order           order_B,                                        \
        const TTYPE*              beta_device_host,                               \
        CTYPE*                    dense_C,                                        \
        int64_t                   ldc,                                            \
        JTYPE                     batch_count_C,                                  \
        int64_t                   batch_stride_C,                                 \
        rocsparse_order           order_C,                                        \
        bool                      force_conj_A,                                   \
        int64_t                   max_row_nnz)
