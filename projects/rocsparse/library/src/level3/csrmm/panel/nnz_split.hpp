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

#include "rocsparse_control.hpp"
#include "rocsparse_grid.hpp"
#include "rocsparse_utility.hpp"

#include "../../csrmm_device_panel.h"
#include "../../rocsparse_csrmm.hpp"
#include "rocsparse_common.h"

namespace rocsparse
{
    template <typename T, typename I, typename J, typename A, typename B, typename C>
    rocsparse_status csrmm_template_nnz_split(rocsparse_handle    handle,
                                              rocsparse_operation trans_B,
                                              J                   m,
                                              J                   n,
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
                                              void*                     temp_buffer,
                                              bool                      force_conj_A,
                                              int64_t                   max_row_nnz)
    {
        ROCSPARSE_ROUTINE_TRACE;

        const bool conj_A = force_conj_A;
        const bool conj_B = (trans_B == rocsparse_operation_conjugate_transpose);

        if(temp_buffer == nullptr)
        {
            RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_invalid_pointer);
        }
        const bool        column_B = rocsparse::csrmm_column_B(trans_B, order_B);
        const I           blocks   = (nnz - 1) / csrmm_chunk_size + 1;
        const int64_t     stride   = csrmm_limits_stride(blocks);
        auto*             limits   = static_cast<J*>(temp_buffer);
        auto*             partials = reinterpret_cast<T*>(limits + stride * batch_count_C);
        const csrmm_batch batch{batch_count_C,
                                offsets_batch_stride_A,
                                columns_values_batch_stride_A,
                                batch_stride_B,
                                batch_stride_C,
                                offsets_batch_stride_A ? stride : 0,
                                int64_t(blocks) * n};
        auto              run = [&](auto split, auto finish, auto layout) -> rocsparse_status {
            auto chunks = [&](T* output, int64_t ld) {
                if(nnz < csrmm_chunk_size)
                {
                    return rocsparse_status_success;
                }
                return csrmm_panel_launch<decltype(split), csrmm_pass::split, csrmm_chunk_size>(
                    handle,
                    blocks,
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
                    output,
                    ld,
                    rocsparse_order_row,
                    descr->base,
                    limits,
                    static_cast<const T*>(nullptr),
                    layout);
            };
            auto rows = [&]() {
                return csrmm_panel_launch<decltype(finish), csrmm_pass::finish, csrmm_chunk_size>(
                    handle,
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
                    partials,
                    layout);
            };
            if constexpr(std::is_same_v<decltype(layout), csrmm_atomic>)
            {
                // Apply beta exactly once before any chunk updates C.
                RETURN_IF_ROCSPARSE_ERROR(rows());
                return chunks(dense_C, ldc);
            }
            else
            {
                RETURN_IF_ROCSPARSE_ERROR(chunks(partials, n));
                return rows();
            }
        };
        if constexpr(csrmm_panel_tuned<I, J, A>)
        {
            if(batch_count_C == 1 && rocsparse::csrmm_use_gfx1250_tiles(handle))
            {
                if constexpr(std::is_same_v<C, float>)
                {
                    if(!column_B && order_C == rocsparse_order_row)
                    {
                        return csrmm_dispatch_atomic(m, n, nnz, [&](auto split, auto finish) {
                            return run(split, finish, csrmm_atomic{});
                        });
                    }
                }
                auto launch = [&](auto split, auto finish) {
                    return run(split, finish, std::false_type{});
                };
                return csrmm_dispatch_split_tuned(
                    column_B, order_C == rocsparse_order_column, m, n, nnz, max_row_nnz, launch);
            }
        }
        return csrmm_dispatch_panel_basic<A>(column_B, m, n, nnz, [&](auto finish) {
            using tile = decltype(finish);
            return run(csrmm_tile<32, 1, tile::width, tile::column>{}, finish, batch);
        });
    }
}

#define ROCSPARSE_CSRMM_INSTANTIATE_NNZ(TTYPE, ITYPE, JTYPE, ATYPE, BTYPE, CTYPE) \
    template rocsparse_status rocsparse::csrmm_template_nnz_split(                \
        rocsparse_handle          handle,                                         \
        rocsparse_operation       trans_B,                                        \
        JTYPE                     m,                                              \
        JTYPE                     n,                                              \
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
        void*                     temp_buffer,                                    \
        bool                      force_conj_A,                                   \
        int64_t                   max_row_nnz)
