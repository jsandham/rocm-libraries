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
#include "rocsparse_grid.hpp"
#include "rocsparse_utility.hpp"

#include "csrmm/row_split/kernel_declarations.h"
#include "csrmm_device_row_split.h"
#include "csrmm_device_wave32.h"
#include "rocsparse_common.h"
#include "rocsparse_csrmm.hpp"

namespace rocsparse
{
#define LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(                              \
    CSRMMNT_DIM, WFSIZE, SUBWFSIZE, LOOPS)                                                     \
    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(                                                        \
        (rocsparse::csrmmnt_row_split_subwfsize_x_loop_columns_kernel<CSRMMNT_DIM,             \
                                                                      WFSIZE,                  \
                                                                      SUBWFSIZE,               \
                                                                      LOOPS>),                 \
        dim3((m - 1) / (CSRMMNT_DIM / WFSIZE) + 1, get_grid_size_y<J>(handle, batch_count_C)), \
        dim3(CSRMMNT_DIM),                                                                     \
        0,                                                                                     \
        handle->stream,                                                                        \
        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),                          \
        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),                           \
        handle->pointer_mode == rocsparse_pointer_mode_host,                                   \
        start,                                                                                 \
        end,                                                                                   \
        m,                                                                                     \
        n,                                                                                     \
        batch_count_C,                                                                         \
        offsets_batch_stride_A,                                                                \
        columns_values_batch_stride_A,                                                         \
        ldb,                                                                                   \
        batch_stride_B,                                                                        \
        ldc,                                                                                   \
        batch_stride_C,                                                                        \
        csr_row_ptr,                                                                           \
        csr_col_ind,                                                                           \
        csr_val,                                                                               \
        dense_B,                                                                               \
        dense_C,                                                                               \
        order_C,                                                                               \
        descr->base,                                                                           \
        conj_A,                                                                                \
        conj_B);

#define LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(                           \
    CSRMMNT_DIM, WFSIZE, SUBWFSIZE, LOOPS, ...)                                                \
    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(                                                        \
        (rocsparse::csrmmnt_row_split_subwfsize_x_loop_plus_swfs_columns_kernel<CSRMMNT_DIM,   \
                                                                                WFSIZE,        \
                                                                                SUBWFSIZE,     \
                                                                                LOOPS,         \
                                                                                __VA_ARGS__>), \
        dim3((m - 1) / (CSRMMNT_DIM / WFSIZE) + 1, get_grid_size_y<J>(handle, batch_count_C)), \
        dim3(CSRMMNT_DIM),                                                                     \
        0,                                                                                     \
        handle->stream,                                                                        \
        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),                          \
        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),                           \
        handle->pointer_mode == rocsparse_pointer_mode_host,                                   \
        start,                                                                                 \
        end,                                                                                   \
        m,                                                                                     \
        n,                                                                                     \
        batch_count_C,                                                                         \
        offsets_batch_stride_A,                                                                \
        columns_values_batch_stride_A,                                                         \
        csr_row_ptr,                                                                           \
        csr_col_ind,                                                                           \
        csr_val,                                                                               \
        dense_B,                                                                               \
        ldb,                                                                                   \
        batch_stride_B,                                                                        \
        dense_C,                                                                               \
        ldc,                                                                                   \
        batch_stride_C,                                                                        \
        order_C,                                                                               \
        descr->base,                                                                           \
        conj_A,                                                                                \
        conj_B);

#define LAUNCH_CSRMMNT_ROW_SPLIT_REMAINDER(CSRMMNT_DIM, WFSIZE, SUBWFSIZE)                      \
    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(                                                         \
        (rocsparse::csrmmnt_row_split_shared_remainder_kernel<CSRMMNT_DIM, WFSIZE, SUBWFSIZE>), \
        dim3((m - 1) / (CSRMMNT_DIM / WFSIZE) + 1, get_grid_size_y<J>(handle, batch_count_C)),  \
        dim3(CSRMMNT_DIM),                                                                      \
        0,                                                                                      \
        handle->stream,                                                                         \
        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),                           \
        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),                            \
        handle->pointer_mode == rocsparse_pointer_mode_host,                                    \
        conj_A,                                                                                 \
        conj_B,                                                                                 \
        start,                                                                                  \
        end,                                                                                    \
        m,                                                                                      \
        n,                                                                                      \
        batch_count_C,                                                                          \
        offsets_batch_stride_A,                                                                 \
        columns_values_batch_stride_A,                                                          \
        csr_row_ptr,                                                                            \
        csr_col_ind,                                                                            \
        csr_val,                                                                                \
        dense_B,                                                                                \
        ldb,                                                                                    \
        batch_stride_B,                                                                         \
        dense_C,                                                                                \
        ldc,                                                                                    \
        batch_stride_C,                                                                         \
        order_C,                                                                                \
        descr->base);

    template <typename I, typename J, typename A, typename B, typename C, typename T>
    rocsparse_status csrmmnn_template_row_split(rocsparse_handle handle,
                                                bool             conj_A,
                                                bool             conj_B,
                                                J                m,
                                                J                n,
                                                J                k,
                                                I                nnz,
                                                J                batch_count_A,
                                                int64_t          offsets_batch_stride_A,
                                                int64_t          columns_values_batch_stride_A,
                                                const T*         alpha_device_host,
                                                const rocsparse_mat_descr descr,
                                                const A*                  csr_val,
                                                const I*                  csr_row_ptr,
                                                const J*                  csr_col_ind,
                                                const B*                  dense_B,
                                                int64_t                   ldb,
                                                J                         batch_count_B,
                                                int64_t                   batch_stride_B,
                                                const T*                  beta_device_host,
                                                C*                        dense_C,
                                                int64_t                   ldc,
                                                J                         batch_count_C,
                                                int64_t                   batch_stride_C,
                                                rocsparse_order           order_C)
    {
        ROCSPARSE_ROUTINE_TRACE;

        // At width 32 all four eight-column panels are full. Use the register
        // reduction below instead of staging these short row grids in LDS.
        const bool use_panels = csrmm_wave32_tuned<I, J, A> && n == 32 && m <= 4096
                                && batch_count_C == 1 && rocsparse::csrmm_use_gfx1250_tiles(handle);
        if(n <= 32 && !use_panels)
        {
#define CSRMMNN_DIM 256
#define WF_SIZE 8
            RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                (rocsparse::csrmmnn_row_split_shared_kernel<CSRMMNN_DIM, WF_SIZE>),
                dim3((m - 1) / (CSRMMNN_DIM / WF_SIZE) + 1,
                     get_grid_size_y<J>(handle, (n - 1) / WF_SIZE + 1),
                     get_grid_size_z<J>(handle, batch_count_C)),
                dim3(CSRMMNN_DIM),
                0,
                handle->stream,
                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                handle->pointer_mode == rocsparse_pointer_mode_host,
                conj_A,
                conj_B,
                m,
                n,
                batch_count_C,
                offsets_batch_stride_A,
                columns_values_batch_stride_A,
                csr_row_ptr,
                csr_col_ind,
                csr_val,
                dense_B,
                ldb,
                batch_stride_B,
                dense_C,
                ldc,
                batch_stride_C,
                order_C,
                descr->base);
#undef CSRMMNN_DIM
#undef WF_SIZE
        }
        else
        {
#define CSRMMNN_DIM 256
#define SUB_WF_SIZE 8
            J start = 0;
            J end   = n - n % 8;

            if((end - start) > 0)
            {
                RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                    (rocsparse::csrmmnn_row_split_kernel<CSRMMNN_DIM, SUB_WF_SIZE, 8>),
                    dim3((m - 1) / (CSRMMNN_DIM / SUB_WF_SIZE) + 1,
                         get_grid_size_y<J>(handle, ((end - start) - 1) / 8 + 1),
                         get_grid_size_z<J>(handle, batch_count_C)),
                    dim3(CSRMMNN_DIM),
                    0,
                    handle->stream,
                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                    handle->pointer_mode == rocsparse_pointer_mode_host,
                    conj_A,
                    conj_B,
                    start,
                    m,
                    n,
                    batch_count_C,
                    offsets_batch_stride_A,
                    columns_values_batch_stride_A,
                    csr_row_ptr,
                    csr_col_ind,
                    csr_val,
                    dense_B,
                    ldb,
                    batch_stride_B,
                    dense_C,
                    ldc,
                    batch_stride_C,
                    order_C,
                    descr->base);
            }

            start = end;
            end   = n;

            if((end - start) > 0)
            {
                RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                    (rocsparse::csrmmnn_row_split_kernel<CSRMMNN_DIM, SUB_WF_SIZE, 1>),
                    dim3((m - 1) / (CSRMMNN_DIM / SUB_WF_SIZE) + 1,
                         get_grid_size_y<J>(handle, ((end - start) - 1) / 1 + 1),
                         get_grid_size_z<J>(handle, batch_count_C)),
                    dim3(CSRMMNN_DIM),
                    0,
                    handle->stream,
                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                    handle->pointer_mode == rocsparse_pointer_mode_host,
                    conj_A,
                    conj_B,
                    start,
                    m,
                    n,
                    batch_count_C,
                    offsets_batch_stride_A,
                    columns_values_batch_stride_A,
                    csr_row_ptr,
                    csr_col_ind,
                    csr_val,
                    dense_B,
                    ldb,
                    batch_stride_B,
                    dense_C,
                    ldc,
                    batch_stride_C,
                    order_C,
                    descr->base);
            }
#undef SUB_WF_SIZE
#undef CSRMMNN_DIM
        }

        return rocsparse_status_success;
    }

    // G x L x W: reduce G nonzeros in parallel, with L lanes each producing
    // W consecutive columns. Return continue to use the generic row-split path.
    template <typename C, typename Launch>
    static rocsparse_status csrmm_dispatch_wave32(bool    column,
                                                  bool    column_C,
                                                  int32_t m,
                                                  int32_t n,
                                                  int32_t k,
                                                  int32_t nnz,
                                                  int64_t peak,
                                                  Launch  launch)
    {
        const int64_t output_size = int64_t(m) * n;
        const bool    short_rows  = nnz <= 16LL * m;
        const bool regular = peak > 0 && (peak <= 8 || (peak <= 16 && 8LL * nnz >= 7 * peak * m));
        if(column && !column_C && m > 4096)
        {
            // Spread row-major stores across columns. The generic kernel
            // wins on small grids, short rows and very thin tails.
            if(short_rows && n > 1 && n < 16)
            {
                return rocsparse_status_continue;
            }
            if(n >= 16)
            {
                // For short rows a scattered FP32 store costs more than
                // the panel saves. Low precision halves that traffic.
                const bool dense_rows = nnz >= 64LL * m;
                if(8LL * k < m || (dense_rows && n >= 32 && (m <= 32768 || n % 8 == 1))
                   || (!dense_rows && (n < 40 || std::is_same_v<C, float>)))
                {
                    return rocsparse_status_continue;
                }
                return n < 64 ? launch(csrmm_tile<4, 2, 4, true>{})
                              : launch(csrmm_tile<4, 2, 8, true>{});
            }
        }
        if(column)
        {
            if(m > 4096 && peak > 0 && 8LL * k >= m)
            {
                // A bound on the longest row lets us pack short rows into
                // a wave without serializing the occasional long row.
                if(regular)
                {
                    if(n >= 8)
                    {
                        return launch(csrmm_tile<1, 1, 8, true>{});
                    }
                    if(n >= 4)
                    {
                        return launch(csrmm_tile<1, 1, 4, true>{});
                    }
                }
                if(n >= 8 && peak <= 32 && nnz < 6LL * m && (n % 8 == 0 || n % 8 >= 4))
                {
                    return launch(csrmm_tile<2, 1, 8, true>{});
                }
                if(n >= 32 && !short_rows && (peak <= 1024 || nnz > 32LL * m))
                {
                    return peak > 256 || nnz > 64LL * m ? launch(csrmm_tile<8, 1, 8, true>{})
                                                        : launch(csrmm_tile<4, 1, 8, true>{});
                }
            }
            // Column-major B is strided across the panel. For large grids of
            // short rows keep the shared kernel instead of rereading the CSR.
            if(n < 4)
            {
                if(m <= 1024)
                {
                    return launch(csrmm_tile<32, 1, 1, true>{});
                }
                if(n == 1 || m <= 4096 || nnz > 32LL * m)
                {
                    return launch(csrmm_tile<8, 1, 1, true>{});
                }
            }
            else if(n < 32 && (m <= 2048 || !short_rows))
            {
                if(m <= 128 || (m <= 512 && !short_rows))
                {
                    return launch(csrmm_tile<32, 1, 4, true>{});
                }
                // Avoid rereading short rows for just one extra column or
                // for a large rectangular B with limited cache reuse.
                if(m >= 16384 && (k > 2LL * m || (nnz <= 48LL * m && (n % 4 == 1 || n <= 8))))
                {
                    return rocsparse_status_continue;
                }
                return short_rows ? launch(csrmm_tile<4, 1, 4, true>{})
                                  : launch(csrmm_tile<8, 1, 4, true>{});
            }
            else if(n > 32 && n % 8 != 0)
            {
                if(!column_C && output_size > 32768 && (nnz < 128LL * m || m > 1024))
                {
                    return rocsparse_status_continue;
                }
                // Fuse the tail when a second launch or another traversal
                // of a long row is costly. Aligned panels already launch once.
                if(output_size <= 65536 || nnz > 64LL * m)
                {
                    if(short_rows && output_size > 32768)
                    {
                        return launch(csrmm_tile<4, 1, 8, true>{});
                    }
                    return launch(csrmm_tile<8, 1, 8, true>{});
                }
                if(output_size <= 131072)
                {
                    return launch(csrmm_tile<4, 1, 8, true>{});
                }
            }
            return rocsparse_status_continue;
        }

        // For column-major C, trade panel width for coalescing across rows.
        if(column_C && m >= 1024 && n >= 16)
        {
            if((m > 4096 && n >= 64) || (m > 2048 && regular))
            {
                return short_rows ? launch(csrmm_tile<1, 4, 8>{}) : launch(csrmm_tile<2, 4, 8>{});
            }
            if(n < 64 && n != 32)
            {
                return rocsparse_status_continue;
            }
        }

        // With a tight bound on the row length the intermediate widths
        // also benefit from sharing a wave across several complete rows.
        if(m > 4096 && peak > 0 && peak <= 8 && n >= 16 && n <= 64)
        {
            return n <= 32 ? launch(csrmm_tile<1, 4, 8>{}) : launch(csrmm_tile<1, 8, 8>{});
        }
        // Small grids need more independent waves, not more columns per wave.
        // For sparse rows, switch to a 32-column panel earlier to fill the lanes.
        const bool few_rows
            = m <= 128 || (m <= 512 && nnz > 32LL * m) || (m <= 1024 && peak >= 256);
        if(few_rows || (m <= 4096 && (n >= 64 || n == 32)))
        {
            if(n < 8)
            {
                return launch(csrmm_tile<32, 1, 1>{});
            }
            if(output_size <= (short_rows ? 65536 : 131072))
            {
                return n % 8 == 0 ? launch(csrmm_tile<32, 1, 8, false, true>{})
                                  : launch(csrmm_tile<32, 1, 8>{});
            }
            return n % 32 == 0 ? launch(csrmm_tile<8, 4, 8, false, true>{})
                               : launch(csrmm_tile<8, 4, 8>{});
        }

        // Narrow outputs: pack multiple independent rows into each wave.
        if(n == 1)
        {
            return m <= 1024 ? launch(csrmm_tile<32, 1, 1>{}) : launch(csrmm_tile<8, 1, 1>{});
        }
        if(n < 4)
        {
            return launch(csrmm_tile<4, 2, 2>{});
        }
        if(n <= 8)
        {
            return launch(csrmm_tile<4, 2, 4>{});
        }
        if(n <= 16)
        {
            if(n == 16 && nnz <= 32LL * m && m <= 65536)
            {
                return rocsparse_status_continue;
            }
            return launch(csrmm_tile<4, 2, 8>{});
        }
        // A nearly full final vector amortizes the extra reduction lanes.
        if(m > 4096 && n < 32 && n % 8 >= 6 && nnz > 32LL * m && nnz <= 128LL * m)
        {
            return launch(csrmm_tile<4, 4, 8>{});
        }
        if(n < 64 && (n % 8 != 0 || n == 24))
        {
            // The generic exact-width kernels often beat an underfilled
            // vector panel when the full output already fits a single tile.
            const bool use_tile = (m <= 2048 || (m <= 4096 && n < 32)) && nnz >= 96LL * m;
            return use_tile ? launch(csrmm_tile<8, 4, 8>{}) : rocsparse_status_continue;
        }
        if(n == 32)
        {
            return launch(csrmm_tile<4, 4, 8>{});
        }
        if(n <= 64)
        {
            return short_rows ? launch(csrmm_tile<2, 8, 8>{}) : launch(csrmm_tile<4, 8, 8>{});
        }
        // On wide outputs, trade reduction parallelism for reuse of CSR
        // offsets and values. A very short row needs no cross-lane reduction.
        // Use a 64-column tile if a single wide panel would be underfilled,
        // or if the last 256-column panel would be at most a quarter full.
        if(nnz <= 32LL * m && (n <= 192 || (n - 1) % 256 < 64))
        {
            return launch(csrmm_tile<1, 8, 8>{});
        }
        if(short_rows)
        {
            return launch(csrmm_tile<1, 32, 8>{});
        }
        if(nnz <= 32LL * m)
        {
            return launch(csrmm_tile<2, 16, 8>{});
        }
        return launch(csrmm_tile<2, 8, 8>{});
    }

    template <typename I, typename J, typename A, typename B, typename C, typename T>
    rocsparse_status csrmmnt_template_row_split(rocsparse_handle handle,
                                                bool             conj_A,
                                                bool             conj_B,
                                                J                m,
                                                J                n,
                                                J                k,
                                                I                nnz,
                                                J                batch_count_A,
                                                int64_t          offsets_batch_stride_A,
                                                int64_t          columns_values_batch_stride_A,
                                                const T*         alpha_device_host,
                                                const rocsparse_mat_descr descr,
                                                const A*                  csr_val,
                                                const I*                  csr_row_ptr,
                                                const J*                  csr_col_ind,
                                                const B*                  dense_B,
                                                int64_t                   ldb,
                                                J                         batch_count_B,
                                                int64_t                   batch_stride_B,
                                                const T*                  beta_device_host,
                                                C*                        dense_C,
                                                int64_t                   ldc,
                                                J                         batch_count_C,
                                                int64_t                   batch_stride_C,
                                                rocsparse_order           order_C)
    {
        ROCSPARSE_ROUTINE_TRACE;

        J start = 0;
        J end   = n;

        while((end - start) >= 16)
        {
            J num_cols = (end - start);

            // Launch appropriate kernel depending on row nnz of A
            if(num_cols >= 64)
            {
                end = start + (num_cols - (num_cols % (8 * 8)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 8);
            }
            else if(num_cols >= 63)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 4, 2, 1);
            }
            else if(num_cols >= 62)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 4, 2);
            }
            else if(num_cols >= 61)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 4, 1);
            }
            else if(num_cols >= 60)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 4);
            }
            else if(num_cols >= 59)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 2, 1);
            }
            else if(num_cols >= 58)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 2);
            }
            else if(num_cols >= 57)
            {
                end = start + (num_cols - (num_cols % (8 * 7 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 7, 1);
            }
            else if(num_cols >= 56)
            {
                end = start + (num_cols - (num_cols % (8 * 7)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 7);
            }

            else if(num_cols >= 55)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 4, 2, 1);
            }
            else if(num_cols >= 54)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 4, 2);
            }
            else if(num_cols >= 53)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 4, 1);
            }
            else if(num_cols >= 52)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 4);
            }
            else if(num_cols >= 51)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 2, 1);
            }
            else if(num_cols >= 50)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 2);
            }
            else if(num_cols >= 49)
            {
                end = start + (num_cols - (num_cols % (8 * 6 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 6, 1);
            }
            else if(num_cols >= 48)
            {
                end = start + (num_cols - (num_cols % (8 * 6)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 6);
            }

            else if(num_cols >= 47)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 4, 2, 1);
            }
            else if(num_cols >= 46)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 4, 2);
            }
            else if(num_cols >= 45)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 4, 1);
            }
            else if(num_cols >= 44)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 4);
            }
            else if(num_cols >= 43)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 2, 1);
            }
            else if(num_cols >= 42)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 2);
            }
            else if(num_cols >= 41)
            {
                end = start + (num_cols - (num_cols % (8 * 5 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 5, 1);
            }
            else if(num_cols >= 40)
            {
                end = start + (num_cols - (num_cols % (8 * 5)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 5);
            }

            else if(num_cols >= 39)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 4, 2, 1);
            }
            else if(num_cols >= 38)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 4, 2);
            }
            else if(num_cols >= 37)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 4, 1);
            }
            else if(num_cols >= 36)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 4);
            }
            else if(num_cols >= 35)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 2, 1);
            }
            else if(num_cols >= 34)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 2);
            }
            else if(num_cols >= 33)
            {
                end = start + (num_cols - (num_cols % (8 * 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 4, 1);
            }
            else if(num_cols >= 32)
            {
                end = start + (num_cols - (num_cols % (8 * 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 4);
            }

            else if(num_cols >= 31)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 4, 2, 1);
            }
            else if(num_cols >= 30)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 4, 2);
            }
            else if(num_cols >= 29)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 4, 1);
            }
            else if(num_cols >= 28)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 4);
            }
            else if(num_cols >= 27)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 2, 1);
            }
            else if(num_cols >= 26)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 2);
            }
            else if(num_cols >= 25)
            {
                end = start + (num_cols - (num_cols % (8 * 3 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 3, 1);
            }
            else if(num_cols >= 24)
            {
                end = start + (num_cols - (num_cols % (8 * 3)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 3);
            }

            else if(num_cols >= 23)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 4 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 4, 2, 1);
            }
            else if(num_cols >= 22)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 4 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 4, 2);
            }
            else if(num_cols >= 21)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 4 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 4, 1);
            }
            else if(num_cols >= 20)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 4)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 4);
            }
            else if(num_cols >= 19)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 2, 1);
            }
            else if(num_cols >= 18)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 2);
            }
            else if(num_cols >= 17)
            {
                end = start + (num_cols - (num_cols % (8 * 2 + 1)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SUBWFSIZE_X_LOOP_PLUS_SWFS_COLUMNS(256, 16, 8, 2, 1);
            }
            else if(num_cols >= 16)
            {
                end = start + (num_cols - (num_cols % (8 * 2)));
                LAUNCH_CSRMMNT_ROW_SPLIT_SHARED_SUBWFSIZE_X_LOOP_COLUMNS(256, 16, 8, 2);
            }

            start = end;
            end   = n;
        }

        // Process remainder
        if((end - start) > 0)
        {
            if((end - start) <= 8)
            {
                LAUNCH_CSRMMNT_ROW_SPLIT_REMAINDER(256, 8, 8);
            }
            else if((end - start) <= 16)
            {
                LAUNCH_CSRMMNT_ROW_SPLIT_REMAINDER(256, 16, 16);
            }
        }

        return rocsparse_status_success;
    }

    template <typename I, typename J, typename A, typename B, typename C, typename T>
    rocsparse_status csrmmtn_template_row_split(rocsparse_handle handle,
                                                bool             conj_A,
                                                bool             conj_B,
                                                J                m,
                                                J                n,
                                                J                k,
                                                I                nnz,
                                                J                batch_count_A,
                                                int64_t          offsets_batch_stride_A,
                                                int64_t          columns_values_batch_stride_A,
                                                const T*         alpha_device_host,
                                                const rocsparse_mat_descr descr,
                                                const A*                  csr_val,
                                                const I*                  csr_row_ptr,
                                                const J*                  csr_col_ind,
                                                const B*                  dense_B,
                                                int64_t                   ldb,
                                                J                         batch_count_B,
                                                int64_t                   batch_stride_B,
                                                const T*                  beta_device_host,
                                                C*                        dense_C,
                                                int64_t                   ldc,
                                                J                         batch_count_C,
                                                int64_t                   batch_stride_C,
                                                rocsparse_order           order_C)
    {
        ROCSPARSE_ROUTINE_TRACE;

        // Scale C with beta
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::scale_2d_array(
            handle, k, n, ldc, batch_count_C, batch_stride_C, beta_device_host, dense_C, order_C));

#define CSRMMTN_DIM 256
#define WF_SIZE 4
        RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
            (rocsparse::csrmmtn_row_split_kernel<CSRMMTN_DIM, WF_SIZE>),
            dim3((m - 1) / (CSRMMTN_DIM / WF_SIZE) + 1,
                 get_grid_size_y<J>(handle, (n - 1) / WF_SIZE + 1),
                 get_grid_size_z<J>(handle, batch_count_C)),
            dim3(CSRMMTN_DIM),
            0,
            handle->stream,
            ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
            ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
            handle->pointer_mode == rocsparse_pointer_mode_host,
            conj_A,
            conj_B,
            m,
            n,
            k,
            batch_count_C,
            offsets_batch_stride_A,
            columns_values_batch_stride_A,
            csr_row_ptr,
            csr_col_ind,
            csr_val,
            dense_B,
            ldb,
            batch_stride_B,
            dense_C,
            ldc,
            batch_stride_C,
            order_C,
            descr->base);

#undef CSRMMTN_DIM
#undef WF_SIZE

        return rocsparse_status_success;
    }

    template <typename I, typename J, typename A, typename B, typename C, typename T>
    rocsparse_status csrmmtt_template_row_split(rocsparse_handle handle,
                                                bool             conj_A,
                                                bool             conj_B,
                                                J                m,
                                                J                n,
                                                J                k,
                                                I                nnz,
                                                J                batch_count_A,
                                                int64_t          offsets_batch_stride_A,
                                                int64_t          columns_values_batch_stride_A,
                                                const T*         alpha_device_host,
                                                const rocsparse_mat_descr descr,
                                                const A*                  csr_val,
                                                const I*                  csr_row_ptr,
                                                const J*                  csr_col_ind,
                                                const B*                  dense_B,
                                                int64_t                   ldb,
                                                J                         batch_count_B,
                                                int64_t                   batch_stride_B,
                                                const T*                  beta_device_host,
                                                C*                        dense_C,
                                                int64_t                   ldc,
                                                J                         batch_count_C,
                                                int64_t                   batch_stride_C,
                                                rocsparse_order           order_C)
    {
        ROCSPARSE_ROUTINE_TRACE;

        // Scale C with beta
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::scale_2d_array(
            handle, k, n, ldc, batch_count_C, batch_stride_C, beta_device_host, dense_C, order_C));

#define CSRMMTT_DIM 256
#define WF_SIZE 4
        RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
            (rocsparse::csrmmtt_row_split_kernel<CSRMMTT_DIM, WF_SIZE>),
            dim3((m - 1) / (CSRMMTT_DIM / WF_SIZE) + 1,
                 get_grid_size_y<J>(handle, (n - 1) / WF_SIZE + 1),
                 get_grid_size_z<J>(handle, batch_count_C)),
            dim3(CSRMMTT_DIM),
            0,
            handle->stream,
            ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
            ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
            handle->pointer_mode == rocsparse_pointer_mode_host,
            conj_A,
            conj_B,
            m,
            n,
            k,
            batch_count_C,
            offsets_batch_stride_A,
            columns_values_batch_stride_A,
            csr_row_ptr,
            csr_col_ind,
            csr_val,
            dense_B,
            ldb,
            batch_stride_B,
            dense_C,
            ldc,
            batch_stride_C,
            order_C,
            descr->base);
#undef CSRMMTT_DIM
#undef WF_SIZE

        return rocsparse_status_success;
    }

#define ROCSPARSE_CSRMM_TEMPLATE_ROW_SPLIT_IMPL(NAME) \
    NAME(handle,                                      \
         conj_A,                                      \
         conj_B,                                      \
         m,                                           \
         n,                                           \
         k,                                           \
         nnz,                                         \
         batch_count_A,                               \
         offsets_batch_stride_A,                      \
         columns_values_batch_stride_A,               \
         alpha_device_host,                           \
         descr,                                       \
         csr_val,                                     \
         csr_row_ptr,                                 \
         csr_col_ind,                                 \
         dense_B,                                     \
         ldb,                                         \
         batch_count_B,                               \
         batch_stride_B,                              \
         beta_device_host,                            \
         dense_C,                                     \
         ldc,                                         \
         batch_count_C,                               \
         batch_stride_C,                              \
         order_C);

    template <typename T, typename I, typename J, typename A, typename B, typename C>
    rocsparse_status csrmm_template_row_split(rocsparse_handle    handle,
                                              rocsparse_operation trans_A,
                                              rocsparse_operation trans_B,
                                              J                   m,
                                              J                   n,
                                              J                   k,
                                              I                   nnz,
                                              J                   batch_count_A,
                                              int64_t             offsets_batch_stride_A,
                                              int64_t             columns_values_batch_stride_A,
                                              const T*            alpha_device_host,
                                              const rocsparse_mat_descr descr,
                                              const A*                  csr_val,
                                              const I*                  csr_row_ptr,
                                              const J*                  csr_col_ind,
                                              const B*                  dense_B,
                                              int64_t                   ldb,
                                              J                         batch_count_B,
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

        const bool conj_A = (trans_A == rocsparse_operation_conjugate_transpose || force_conj_A);
        const bool conj_B = (trans_B == rocsparse_operation_conjugate_transpose);
        // Run different csrmv kernels
        if(trans_A == rocsparse_operation_none)
        {
            if(batch_count_C == 1 && m > 0 && n > 0 && rocsparse::csrmm_use_gfx1250_tiles(handle))
            {
                const bool column_B = rocsparse::csrmm_column_B(trans_B, order_B);
                auto       launch   = [&](auto config) -> rocsparse_status {
                    return csrmm_wave32_launch<decltype(config)>(handle,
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
                                                                 descr->base);
                };
                if constexpr(csrmm_wave32_tuned<I, J, A>)
                {
                    const auto status = csrmm_dispatch_wave32<C>(column_B,
                                                                 order_C == rocsparse_order_column,
                                                                 m,
                                                                 n,
                                                                 k,
                                                                 nnz,
                                                                 max_row_nnz,
                                                                 launch);
                    if(status != rocsparse_status_continue)
                    {
                        return status;
                    }
                }
                else
                {
                    return csrmm_dispatch_wave32_basic<A>(column_B, n, launch);
                }
            }

            if((order_B == rocsparse_order_column && trans_B == rocsparse_operation_none)
               || (order_B == rocsparse_order_row && trans_B == rocsparse_operation_transpose)
               || (order_B == rocsparse_order_row
                   && trans_B == rocsparse_operation_conjugate_transpose))
            {
                return ROCSPARSE_CSRMM_TEMPLATE_ROW_SPLIT_IMPL(
                    rocsparse::csrmmnn_template_row_split);
            }
            else if((order_B == rocsparse_order_column && trans_B == rocsparse_operation_transpose)
                    || (order_B == rocsparse_order_column
                        && trans_B == rocsparse_operation_conjugate_transpose)
                    || (order_B == rocsparse_order_row && trans_B == rocsparse_operation_none))
            {
                return ROCSPARSE_CSRMM_TEMPLATE_ROW_SPLIT_IMPL(
                    rocsparse::csrmmnt_template_row_split);
            }
        }
        else
        {
            if((order_B == rocsparse_order_column && trans_B == rocsparse_operation_none)
               || (order_B == rocsparse_order_row && trans_B == rocsparse_operation_transpose)
               || (order_B == rocsparse_order_row
                   && trans_B == rocsparse_operation_conjugate_transpose))
            {
                return ROCSPARSE_CSRMM_TEMPLATE_ROW_SPLIT_IMPL(
                    rocsparse::csrmmtn_template_row_split);
            }
            else if((order_B == rocsparse_order_column && trans_B == rocsparse_operation_transpose)
                    || (order_B == rocsparse_order_column
                        && trans_B == rocsparse_operation_conjugate_transpose)
                    || (order_B == rocsparse_order_row && trans_B == rocsparse_operation_none))
            {
                return ROCSPARSE_CSRMM_TEMPLATE_ROW_SPLIT_IMPL(
                    rocsparse::csrmmtt_template_row_split);
            }
        }
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_not_implemented);
    }
}
#define INSTANTIATE(TTYPE, ITYPE, JTYPE, ATYPE, BTYPE, CTYPE)      \
    template rocsparse_status rocsparse::csrmm_template_row_split( \
        rocsparse_handle          handle,                          \
        rocsparse_operation       trans_A,                         \
        rocsparse_operation       trans_B,                         \
        JTYPE                     m,                               \
        JTYPE                     n,                               \
        JTYPE                     k,                               \
        ITYPE                     nnz,                             \
        JTYPE                     batch_count_A,                   \
        int64_t                   offsets_batch_stride_A,          \
        int64_t                   columns_values_batch_stride_A,   \
        const TTYPE*              alpha_device_host,               \
        const rocsparse_mat_descr descr,                           \
        const ATYPE*              csr_val,                         \
        const ITYPE*              csr_row_ptr,                     \
        const JTYPE*              csr_col_ind,                     \
        const BTYPE*              dense_B,                         \
        int64_t                   ldb,                             \
        JTYPE                     batch_count_B,                   \
        int64_t                   batch_stride_B,                  \
        rocsparse_order           order_B,                         \
        const TTYPE*              beta_device_host,                \
        CTYPE*                    dense_C,                         \
        int64_t                   ldc,                             \
        JTYPE                     batch_count_C,                   \
        int64_t                   batch_stride_C,                  \
        rocsparse_order           order_C,                         \
        bool                      force_conj_A,                    \
        int64_t                   max_row_nnz)

// Uniform precisions
INSTANTIATE(float, int32_t, int32_t, float, float, float);
INSTANTIATE(float, int64_t, int32_t, float, float, float);
INSTANTIATE(float, int64_t, int64_t, float, float, float);
INSTANTIATE(double, int32_t, int32_t, double, double, double);
INSTANTIATE(double, int64_t, int32_t, double, double, double);
INSTANTIATE(double, int64_t, int64_t, double, double, double);
INSTANTIATE(rocsparse_float_complex,
            int32_t,
            int32_t,
            rocsparse_float_complex,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_float_complex,
            int64_t,
            int32_t,
            rocsparse_float_complex,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_float_complex,
            int64_t,
            int64_t,
            rocsparse_float_complex,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_double_complex,
            int32_t,
            int32_t,
            rocsparse_double_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int32_t,
            rocsparse_double_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int64_t,
            rocsparse_double_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
// Mixed Precisions
INSTANTIATE(float, int32_t, int32_t, _Float16, _Float16, float);
INSTANTIATE(float, int64_t, int32_t, _Float16, _Float16, float);
INSTANTIATE(float, int64_t, int64_t, _Float16, _Float16, float);
INSTANTIATE(float, int32_t, int32_t, _Float16, _Float16, _Float16);
INSTANTIATE(float, int64_t, int32_t, _Float16, _Float16, _Float16);
INSTANTIATE(float, int64_t, int64_t, _Float16, _Float16, _Float16);
INSTANTIATE(float, int32_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE(float, int64_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE(float, int64_t, int64_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE(float, int32_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE(float, int64_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE(float, int64_t, int64_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE(int32_t, int32_t, int32_t, int8_t, int8_t, int32_t);
INSTANTIATE(int32_t, int64_t, int32_t, int8_t, int8_t, int32_t);
INSTANTIATE(int32_t, int64_t, int64_t, int8_t, int8_t, int32_t);
INSTANTIATE(float, int32_t, int32_t, int8_t, int8_t, float);
INSTANTIATE(float, int64_t, int32_t, int8_t, int8_t, float);
INSTANTIATE(float, int64_t, int64_t, int8_t, int8_t, float);
#undef INSTANTIATE
