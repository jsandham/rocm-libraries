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
#pragma once

#include "csrmm_panel_dispatch.hpp"
#include "rocsparse_common.hpp"
#include "rocsparse_grid.hpp"
#include "rocsparse_scalar.hpp"

#include <type_traits>

namespace rocsparse
{
    // Strides are measured in elements. A zero stride broadcasts that input.
    // For split/finish, scratch is private to each output batch even if
    // one or both input matrices are broadcast.
    struct csrmm_batch
    {
        int64_t count;
        int64_t offsets_A;
        int64_t entries_A;
        int64_t b;
        int64_t c;
        int64_t limits   = 0;
        int64_t partials = 0;
        bool    column_C = false;
    };

    // Single, row-major FP32 output. Scale long rows in the row pass
    // before adding chunks, avoiding a serial reduction of many partials.
    struct csrmm_atomic : std::false_type
    {
    };

    // Each subgroup owns a row and a panel of LANES * WIDTH columns.
    // LANES adjacent threads share a nonzero; GROUPS such sets reduce
    // independent slices of the row. Only the first set writes C. Dispatch
    // requires WIDTH <= n; a full tile also requires LANES * WIDTH to divide n.
    // Interleaved tiles cover the whole output width in one 256-thread
    // block per group of rows, with the last stripe optionally masked.
    template <typename Tile,
              csrmm_pass PASS,
              uint32_t   CHUNK,
              typename Layout,
              typename T,
              typename M,
              typename I,
              typename J,
              typename A,
              typename C>
    __global__ void csrmm_panel_kernel(ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                       ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                       bool is_host_mode,
                                       bool conj_A,
                                       bool conj_B,
                                       M    m,
                                       J    n,
                                       const I* __restrict__ row_ptr_data,
                                       const J* __restrict__ col_ind_data,
                                       const A* __restrict__ values_data,
                                       const A* __restrict__ dense_B_data,
                                       int64_t ldb,
                                       C* __restrict__ dense_C_data,
                                       int64_t              ldc,
                                       rocsparse_index_base base,
                                       const J* __restrict__ limits_ptr,
                                       const T* __restrict__ partials_ptr,
                                       Layout layout)
    {
        // m counts chunks (I) in the split pass, rows (J) otherwise. A
        // 64-bit offset matrix can have more chunks than fit in a 32-bit J.
        using row_type             = std::make_unsigned_t<M>;
        using offset_type          = std::make_unsigned_t<I>;
        using column_type          = std::make_unsigned_t<J>;
        constexpr uint32_t LANES   = Tile::lanes;
        constexpr uint32_t WIDTH   = Tile::width;
        constexpr bool     COLUMN  = Tile::column;
        constexpr bool     STRIPED = Tile::interleaved;
        constexpr bool     ATOMIC  = std::is_same_v<Layout, csrmm_atomic>;
        static_assert(!ATOMIC || (std::is_same_v<C, float> && std::is_same_v<T, float>));
        // Contiguous direct loads benefit from unrolling. Limit live
        // panels for strided loads and the two-pass batch kernels.
        constexpr bool BATCHED = std::is_same_v<Layout, csrmm_batch>;
        constexpr bool LIMIT_UNROLL
            = (COLUMN && Tile::full) || (BATCHED && (COLUMN || PASS != csrmm_pass::direct));
        constexpr int  UNROLL  = LIMIT_UNROLL ? 1 : 4;
        const uint32_t threads = csrmm_panel_threads<Tile, PASS>(warpSize);
        const uint32_t GROUPS  = threads / LANES;
        static_assert(!Tile::full || PASS == csrmm_pass::direct);
        static_assert(!STRIPED || (!COLUMN && PASS == csrmm_pass::direct));
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha == 0 && (PASS == csrmm_pass::split || beta == 1))
        {
            return;
        }

        auto compute = [&](const I* row_ptr,
                           const J* col_ind,
                           const A* values,
                           const A* dense_B,
                           C*       dense_C,
                           const J* limits,
                           const T* partials,
                           bool     column_C) {
            const uint32_t lane = hipThreadIdx_x % threads;
            const uint32_t rows = (STRIPED ? 256 : hipBlockDim_x) / threads;
            for(row_type row = row_type(hipBlockIdx_x) * rows + hipThreadIdx_x / threads;
                row < static_cast<row_type>(m);
                row += row_type(hipGridDim_x) * rows)
            {
                const J     owner = PASS == csrmm_pass::split ? limits[row] : static_cast<J>(row);
                offset_type begin = row_ptr[owner] - base;
                offset_type end   = alpha == 0 ? begin : row_ptr[owner + 1] - base;
                const bool  split = PASS != csrmm_pass::direct && end - begin >= CHUNK;
                if constexpr(PASS == csrmm_pass::split)
                {
                    if(!split)
                    {
                        continue;
                    }
                    // Include the unaligned prefix with the first chunk. Each long
                    // row uses slots [ceil(begin/CHUNK), ceil(end/CHUNK)).
                    const offset_type pos = row * CHUNK;
                    if(pos - begin >= CHUNK)
                    {
                        begin = pos;
                    }
                    end = end < pos + CHUNK ? end : pos + CHUNK;
                }
                // Interleaved tiles always cover n in a single panel.
                for(column_type col
                    = STRIPED ? lane % LANES
                              : (column_type(hipBlockIdx_y) * LANES + lane % LANES) * WIDTH;
                    col < static_cast<column_type>(n);
                    col
                    = STRIPED ? column_type(n) : col + column_type(hipGridDim_y) * LANES * WIDTH)
                {
                    // Shift a partial vector left within B, never across a row boundary.
                    // Its overlapping prefix is discarded before reading or writing C.
                    const column_type last_start = static_cast<column_type>(n) - WIDTH;
                    const column_type start
                        = Tile::full || STRIPED || col < last_start ? col : last_start;
                    T sum[WIDTH]{};
                    if(PASS == csrmm_pass::finish && split)
                    {
                        if constexpr(ATOMIC)
                        {
                            if(lane < LANES && beta != 1)
                            {
#pragma unroll
                                for(uint32_t i = 0; i < WIDTH; ++i)
                                {
                                    if(start + i >= col)
                                    {
                                        C& out = dense_C[row * ldc + start + i];
                                        out    = beta == 0 ? 0 : beta * out;
                                    }
                                }
                            }
                            continue;
                        }
                        const offset_type first = (begin + CHUNK - 1) / CHUNK;
                        const offset_type last  = (end + CHUNK - 1) / CHUNK;
                        for(offset_type p = first + lane / LANES; p < last; p += GROUPS)
                        {
#pragma unroll
                            for(uint32_t i = 0; i < WIDTH; ++i)
                            {
                                sum[i] += partials[int64_t(p) * n + start + i];
                            }
                        }
                    }
                    else
                    {
                        // Unsigned offsets leave room for the last step past max(I).
#pragma unroll UNROLL
                        for(offset_type j = begin + lane / LANES; j < end; j += GROUPS)
                        {
                            const T value = rocsparse::conj_val(static_cast<T>(values[j]), conj_A);
                            const J k     = col_ind[j] - base;
                            A       b[WIDTH];
                            if constexpr(COLUMN)
                            {
#pragma unroll
                                for(uint32_t i = 0; i < WIDTH; ++i)
                                {
                                    b[i] = dense_B[k + (start + i) * ldb];
                                }
                            }
                            else if constexpr(STRIPED)
                            {
#pragma unroll
                                for(uint32_t i = 0; i < WIDTH; ++i)
                                {
                                    const column_type q = col + i * LANES;
                                    b[i]
                                        = dense_B[k * ldb
                                                  + (Tile::full || i + 1 < WIDTH || q < n ? q
                                                                                          : n - 1)];
                                }
                            }
                            else
                            {
                                // No extra alignment requirement on B or ldb.
                                __builtin_memcpy(b, dense_B + k * ldb + start, sizeof(b));
                            }
#pragma unroll
                            for(uint32_t i = 0; i < WIDTH; ++i)
                            {
                                sum[i] = rocsparse::fma<T>(
                                    value,
                                    rocsparse::conj_val(static_cast<T>(b[i]), conj_B),
                                    sum[i]);
                            }
                        }
                    }

#pragma unroll
                    for(uint32_t d = threads / 2; d >= LANES; d /= 2)
                    {
#pragma unroll
                        for(uint32_t i = 0; i < WIDTH; ++i)
                        {
                            sum[i] += rocsparse::shfl_down(sum[i], d, threads);
                        }
                    }
                    if(lane < LANES)
                    {
                        // Separate the read-modify-write path so the common
                        // beta-zero case does not keep old C values live.
                        if constexpr(PASS != csrmm_pass::split && WIDTH > 1 && !STRIPED && !BATCHED)
                        {
                            // Keep the old C loads independent. On the last
                            // vector clamp redundant reads to this lane's first
                            // output, never an element updated by a neighbor.
                            if(beta != 0)
                            {
                                T old[WIDTH];
#pragma unroll
                                for(uint32_t i = 0; i < WIDTH; ++i)
                                {
                                    const column_type q = col > start + i ? col : start + i;
                                    old[i]              = static_cast<T>(
                                        dense_C[column_C ? row + q * ldc : row * ldc + q]);
                                }
#pragma unroll
                                for(uint32_t i = 0; i < WIDTH; ++i)
                                {
                                    if(Tile::full || start + i >= col)
                                    {
                                        C& out = dense_C[column_C ? row + (start + i) * ldc
                                                                  : row * ldc + start + i];
                                        out    = rocsparse::fma<T>(beta, old[i], alpha * sum[i]);
                                    }
                                }
                                continue;
                            }
                        }
                        if constexpr(PASS == csrmm_pass::direct && !Tile::full && WIDTH == 8
                                     && (COLUMN || Tile::groups >= 8))
                        {
                            // Write a complete unaligned vector when the output
                            // is contiguous and the old value is not needed.
                            if(!column_C && start == col && beta == 0)
                            {
                                C* out = dense_C + row * ldc + col;
                                C  vec[WIDTH];
#pragma unroll
                                for(uint32_t i = 0; i < WIDTH; ++i)
                                {
                                    vec[i] = alpha * sum[i];
                                }
                                __builtin_memcpy(out, vec, sizeof(vec));
                                continue;
                            }
                        }
#pragma unroll
                        for(uint32_t i = 0; i < WIDTH; ++i)
                        {
                            const column_type q = start + i * (STRIPED ? LANES : 1);
                            if(Tile::full || (STRIPED ? i + 1 < WIDTH || q < n : q >= col))
                            {
                                if constexpr(PASS == csrmm_pass::split && ATOMIC)
                                {
                                    atomicAdd(dense_C + owner * ldc + q, alpha * sum[i]);
                                }
                                else if constexpr(PASS == csrmm_pass::split)
                                {
                                    dense_C[int64_t(row) * n + q] = sum[i];
                                }
                                else
                                {
                                    C& out = dense_C[column_C ? row + q * ldc : row * ldc + q];
                                    out    = beta == 0 ? alpha * sum[i]
                                                       : rocsparse::fma<T>(beta,
                                                                        static_cast<T>(out),
                                                                        alpha * sum[i]);
                                }
                            }
                        }
                    }
                }
            }
        };
        if constexpr(std::is_same_v<Layout, csrmm_batch>)
        {
            for(int64_t batch = hipBlockIdx_z; batch < layout.count; batch += hipGridDim_z)
            {
                compute(
                    row_ptr_data + batch * layout.offsets_A,
                    col_ind_data + batch * layout.entries_A,
                    values_data + batch * layout.entries_A,
                    dense_B_data + batch * layout.b,
                    dense_C_data + batch * (PASS == csrmm_pass::split ? layout.partials : layout.c),
                    PASS == csrmm_pass::split ? limits_ptr + batch * layout.limits : nullptr,
                    PASS == csrmm_pass::finish ? partials_ptr + batch * layout.partials : nullptr,
                    layout.column_C);
            }
        }
        else
        {
            compute(row_ptr_data,
                    col_ind_data,
                    values_data,
                    dense_B_data,
                    dense_C_data,
                    limits_ptr,
                    partials_ptr,
                    Layout::value);
        }
    }

    template <typename Tile,
              csrmm_pass PASS  = csrmm_pass::direct,
              uint32_t   CHUNK = 1,
              typename M,
              typename I,
              typename J,
              typename T,
              typename A,
              typename C,
              typename Batch = std::false_type>
    inline rocsparse_status csrmm_panel_launch(rocsparse_handle     handle,
                                               M                    m,
                                               J                    n,
                                               bool                 conj_A,
                                               bool                 conj_B,
                                               const T*             alpha,
                                               const I*             offsets,
                                               const J*             indices,
                                               const A*             values,
                                               const A*             b,
                                               int64_t              ldb,
                                               const T*             beta,
                                               C*                   c,
                                               int64_t              ldc,
                                               rocsparse_order      order_C,
                                               rocsparse_index_base base,
                                               const J*             limits   = nullptr,
                                               const T*             partials = nullptr,
                                               Batch                batch    = {})
    {
        // A larger block improves reuse for wide column-major outputs;
        // smaller grids need more independently schedulable blocks.
        const bool     wide_column = Tile::column && Tile::width == 8 && m > 65536 / n;
        const uint32_t block
            = m <= 4096 && !wide_column && !Tile::interleaved && !(Tile::column && Tile::full)
                  ? 64
                  : 256;
        const uint32_t rows   = block / csrmm_panel_threads<Tile, PASS>(handle->wavefront_size);
        const auto     panels = rocsparse::ceil_div(n, Tile::lanes * Tile::width);
        // The ordinary split pass always writes a contiguous scratch
        // panel. Atomic split instead writes directly to row-major C.
        auto launch = [&](auto layout, uint32_t batches) -> rocsparse_status {
            RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                (rocsparse::csrmm_panel_kernel<Tile, PASS, CHUNK>),
                dim3(get_grid_size_x(handle, rocsparse::ceil_div(m, rows), block),
                     get_grid_size_y(handle, panels),
                     batches),
                dim3(block),
                0,
                handle->stream,
                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha),
                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta),
                handle->pointer_mode == rocsparse_pointer_mode_host,
                conj_A,
                conj_B,
                m,
                n,
                offsets,
                indices,
                values,
                b,
                ldb,
                c,
                ldc,
                base,
                limits,
                partials,
                layout);
            return rocsparse_status_success;
        };
        if constexpr(std::is_same_v<Batch, csrmm_batch>)
        {
            batch.column_C = order_C == rocsparse_order_column;
            return launch(batch, get_grid_size_z(handle, batch.count));
        }
        else if constexpr(std::is_same_v<Batch, csrmm_atomic>)
        {
            return launch(batch, 1);
        }
        else
        {
            // The measured single-batch kernels specialize C layout so
            // the vector store and its alignment checks compile away.
            if constexpr(PASS != csrmm_pass::split)
            {
                if(order_C == rocsparse_order_column)
                {
                    return launch(std::true_type{}, 1);
                }
            }
            return launch(std::false_type{}, 1);
        }
    }
}
