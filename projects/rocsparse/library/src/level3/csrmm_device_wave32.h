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

#include "rocsparse_common.h"
#include "rocsparse_dichotomic_search.hpp"
#include "rocsparse_grid.hpp"
#include "rocsparse_scalar.hpp"

#include <limits>
#include <type_traits>

namespace rocsparse
{
    // Only these combinations have a measured, shape-specific dispatch policy.
    template <typename I, typename J, typename A>
    static constexpr bool csrmm_wave32_tuned
        = std::is_same_v<I, int32_t> && std::is_same_v<J, int32_t>
          && (std::is_same_v<A, _Float16> || std::is_same_v<A, rocsparse_bfloat16>);

    template <uint32_t G, uint32_t L, uint32_t W, bool COL = false, bool FULL = false>
    struct csrmm_tile
    {
        static constexpr uint32_t groups = G;
        static constexpr uint32_t lanes  = L;
        static constexpr uint32_t width  = W;
        static constexpr bool     column = COL;
        static constexpr bool     full   = FULL;
    };

    // Shared by direct and finishing passes for the other CSRMM combinations.
    // Limit input vectors to 16 bytes and accumulators to eight elements.
    // For narrow problems use scalar panels so the tail cannot cross a row.
    template <typename A, typename J, typename Launch>
    inline rocsparse_status csrmm_dispatch_wave32_basic(bool column, J n, Launch launch)
    {
        constexpr uint32_t width = sizeof(A) <= 2 ? 8 : 16 / sizeof(A);
        if constexpr(width > 1)
        {
            if(n < static_cast<J>(width))
            {
                return column ? launch(csrmm_tile<8, 1, 1, true>{}) : launch(csrmm_tile<8, 1, 1>{});
            }
        }
        return column ? launch(csrmm_tile<8, 1, width, true>{}) : launch(csrmm_tile<8, 4, width>{});
    }

    enum class csrmm_pass
    {
        direct,
        split,
        finish
    };

    // Each subgroup owns a row and a panel of LANES * WIDTH columns.
    // LANES adjacent threads share a nonzero; GROUPS such sets reduce
    // independent slices of the row. Only the first set writes C. Dispatch
    // requires WIDTH <= n; a full tile also requires LANES * WIDTH to divide n.
    template <typename Tile,
              csrmm_pass PASS,
              uint32_t   CHUNK,
              bool       COLUMN_C,
              typename T,
              typename M,
              typename I,
              typename J,
              typename A,
              typename C>
    __global__ void csrmm_wave32_kernel(ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                        ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                        bool is_host_mode,
                                        bool conj_A,
                                        bool conj_B,
                                        M    m,
                                        J    n,
                                        const I* __restrict__ row_ptr,
                                        const J* __restrict__ col_ind,
                                        const A* __restrict__ values,
                                        const A* __restrict__ dense_B,
                                        int64_t ldb,
                                        C* __restrict__ dense_C,
                                        int64_t              ldc,
                                        rocsparse_index_base base,
                                        const J* __restrict__ limits,
                                        const T* __restrict__ partials)
    {
        // m counts chunks (I) in the split pass, rows (J) otherwise. A
        // 64-bit offset matrix can have more chunks than fit in a 32-bit J.
        using row_type             = std::make_unsigned_t<M>;
        using offset_type          = std::make_unsigned_t<I>;
        using column_type          = std::make_unsigned_t<J>;
        constexpr uint32_t GROUPS  = Tile::groups;
        constexpr uint32_t LANES   = Tile::lanes;
        constexpr uint32_t WIDTH   = Tile::width;
        constexpr bool     COLUMN  = Tile::column;
        constexpr uint32_t threads = GROUPS * LANES;
        static_assert(threads > 0 && threads <= 32 && (threads & (threads - 1)) == 0);
        static_assert(!Tile::full || PASS == csrmm_pass::direct);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha == 0 && (PASS == csrmm_pass::split || beta == 1))
        {
            return;
        }

        const uint32_t lane = hipThreadIdx_x % threads;
        const uint32_t rows = Tile::full ? 64 / threads : hipBlockDim_x / threads;
        for(row_type row = row_type(hipBlockIdx_x) * rows + hipThreadIdx_x / threads;
            row < static_cast<row_type>(m);
            row += row_type(hipGridDim_x) * rows)
        {
            J owner;
            if constexpr(PASS == csrmm_pass::split)
            {
                // Analysis already located the row containing this entry,
                // except when its offset is shared with preceding empty rows.
                owner               = limits[row];
                const I entry       = static_cast<I>(row * CHUNK + base);
                if(row_ptr[owner + 1] <= entry)
                {
                    owner = rocsparse::dichotomic_search<I, J>(
                        owner + 1, limits[row + 1], entry, std::numeric_limits<I>::max(), row_ptr);
                }
            }
            else
            {
                owner = static_cast<J>(row);
            }
            offset_type begin = row_ptr[owner] - base;
            offset_type end   = alpha == 0 ? begin : row_ptr[owner + 1] - base;
            const bool split = PASS != csrmm_pass::direct && end - begin >= CHUNK;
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
            for(column_type col = (column_type(hipBlockIdx_y) * LANES + lane % LANES) * WIDTH;
                col < static_cast<column_type>(n);
                col += column_type(hipGridDim_y) * LANES * WIDTH)
            {
                // Shift a partial vector left within B, never across a row boundary.
                // Its overlapping prefix is discarded before reading or writing C.
                const column_type last_start = static_cast<column_type>(n) - WIDTH;
                const column_type start      = Tile::full || col < last_start ? col : last_start;
                T                 sum[WIDTH]{};
                if(PASS == csrmm_pass::finish && split)
                {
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
#pragma unroll 4
                    for(offset_type j = begin + lane / LANES; j < end; j += GROUPS)
                    {
                        const T value = rocsparse::conj_val(static_cast<T>(values[j]), conj_A);
                        const J k     = col_ind[j] - base;
                        A             b[WIDTH];
                        if constexpr(COLUMN)
                        {
#pragma unroll
                            for(uint32_t i = 0; i < WIDTH; ++i)
                            {
                                b[i] = dense_B[k + (start + i) * ldb];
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
                                value, rocsparse::conj_val(static_cast<T>(b[i]), conj_B), sum[i]);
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
                    if constexpr(PASS != csrmm_pass::split && WIDTH > 1)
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
                                    dense_C[COLUMN_C ? row + q * ldc : row * ldc + q]);
                            }
#pragma unroll
                            for(uint32_t i = 0; i < WIDTH; ++i)
                            {
                                if(Tile::full || start + i >= col)
                                {
                                    C& out = dense_C[COLUMN_C ? row + (start + i) * ldc
                                                              : row * ldc + start + i];
                                    out    = rocsparse::fma<T>(beta, old[i], alpha * sum[i]);
                                }
                            }
                            continue;
                        }
                    }
                    if constexpr(PASS == csrmm_pass::direct && !COLUMN_C && !Tile::full
                                 && WIDTH == 8 && (COLUMN || GROUPS >= 8))
                    {
                        // Write a complete unaligned vector when the output
                        // is contiguous and the old value is not needed.
                        if(start == col && beta == 0)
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
                        if(Tile::full || start + i >= col)
                        {
                            if constexpr(PASS == csrmm_pass::split)
                            {
                                dense_C[int64_t(row) * n + start + i] = sum[i];
                            }
                            else
                            {
                                C& out = dense_C[COLUMN_C ? row + (start + i) * ldc
                                                          : row * ldc + start + i];
                                out    = beta == 0 ? alpha * sum[i]
                                                   : rocsparse::fma<T>(
                                                      beta, static_cast<T>(out), alpha * sum[i]);
                            }
                        }
                    }
                }
            }
            if constexpr(Tile::full)
            {
                // Only used for m <= 4096 with full panels and a 64-thread
                // block. The x extent fits without clamping on gfx1250.
                break;
            }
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
              typename C>
    inline rocsparse_status csrmm_wave32_launch(rocsparse_handle     handle,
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
                                                const T*             partials = nullptr)
    {
        // A larger block improves reuse for wide column-major outputs;
        // smaller grids need more independently schedulable blocks.
        const bool     wide_column = Tile::column && Tile::width == 8 && m > 65536 / n;
        const uint32_t block       = m <= 4096 && !wide_column ? 64 : 256;
        const uint32_t rows        = block / (Tile::groups * Tile::lanes);
        const auto     panels      = rocsparse::ceil_div(n, Tile::lanes * Tile::width);
        // Keep the layout decision out of the unrolled store loop. The
        // first pass always writes a contiguous scratch panel.
        auto launch = [&](auto column_C) -> rocsparse_status {
            RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                (rocsparse::csrmm_wave32_kernel<Tile, PASS, CHUNK, decltype(column_C)::value>),
                dim3(get_grid_size_x(handle, rocsparse::ceil_div(m, rows), block),
                     get_grid_size_y(handle, panels)),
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
                partials);
            return rocsparse_status_success;
        };
        if constexpr(PASS != csrmm_pass::split)
        {
            if(order_C == rocsparse_order_column)
            {
                return launch(std::true_type{});
            }
        }
        return launch(std::false_type{});
    }
}
