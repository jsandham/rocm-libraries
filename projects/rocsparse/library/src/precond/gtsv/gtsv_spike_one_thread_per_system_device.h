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

#include <assert.h>

#include "rocsparse_common.hpp"

#include "pivot_mask.h"

namespace rocsparse
{
    template <uint32_t TILE_X, uint32_t TILE_Y, typename T>
    ROCSPARSE_KERNEL(TILE_X* TILE_Y)
    void transpose_kernel(
        int m, int n, int ldb, int ldx, const T* __restrict__ B, T* __restrict__ X)
    {
        for(int b = 0; b < n; b += TILE_Y * gridDim.y)
        {
            __shared__ T s_tile[TILE_Y][TILE_X + 1];

            const int tx = threadIdx.x; // [0, TILE_X - 1]
            const int ty = threadIdx.y; // [0, TILE_Y - 1]

            const int thread_id = ty * TILE_X + tx;

            const int block_row_B = blockIdx.x * TILE_X;
            const int block_col_B = blockIdx.y * TILE_Y;

            const int row_B = block_row_B + thread_id % TILE_X;
            const int col_B = b + block_col_B + thread_id / TILE_X;

            if(row_B < m && col_B < n)
            {
                s_tile[thread_id / TILE_X][thread_id % TILE_X] = B[row_B + col_B * ldb];
            }

            __syncthreads();

            const int row_X = b + block_col_B + thread_id % TILE_Y;
            const int col_X = block_row_B + thread_id / TILE_Y;

            if(row_X < n && col_X < m)
            {
                X[row_X + col_X * ldx] = s_tile[thread_id % TILE_Y][thread_id / TILE_Y];
            }

            __syncthreads();
        }
    }

    template <uint32_t BLOCKDIM, typename T>
    struct gtsv_small_factors
    {
        static_assert(BLOCKDIM <= 64);
        T        inv[BLOCKDIM]; // Reciprocal of the pivot or its determinant.
        T        diag[BLOCKDIM];
        T        mt[BLOCKDIM];
        uint64_t pivots; // Bit k marks the first row of a 2x2 pivot.
    };

    // Factor once, apply cached factors, or do both in one pass for small batches.
    template <bool FACTOR, bool SOLVE, uint32_t BLOCKDIM, typename T>
    ROCSPARSE_DEVICE_ILF void solve_one_thread_per_system_device(int      m,
                                                                 const T* lower,
                                                                 const T* main,
                                                                 const T* upper,
                                                                 gtsv_small_factors<BLOCKDIM, T>& f,
                                                                 T* rhs)
    {
        uint64_t pivots = FACTOR ? 0 : f.pivots;
        int      k      = 0;
        T        bk     = main[0];
        T        next   = SOLVE ? rhs[0] : T(0);

        while(k < m)
        {
            T ck   = upper[k];
            T ck_1 = (k < (m - 1)) ? upper[k + 1] : static_cast<T>(0);
            T bk_1 = (k < (m - 1)) ? main[k + 1] : static_cast<T>(0);
            T ak_1 = (k < (m - 1)) ? lower[k + 1] : static_cast<T>(0);
            T ak_2 = (k < (m - 2)) ? lower[k + 2] : static_cast<T>(0);

            const bool use_1x1_pivot
                = FACTOR ? (k == m - 1 || bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1))
                         : ((pivots >> k) & 1) == 0;

            // 1x1 pivoting
            if(use_1x1_pivot)
            {
                const T inv_bk = FACTOR ? static_cast<T>(1) / bk : f.inv[k];

                if constexpr(FACTOR)
                {
                    if(threadIdx.x == 0)
                    {
                        f.mt[k] = ck * inv_bk;
                    }
                    if constexpr(!SOLVE)
                    {
                        f.inv[k] = inv_bk;
                    }
                    bk = bk_1 - ak_1 * ck * inv_bk;
                }
                if constexpr(SOLVE)
                {
                    rhs[k] = next * inv_bk;
                    if(k < m - 1)
                    {
                        next = rhs[k + 1] - lower[k + 1] * rhs[k];
                    }
                }
                k += 1;
            }
            else
            {
                if constexpr(!FACTOR)
                {
                    bk = f.diag[k];
                }
                const T det = FACTOR ? static_cast<T>(1) / (bk * bk_1 - ak_1 * ck) : f.inv[k];

                if constexpr(FACTOR)
                {
                    pivots |= uint64_t(1) << k;
                    if(threadIdx.x == 0)
                    {
                        f.mt[k]     = -ck * ck_1 * det;
                        f.mt[k + 1] = bk * ck_1 * det;
                    }
                    if constexpr(!SOLVE)
                    {
                        f.inv[k]  = det;
                        f.diag[k] = bk;
                    }
                }
                if constexpr(SOLVE)
                {
                    const T rhsk   = next * det;
                    const T rhsk_1 = rhs[k + 1] * det;
                    rhs[k]         = bk_1 * rhsk - ck * rhsk_1;
                    rhs[k + 1]     = -ak_1 * rhsk + bk * rhsk_1;
                    if(k < m - 2)
                    {
                        const T a = lower[k + 2];
                        next      = rhs[k + 2] - (-ak_1 * a * rhsk + a * bk * rhsk_1);
                    }
                }
                if(FACTOR && k < m - 2)
                {
                    bk = main[k + 2] - ak_2 * bk * ck_1 * det;
                }
                k += 2;
            }
        }

        if constexpr(!SOLVE)
        {
            f.pivots = pivots;
            return;
        }
        if constexpr(FACTOR && SOLVE)
        {
            // Only thread zero wrote the shared backward coefficients.
            __syncthreads();
        }

        // Skip the last pivot. Both rows of a 2x2 pivot use the same next value.
        k    = m - 2 - int((pivots >> (m - 2)) & 1);
        next = rhs[k + 1];
        while(k >= 0)
        {
            T value = rhs[k] - f.mt[k] * next;
            rhs[k]  = value;
            if(k > 0 && ((pivots >> (k - 1)) & 1))
            {
                --k;
                value  = rhs[k] - f.mt[k] * next;
                rhs[k] = value;
            }
            next = value;
            --k;
        }
    }

    template <uint32_t BLOCKDIM, typename T>
    ROCSPARSE_KERNEL(64)
    void gtsv_small_factor_kernel(
        int m, const T* dl, const T* d, const T* du, gtsv_small_factors<BLOCKDIM, T>* factors)
    {
        __shared__ T lower[BLOCKDIM], main[BLOCKDIM], upper[BLOCKDIM];
        const int    tid = threadIdx.x;
        if(tid < m)
        {
            lower[tid] = dl[tid];
            main[tid]  = d[tid];
            upper[tid] = du[tid];
            // The solve loads whole rows, including unused slots of 2x2 pivots.
            factors->inv[tid]  = T(0);
            factors->diag[tid] = T(0);
        }
        __syncthreads();
        if(tid == 0)
        {
            solve_one_thread_per_system_device<true, false>(
                m, lower, main, upper, *factors, static_cast<T*>(nullptr));
        }
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, bool FUSED, typename T>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void gtsv_small_rhs_kernel(int                                    m,
                               int                                    n,
                               int                                    ldb,
                               const T*                               dl,
                               const T*                               d,
                               const T*                               du,
                               const gtsv_small_factors<BLOCKDIM, T>* factors,
                               T*                                     B)
    {
        __shared__ T lower[BLOCKDIM], main[BLOCKDIM], upper[BLOCKDIM];
        __shared__ gtsv_small_factors<BLOCKDIM, T> f;
        __shared__ T                               tile[BLOCKSIZE][BLOCKDIM + 1];

        const int tid = threadIdx.x;
        for(int i = tid; i < BLOCKDIM; i += BLOCKSIZE)
        {
            lower[i] = i < m ? dl[i] : T(0);
            main[i]  = i < m ? d[i] : T(1);
            upper[i] = i < m ? du[i] : T(0);
            if constexpr(!FUSED)
            {
                f.inv[i]  = i < m ? factors->inv[i] : T(1);
                f.diag[i] = i < m ? factors->diag[i] : T(0);
                f.mt[i]   = i < m ? factors->mt[i] : T(0);
            }
        }
        if(!FUSED && tid == 0)
        {
            f.pivots = factors->pivots;
        }

        // Coalesced transfers, one column per thread during the solve. Keep
        // the entire last block active through the shared-memory barriers.
        const int first = blockIdx.x * BLOCKSIZE;
#pragma unroll
        for(int i = 0; i < BLOCKDIM; ++i)
        {
            const int col  = (tid + i * BLOCKSIZE) / BLOCKDIM;
            const int row  = (tid + i * BLOCKSIZE) % BLOCKDIM;
            tile[col][row] = first + col < n && row < m
                                 ? B[static_cast<int64_t>(first + col) * ldb + row]
                                 : T(0);
        }
        __syncthreads();

        T* rhs = tile[tid];
        if(!FUSED && f.pivots == 0)
        {
            // Identity padding lets the all-1x1 path stay in registers.
            T x[BLOCKDIM];
            x[0] = rhs[0] * f.inv[0];
#pragma unroll
            for(int i = 1; i < BLOCKDIM; ++i)
                x[i] = (rhs[i] - lower[i] * x[i - 1]) * f.inv[i];
#pragma unroll
            for(int i = BLOCKDIM - 2; i >= 0; --i)
                x[i] -= f.mt[i] * x[i + 1];
#pragma unroll
            for(int i = 0; i < BLOCKDIM; ++i)
                rhs[i] = x[i];
        }
        else
        {
            solve_one_thread_per_system_device<FUSED, true>(m, lower, main, upper, f, rhs);
        }
        __syncthreads();
#pragma unroll
        for(int i = 0; i < BLOCKDIM; ++i)
        {
            const int col = (tid + i * BLOCKSIZE) / BLOCKDIM;
            const int row = (tid + i * BLOCKSIZE) % BLOCKDIM;
            if(first + col < n && row < m)
            {
                B[static_cast<int64_t>(first + col) * ldb + row] = tile[col][row];
            }
        }
    }

    template <typename T>
    ROCSPARSE_KERNEL(1)
    void LBMT_solve_mt_kernel(int m,
                              const T* __restrict__ lower,
                              const T* __restrict__ main,
                              const T* __restrict__ upper,
                              T* __restrict__ mt)
    {
        int k  = 0;
        T   bk = main[k];

        while(k < m)
        {
            T ck   = upper[k];
            T ck_1 = (k < (m - 1)) ? upper[k + 1] : static_cast<T>(0);
            T bk_1 = (k < (m - 1)) ? main[k + 1] : static_cast<T>(0);
            T ak_1 = (k < (m - 1)) ? lower[k + 1] : static_cast<T>(0);
            T ak_2 = (k < (m - 2)) ? lower[k + 2] : static_cast<T>(0);

            // decide whether we should use 1x1 or 2x2 pivoting using Bunch-Kaufman
            // pivoting criteria
            const bool use_1x1_pivot = bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1);

            // 1x1 pivoting
            if(use_1x1_pivot || k == (m - 1))
            {
                const T inv_bk = static_cast<T>(1) / bk;

                mt[k] = ck * inv_bk;

                if(k < (m - 1))
                {
                    bk_1 = bk_1 - ak_1 * ck * inv_bk;
                }

                bk = bk_1;

                k += 1;
            }
            else
            {
                const T det = static_cast<T>(1) / (bk * bk_1 - ak_1 * ck);

                mt[k] = -ck * ck_1 * det;

                if(k < (m - 1))
                {
                    mt[k + 1] = bk * ck_1 * det;
                }

                T bk_2 = static_cast<T>(0);

                if(k < (m - 2))
                {
                    bk_2 = main[k + 2];
                    bk_2 = bk_2 - ak_2 * bk * ck_1 * det;
                }

                bk = bk_2;
                k += 2;
            }
        }
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void LBMT_solve_rhs_one_thread_per_system_kernel(int m,
                                                     int n,
                                                     const T* __restrict__ lower,
                                                     const T* __restrict__ main,
                                                     const T* __restrict__ upper,
                                                     const T* __restrict__ mt,
                                                     T* __restrict__ rhs)
    {
        static_assert(BLOCKDIM >= 2);
        static_assert(BLOCKDIM <= BLOCKSIZE);

        const int gid = BLOCKSIZE * blockIdx.x + threadIdx.x;

        __shared__ T shared_mt[BLOCKDIM];

        if(threadIdx.x < m)
        {
            shared_mt[threadIdx.x] = mt[threadIdx.x];
        }

        __syncthreads();

        if(gid >= n)
        {
            return;
        }

        pivot_mask<BLOCKDIM> pivot{};

        int k  = 0;
        T   bk = main[k];

        while(k < m)
        {
            T ck   = upper[k];
            T ck_1 = (k < (m - 1)) ? upper[k + 1] : static_cast<T>(0);
            T bk_1 = (k < (m - 1)) ? main[k + 1] : static_cast<T>(0);
            T ak_1 = (k < (m - 1)) ? lower[k + 1] : static_cast<T>(0);
            T ak_2 = (k < (m - 2)) ? lower[k + 2] : static_cast<T>(0);

            // decide whether we should use 1x1 or 2x2 pivoting using Bunch-Kaufman
            // pivoting criteria
            const bool use_1x1_pivot = bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1);

            // 1x1 pivoting
            if(use_1x1_pivot || k == (m - 1))
            {
                const T inv_bk = static_cast<T>(1) / bk;

                pivot.set_pivoting_to_1x1(k);

                // L * B * x = y
                const T rhsk = rhs[n * k + gid] * inv_bk;

                rhs[n * k + gid] = rhsk;

                if(k < (m - 1))
                {
                    rhs[n * (k + 1) + gid] += -(ak_1 * rhsk);

                    bk_1 = bk_1 - ak_1 * ck * inv_bk;
                }

                bk = bk_1;

                k += 1;
            }
            else
            {
                const T det = static_cast<T>(1) / (bk * bk_1 - ak_1 * ck);

                pivot.set_pivoting_to2x2(k);

                if(k < (m - 1))
                {
                    pivot.set_pivoting_to2x2(k + 1);
                }

                T bk_2 = static_cast<T>(0);

                // L * B * x = y
                const T rhsk   = rhs[n * k + gid] * det;
                const T rhsk_1 = rhs[n * (k + 1) + gid] * det;

                rhs[n * k + gid]       = (bk_1 * rhsk - ck * rhsk_1);
                rhs[n * (k + 1) + gid] = (-ak_1 * rhsk + bk * rhsk_1);

                if(k < (m - 2))
                {
                    rhs[n * (k + 2) + gid] += -(-ak_1 * ak_2 * rhsk + ak_2 * bk * rhsk_1);

                    bk_2 = main[k + 2];
                    bk_2 = bk_2 - ak_2 * bk * ck_1 * det;
                }

                bk = bk_2;
                k += 2;
            }
        }

        assert(k == m);
        // at this point k = m. Could just set k = m - 1 here
        k--;

        k -= pivot.get_pivoting(k);

        // backward solve (M^T * rhs = rhs)
        while(k >= 0)
        {
            if(pivot.get_pivoting(k) == 1)
            {
                const T tmp = shared_mt[k];

                rhs[n * k + gid] += -tmp * rhs[n * (k + 1) + gid];

                k -= 1;
            }
            else
            {
                const T tmp1 = shared_mt[k];
                const T tmp2 = shared_mt[k - 1];

                rhs[n * k + gid] += -tmp1 * rhs[n * (k + 1) + gid];
                rhs[n * (k - 1) + gid] += -tmp2 * rhs[n * (k + 1) + gid];

                k -= 2;
            }
        }
    }
}