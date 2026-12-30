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
    // Sets bit k to 0 to record a 1x1 pivot at row k.
    __device__ __forceinline__ void set_pivoting_to_1x1(int* mask, int k)
    {
        *mask &= ~(1u << k);
    }

    // Sets bit k to 1 to record 2x2 pivoting at row k.
    __device__ __forceinline__ void set_pivoting_to_2x2(int* mask, int k)
    {
        *mask |= (1u << k);
    }

    // Returns 1 if row k used 1x1 pivoting, 2 if row k is part of a 2x2 pivot.
    __device__ __forceinline__ int get_pivoting(int mask, int k)
    {
        return ((mask >> k) & 1u) ? 2 : 1;
    }

    // Factor partitions independently in small tiles. BLOCKSIZE is still the
    // total partition count and the stride of the global coefficient arrays.
    constexpr uint32_t GTSV_FACTOR_THREADS = 32;

    // Need to store:
    // bk_1 * det
    // ck * det
    // ak_2
    // -ak_1 * det
    // bk * det
    // mt
    // w
    // v
    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    ROCSPARSE_KERNEL(GTSV_FACTOR_THREADS)
    void solve_fused_wvmt_kernel(int m,
                                 const T* __restrict__ lower,
                                 const T* __restrict__ main,
                                 const T* __restrict__ upper,
                                 T* __restrict__ coeff1,
                                 T* __restrict__ coeff2,
                                 T* __restrict__ coeff3,
                                 T* __restrict__ coeff4,
                                 T* __restrict__ coeff5,
                                 T* __restrict__ w,
                                 T* __restrict__ v,
                                 T* __restrict__ mt,
                                 int* __restrict__ pivot_mask)
    {
        static_assert(BLOCKDIM >= 2 && BLOCKDIM <= 32);
        static_assert(BLOCKDIM % 2 == 0);
        static_assert(BLOCKSIZE % GTSV_FACTOR_THREADS == 0);

        constexpr int TILE_ROWS = GTSV_FACTOR_THREADS * BLOCKDIM;
        const int     tid       = blockIdx.x * GTSV_FACTOR_THREADS + threadIdx.x;
        const int     local_row = BLOCKDIM * threadIdx.x;

        __shared__ T slower[TILE_ROWS];
        __shared__ T smain[TILE_ROWS];
        __shared__ T supper[TILE_ROWS];

        for(int i = threadIdx.x; i < TILE_ROWS; i += GTSV_FACTOR_THREADS)
        {
            const int row = blockIdx.x * TILE_ROWS + i;
            slower[i]     = (row < m) ? lower[row] : static_cast<T>(0);
            smain[i]      = (row < m) ? main[row] : static_cast<T>(1);
            supper[i]     = (row < m) ? upper[row] : static_cast<T>(0);
        }

        __syncthreads();

        // LBMT solve
        T bk = smain[local_row];

        w[tid]                              = slower[local_row];
        v[BLOCKSIZE * (BLOCKDIM - 1) + tid] = supper[local_row + (BLOCKDIM - 1)];

        int  part_mask = 0;
        bool skip      = false;
#pragma unroll
        for(int k = 0; k < BLOCKDIM; k++)
        {
            if(skip)
            {
                skip = false;
                continue;
            }

            T ck   = supper[local_row + k];
            T ck_1 = (k < (BLOCKDIM - 1)) ? supper[local_row + k + 1] : static_cast<T>(0);
            T bk_1 = (k < (BLOCKDIM - 1)) ? smain[local_row + k + 1] : static_cast<T>(0);
            T ak_1 = (k < (BLOCKDIM - 1)) ? slower[local_row + k + 1] : static_cast<T>(0);
            T ak_2 = (k < (BLOCKDIM - 2)) ? slower[local_row + k + 2] : static_cast<T>(0);

            // decide whether we should use 1x1 or 2x2 pivoting using Bunch-Kaufman
            // pivoting criteria
            const bool use_1x1_pivot = bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1);

            // 1x1 pivoting
            if(use_1x1_pivot || k == (BLOCKDIM - 1))
            {
                const T inv_bk = static_cast<T>(1) / bk;

                const T wk = w[BLOCKSIZE * k + tid];
                const T vk = v[BLOCKSIZE * k + tid];

                w[BLOCKSIZE * k + tid]  = wk * inv_bk;
                v[BLOCKSIZE * k + tid]  = vk * inv_bk;
                mt[BLOCKSIZE * k + tid] = ck * inv_bk;

                set_pivoting_to_1x1(&part_mask, k);

                if(k < (BLOCKDIM - 1))
                {
                    w[BLOCKSIZE * (k + 1) + tid] += -ak_1 * wk * inv_bk;
                }

                coeff1[BLOCKSIZE * k + tid] = inv_bk;
                coeff2[BLOCKSIZE * k + tid] = ak_1;

                if(k < (BLOCKDIM - 1))
                {
                    bk_1 = bk_1 - ak_1 * ck * inv_bk;
                }

                bk = bk_1;
            }
            else
            {
                const T det = static_cast<T>(1) / (bk * bk_1 - ak_1 * ck);

                const T wk   = w[BLOCKSIZE * k + tid];
                const T wk_1 = w[BLOCKSIZE * (k + 1) + tid];
                const T vk   = v[BLOCKSIZE * k + tid];
                const T vk_1 = v[BLOCKSIZE * (k + 1) + tid];

                w[BLOCKSIZE * k + tid]  = (bk_1 * wk - ck * wk_1) * det;
                v[BLOCKSIZE * k + tid]  = (bk_1 * vk - ck * vk_1) * det;
                mt[BLOCKSIZE * k + tid] = -ck * ck_1 * det;

                set_pivoting_to_2x2(&part_mask, k);

                if(k < (BLOCKDIM - 1))
                {
                    w[BLOCKSIZE * (k + 1) + tid]  = (-ak_1 * wk + bk * wk_1) * det;
                    v[BLOCKSIZE * (k + 1) + tid]  = (-ak_1 * vk + bk * vk_1) * det;
                    mt[BLOCKSIZE * (k + 1) + tid] = bk * ck_1 * det;

                    set_pivoting_to_2x2(&part_mask, k + 1);
                }

                T bk_2 = static_cast<T>(0);

                if(k < (BLOCKDIM - 2))
                {
                    w[BLOCKSIZE * (k + 2) + tid] += -(-ak_1 * ak_2 * wk + ak_2 * bk * wk_1) * det;
                }

                // |bk   ck  ||xk  |   |rhsk   |
                // |ak_1 bk_1||xk_1| = |rhsk _1|
                //
                //inv = 1 / (bk * bk_1 - ak_1 * ck) |bk_1 -ck  |
                //                                  |-ak_1  bk |
                coeff1[BLOCKSIZE * k + tid] = bk_1 * det;
                coeff2[BLOCKSIZE * k + tid] = ck * det;
                coeff3[BLOCKSIZE * k + tid] = ak_2;
                coeff4[BLOCKSIZE * k + tid] = -ak_1 * det;
                coeff5[BLOCKSIZE * k + tid] = bk * det;

                if(k < (BLOCKDIM - 2))
                {
                    bk_2 = smain[local_row + k + 2];
                    bk_2 = bk_2 - ak_2 * bk * ck_1 * det;
                }

                bk   = bk_2;
                skip = true;
            }
        }

        pivot_mask[tid] = part_mask;
        int kc          = (BLOCKDIM - 1) - get_pivoting(part_mask, BLOCKDIM - 1);

        // backward solve (M^T * w = w, M^T * v = v, and M^T * rhs = rhs)
#pragma unroll
        for(int k = BLOCKDIM - 2; k >= 0; --k)
        {
            if(k != kc)
            {
                continue;
            }

            if(get_pivoting(part_mask, k) == 1)
            {
                const T tmp = mt[BLOCKSIZE * k + tid];

                w[BLOCKSIZE * k + tid] += -tmp * w[BLOCKSIZE * (k + 1) + tid];
                v[BLOCKSIZE * k + tid] += -tmp * v[BLOCKSIZE * (k + 1) + tid];

                kc -= 1;
            }
            else
            {
                const T tmp1 = mt[BLOCKSIZE * k + tid];
                const T tmp2 = mt[BLOCKSIZE * (k - 1) + tid];

                w[BLOCKSIZE * k + tid] += -tmp1 * w[BLOCKSIZE * (k + 1) + tid];
                w[BLOCKSIZE * (k - 1) + tid] += -tmp2 * w[BLOCKSIZE * (k + 1) + tid];
                v[BLOCKSIZE * k + tid] += -tmp1 * v[BLOCKSIZE * (k + 1) + tid];
                v[BLOCKSIZE * (k - 1) + tid] += -tmp2 * v[BLOCKSIZE * (k + 1) + tid];

                kc -= 2;
            }
        }
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    ROCSPARSE_DEVICE_ILF void reduced_system_solver_device(T* __restrict__ S_w,
                                                            T* __restrict__ S_v,
                                                            T* __restrict__ S_rhs)
    {
        const int tid = threadIdx.x;
        const int bid = blockIdx.x;

        //while(stride < BLOCKSIZE)
        for(int stride = 2; stride < BLOCKSIZE; stride*=2)
        {
            // Need to solve the following system of equations:
            // |1 0 v1t 0||rhs1_new| = |rhs1|
            // |0 1 v1b 0||rhs2_new|   |rhs2|
            // |0 w2t 1 0||rhs3_new|   |rhs3|
            // |0 w2b 0 1||rhs4_new|   |rhs4|
            //
            // |1 0 v1t 0||w1t_new| = |w1t|
            // |0 1 v1b 0||w1b_new|   |w1b|
            // |0 w2t 1 0||w2t_new|   |0  |
            // |0 w2b 0 1||w2b_new|   |0  |
            //
            // |1 0 v1t 0||v1t_new| = |0|
            // |0 1 v1b 0||v1b_new|   |0|
            // |0 w2t 1 0||v2t_new|   |v2t|
            // |0 w2b 0 1||v2b_new|   |v2b|
            if(tid < BLOCKSIZE / stride)
            {
                const int index = stride * (2 * tid);
                // stride = 2: 0, 4, 8, 12
                // stride = 4: 0, 8
                // stride = 8: 0

                const T v1b = S_v[index + stride - 1];
                const T w2t = S_w[index + stride];

                const T det = static_cast<T>(1) / (static_cast<T>(1) - w2t * v1b);

                for(int c = 0; c < NCOLS; c++)
                {
                    T* S_rhs_ptr = &S_rhs[2 * BLOCKSIZE * c];

                    const T tmp1 = S_rhs_ptr[index + stride - 1];
                    const T tmp2 = S_rhs_ptr[index + stride];

                    // |1  v1b||rhs2_new| = |rhs2|
                    // |w2t 1 ||rhs3_new|   |rhs3|
                    S_rhs_ptr[index + stride - 1] = (tmp1 - v1b * tmp2) * det;
                    S_rhs_ptr[index + stride] = (tmp2 - w2t * tmp1) * det;

                    // rhs1_new = rhs1 - v1t * rhs3_new
                    // rhs4_new = rhs4 - w2b * rhs2_new
                    for(int i = 0; i < (stride - 1); i++)
                    {
                        S_rhs_ptr[index + i] = S_rhs_ptr[index + i] - S_v[index + i] * S_rhs_ptr[index + stride];
                        S_rhs_ptr[index + stride + 1 + i]  = S_rhs_ptr[index + stride + 1 + i] - S_w[index + stride + 1 + i] * S_rhs_ptr[index + stride - 1];
                    }
                }
            }
            __syncthreads();

            if(tid < BLOCKSIZE / stride)
            {
                const int index = stride * (2 * tid);
                // stride = 2: 0, 4, 8, 12
                // stride = 4: 0, 8
                // stride = 8: 0

                const T v1b = S_v[index + stride - 1];
                const T w2t = S_w[index + stride];
                const T w1b = S_w[index + stride - 1];
                const T v2t = S_v[index + stride];

                const T det = static_cast<T>(1) / (static_cast<T>(1) - w2t * v1b);

                // |1  v1b||w1b_new| = |w1b|
                // |w2t 1 ||w2t_new|   |0  |
                S_w[index + stride - 1] = det * w1b;
                S_w[index + stride]     = -det * (w2t * w1b);

                // |1  v1b||v1b_new| = |0  |
                // |w2t 1 ||v2t_new|   |v2t|
                S_v[index + stride - 1] = -det * (v1b * v2t);
                S_v[index + stride]     = det * v2t;

                // w1t_new = w1t - v1t * w2t_new
                // v2b_new = v2b - w2b * v1b_new
                // w2b_new = -w2b * w1b_new
                // v1t_new = -v1t * v2t_new
                for(int i = 0; i < (stride - 1); i++)
                {
                    S_w[index + i] = S_w[index + i] - S_v[index + i] * S_w[index + stride];
                    S_v[index + stride + 1 + i]  = S_v[index + stride + 1 + i] - S_w[index + stride + 1 + i] * S_v[index + stride - 1];

                    S_w[index + stride + 1 + i]  = -S_w[index + stride + 1 + i] * S_w[index + stride - 1];
                    S_v[index + i] = -S_v[index + i] * S_v[index + stride];
                }
            }
            __syncthreads();
        }

        constexpr int stride = BLOCKSIZE;

        if(tid < BLOCKSIZE / stride)
        {
            const int index = stride * (2 * tid);
            // stride = 2: 0, 4, 8, 12
            // stride = 4: 0, 8
            // stride = 8: 0

            const T v1b = S_v[index + stride - 1];
            const T w2t = S_w[index + stride];

            const T det = static_cast<T>(1) / (static_cast<T>(1) - w2t * v1b);

            for(int c = 0; c < NCOLS; c++)
            {
                T* S_rhs_ptr = &S_rhs[2 * BLOCKSIZE * c];

                const T tmp1 = S_rhs_ptr[index + stride - 1];
                const T tmp2 = S_rhs_ptr[index + stride];

                // |1  v1b||rhs2_new| = |rhs2|
                // |w2t 1 ||rhs3_new|   |rhs3|
                S_rhs_ptr[index + stride - 1] = (tmp1 - v1b * tmp2) * det;
                S_rhs_ptr[index + stride] = (tmp2 - w2t * tmp1) * det;

                // rhs1_new = rhs1 - v1t * rhs3_new
                // rhs4_new = rhs4 - w2b * rhs2_new
                for(int i = 0; i < (stride - 1); i++)
                {
                    S_rhs_ptr[index + i] = S_rhs_ptr[index + i] - S_v[index + i] * S_rhs_ptr[index + stride];
                    S_rhs_ptr[index + stride + 1 + i]  = S_rhs_ptr[index + stride + 1 + i] - S_w[index + stride + 1 + i] * S_rhs_ptr[index + stride - 1];
                }
            }
        }
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    ROCSPARSE_DEVICE_ILF void reduced_system_solver_device_v2(T* __restrict__ S_w,
                                                              T* __restrict__ S_v,
                                                              T* __restrict__ S_rhs)
    {
        static_assert(BLOCKSIZE >= 2 && (BLOCKSIZE & (BLOCKSIZE - 1)) == 0);

        const uint32_t tid = threadIdx.x;

#pragma unroll
        for(uint32_t stride = 2; stride <= BLOCKSIZE; stride *= 2)
        {
            // Each group of stride threads owns 2 * stride rows. Offset 0 solves the
            // middle pair; offset k propagates to the pair k rows farther out.
            const uint32_t offset = tid & (stride - 1);
            const uint32_t right  = 2 * (tid - offset) + stride;
            const uint32_t left   = right - 1;

            if(offset == 0)
            {
                const T v1b = S_v[left];
                const T w2t = S_w[right];
                const T det = static_cast<T>(1) / (static_cast<T>(1) - w2t * v1b);

                for(uint32_t c = 0; c < NCOLS; ++c)
                {
                    T*      rhs  = S_rhs + 2 * BLOCKSIZE * c;
                    const T tmp1 = rhs[left];
                    const T tmp2 = rhs[right];

                    rhs[left]  = (tmp1 - v1b * tmp2) * det;
                    rhs[right] = (tmp2 - w2t * tmp1) * det;
                }

                // Only subsequent merges need the updated spikes.
                if(stride < BLOCKSIZE)
                {
                    const T w1b = S_w[left];
                    const T v2t = S_v[right];

                    S_w[left]  = det * w1b;
                    S_w[right] = -det * (w2t * w1b);
                    S_v[left]  = -det * (v1b * v2t);
                    S_v[right] = det * v2t;
                }
            }
            __syncthreads();

            if(offset != 0)
            {
                const uint32_t i   = left - offset;
                const uint32_t j   = right + offset;
                const T        v1t = S_v[i];
                const T        w2b = S_w[j];

                for(uint32_t c = 0; c < NCOLS; ++c)
                {
                    T* rhs = S_rhs + 2 * BLOCKSIZE * c;
                    rhs[i] = rhs[i] - v1t * rhs[right];
                    rhs[j] = rhs[j] - w2b * rhs[left];
                }

                if(stride < BLOCKSIZE)
                {
                    S_w[i] = S_w[i] - v1t * S_w[right];
                    S_v[j] = S_v[j] - w2b * S_v[left];
                    S_w[j] = -w2b * S_w[left];
                    S_v[i] = -v1t * S_v[right];
                }
            }

            // The caller synchronizes after the final merge.
            if(stride < BLOCKSIZE)
            {
                __syncthreads();
            }
        }
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void solve_fused_rhs_kernel(int m,
                                int ldb,
                                const T* __restrict__ coeff1,
                                const T* __restrict__ coeff2,
                                const T* __restrict__ coeff3,
                                const T* __restrict__ coeff4,
                                const T* __restrict__ coeff5,
                                const T* __restrict__ w,
                                const T* __restrict__ v,
                                const T* __restrict__ mt,
                                const int* mask,
                                T* __restrict__ B)
    {
        static_assert(BLOCKDIM >= 2);
        static_assert(BLOCKDIM <= 32);
        static_assert(BLOCKDIM % 2 == 0);
        static_assert(BLOCKSIZE % 2 == 0);
        static_assert(NCOLS <= BLOCKSIZE);
        static_assert(2 * BLOCKSIZE * (NCOLS + 2) * sizeof(T) <= 64 * 1024);

        const int tid = threadIdx.x;
        const int bid = blockIdx.x;

        // Column offset is 64-bit so the compiler keeps B's base in a scalar
        // register and folds each row into an immediate offset, matching version 2.
        const int64_t col0 = static_cast<int64_t>(NCOLS) * bid;

        T rhs_reg[NCOLS][BLOCKDIM];
        for(int c = 0; c < NCOLS; c++)
        {
            for(int i = 0; i < BLOCKDIM; i++)
            {
                const int row = BLOCKDIM * tid + i;
                rhs_reg[c][i] = (row < m) ? B[row + ldb * (col0 + c)] : static_cast<T>(0);
            }
        }

        // LBMT solve. Slots are inv_bk or bk_1*det, ak_1 or ck*det,
        // -ak_1*det, bk*det, ak_2, mt. Both arms read slots 0 and 1.
        const int part_mask = mask[tid];

        bool skip = false;
#pragma unroll
        for(int k = 0; k < BLOCKDIM; k++)
        {
            if(skip)
            {
                skip = false;
                continue;
            }

            const int k1 = (k + 1 < BLOCKDIM) ? (k + 1) : k;
            const int k2 = (k + 2 < BLOCKDIM) ? (k + 2) : k;

            // 1x1 pivoting
            if(((part_mask >> k) & 1) == 0)
            {
                const T inv_bk = coeff1[BLOCKSIZE * k + tid];
                const T ak_1   = coeff2[BLOCKSIZE * k + tid];

                // L * B * x = y
                for(int c = 0; c < NCOLS; c++)
                {
                    const T rhsk = rhs_reg[c][k] * inv_bk;

                    rhs_reg[c][k] = rhsk;

                    if(k < (BLOCKDIM - 1))
                    {
                        rhs_reg[c][k1] -= ak_1 * rhsk;
                    }
                }
            }
            else
            {
                const T bk_1_det  = coeff1[BLOCKSIZE * k + tid];
                const T ck_det    = coeff2[BLOCKSIZE * k + tid];
                const T nak_1_det = coeff4[BLOCKSIZE * k + tid];
                const T bk_det    = coeff5[BLOCKSIZE * k + tid];
                const T ak_2      = coeff3[BLOCKSIZE * k + tid];

                // L * B * x = y
                for(int c = 0; c < NCOLS; c++)
                {
                    const T rhsk   = rhs_reg[c][k];
                    const T rhsk_1 = rhs_reg[c][k1];

                    const T tmp0 = bk_1_det * rhsk - ck_det * rhsk_1;
                    const T tmp1 = nak_1_det * rhsk + bk_det * rhsk_1;

                    rhs_reg[c][k]  = tmp0;
                    rhs_reg[c][k1] = tmp1;

                    if(k < (BLOCKDIM - 2))
                    {
                        rhs_reg[c][k2] -= ak_2 * tmp1;
                    }
                }

                skip = true;
            }
        }

        int kc = BLOCKDIM - 1 - ((((part_mask >> (BLOCKDIM - 1)) & 1) != 0) ? 2 : 1);

        // backward solve (M^T * rhs = rhs)
#pragma unroll
        for(int k = BLOCKDIM - 2; k >= 0; k--)
        {
            if(k != kc)
            {
                continue;
            }

            // Both pivot types update row k, so do it before branching.
            const int km1 = (k > 0) ? (k - 1) : 0;
            const T   tmp = mt[BLOCKSIZE * k + tid];
            for(int c = 0; c < NCOLS; c++)
            {
                rhs_reg[c][k] -= tmp * rhs_reg[c][k + 1];
            }

            if(((part_mask >> k) & 1) == 0)
            {
                kc -= 1;
            }
            else
            {
                const T tmp2 = mt[BLOCKSIZE * km1 + tid];
                for(int c = 0; c < NCOLS; c++)
                {
                    rhs_reg[c][km1] -= tmp2 * rhs_reg[c][k + 1];
                }

                kc -= 2;
            }
        }

        // Solve reduced system
        __shared__ T S_w[2 * BLOCKSIZE];
        __shared__ T S_v[2 * BLOCKSIZE];
        __shared__ T S_rhs[2 * BLOCKSIZE * NCOLS];

        S_w[2 * tid] = w[tid];
        S_w[2 * tid + 1] = w[BLOCKSIZE * (BLOCKDIM - 1) + tid];
        S_v[2 * tid] = v[tid];
        S_v[2 * tid + 1] = v[BLOCKSIZE * (BLOCKDIM - 1) + tid];

        for(int c = 0; c < NCOLS; c++)
        {
            // S_rhs[2 * BLOCKSIZE * c + 2 * tid] = rhs_reg[BLOCKDIM * c + 0];
            // S_rhs[2 * BLOCKSIZE * c + 2 * tid + 1] = rhs_reg[BLOCKDIM * c + (BLOCKDIM - 1)];
            S_rhs[2 * BLOCKSIZE * c + 2 * tid] = rhs_reg[c][0];
            S_rhs[2 * BLOCKSIZE * c + 2 * tid + 1] = rhs_reg[c][(BLOCKDIM - 1)];
        }
        __syncthreads();

        reduced_system_solver_device_v2<BLOCKSIZE, BLOCKDIM, NCOLS>(S_w, S_v, S_rhs);
        __syncthreads();

        // Backward solve
        T x1[NCOLS];
        T x2[NCOLS];
        for(int c = 0; c < NCOLS; c++)
        {
            // rhs_reg[BLOCKDIM * c + 0]            = S_rhs[2 * BLOCKSIZE * c + 2 * tid];
            // rhs_reg[BLOCKDIM * c + (BLOCKDIM - 1)] = S_rhs[2 * BLOCKSIZE * c + 2 * tid + 1];
            rhs_reg[c][0]            = S_rhs[2 * BLOCKSIZE * c + 2 * tid];
            rhs_reg[c][(BLOCKDIM - 1)] = S_rhs[2 * BLOCKSIZE * c + 2 * tid + 1];

            // backward solve (S * x = rhs)
            x1[c] = (tid >= 1) ? S_rhs[2 * BLOCKSIZE * c + 2 * (tid - 1) + 1] : static_cast<T>(0);
            x2[c] = (tid < (BLOCKSIZE - 1)) ? S_rhs[2 * BLOCKSIZE * c + 2 * (tid + 1)] : static_cast<T>(0);
        }

        for(int j = 1; j < BLOCKDIM - 1; j++)
        {
            const T wj = w[BLOCKSIZE * j + tid];
            const T vj = v[BLOCKSIZE * j + tid];

            for(int c = 0; c < NCOLS; c++)
            {
                rhs_reg[c][j] = rhs_reg[c][j] - wj * x1[c] - vj * x2[c];
            }
        }

        // Transpose back
        for(int c = 0; c < NCOLS; c++)
        {
            for(int i = 0; i < BLOCKDIM; i++)
            {
                const int row = BLOCKDIM * tid + i;
                if(row < m)
                {
                    B[row + ldb * (col0 + c)] = rhs_reg[c][i];
                }
            }
        }
    }
}