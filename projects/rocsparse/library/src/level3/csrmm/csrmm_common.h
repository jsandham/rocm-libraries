/*! \file */
/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

// Keep the index and data tuples shared between the panel and merge paths.
// The panel translation units instantiate subsets so that the expensive
// FP16/BF16 row kernels can compile concurrently.
#define ROCSPARSE_CSRMM_INDICES(M, T, A, C) \
    M(T, int32_t, int32_t, A, A, C);        \
    M(T, int64_t, int32_t, A, A, C);        \
    M(T, int64_t, int64_t, A, A, C);

#define ROCSPARSE_CSRMM_REAL(M)                     \
    ROCSPARSE_CSRMM_INDICES(M, float, float, float) \
    ROCSPARSE_CSRMM_INDICES(M, double, double, double)

#define ROCSPARSE_CSRMM_COMPLEX(M)                                                    \
    ROCSPARSE_CSRMM_INDICES(                                                          \
        M, rocsparse_float_complex, rocsparse_float_complex, rocsparse_float_complex) \
    ROCSPARSE_CSRMM_INDICES(                                                          \
        M, rocsparse_double_complex, rocsparse_double_complex, rocsparse_double_complex)

#define ROCSPARSE_CSRMM_F16_F32(M) ROCSPARSE_CSRMM_INDICES(M, float, _Float16, float)

#define ROCSPARSE_CSRMM_F16_F16(M) ROCSPARSE_CSRMM_INDICES(M, float, _Float16, _Float16)

#define ROCSPARSE_CSRMM_BF16_F32(M) ROCSPARSE_CSRMM_INDICES(M, float, rocsparse_bfloat16, float)

#define ROCSPARSE_CSRMM_BF16_BF16(M) \
    ROCSPARSE_CSRMM_INDICES(M, float, rocsparse_bfloat16, rocsparse_bfloat16)

#define ROCSPARSE_CSRMM_INT8(M)                          \
    ROCSPARSE_CSRMM_INDICES(M, int32_t, int8_t, int32_t) \
    ROCSPARSE_CSRMM_INDICES(M, float, int8_t, float)

#define INSTANTIATE_KERNELS(M)   \
    ROCSPARSE_CSRMM_REAL(M)      \
    ROCSPARSE_CSRMM_COMPLEX(M)   \
    ROCSPARSE_CSRMM_F16_F32(M)   \
    ROCSPARSE_CSRMM_F16_F16(M)   \
    ROCSPARSE_CSRMM_BF16_F32(M)  \
    ROCSPARSE_CSRMM_BF16_BF16(M) \
    ROCSPARSE_CSRMM_INT8(M)
