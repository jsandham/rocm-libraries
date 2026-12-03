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

//
// rocSPARSE enum values as pieces of a GoogleTest parameter name. The tokens
// are the ones the YAML-driven suite uses (NT, T, CT; L, U; csradaptive, ...),
// so that the names of migrated tests stay recognizable and filters written
// against them keep matching.
//
#pragma once

#include "rocsparse-types.h"

#include <stdexcept>
#include <string>

namespace rocsparse_kit
{
    inline std::string name_token(rocsparse_operation trans)
    {
        switch(trans)
        {
        case rocsparse_operation_none:
            return "NT";
        case rocsparse_operation_transpose:
            return "T";
        case rocsparse_operation_conjugate_transpose:
            return "CT";
        }
        throw std::invalid_argument("rocsparse_kit::name_token: invalid rocsparse_operation");
    }

    inline std::string name_token(rocsparse_fill_mode uplo)
    {
        switch(uplo)
        {
        case rocsparse_fill_mode_lower:
            return "L";
        case rocsparse_fill_mode_upper:
            return "U";
        }
        throw std::invalid_argument("rocsparse_kit::name_token: invalid rocsparse_fill_mode");
    }

    inline std::string name_token(rocsparse_matrix_type type)
    {
        switch(type)
        {
        case rocsparse_matrix_type_general:
            return "general";
        case rocsparse_matrix_type_symmetric:
            return "symmetric";
        case rocsparse_matrix_type_hermitian:
            return "hermitian";
        case rocsparse_matrix_type_triangular:
            return "triangular";
        }
        throw std::invalid_argument("rocsparse_kit::name_token: invalid rocsparse_matrix_type");
    }

    inline std::string name_token(rocsparse_spmv_alg alg)
    {
        switch(alg)
        {
        case rocsparse_spmv_alg_default:
            return "default";
        case rocsparse_spmv_alg_coo:
            return "coo";
        case rocsparse_spmv_alg_csr_adaptive:
            return "csradaptive";
        case rocsparse_spmv_alg_csr_rowsplit:
            return "csrrowsplit";
        case rocsparse_spmv_alg_ell:
            return "ell";
        case rocsparse_spmv_alg_coo_atomic:
            return "cooatomic";
        case rocsparse_spmv_alg_bsr:
            return "bsr";
        case rocsparse_spmv_alg_csr_lrb:
            return "csrlrb";
        case rocsparse_spmv_alg_csr_nnzsplit:
            return "csrnnzsplit";
        case rocsparse_spmv_alg_sell:
            return "sell";
        }
        throw std::invalid_argument("rocsparse_kit::name_token: invalid rocsparse_spmv_alg");
    }
}
