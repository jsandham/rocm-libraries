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
// What a rocsparse-bench routine built on clients/kit needs from the command
// line (Arguments): the matrix as a plain rocsparse_kit::csr_matrix and the
// iteration counts.
//
// A generated matrix (random, Laplace, tridiagonal, pentadiagonal, zero) comes
// from kit/matrix_generators.hpp. A matrix file is read by the importers behind
// rocsparse_matrix_factory, straight into the std::vector members of the
// matrix: reading files is a feature of the benchmark only.
//
#pragma once

#include "kit/benchmark.hpp"
#include "kit/matrix_generators.hpp"
#include "kit/sparse_types.hpp"

#include "rocsparse_arguments.hpp"
#include "rocsparse_matrix_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>

// The matrix types that are stored as one triangle, the one arg.uplo names.
inline bool bench_stores_triangle(rocsparse_matrix_type matrix_type)
{
    return matrix_type == rocsparse_matrix_type_symmetric
           || matrix_type == rocsparse_matrix_type_hermitian
           || matrix_type == rocsparse_matrix_type_triangular;
}

// The generated matrix the command line describes. Not for a matrix file.
inline rocsparse_kit::matrix_spec bench_matrix_spec(const Arguments& arg)
{
    using namespace rocsparse_kit;

    const int64_t m = arg.M;
    const int64_t n = arg.N;

    matrix_spec spec;
    switch(arg.matrix)
    {
    case rocsparse_matrix_random:
    {
        if(arg.matrix_init_kind == rocsparse_matrix_init_kind_tunedavg)
        {
            // --matrix_init_kind tunedavg: an average row length that depends
            // on the number of columns.
            const int64_t row_nnz = (n >= 8192) ? 8 : (n >= 4096) ? 16 : (n >= 1024) ? 32 : 64;
            spec                  = random_clustered(m, n, std::min(m * row_nnz, m * n));
        }
        else
        {
            spec = random_sparse(m, n);
        }
        break;
    }
    case rocsparse_matrix_laplace_2d:
    {
        spec = laplace_2d(arg.dimx, arg.dimy, stencil::box);
        break;
    }
    case rocsparse_matrix_laplace_3d:
    {
        spec = laplace_3d(arg.dimx, arg.dimy, arg.dimz, stencil::box);
        break;
    }
    case rocsparse_matrix_tridiagonal:
    {
        if(arg.l >= 0 || -arg.l >= m || arg.u <= 0 || arg.u >= n)
        {
            throw std::invalid_argument(
                "tridiagonal matrix: --diag_l must be in (-M, 0) and --diag_u in (0, N)");
        }
        spec = diagonals(m, n, {arg.l, 0, arg.u});
        break;
    }
    case rocsparse_matrix_pentadiagonal:
    {
        if(arg.ll >= arg.l || arg.l >= 0 || -arg.ll >= m || arg.u <= 0 || arg.uu <= arg.u
           || arg.uu >= n)
        {
            throw std::invalid_argument("pentadiagonal matrix: the offsets must satisfy "
                                        "-M < diag_ll < diag_l < 0 < diag_u < diag_uu < N");
        }
        spec = diagonals(m, n, {arg.ll, arg.l, 0, arg.u, arg.uu});
        break;
    }
    case rocsparse_matrix_zero:
    {
        spec = empty_matrix(m, n);
        break;
    }
    default:
    {
        throw std::logic_error("bench_matrix_spec: the matrix is read from a file");
    }
    }

    if(bench_stores_triangle(arg.matrix_type))
    {
        spec = (arg.uplo == rocsparse_fill_mode_lower) ? spec.lower() : spec.upper();
    }
    if(arg.storage == rocsparse_storage_mode_unsorted)
    {
        spec = spec.unsorted();
    }
    return spec.with_base(arg.baseA);
}

// The matrix the command line asks for: generated, or read from the file given
// by --mtx, --rocalution, --rocsparseio, --smtx or --bsmtx. arg.M and arg.N do
// not apply to a Laplace matrix or to a file; the matrix returned has the sizes.
template <typename I, typename J, typename T>
rocsparse_kit::csr_matrix<I, J, T> bench_csr_matrix(const Arguments& arg)
{
    if(!rocsparse_arguments_has_datafile(arg))
    {
        return rocsparse_kit::generate<I, J, T>(bench_matrix_spec(arg));
    }

    // With --verify the values of a file are replaced by integers, so that the
    // comparison with the host result does not depend on the order of the sums.
    const bool to_int    = (arg.unit_check != 0);
    const bool full_rank = false;

    rocsparse_kit::csr_matrix<I, J, T> A;
    A.m    = static_cast<J>(arg.M);
    A.n    = static_cast<J>(arg.N);
    A.base = arg.baseA;
    rocsparse_matrix_factory<T, I, J> factory(arg, to_int, full_rank);
    factory.init_csr(A.row_ptr, A.col_ind, A.val, A.m, A.n, A.nnz, A.base);
    return A;
}

// --iters timed batches of --iters_inner calls each, after two untimed calls.
inline rocsparse_kit::repetitions bench_repetitions(const Arguments& arg)
{
    if(arg.iters_inner <= 0 || arg.iters <= 0)
    {
        std::cerr << "error: --iters and --iters_inner must be positive, exit program."
                  << std::endl;
        throw rocsparse_status_invalid_value;
    }

    rocsparse_kit::repetitions reps;
    reps.warmup          = 2;
    reps.batches         = static_cast<int>(arg.iters);
    reps.calls_per_batch = static_cast<int>(arg.iters_inner);
    return reps;
}
