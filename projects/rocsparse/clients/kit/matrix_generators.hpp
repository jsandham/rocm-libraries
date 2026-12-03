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
// Generated test matrices. No test reads a matrix from a file.
//
// A matrix_spec is a small value that says which matrix to build: a sparsity
// pattern, its parameters, and modifiers. It is test-case data: it can be
// copied, put in a case table and printed as part of the test name. Building
// the matrix is a separate step, generate<I, J, T>(spec), called in the test
// body with the index and value types of that case.
//
//     using namespace rocsparse_kit;
//
//     matrix_spec spec = random_variable(100000, 100000, 1, 400).with_dense_rows(2, 60000);
//     csr_matrix<int32_t, int32_t, double> A = generate<int32_t, int32_t, double>(spec);
//
// Patterns
//     dense, diagonal, tridiagonal, banded, diagonals   structured
//     laplace_2d, laplace_3d                             finite-difference stencils
//     random_uniform                                     same number of non-zeros in every row
//     random_variable                                    heavy-tailed row lengths, optional
//                                                        near-dense rows and empty rows
//     random_scattered                                   non-zeros thrown at random positions
//     random_clustered, random_sparse                    random columns close to the diagonal
//     empty_matrix                                       no non-zeros
// Every pattern takes m and n separately, so wide and tall matrices need no
// pattern of their own.
//
// Modifiers (each returns a modified copy, so they chain)
//     symmetric()            pattern and values become symmetric
//     lower(), upper()       keep one triangle, with the diagonal
//     diagonally_dominant()  full diagonal, each entry larger than the rest of its row
//     unsorted()             shuffle the column order inside each row
//     one_based()            index base one
//     with_values(kind)      integers (default), positive_integers, ones, fractions
//     with_seed(seed)        another matrix of the same family
//     within_band(kl, ku)    random patterns only: keep columns within a band
//
// Generation is deterministic: the same spec gives the same matrix on every
// platform (see kit/values.hpp).
//
#pragma once

#include "sparse_types.hpp"
#include "values.hpp"

#include "rocsparse-types.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocsparse_kit
{
    enum class matrix_pattern
    {
        empty,
        dense,
        diagonals,
        laplace_2d,
        laplace_3d,
        random_uniform,
        random_variable,
        random_scattered,
        random_clustered
    };

    enum class matrix_part
    {
        full,
        lower,
        upper
    };

    // Which grid points a Laplace pattern couples a point with.
    enum class stencil
    {
        // The neighbours one step along one axis: 5 points in two dimensions,
        // 7 in three. The textbook finite-difference Laplacian.
        star,
        // Every point of the surrounding 3 x 3 (x 3) box: 9 and 27 points. The
        // matrices of rocsparse_matrix_laplace_2d and rocsparse_matrix_laplace_3d,
        // and of `rocsparse-bench --dimx --dimy --dimz`.
        box
    };

    struct matrix_spec
    {
        // ----- pattern and its parameters -------------------------------------
        matrix_pattern pattern = matrix_pattern::empty;
        int64_t        m       = 0;
        int64_t        n       = 0;

        // diagonals: column minus row of every stored diagonal, ascending.
        std::vector<int64_t> offsets;

        // laplace_2d, laplace_3d: grid dimensions and coupled neighbours.
        int64_t dimx  = 0;
        int64_t dimy  = 0;
        int64_t dimz  = 0;
        stencil shape = stencil::star;

        // random_uniform: non-zeros in every row.
        // random_variable: non-zeros in the shortest non-empty row.
        int64_t row_nnz = 0;
        // random_variable: non-zeros in the longest ordinary row.
        int64_t row_nnz_max = 0;
        // random_variable: each step up the tail multiplies the row length by
        // this percentage and halves the number of rows that get there.
        int growth_percent = 150;
        // random_variable: this many rows are given dense_row_nnz non-zeros.
        int64_t dense_rows    = 0;
        int64_t dense_row_nnz = 0;
        // random_variable: percentage of rows left empty.
        int empty_rows_percent = 0;

        // random_scattered, random_clustered: total number of non-zeros.
        int64_t nnz = 0;

        // Random patterns: columns are drawn from [row - band_lower, row +
        // band_upper]. Negative means the whole row.
        int64_t band_lower = -1;
        int64_t band_upper = -1;

        // ----- modifiers ------------------------------------------------------
        bool                 is_symmetric = false;
        matrix_part          part         = matrix_part::full;
        bool                 is_dominant  = false;
        bool                 is_unsorted  = false;
        rocsparse_index_base base         = rocsparse_index_base_zero;
        value_kind           values       = value_kind::integers;
        // Laplace patterns only: the stencil coefficients (-1 for each neighbour,
        // the number of neighbours of an interior point on the diagonal) instead
        // of `values`.
        bool     stencil_values = false;
        uint64_t seed           = default_seed;

        // Replaces the pattern part of name(); the presets use it.
        std::string label;

        static constexpr uint64_t default_seed = 0x726F6373ull; // "rocs"

        matrix_spec symmetric() const;
        matrix_spec lower() const;
        matrix_spec upper() const;
        matrix_spec diagonally_dominant() const;
        matrix_spec unsorted() const;
        matrix_spec one_based() const;
        matrix_spec with_base(rocsparse_index_base new_base) const;
        matrix_spec with_values(value_kind kind) const;
        matrix_spec with_seed(uint64_t new_seed) const;
        matrix_spec within_band(int64_t lower_bandwidth, int64_t upper_bandwidth) const;
        matrix_spec with_dense_rows(int64_t count, int64_t row_nnz_of_each) const;
        matrix_spec with_empty_rows(int percent) const;
        matrix_spec with_growth(int percent) const;
        matrix_spec named(const std::string& new_label) const;

        // Alphanumerics and underscores only, and different for different specs
        // (a label must be unique among the specs of one test suite).
        std::string name() const;
    };

    // ----- patterns -----------------------------------------------------------
    matrix_spec empty_matrix(int64_t m, int64_t n);
    matrix_spec dense(int64_t m, int64_t n);
    matrix_spec diagonal(int64_t m, int64_t n);
    matrix_spec tridiagonal(int64_t m, int64_t n);
    // Diagonals -lower_bandwidth to upper_bandwidth.
    matrix_spec banded(int64_t m, int64_t n, int64_t lower_bandwidth, int64_t upper_bandwidth);
    // Any set of diagonals; an offset is column minus row.
    matrix_spec diagonals(int64_t m, int64_t n, std::vector<int64_t> offsets);
    // Stencil on a dimx by dimy grid: m = n = dimx * dimy. Five points per row
    // with stencil::star, nine with stencil::box.
    matrix_spec laplace_2d(int64_t dimx, int64_t dimy, stencil shape = stencil::star);
    // Stencil on a dimx by dimy by dimz grid: seven points per row with
    // stencil::star, 27 with stencil::box.
    matrix_spec laplace_3d(int64_t dimx, int64_t dimy, int64_t dimz, stencil shape = stencil::star);
    // min(nnz_per_row, n) non-zeros in every row.
    matrix_spec random_uniform(int64_t m, int64_t n, int64_t nnz_per_row);
    // Row lengths between min_row_nnz and max_row_nnz with a heavy tail: most
    // rows are short, a few are long.
    matrix_spec random_variable(int64_t m, int64_t n, int64_t min_row_nnz, int64_t max_row_nnz);
    // nnz non-zeros, each in a row chosen at random: row lengths vary mildly and
    // rows can be empty.
    matrix_spec random_scattered(int64_t m, int64_t n, int64_t nnz);
    // Exactly nnz non-zeros (nnz <= m * n) close to the diagonal. A row has
    // between zero and about twice the average number of non-zeros, in columns
    // at most twice the longest row away from the diagonal; next to the last
    // column, and in the rows below it, the window moves left instead.
    // This is how rocsparse_matrix_random has always been generated, so SpMV on
    // it reads x with far better locality than on random_scattered.
    matrix_spec random_clustered(int64_t m, int64_t n, int64_t nnz);
    // The "random" matrix of the YAML-driven suite and of rocsparse-bench:
    // random_clustered with 2 non-zeros per row or column for large matrices,
    // 2% for small ones.
    matrix_spec random_sparse(int64_t m, int64_t n);
    int64_t     random_default_nnz(int64_t m, int64_t n);

    // ----- generation ---------------------------------------------------------
    // The pattern of a spec, with 64-bit zero-based indices.
    struct sparsity
    {
        int64_t              m = 0;
        int64_t              n = 0;
        std::vector<int64_t> row_ptr; // m + 1 entries
        std::vector<int64_t> col_ind;
        // With diagonally_dominant(): the value of each diagonal entry.
        std::vector<int64_t> dominant_diagonal;
    };

    // Throws std::invalid_argument for a spec that makes no sense (negative
    // sizes, symmetric() on a rectangular matrix, ...).
    sparsity make_sparsity(const matrix_spec& spec);

    // The value at (row, col) of the matrix a spec describes: a function of the
    // seed and the position only, so it does not depend on the modifiers that
    // remove or reorder entries. Off the diagonal of a diagonally_dominant()
    // matrix this is the stored value; on it, the stored value is larger.
    template <typename T>
    T value_at(const matrix_spec& spec, int64_t row, int64_t col)
    {
        if(spec.stencil_values)
        {
            const bool   three_dimensional = (spec.pattern == matrix_pattern::laplace_3d);
            const double neighbours        = (spec.shape == stencil::star)
                                                 ? (three_dimensional ? 6.0 : 4.0)
                                                 : (three_dimensional ? 26.0 : 8.0);
            return make_scalar<T>(row == col ? neighbours : -1.0);
        }
        // A symmetric matrix takes the value of (row, col) and of (col, row)
        // from the same hash.
        const bool     swap = spec.is_symmetric && row > col;
        const uint64_t a    = static_cast<uint64_t>(swap ? col : row);
        const uint64_t b    = static_cast<uint64_t>(swap ? row : col);
        return make_value<T>(spec.values, hash64(spec.seed, a, b));
    }

    // Builds the matrix with index types I (non-zeros) and J (rows and columns)
    // and value type T. Throws std::overflow_error if the matrix does not fit
    // in the index types.
    template <typename I, typename J, typename T>
    csr_matrix<I, J, T> generate(const matrix_spec& spec)
    {
        const sparsity pattern = make_sparsity(spec);
        const int64_t  nnz     = pattern.row_ptr.back();
        const int64_t  base    = static_cast<int64_t>(spec.base);

        // The largest numbers stored: the last row pointer, the dimensions, and
        // the last column index.
        const int64_t max_i = static_cast<int64_t>(std::numeric_limits<I>::max());
        const int64_t max_j = static_cast<int64_t>(std::numeric_limits<J>::max());
        if(nnz + base > max_i || pattern.m > max_j || pattern.n > max_j
           || pattern.n - 1 + base > max_j)
        {
            throw std::overflow_error("rocsparse_kit::generate: matrix " + spec.name()
                                      + " does not fit in the index types");
        }

        csr_matrix<I, J, T> A;
        A.m    = static_cast<J>(pattern.m);
        A.n    = static_cast<J>(pattern.n);
        A.nnz  = static_cast<I>(nnz);
        A.base = spec.base;
        A.row_ptr.resize(static_cast<size_t>(pattern.m) + 1);
        A.col_ind.resize(static_cast<size_t>(nnz));
        A.val.resize(static_cast<size_t>(nnz));

        for(int64_t i = 0; i <= pattern.m; ++i)
        {
            A.row_ptr[i] = static_cast<I>(pattern.row_ptr[i] + base);
        }

        // value_at() for every entry, with the part of the hash that depends on
        // the row alone taken out of the inner loop.
        const bool     hashed   = !spec.stencil_values;
        const bool     mirrored = spec.is_symmetric;
        const uint64_t seed_key = mix64(spec.seed);
        // Stencil values depend on whether the entry is on the diagonal only.
        const T stencil_diagonal = hashed ? T{} : value_at<T>(spec, 0, 0);
        const T stencil_other    = hashed ? T{} : value_at<T>(spec, 0, 1);
        for(int64_t i = 0; i < pattern.m; ++i)
        {
            const uint64_t row_key = mix64(seed_key ^ static_cast<uint64_t>(i));
            for(int64_t k = pattern.row_ptr[i]; k < pattern.row_ptr[i + 1]; ++k)
            {
                const int64_t j = pattern.col_ind[k];
                A.col_ind[k]    = static_cast<J>(j + base);
                if(spec.is_dominant && i == j)
                {
                    A.val[k] = make_scalar<T>(static_cast<double>(pattern.dominant_diagonal[i]));
                }
                else if(!hashed)
                {
                    A.val[k] = (i == j) ? stencil_diagonal : stencil_other;
                }
                else if(mirrored && i > j)
                {
                    A.val[k] = make_value<T>(spec.values,
                                             mix64(mix64(seed_key ^ static_cast<uint64_t>(j))
                                                   ^ static_cast<uint64_t>(i)));
                }
                else
                {
                    A.val[k]
                        = make_value<T>(spec.values, mix64(row_key ^ static_cast<uint64_t>(j)));
                }
            }
        }

        return A;
    }
}
