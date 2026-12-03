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
// Tests of the matrix generators (clients/kit/matrix_generators.hpp). The
// integration tests have no matrix files to fall back on, so the generators
// must deliver what their names promise: a valid CSR matrix, the pattern and
// the row-length distribution asked for, the modifiers applied, and the same
// matrix every time.
//
#include "kit/matrix_generators.hpp"
#include "kit/matrix_presets.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using namespace rocsparse_kit;

    using matrix = csr_matrix<int64_t, int32_t, double>;

    matrix make(const matrix_spec& spec)
    {
        return generate<int64_t, int32_t, double>(spec);
    }

    // The structural invariants of CSR, whatever the pattern.
    void expect_valid_csr(const matrix& A, const matrix_spec& spec)
    {
        const int64_t base = static_cast<int64_t>(A.base);

        ASSERT_EQ(A.m, spec.m) << spec.name();
        ASSERT_EQ(A.n, spec.n) << spec.name();
        ASSERT_EQ(A.base, spec.base) << spec.name();
        ASSERT_EQ(A.row_ptr.size(), static_cast<size_t>(A.m) + 1) << spec.name();
        ASSERT_EQ(A.row_ptr.front(), base) << spec.name();
        ASSERT_EQ(A.row_ptr.back(), A.nnz + base) << spec.name();
        ASSERT_EQ(A.col_ind.size(), static_cast<size_t>(A.nnz)) << spec.name();
        ASSERT_EQ(A.val.size(), static_cast<size_t>(A.nnz)) << spec.name();

        for(int64_t i = 0; i < A.m; ++i)
        {
            ASSERT_LE(A.row_ptr[i], A.row_ptr[i + 1]) << spec.name() << ", row " << i;

            std::set<int32_t> seen;
            for(int64_t k = A.row_ptr[i] - base; k < A.row_ptr[i + 1] - base; ++k)
            {
                const int32_t j = A.col_ind[k];
                ASSERT_GE(j, base) << spec.name() << ", row " << i;
                ASSERT_LT(j, A.n + base) << spec.name() << ", row " << i;
                ASSERT_TRUE(seen.insert(j).second)
                    << spec.name() << ": column " << j << " twice in row " << i;
                if(!spec.is_unsorted && k > A.row_ptr[i] - base)
                {
                    ASSERT_LT(A.col_ind[k - 1], j) << spec.name() << ": row " << i << " not sorted";
                }
            }
        }
    }

    std::vector<int64_t> row_lengths(const matrix& A)
    {
        std::vector<int64_t> lengths(static_cast<size_t>(A.m));
        for(int64_t i = 0; i < A.m; ++i)
        {
            lengths[i] = A.row_ptr[i + 1] - A.row_ptr[i];
        }
        return lengths;
    }

    // (row, column) -> value, zero-based.
    std::map<std::pair<int64_t, int64_t>, double> entries(const matrix& A)
    {
        std::map<std::pair<int64_t, int64_t>, double> map;
        const int64_t                                 base = static_cast<int64_t>(A.base);
        for(int64_t i = 0; i < A.m; ++i)
        {
            for(int64_t k = A.row_ptr[i] - base; k < A.row_ptr[i + 1] - base; ++k)
            {
                map[{i, A.col_ind[k] - base}] = A.val[k];
            }
        }
        return map;
    }

    struct length_stats
    {
        int64_t min;
        int64_t median;
        int64_t max;
        double  mean;
        int64_t empty;
    };

    length_stats stats_of(std::vector<int64_t> lengths)
    {
        length_stats s{0, 0, 0, 0.0, 0};
        if(lengths.empty())
        {
            return s;
        }
        std::sort(lengths.begin(), lengths.end());
        s.min         = lengths.front();
        s.median      = lengths[lengths.size() / 2];
        s.max         = lengths.back();
        int64_t total = 0;
        for(const int64_t length : lengths)
        {
            total += length;
            s.empty += (length == 0);
        }
        s.mean = static_cast<double>(total) / static_cast<double>(lengths.size());
        return s;
    }

    // ----- structured patterns --------------------------------------------------
    TEST(kit_generators, dense_has_every_entry)
    {
        for(const matrix_spec& spec :
            {dense(5, 7), dense(7, 5), dense(1, 1), dense(0, 4), dense(4, 0)})
        {
            const matrix A = make(spec);
            expect_valid_csr(A, spec);
            EXPECT_EQ(A.nnz, spec.m * spec.n) << spec.name();
        }
    }

    TEST(kit_generators, empty_matrix_has_no_entry)
    {
        const matrix A = make(empty_matrix(6, 9));
        expect_valid_csr(A, empty_matrix(6, 9));
        EXPECT_EQ(A.nnz, 0);
    }

    TEST(kit_generators, diagonal_and_tridiagonal)
    {
        // Square, wide and tall.
        for(const auto& size :
            std::vector<std::pair<int64_t, int64_t>>{{9, 9}, {5, 12}, {12, 5}, {1, 1}})
        {
            const int64_t m = size.first;
            const int64_t n = size.second;

            const matrix D = make(diagonal(m, n));
            expect_valid_csr(D, diagonal(m, n));
            EXPECT_EQ(D.nnz, std::min(m, n));

            const matrix T = make(tridiagonal(m, n));
            expect_valid_csr(T, tridiagonal(m, n));
            for(const auto& entry : entries(T))
            {
                EXPECT_LE(std::abs(entry.first.first - entry.first.second), 1);
            }
            // Main diagonal, and the sub- and super-diagonal as far as they fit.
            const int64_t expected = std::min(m, n) + std::min(m - 1, n) + std::min(m, n - 1);
            EXPECT_EQ(T.nnz, expected) << m << " x " << n;
        }
    }

    TEST(kit_generators, banded_fills_the_band_and_nothing_else)
    {
        const matrix_spec spec = banded(40, 33, 3, 5);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);

        const auto map   = entries(A);
        int64_t    count = 0;
        for(int64_t i = 0; i < 40; ++i)
        {
            for(int64_t j = 0; j < 33; ++j)
            {
                const bool in_band = (j - i >= -3 && j - i <= 5);
                EXPECT_EQ(map.count({i, j}) == 1, in_band) << "(" << i << ", " << j << ")";
                count += in_band;
            }
        }
        EXPECT_EQ(A.nnz, count);
        EXPECT_THROW(banded(4, 4, -1, 0), std::invalid_argument);
    }

    TEST(kit_generators, diagonals_at_arbitrary_offsets)
    {
        // Given out of order and with a duplicate: both are tidied up.
        const matrix_spec spec = diagonals(50, 50, {7, -3, 0, 7, -20});
        EXPECT_EQ(spec.offsets, (std::vector<int64_t>{-20, -3, 0, 7}));

        const matrix A = make(spec);
        expect_valid_csr(A, spec);
        for(const auto& entry : entries(A))
        {
            const int64_t offset = entry.first.second - entry.first.first;
            EXPECT_TRUE(offset == -20 || offset == -3 || offset == 0 || offset == 7) << offset;
        }
        EXPECT_EQ(A.nnz, 30 + 47 + 50 + 43);
    }

    TEST(kit_generators, laplace_2d_is_the_five_point_stencil)
    {
        const int64_t     dimx = 7;
        const int64_t     dimy = 4;
        const matrix_spec spec = laplace_2d(dimx, dimy);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);

        EXPECT_EQ(A.m, dimx * dimy);
        EXPECT_EQ(A.n, dimx * dimy);
        EXPECT_EQ(A.nnz, 5 * dimx * dimy - 2 * dimx - 2 * dimy);

        const auto map = entries(A);
        for(const auto& entry : map)
        {
            const int64_t i = entry.first.first;
            const int64_t j = entry.first.second;
            EXPECT_EQ(entry.second, i == j ? 4.0 : -1.0);
            // Symmetric, and a neighbour is one step in x or one step in y.
            EXPECT_EQ(map.count({j, i}), 1u);
            const int64_t distance = std::abs(i % dimx - j % dimx) + std::abs(i / dimx - j / dimx);
            EXPECT_LE(distance, 1) << "(" << i << ", " << j << ")";
        }
    }

    TEST(kit_generators, laplace_3d_is_the_seven_point_stencil)
    {
        const int64_t     dimx = 5;
        const int64_t     dimy = 4;
        const int64_t     dimz = 3;
        const matrix_spec spec = laplace_3d(dimx, dimy, dimz);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);

        EXPECT_EQ(A.m, dimx * dimy * dimz);
        EXPECT_EQ(A.nnz, 7 * dimx * dimy * dimz - 2 * (dimx * dimy + dimy * dimz + dimx * dimz));

        const auto map = entries(A);
        for(const auto& entry : map)
        {
            EXPECT_EQ(entry.second, entry.first.first == entry.first.second ? 6.0 : -1.0);
            EXPECT_EQ(map.count({entry.first.second, entry.first.first}), 1u);
        }

        // Interior rows have all seven entries.
        const std::vector<int64_t> lengths = row_lengths(A);
        EXPECT_EQ(lengths[1 + dimx * (1 + dimy * 1)], 7);
        EXPECT_EQ(lengths[0], 4);
    }

    TEST(kit_generators, laplace_box_couples_every_point_of_the_surrounding_box)
    {
        // Two dimensions: nine points.
        {
            const int64_t     dimx = 7;
            const int64_t     dimy = 4;
            const matrix_spec spec = laplace_2d(dimx, dimy, stencil::box);
            const matrix      A    = make(spec);
            expect_valid_csr(A, spec);

            EXPECT_EQ(A.m, dimx * dimy);
            // Every pair of points at most one step apart in x and in y.
            EXPECT_EQ(A.nnz, (3 * dimx - 2) * (3 * dimy - 2));

            const auto map = entries(A);
            for(const auto& entry : map)
            {
                const int64_t i = entry.first.first;
                const int64_t j = entry.first.second;
                EXPECT_EQ(entry.second, i == j ? 8.0 : -1.0);
                EXPECT_EQ(map.count({j, i}), 1u);
                EXPECT_LE(std::abs(i % dimx - j % dimx), 1) << "(" << i << ", " << j << ")";
                EXPECT_LE(std::abs(i / dimx - j / dimx), 1) << "(" << i << ", " << j << ")";
            }

            const std::vector<int64_t> lengths = row_lengths(A);
            EXPECT_EQ(lengths[0], 4);
            EXPECT_EQ(lengths[1], 6);
            EXPECT_EQ(lengths[1 + dimx], 9);
        }

        // Three dimensions: 27 points.
        {
            const int64_t     dimx = 5;
            const int64_t     dimy = 4;
            const int64_t     dimz = 3;
            const matrix_spec spec = laplace_3d(dimx, dimy, dimz, stencil::box);
            const matrix      A    = make(spec);
            expect_valid_csr(A, spec);

            EXPECT_EQ(A.m, dimx * dimy * dimz);
            EXPECT_EQ(A.nnz, (3 * dimx - 2) * (3 * dimy - 2) * (3 * dimz - 2));

            const auto map = entries(A);
            for(const auto& entry : map)
            {
                EXPECT_EQ(entry.second, entry.first.first == entry.first.second ? 26.0 : -1.0);
                EXPECT_EQ(map.count({entry.first.second, entry.first.first}), 1u);
            }

            const std::vector<int64_t> lengths = row_lengths(A);
            EXPECT_EQ(lengths[0], 8);
            EXPECT_EQ(lengths[1 + dimx * (1 + dimy * 1)], 27);
        }
    }

    TEST(kit_generators, laplace_takes_other_values_on_request)
    {
        const matrix A = make(laplace_2d(6, 6).with_values(value_kind::ones));
        for(const double value : A.val)
        {
            EXPECT_EQ(value, 1.0);
        }
    }

    // ----- random patterns ------------------------------------------------------
    TEST(kit_generators, random_uniform_has_the_same_length_in_every_row)
    {
        // Square, wide, tall, and more non-zeros asked for than there are columns.
        const std::vector<std::pair<matrix_spec, int64_t>> specs
            = {{random_uniform(300, 300, 12), 12},
               {random_uniform(20, 5000, 700), 700},
               {random_uniform(5000, 20, 6), 6},
               {random_uniform(50, 8, 30), 8},
               {random_uniform(50, 50, 0), 0}};

        for(const auto& item : specs)
        {
            const matrix A = make(item.first);
            expect_valid_csr(A, item.first);
            for(const int64_t length : row_lengths(A))
            {
                ASSERT_EQ(length, item.second) << item.first.name();
            }
        }
    }

    TEST(kit_generators, random_uniform_rows_differ_from_each_other)
    {
        const matrix                   A = make(random_uniform(200, 100000, 5));
        std::set<std::vector<int32_t>> rows;
        for(int64_t i = 0; i < A.m; ++i)
        {
            rows.insert(std::vector<int32_t>(A.col_ind.begin() + A.row_ptr[i],
                                             A.col_ind.begin() + A.row_ptr[i + 1]));
        }
        EXPECT_EQ(rows.size(), 200u);
    }

    TEST(kit_generators, random_variable_has_a_heavy_tail)
    {
        const matrix_spec spec = random_variable(50000, 50000, 4, 2000);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);

        const length_stats s = stats_of(row_lengths(A));
        EXPECT_GE(s.min, 4);
        EXPECT_LE(s.max, 2000);
        // Most rows are short, a few are long: the median is close to the
        // minimum, the mean is well above the median, the longest row is far
        // above both.
        EXPECT_LE(s.median, 8);
        EXPECT_GT(s.mean, 1.25 * static_cast<double>(s.median));
        EXPECT_GT(s.max, 50 * s.median);
        EXPECT_EQ(s.empty, 0);
    }

    TEST(kit_generators, random_variable_growth_controls_the_tail)
    {
        const length_stats mild
            = stats_of(row_lengths(make(random_variable(40000, 40000, 20, 4000).with_growth(110))));
        const length_stats heavy
            = stats_of(row_lengths(make(random_variable(40000, 40000, 20, 4000).with_growth(200))));
        EXPECT_LT(mild.mean, heavy.mean);
        EXPECT_LT(mild.max, heavy.max);
        EXPECT_LT(mild.max, 200);
        EXPECT_EQ(heavy.max, 4000);
    }

    TEST(kit_generators, random_variable_dense_and_empty_rows)
    {
        const matrix_spec spec
            = random_variable(20000, 30000, 2, 100).with_dense_rows(3, 25000).with_empty_rows(10);
        const matrix A = make(spec);
        expect_valid_csr(A, spec);

        const std::vector<int64_t> lengths = row_lengths(A);
        const int64_t dense_count = std::count(lengths.begin(), lengths.end(), int64_t(25000));
        EXPECT_GE(dense_count, 1);
        EXPECT_LE(dense_count, 3);

        const length_stats s = stats_of(lengths);
        EXPECT_EQ(s.max, 25000);
        // 10% of 20000, give or take sampling noise.
        EXPECT_GT(s.empty, 1700);
        EXPECT_LT(s.empty, 2300);

        // Apart from the dense rows nothing exceeds the cap.
        for(const int64_t length : lengths)
        {
            EXPECT_TRUE(length <= 100 || length == 25000) << length;
        }
    }

    TEST(kit_generators, random_scattered_places_the_requested_number_of_non_zeros)
    {
        const matrix_spec spec = random_scattered(4000, 6000, 40000);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);
        EXPECT_EQ(A.nnz, 40000);

        // Row lengths vary around the mean of 10.
        const length_stats s = stats_of(row_lengths(A));
        EXPECT_LT(s.min, 6);
        EXPECT_GT(s.max, 15);
        EXPECT_LT(s.max, 40);
    }

    TEST(kit_generators, random_scattered_caps_a_row_at_the_number_of_columns)
    {
        // 1000 non-zeros into 10 rows of 5 columns.
        const matrix_spec spec = random_scattered(10, 5, 1000);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);
        EXPECT_EQ(A.nnz, 50);
    }

    TEST(kit_generators, random_clustered_keeps_the_columns_close_to_the_diagonal)
    {
        // Square, wide and tall. The average row has 6, 3 and 12 non-zeros.
        for(const matrix_spec& spec : {random_clustered(5000, 5000, 30000),
                                       random_clustered(2000, 9000, 6000),
                                       random_clustered(9000, 700, 108000)})
        {
            SCOPED_TRACE(spec.name());
            const matrix A = make(spec);
            expect_valid_csr(A, spec);
            EXPECT_EQ(A.nnz, spec.nnz);

            // Every length from zero to twice the average, and a little more in
            // the rows that took the non-zeros still missing after the draw.
            const int64_t      average = spec.nnz / spec.m;
            const length_stats s       = stats_of(row_lengths(A));
            EXPECT_EQ(s.min, 0);
            EXPECT_GE(s.max, 2 * average);
            EXPECT_LE(s.max, 2 * average + 3);

            // 2 * radius + 1 columns around the diagonal, moved left at the
            // right edge of the matrix and in the rows below its last column.
            const int64_t radius = 2 * s.max;
            for(const auto& entry : entries(A))
            {
                const int64_t i    = entry.first.first;
                const int64_t j    = entry.first.second;
                const int64_t last = std::min(i + radius, spec.n - 1);
                EXPECT_LE(j, last) << "row " << i;
                EXPECT_GE(j, last - 2 * radius) << "row " << i;
            }
        }
    }

    TEST(kit_generators, random_clustered_fills_a_matrix_up_to_dense)
    {
        // More than the average draw gives, up to every position.
        for(const int64_t nnz : {0, 1, 59, 60})
        {
            const matrix_spec spec = random_clustered(10, 6, nnz);
            const matrix      A    = make(spec);
            expect_valid_csr(A, spec);
            EXPECT_EQ(A.nnz, nnz);
        }
        EXPECT_THROW(make_sparsity(random_clustered(10, 6, 61)), std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_clustered(10, 6, -1)), std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_clustered(0, 6, 1)), std::invalid_argument);
    }

    TEST(kit_generators, random_sparse_has_the_density_of_the_yaml_suite)
    {
        EXPECT_EQ(random_default_nnz(20000, 20000), 40000);
        EXPECT_EQ(random_default_nnz(1000, 1000), 20000);
        EXPECT_EQ(random_default_nnz(7111, 4441), 8882);
        EXPECT_EQ(random_default_nnz(12, 12), 36);
        EXPECT_EQ(random_default_nnz(3, 2), 3);
        EXPECT_EQ(random_default_nnz(0, 5), 0);
        EXPECT_EQ(random_default_nnz(5, 0), 0);

        const matrix_spec spec = random_sparse(7111, 4441);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);
        EXPECT_EQ(A.nnz, 8882);
        // Barely more than one non-zero per row on average: many rows are empty.
        EXPECT_GT(stats_of(row_lengths(A)).empty, 1000);
    }

    TEST(kit_generators, empty_dimensions)
    {
        for(const matrix_spec& spec : {random_sparse(0, 0),
                                       random_sparse(0, 4441),
                                       random_sparse(7111, 0),
                                       random_uniform(0, 10, 3),
                                       random_variable(10, 0, 1, 5),
                                       tridiagonal(0, 0),
                                       laplace_2d(0, 5)})
        {
            const matrix A = make(spec);
            expect_valid_csr(A, spec);
            EXPECT_EQ(A.nnz, 0) << spec.name();
        }
    }

    TEST(kit_generators, within_band_keeps_columns_near_the_diagonal)
    {
        const matrix_spec spec = random_variable(3000, 3000, 3, 40).within_band(25, 60);
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);
        EXPECT_GT(A.nnz, 9000);
        for(const auto& entry : entries(A))
        {
            const int64_t offset = entry.first.second - entry.first.first;
            EXPECT_GE(offset, -25);
            EXPECT_LE(offset, 60);
        }
    }

    // ----- modifiers ------------------------------------------------------------
    TEST(kit_generators, symmetric_mirrors_pattern_and_values)
    {
        const matrix_spec spec = random_scattered(300, 300, 2500).symmetric();
        const matrix      A    = make(spec);
        expect_valid_csr(A, spec);

        const auto map = entries(A);
        for(const auto& entry : map)
        {
            const auto mirror = map.find({entry.first.second, entry.first.first});
            ASSERT_NE(mirror, map.end());
            EXPECT_EQ(mirror->second, entry.second);
        }

        // It contains the matrix it was made from.
        const auto original = entries(make(random_scattered(300, 300, 2500)));
        for(const auto& entry : original)
        {
            EXPECT_EQ(map.count(entry.first), 1u);
        }
        EXPECT_GT(map.size(), original.size());
    }

    TEST(kit_generators, complex_symmetric_values_are_symmetric_not_hermitian)
    {
        const auto A
            = generate<int32_t, int32_t, rocsparse_double_complex>(dense(6, 6).symmetric());
        for(int i = 0; i < 6; ++i)
        {
            for(int j = 0; j < 6; ++j)
            {
                EXPECT_EQ(real_part(A.val[i * 6 + j]), real_part(A.val[j * 6 + i]));
                EXPECT_EQ(imag_part(A.val[i * 6 + j]), imag_part(A.val[j * 6 + i]));
            }
        }
    }

    TEST(kit_generators, lower_and_upper_keep_one_triangle_with_the_diagonal)
    {
        const matrix_spec full = dense(8, 11);

        const matrix L = make(full.lower());
        expect_valid_csr(L, full.lower());
        for(const auto& entry : entries(L))
        {
            EXPECT_LE(entry.first.second, entry.first.first);
        }
        EXPECT_EQ(L.nnz, 8 * 9 / 2);

        const matrix U = make(full.upper());
        expect_valid_csr(U, full.upper());
        for(const auto& entry : entries(U))
        {
            EXPECT_GE(entry.first.second, entry.first.first);
        }
        EXPECT_EQ(U.nnz, 8 * 11 - 8 * 7 / 2);

        // The values are those of the full matrix.
        const auto all = entries(make(full));
        for(const auto& entry : entries(L))
        {
            EXPECT_EQ(all.at(entry.first), entry.second);
        }
    }

    TEST(kit_generators, the_two_triangles_of_a_symmetric_matrix_are_transposes)
    {
        const matrix_spec spec  = random_scattered(200, 200, 1500).symmetric();
        const auto        lower = entries(make(spec.lower()));
        const auto        upper = entries(make(spec.upper()));
        const auto        full  = entries(make(spec));

        ASSERT_EQ(lower.size(), upper.size());
        for(const auto& entry : lower)
        {
            const auto mirror = upper.find({entry.first.second, entry.first.first});
            ASSERT_NE(mirror, upper.end());
            EXPECT_EQ(mirror->second, entry.second);
        }

        size_t diagonal_entries = 0;
        for(const auto& entry : lower)
        {
            diagonal_entries += (entry.first.first == entry.first.second);
        }
        EXPECT_EQ(lower.size() + upper.size() - diagonal_entries, full.size());
    }

    TEST(kit_generators, diagonally_dominant_rows)
    {
        // Scattered matrices have rows without a diagonal entry; it is added.
        for(const matrix_spec& spec : {random_scattered(400, 400, 3000).diagonally_dominant(),
                                       random_scattered(400, 400, 3000)
                                           .with_values(value_kind::fractions)
                                           .diagonally_dominant(),
                                       random_scattered(300, 500, 3000).diagonally_dominant(),
                                       laplace_2d(9, 9).diagonally_dominant()})
        {
            const matrix A = make(spec);
            expect_valid_csr(A, spec);

            std::vector<double> diagonal(static_cast<size_t>(A.m), 0.0);
            std::vector<double> rest(static_cast<size_t>(A.m), 0.0);
            for(const auto& entry : entries(A))
            {
                if(entry.first.first == entry.first.second)
                {
                    diagonal[entry.first.first] = std::abs(entry.second);
                }
                else
                {
                    rest[entry.first.first] += std::abs(entry.second);
                }
            }
            for(int64_t i = 0; i < std::min<int64_t>(A.m, A.n); ++i)
            {
                EXPECT_GT(diagonal[i], rest[i]) << spec.name() << ", row " << i;
            }
        }
    }

    TEST(kit_generators, a_triangle_of_a_dominant_symmetric_matrix_belongs_to_a_dominant_matrix)
    {
        const matrix_spec spec = random_scattered(250, 250, 2000).symmetric().diagonally_dominant();
        const auto        full = entries(make(spec));
        const auto        lower = entries(make(spec.lower()));

        // The diagonal of the triangle is the diagonal of the whole matrix,
        // which dominates the whole row and not only the stored part of it.
        std::vector<double> rest(250, 0.0);
        for(const auto& entry : full)
        {
            if(entry.first.first != entry.first.second)
            {
                rest[entry.first.first] += std::abs(entry.second);
            }
        }
        for(int64_t i = 0; i < 250; ++i)
        {
            ASSERT_EQ(lower.count({i, i}), 1u);
            EXPECT_EQ(lower.at({i, i}), full.at({i, i}));
            EXPECT_GT(std::abs(lower.at({i, i})), rest[i]);
        }
    }

    TEST(kit_generators, unsorted_shuffles_columns_and_values_together)
    {
        const matrix_spec sorted_spec = random_uniform(100, 400, 25);
        const matrix_spec spec        = sorted_spec.unsorted();
        const matrix      A           = make(spec);
        expect_valid_csr(A, spec);

        // Same entries, same values.
        EXPECT_EQ(entries(A), entries(make(sorted_spec)));

        // And really out of order.
        int64_t unsorted_rows = 0;
        for(int64_t i = 0; i < A.m; ++i)
        {
            unsorted_rows += !std::is_sorted(A.col_ind.begin() + A.row_ptr[i],
                                             A.col_ind.begin() + A.row_ptr[i + 1]);
        }
        EXPECT_GT(unsorted_rows, 95);
    }

    TEST(kit_generators, one_based_shifts_every_index_by_one)
    {
        const matrix_spec spec = random_variable(500, 700, 2, 60);
        const matrix      zero = make(spec);
        const matrix      one  = make(spec.one_based());
        expect_valid_csr(one, spec.one_based());

        ASSERT_EQ(zero.nnz, one.nnz);
        EXPECT_EQ(zero.val, one.val);
        for(size_t i = 0; i < zero.row_ptr.size(); ++i)
        {
            ASSERT_EQ(zero.row_ptr[i] + 1, one.row_ptr[i]);
        }
        for(size_t k = 0; k < zero.col_ind.size(); ++k)
        {
            ASSERT_EQ(zero.col_ind[k] + 1, one.col_ind[k]);
        }
    }

    TEST(kit_generators, value_kinds)
    {
        const matrix_spec spec = random_uniform(200, 200, 20);

        bool negative = false;
        for(const double value : make(spec).val)
        {
            EXPECT_EQ(value, std::trunc(value));
            EXPECT_NE(value, 0.0);
            EXPECT_LE(std::abs(value), 8.0);
            negative = negative || value < 0.0;
        }
        EXPECT_TRUE(negative);

        for(const double value : make(spec.with_values(value_kind::positive_integers)).val)
        {
            EXPECT_GE(value, 1.0);
            EXPECT_LE(value, 8.0);
        }

        for(const double value : make(spec.with_values(value_kind::ones)).val)
        {
            EXPECT_EQ(value, 1.0);
        }

        bool fraction = false;
        for(const double value : make(spec.with_values(value_kind::fractions)).val)
        {
            EXPECT_GE(value, 0.5);
            EXPECT_LT(value, 1.5);
            fraction = fraction || value != std::trunc(value);
        }
        EXPECT_TRUE(fraction);
    }

    TEST(kit_generators, value_at_agrees_with_the_generated_values)
    {
        const matrix_spec spec = random_scattered(120, 150, 900).with_seed(77);
        for(const auto& entry : entries(make(spec)))
        {
            EXPECT_EQ(entry.second, value_at<double>(spec, entry.first.first, entry.first.second));
        }

        const matrix_spec mirrored = random_scattered(120, 120, 900).symmetric();
        for(const auto& entry : entries(make(mirrored)))
        {
            EXPECT_EQ(entry.second,
                      value_at<double>(mirrored, entry.first.first, entry.first.second));
        }
    }

    // ----- determinism ----------------------------------------------------------
    TEST(kit_generators, the_same_spec_gives_the_same_matrix)
    {
        const matrix_spec spec
            = random_variable(3000, 4000, 2, 300).with_dense_rows(2, 3500).with_empty_rows(5);
        const matrix a = make(spec);
        const matrix b = make(spec);
        EXPECT_EQ(a.row_ptr, b.row_ptr);
        EXPECT_EQ(a.col_ind, b.col_ind);
        EXPECT_EQ(a.val, b.val);
    }

    TEST(kit_generators, another_seed_gives_another_matrix_of_the_same_family)
    {
        const matrix_spec spec = random_uniform(500, 5000, 10);
        const matrix      a    = make(spec);
        const matrix      b    = make(spec.with_seed(12345));
        EXPECT_EQ(a.row_ptr, b.row_ptr); // same row lengths
        EXPECT_NE(a.col_ind, b.col_ind);
        EXPECT_NE(a.val, b.val);
    }

    TEST(kit_generators, index_and_value_types_do_not_change_the_matrix)
    {
        const matrix_spec spec = random_variable(400, 600, 1, 80).one_based();
        const auto        a    = generate<int64_t, int64_t, double>(spec);
        const auto        b    = generate<int32_t, int32_t, float>(spec);
        const auto        c    = generate<int64_t, int32_t, int8_t>(spec);

        ASSERT_EQ(a.nnz, b.nnz);
        ASSERT_EQ(a.nnz, c.nnz);
        for(int64_t k = 0; k < a.nnz; ++k)
        {
            ASSERT_EQ(a.col_ind[k], b.col_ind[k]);
            ASSERT_EQ(a.col_ind[k], c.col_ind[k]);
            ASSERT_EQ(a.val[k], static_cast<double>(b.val[k]));
            ASSERT_EQ(a.val[k], static_cast<double>(c.val[k]));
        }
    }

    // A checksum of one generated matrix. It changes only if the generators
    // change the data they produce, which changes what every integration test
    // runs on and should be a deliberate decision. It also has to come out the
    // same on every platform.
    TEST(kit_generators, generated_data_is_pinned)
    {
        const matrix A        = make(random_variable(1000, 1500, 2, 120).with_dense_rows(1, 900));
        uint64_t     checksum = 0;
        for(const int64_t p : A.row_ptr)
        {
            checksum = mix64(checksum ^ static_cast<uint64_t>(p));
        }
        for(const int32_t j : A.col_ind)
        {
            checksum = mix64(checksum ^ static_cast<uint64_t>(j));
        }
        for(const double v : A.val)
        {
            checksum = mix64(checksum ^ static_cast<uint64_t>(static_cast<int64_t>(v)));
        }
        EXPECT_EQ(checksum, 0x6755827C604CB84Cull) << std::hex << "checksum is 0x" << checksum;
    }

    // ----- errors ---------------------------------------------------------------
    TEST(kit_generators, a_matrix_that_does_not_fit_the_index_type_is_refused)
    {
        // 200 rows do not fit in an 8-bit row index.
        EXPECT_THROW((generate<int64_t, int8_t, float>(diagonal(200, 200))), std::overflow_error);
        // 100 rows fit; 100 rows of 2 non-zeros do not fit in an 8-bit count.
        EXPECT_NO_THROW((generate<int64_t, int8_t, float>(diagonal(100, 100))));
        EXPECT_THROW((generate<int8_t, int64_t, float>(banded(100, 100, 1, 0))),
                     std::overflow_error);
        // With index base one the last row pointer is nnz + 1.
        EXPECT_NO_THROW((generate<int8_t, int64_t, float>(diagonal(127, 127))));
        EXPECT_THROW((generate<int8_t, int64_t, float>(diagonal(127, 127).one_based())),
                     std::overflow_error);
        // ... and the last column index is n.
        EXPECT_NO_THROW((generate<int64_t, int8_t, float>(diagonal(127, 127).one_based())));
        EXPECT_THROW((generate<int64_t, int8_t, float>(diagonal(128, 128))), std::overflow_error);
    }

    TEST(kit_generators, specs_that_make_no_sense_are_refused)
    {
        EXPECT_THROW(make_sparsity(dense(-1, 3)), std::invalid_argument);
        EXPECT_THROW(make_sparsity(dense(3, 4).symmetric()), std::invalid_argument);
        EXPECT_THROW(make_sparsity(tridiagonal(5, 5).within_band(1, 1)), std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_uniform(5, 5, 2).within_band(1, -1)),
                     std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_uniform(5, 5, -2)), std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_variable(5, 5, 4, 2)), std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_variable(5, 5, 1, 2).with_growth(100)),
                     std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_variable(5, 5, 1, 2).with_empty_rows(101)),
                     std::invalid_argument);
        EXPECT_THROW(make_sparsity(random_scattered(5, 5, -1)), std::invalid_argument);

        matrix_spec stencil_on_dense    = dense(3, 3);
        stencil_on_dense.stencil_values = true;
        EXPECT_THROW(make_sparsity(stencil_on_dense), std::invalid_argument);
    }

    // ----- names ----------------------------------------------------------------
    TEST(kit_generators, names_are_valid_and_tell_specs_apart)
    {
        const std::vector<matrix_spec> specs
            = {dense(3, 4),
               dense(4, 3),
               empty_matrix(3, 4),
               diagonal(5, 5),
               tridiagonal(5, 5),
               banded(5, 5, 2, 3),
               diagonals(5, 5, {-2, 0, 3}),
               diagonals(5, 5, {1, 2}),
               laplace_2d(3, 4),
               laplace_2d(4, 3),
               laplace_3d(3, 4, 5),
               laplace_2d(3, 4, stencil::box),
               laplace_3d(3, 4, 5, stencil::box),
               laplace_2d(3, 4).with_values(value_kind::integers),
               random_uniform(9, 9, 3),
               random_uniform(9, 9, 4),
               random_variable(9, 9, 1, 5),
               random_variable(9, 9, 1, 6),
               random_variable(9, 9, 1, 5).with_growth(200),
               random_variable(9, 9, 1, 5).with_dense_rows(1, 9),
               random_variable(9, 9, 1, 5).with_empty_rows(20),
               random_variable(9, 9, 1, 5).within_band(2, 2),
               random_scattered(9, 9, 30),
               random_clustered(9, 9, 30),
               random_sparse(9, 9),
               random_sparse(9, 9).symmetric(),
               random_sparse(9, 9).lower(),
               random_sparse(9, 9).upper(),
               random_sparse(9, 9).symmetric().lower(),
               random_sparse(9, 9).diagonally_dominant(),
               random_sparse(9, 9).unsorted(),
               random_sparse(9, 9).one_based(),
               random_sparse(9, 9).with_values(value_kind::ones),
               random_sparse(9, 9).with_values(value_kind::positive_integers),
               random_sparse(9, 9).with_values(value_kind::fractions),
               random_sparse(9, 9).with_seed(3),
               random_sparse(9, 9).named("custom"),
               random_sparse(9, 9).named("custom").one_based()};

        std::set<std::string> names;
        for(const matrix_spec& spec : specs)
        {
            const std::string name = spec.name();
            EXPECT_FALSE(name.empty());
            for(const char c : name)
            {
                const bool valid = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')
                                   || (c >= 'A' && c <= 'Z') || c == '_';
                EXPECT_TRUE(valid) << "character '" << c << "' in " << name;
            }
            EXPECT_TRUE(names.insert(name).second) << "two specs are named " << name;
        }

        EXPECT_EQ(tridiagonal(2048, 4096).name(), "tridiag_2048x4096_0b");
        EXPECT_EQ(random_sparse(100, 100).one_based().name(), "rand_100x100_1b");
        EXPECT_EQ(laplace_2d(400, 700).name(), "laplace2d_400x700_0b");
        EXPECT_EQ(laplace_2d(400, 700, stencil::box).name(), "laplace2d_9pt_400x700_0b");
        EXPECT_EQ(laplace_3d(4, 5, 6, stencil::box).name(), "laplace3d_27pt_4x5x6_0b");
        EXPECT_EQ(presets::like_nos3().name(), "like_nos3_sym_0b");
    }

    // ----- presets --------------------------------------------------------------
    // Each stand-in must have the property it is in the suite for. The figures
    // are those of the original matrix, with the room a stand-in needs.
    struct preset_expectation
    {
        matrix_spec spec;
        int64_t     rows;
        int64_t     columns;
        double      mean_low;
        double      mean_high;
        int64_t     max_low;
        int64_t     max_high;
    };

    TEST(kit_generators, presets_have_the_structure_of_the_matrices_they_stand_in_for)
    {
        using namespace presets;
        const std::vector<preset_expectation> expectations
            = {{like_nos1(), 237, 237, 3.5, 5.0, 5, 5},
               {like_nos2(), 957, 957, 3.5, 5.0, 5, 5},
               {like_nos3(), 960, 960, 14.0, 18.0, 17, 18},
               {like_nos4(), 100, 100, 5.0, 7.0, 7, 7},
               {like_nos5(), 468, 468, 9.0, 13.0, 13, 23},
               {like_nos6(), 675, 675, 4.5, 5.0, 5, 5},
               {like_nos7(), 729, 729, 6.0, 7.0, 7, 7},
               {like_qc2534(), 2534, 2534, 170.0, 183.0, 183, 183},
               {like_mplate(), 5962, 5962, 18.0, 24.0, 21, 36},
               {like_mc2depi(), 525825, 525825, 3.9, 4.0, 4, 4},
               {like_chevron2(), 90249, 90249, 8.8, 9.0, 9, 9},
               {like_chevron3(), 381381, 381381, 8.8, 9.0, 9, 9},
               {like_chevron4(), 711450, 711450, 8.8, 9.0, 9, 9},
               {like_rma10(), 46835, 46835, 40.0, 60.0, 145, 145},
               {like_bmwcra_1(), 148770, 148770, 60.0, 85.0, 351, 351},
               {like_sme3dc(), 42930, 42930, 60.0, 90.0, 405, 405},
               {like_shipsec1(), 140874, 140874, 45.0, 65.0, 102, 102},
               {like_asic_320k(), 321821, 321821, 6.0, 11.0, 203800, 203800},
               {like_scircuit(), 170998, 170998, 4.5, 7.0, 353, 353},
               {like_chebyshev4(), 68121, 68121, 55.0, 105.0, 68121, 68121},
               {like_mac_econ_fwd500(), 206500, 206500, 5.0, 7.5, 44, 44},
               {like_amazon0312(), 400727, 400727, 6.0, 10.0, 10, 10},
               {like_bibd_22_8(), 231, 319770, 38760.0, 38760.0, 38760, 38760}};

        std::set<std::string> names;
        for(const preset_expectation& e : expectations)
        {
            const std::string name = e.spec.name();
            EXPECT_TRUE(names.insert(name).second) << name;

            const sparsity p = make_sparsity(e.spec);
            EXPECT_EQ(p.m, e.rows) << name;
            EXPECT_EQ(p.n, e.columns) << name;

            std::vector<int64_t> lengths(static_cast<size_t>(p.m));
            for(int64_t i = 0; i < p.m; ++i)
            {
                lengths[i] = p.row_ptr[i + 1] - p.row_ptr[i];
            }
            const length_stats s = stats_of(lengths);
            EXPECT_GE(s.mean, e.mean_low) << name;
            EXPECT_LE(s.mean, e.mean_high) << name;
            EXPECT_GE(s.max, e.max_low) << name;
            EXPECT_LE(s.max, e.max_high) << name;
        }

        // The properties single presets are chosen for.
        const sparsity amazon = make_sparsity(like_amazon0312());
        int64_t        empty  = 0;
        for(int64_t i = 0; i < amazon.m; ++i)
        {
            empty += (amazon.row_ptr[i + 1] == amazon.row_ptr[i]);
        }
        EXPECT_GT(empty, 400727 / 50); // about 3% of the rows

        const sparsity shipsec = make_sparsity(like_shipsec1());
        for(int64_t i = 0; i < shipsec.m; i += 97)
        {
            for(int64_t k = shipsec.row_ptr[i]; k < shipsec.row_ptr[i + 1]; ++k)
            {
                ASSERT_LE(std::abs(shipsec.col_ind[k] - i), 5237);
            }
        }
    }
}
