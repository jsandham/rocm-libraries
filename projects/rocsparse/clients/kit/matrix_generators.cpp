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

#include "matrix_generators.hpp"

#include <algorithm>
#include <iterator>
#include <sstream>
#include <utility>

namespace rocsparse_kit
{
    namespace
    {
        // Identifies what a hash_stream is used for, so that the streams of one
        // row are independent of each other.
        enum stream_id : uint64_t
        {
            stream_row_length = 1,
            stream_columns    = 2,
            stream_shuffle    = 3,
            stream_dense_rows = 4,
            stream_scatter    = 5
        };

        // The random patterns compute products of two dimensions in 64 bits.
        constexpr int64_t max_random_dimension = int64_t(1) << 31;

        void require(bool condition, const char* message)
        {
            if(!condition)
            {
                throw std::invalid_argument(std::string("rocsparse_kit::matrix_spec: ") + message);
            }
        }

        // ----- structured patterns --------------------------------------------
        void build_dense(const matrix_spec& spec, sparsity& p)
        {
            p.col_ind.reserve(static_cast<size_t>(spec.m * spec.n));
            for(int64_t i = 0; i < spec.m; ++i)
            {
                for(int64_t j = 0; j < spec.n; ++j)
                {
                    p.col_ind.push_back(j);
                }
                p.row_ptr[i + 1] = static_cast<int64_t>(p.col_ind.size());
            }
        }

        void build_diagonals(const matrix_spec& spec, sparsity& p)
        {
            require(std::is_sorted(spec.offsets.begin(), spec.offsets.end())
                        && std::adjacent_find(spec.offsets.begin(), spec.offsets.end())
                               == spec.offsets.end(),
                    "diagonal offsets must be ascending and distinct");
            // No diagonal is longer than the shorter side of the matrix.
            p.col_ind.reserve(spec.offsets.size() * static_cast<size_t>(std::min(spec.m, spec.n)));
            for(int64_t i = 0; i < spec.m; ++i)
            {
                for(const int64_t offset : spec.offsets)
                {
                    const int64_t j = i + offset;
                    if(j >= 0 && j < spec.n)
                    {
                        p.col_ind.push_back(j);
                    }
                }
                p.row_ptr[i + 1] = static_cast<int64_t>(p.col_ind.size());
            }
        }

        void build_laplace(const matrix_spec& spec, sparsity& p)
        {
            const int64_t dimx = spec.dimx;
            const int64_t dimy = spec.dimy;
            const int64_t dimz = (spec.pattern == matrix_pattern::laplace_3d) ? spec.dimz : 1;
            const int64_t slab = dimx * dimy;
            const bool    star = (spec.shape == stencil::star);

            // The number of entries of an interior row is an upper bound.
            const int64_t dims   = (dimz > 1) ? 3 : 2;
            const int64_t points = star ? 2 * dims + 1 : (dims == 3 ? 27 : 9);
            p.col_ind.reserve(static_cast<size_t>(points * spec.m));

            int64_t row = 0;
            for(int64_t z = 0; z < dimz; ++z)
            {
                // The steps that stay on the grid.
                const int64_t sz_first = (z > 0) ? -1 : 0;
                const int64_t sz_last  = (z + 1 < dimz) ? 1 : 0;
                for(int64_t y = 0; y < dimy; ++y)
                {
                    const int64_t sy_first = (y > 0) ? -1 : 0;
                    const int64_t sy_last  = (y + 1 < dimy) ? 1 : 0;
                    for(int64_t x = 0; x < dimx; ++x, ++row)
                    {
                        const int64_t sx_first = (x > 0) ? -1 : 0;
                        const int64_t sx_last  = (x + 1 < dimx) ? 1 : 0;

                        // In this order the columns come out ascending.
                        for(int64_t sz = sz_first; sz <= sz_last; ++sz)
                        {
                            for(int64_t sy = sy_first; sy <= sy_last; ++sy)
                            {
                                for(int64_t sx = sx_first; sx <= sx_last; ++sx)
                                {
                                    const bool on_axis = (sx != 0) + (sy != 0) + (sz != 0) <= 1;
                                    if(on_axis || !star)
                                    {
                                        p.col_ind.push_back(row + sz * slab + sy * dimx + sx);
                                    }
                                }
                            }
                        }
                        p.row_ptr[row + 1] = static_cast<int64_t>(p.col_ind.size());
                    }
                }
            }
        }

        // ----- random patterns ------------------------------------------------
        // Appends min(count, window) distinct, ascending columns of row `row`.
        // The window (the whole row, or a band around the diagonal) is cut into
        // `count` consecutive strata and one column is drawn from each, which
        // gives distinct sorted columns without rejection or sorting.
        // `radius` is the half-width of the window of random_clustered, negative
        // for the other patterns.
        void sample_row(
            const matrix_spec& spec, int64_t row, int64_t count, int64_t radius, sparsity& p)
        {
            int64_t first = 0;
            int64_t last  = spec.n; // one past the end
            if(radius >= 0)
            {
                // 2 * radius + 1 columns around the diagonal, moved left where
                // they would pass the last column and cut at the first one.
                last  = std::min(row + radius, spec.n - 1) + 1;
                first = std::max<int64_t>(last - 1 - 2 * radius, 0);
            }
            if(spec.band_lower >= 0)
            {
                first = std::max<int64_t>(first, row - spec.band_lower);
                last  = std::min<int64_t>(last, row + spec.band_upper + 1);
            }

            const int64_t window = last - first;
            if(window <= 0 || count <= 0)
            {
                return;
            }
            count = std::min(count, window);

            // Stratum t is [first + t * window / count, first + (t + 1) * window /
            // count). The widths are tracked incrementally to keep the division
            // out of the loop.
            const int64_t quotient  = window / count;
            const int64_t remainder = window % count;
            int64_t       begin     = first;
            int64_t       carry     = 0;

            hash_stream stream(spec.seed, static_cast<uint64_t>(row), stream_columns);
            for(int64_t t = 0; t < count; ++t)
            {
                int64_t width = quotient;
                carry += remainder;
                if(carry >= count)
                {
                    carry -= count;
                    ++width;
                }
                p.col_ind.push_back(
                    begin + static_cast<int64_t>(stream.below(static_cast<uint64_t>(width))));
                begin += width;
            }
        }

        void build_from_row_lengths(const matrix_spec&          spec,
                                    const std::vector<int64_t>& lengths,
                                    sparsity&                   p)
        {
            int64_t total = 0;
            for(const int64_t length : lengths)
            {
                total += std::min(length, spec.n);
            }
            p.col_ind.reserve(static_cast<size_t>(total));

            int64_t radius = -1;
            if(spec.pattern == matrix_pattern::random_clustered)
            {
                const int64_t longest
                    = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
                radius = std::min(2 * longest, spec.n);
            }

            for(int64_t i = 0; i < spec.m; ++i)
            {
                sample_row(spec, i, lengths[i], radius, p);
                p.row_ptr[i + 1] = static_cast<int64_t>(p.col_ind.size());
            }
        }

        std::vector<int64_t> uniform_row_lengths(const matrix_spec& spec)
        {
            require(spec.row_nnz >= 0, "the number of non-zeros per row must not be negative");
            return std::vector<int64_t>(static_cast<size_t>(spec.m), spec.row_nnz);
        }

        // Heavy-tailed row lengths. A row starts at row_nnz. With probability
        // 1/2 its length is multiplied by growth_percent / 100, with probability
        // 1/4 twice, and so on, then it is placed uniformly inside that step and
        // capped at row_nnz_max. With the default growth of 150% the mean is
        // about 2.5 times row_nnz and one row in a thousand reaches 57 times
        // row_nnz. Integer arithmetic only, so that every platform agrees.
        std::vector<int64_t> variable_row_lengths(const matrix_spec& spec)
        {
            require(spec.row_nnz >= 0 && spec.row_nnz_max >= spec.row_nnz,
                    "random_variable needs 0 <= min_row_nnz <= max_row_nnz");
            require(spec.growth_percent > 100, "the growth percentage must exceed 100");
            require(spec.empty_rows_percent >= 0 && spec.empty_rows_percent <= 100,
                    "the percentage of empty rows must be between 0 and 100");
            require(spec.dense_rows >= 0 && spec.dense_row_nnz >= 0,
                    "the number and length of dense rows must not be negative");

            std::vector<int64_t> lengths(static_cast<size_t>(spec.m));
            for(int64_t i = 0; i < spec.m; ++i)
            {
                hash_stream stream(spec.seed, static_cast<uint64_t>(i), stream_row_length);
                if(static_cast<int>(stream.below(100)) < spec.empty_rows_percent)
                {
                    lengths[i] = 0;
                    continue;
                }

                // Number of steps up the tail: geometric, one bit per step.
                uint64_t bits   = stream.next();
                int64_t  length = spec.row_nnz;
                while((bits & 1u) != 0 && length < spec.row_nnz_max)
                {
                    length = std::max(length + 1, (length * spec.growth_percent) / 100);
                    bits >>= 1;
                }
                const int64_t next = std::max(length + 1, (length * spec.growth_percent) / 100);
                length += static_cast<int64_t>(stream.below(static_cast<uint64_t>(next - length)));
                lengths[i] = std::min(length, spec.row_nnz_max);
            }

            if(spec.m > 0)
            {
                hash_stream stream(spec.seed, 0, stream_dense_rows);
                for(int64_t d = 0; d < spec.dense_rows; ++d)
                {
                    lengths[stream.below(static_cast<uint64_t>(spec.m))] = spec.dense_row_nnz;
                }
            }
            return lengths;
        }

        // Each of the nnz non-zeros picks its row at random.
        std::vector<int64_t> scattered_row_lengths(const matrix_spec& spec)
        {
            require(spec.nnz >= 0, "the number of non-zeros must not be negative");
            std::vector<int64_t> lengths(static_cast<size_t>(spec.m), 0);
            if(spec.m > 0)
            {
                hash_stream stream(spec.seed, 0, stream_scatter);
                for(int64_t k = 0; k < spec.nnz; ++k)
                {
                    ++lengths[stream.below(static_cast<uint64_t>(spec.m))];
                }
            }
            return lengths;
        }

        // Row lengths drawn between zero and twice the average, then corrected
        // one non-zero at a time, in rows chosen at random, until they add up
        // to nnz.
        std::vector<int64_t> clustered_row_lengths(const matrix_spec& spec)
        {
            require(spec.nnz >= 0, "the number of non-zeros must not be negative");
            require(spec.nnz <= spec.m * spec.n, "random_clustered needs nnz <= m * n");

            std::vector<int64_t> lengths(static_cast<size_t>(spec.m), 0);
            if(spec.m == 0)
            {
                return lengths;
            }

            const int64_t longest = std::min(2 * (spec.nnz / spec.m), spec.n);
            int64_t       total   = 0;
            for(int64_t i = 0; i < spec.m; ++i)
            {
                hash_stream stream(spec.seed, static_cast<uint64_t>(i), stream_row_length);
                lengths[i] = static_cast<int64_t>(stream.below(static_cast<uint64_t>(longest) + 1));
                total += lengths[i];
            }

            // total < nnz <= m * n leaves a row that is not full, and
            // total > nnz >= 0 a row that is not empty: the search ends.
            hash_stream   stream(spec.seed, 0, stream_scatter);
            const int64_t step = (total < spec.nnz) ? 1 : -1;
            while(total != spec.nnz)
            {
                int64_t i = static_cast<int64_t>(stream.below(static_cast<uint64_t>(spec.m)));
                while((step > 0) ? (lengths[i] >= spec.n) : (lengths[i] <= 0))
                {
                    i = (i + 1 == spec.m) ? 0 : i + 1;
                }
                lengths[i] += step;
                total += step;
            }
            return lengths;
        }

        // ----- modifiers ------------------------------------------------------
        // Pattern of A + A^T.
        void symmetrize(sparsity& p)
        {
            const int64_t n   = p.n;
            const int64_t nnz = p.row_ptr.back();

            // Transpose by counting. Rows are visited in order, so the rows of
            // the transpose come out sorted.
            std::vector<int64_t> t_ptr(static_cast<size_t>(n) + 1, 0);
            for(int64_t k = 0; k < nnz; ++k)
            {
                ++t_ptr[p.col_ind[k] + 1];
            }
            for(int64_t j = 0; j < n; ++j)
            {
                t_ptr[j + 1] += t_ptr[j];
            }
            std::vector<int64_t> t_ind(static_cast<size_t>(nnz));
            std::vector<int64_t> fill(t_ptr.begin(), t_ptr.end() - 1);
            for(int64_t i = 0; i < p.m; ++i)
            {
                for(int64_t k = p.row_ptr[i]; k < p.row_ptr[i + 1]; ++k)
                {
                    t_ind[fill[p.col_ind[k]]++] = i;
                }
            }

            std::vector<int64_t> ptr(static_cast<size_t>(p.m) + 1, 0);
            std::vector<int64_t> ind;
            ind.reserve(static_cast<size_t>(2 * nnz));
            for(int64_t i = 0; i < p.m; ++i)
            {
                std::set_union(p.col_ind.begin() + p.row_ptr[i],
                               p.col_ind.begin() + p.row_ptr[i + 1],
                               t_ind.begin() + t_ptr[i],
                               t_ind.begin() + t_ptr[i + 1],
                               std::back_inserter(ind));
                ptr[i + 1] = static_cast<int64_t>(ind.size());
            }
            p.row_ptr = std::move(ptr);
            p.col_ind = std::move(ind);
        }

        // Keeps the entries for which keep(row, col) holds and inserts (i, i)
        // where add_diagonal asks for it and it is missing. Rows must be sorted.
        template <typename Keep>
        void filter(sparsity& p, bool add_diagonal, Keep keep)
        {
            std::vector<int64_t> ptr(static_cast<size_t>(p.m) + 1, 0);
            std::vector<int64_t> ind;
            ind.reserve(p.col_ind.size() + (add_diagonal ? static_cast<size_t>(p.m) : 0));
            for(int64_t i = 0; i < p.m; ++i)
            {
                bool need_diagonal = add_diagonal && i < p.n;
                for(int64_t k = p.row_ptr[i]; k < p.row_ptr[i + 1]; ++k)
                {
                    const int64_t j = p.col_ind[k];
                    if(need_diagonal && j >= i)
                    {
                        if(j > i)
                        {
                            ind.push_back(i);
                        }
                        need_diagonal = false;
                    }
                    if(keep(i, j))
                    {
                        ind.push_back(j);
                    }
                }
                if(need_diagonal)
                {
                    ind.push_back(i);
                }
                ptr[i + 1] = static_cast<int64_t>(ind.size());
            }
            p.row_ptr = std::move(ptr);
            p.col_ind = std::move(ind);
        }

        // Fisher-Yates shuffle of the columns of every row.
        void shuffle_rows(const matrix_spec& spec, sparsity& p)
        {
            for(int64_t i = 0; i < p.m; ++i)
            {
                const int64_t begin = p.row_ptr[i];
                const int64_t count = p.row_ptr[i + 1] - begin;
                hash_stream   stream(spec.seed, static_cast<uint64_t>(i), stream_shuffle);
                for(int64_t k = count - 1; k > 0; --k)
                {
                    const int64_t other
                        = static_cast<int64_t>(stream.below(static_cast<uint64_t>(k) + 1));
                    std::swap(p.col_ind[begin + k], p.col_ind[begin + other]);
                }
            }
        }

        std::string size_token(const matrix_spec& spec)
        {
            return std::to_string(spec.m) + "x" + std::to_string(spec.n);
        }

        std::string pattern_token(const matrix_spec& spec)
        {
            std::ostringstream os;
            switch(spec.pattern)
            {
            case matrix_pattern::empty:
                os << "zero";
                break;
            case matrix_pattern::dense:
                os << "dense";
                break;
            case matrix_pattern::diagonals:
            {
                const std::vector<int64_t>& offsets    = spec.offsets;
                const bool                  contiguous = !offsets.empty()
                                        && offsets.back() - offsets.front() + 1
                                               == static_cast<int64_t>(offsets.size());
                if(offsets == std::vector<int64_t>{0})
                {
                    os << "diag";
                }
                else if(offsets == std::vector<int64_t>{-1, 0, 1})
                {
                    os << "tridiag";
                }
                else if(contiguous && offsets.front() <= 0 && offsets.back() >= 0)
                {
                    os << "band" << -offsets.front() << "l" << offsets.back() << "u";
                }
                else
                {
                    os << "diags";
                    for(const int64_t offset : offsets)
                    {
                        os << "_";
                        if(offset < 0)
                        {
                            os << "n";
                        }
                        os << (offset < 0 ? -offset : offset);
                    }
                }
                break;
            }
            case matrix_pattern::laplace_2d:
                os << "laplace2d_" << (spec.shape == stencil::box ? "9pt_" : "") << spec.dimx << "x"
                   << spec.dimy;
                break;
            case matrix_pattern::laplace_3d:
                os << "laplace3d_" << (spec.shape == stencil::box ? "27pt_" : "") << spec.dimx
                   << "x" << spec.dimy << "x" << spec.dimz;
                break;
            case matrix_pattern::random_uniform:
                os << "uniform" << spec.row_nnz;
                break;
            case matrix_pattern::random_variable:
                os << "variable" << spec.row_nnz << "to" << spec.row_nnz_max;
                if(spec.growth_percent != 150)
                {
                    os << "_g" << spec.growth_percent;
                }
                if(spec.dense_rows > 0)
                {
                    os << "_d" << spec.dense_rows << "x" << spec.dense_row_nnz;
                }
                if(spec.empty_rows_percent > 0)
                {
                    os << "_e" << spec.empty_rows_percent;
                }
                break;
            case matrix_pattern::random_scattered:
                os << "scattered" << spec.nnz;
                break;
            case matrix_pattern::random_clustered:
                os << "rand";
                if(spec.nnz != random_default_nnz(spec.m, spec.n))
                {
                    os << spec.nnz << "nnz";
                }
                break;
            }
            return os.str();
        }
    }

    // ----- matrix_spec --------------------------------------------------------
    matrix_spec matrix_spec::symmetric() const
    {
        matrix_spec spec  = *this;
        spec.is_symmetric = true;
        return spec;
    }

    matrix_spec matrix_spec::lower() const
    {
        matrix_spec spec = *this;
        spec.part        = matrix_part::lower;
        return spec;
    }

    matrix_spec matrix_spec::upper() const
    {
        matrix_spec spec = *this;
        spec.part        = matrix_part::upper;
        return spec;
    }

    matrix_spec matrix_spec::diagonally_dominant() const
    {
        matrix_spec spec = *this;
        spec.is_dominant = true;
        return spec;
    }

    matrix_spec matrix_spec::unsorted() const
    {
        matrix_spec spec = *this;
        spec.is_unsorted = true;
        return spec;
    }

    matrix_spec matrix_spec::one_based() const
    {
        return with_base(rocsparse_index_base_one);
    }

    matrix_spec matrix_spec::with_base(rocsparse_index_base new_base) const
    {
        matrix_spec spec = *this;
        spec.base        = new_base;
        return spec;
    }

    matrix_spec matrix_spec::with_values(value_kind kind) const
    {
        matrix_spec spec    = *this;
        spec.values         = kind;
        spec.stencil_values = false;
        return spec;
    }

    matrix_spec matrix_spec::with_seed(uint64_t new_seed) const
    {
        matrix_spec spec = *this;
        spec.seed        = new_seed;
        return spec;
    }

    matrix_spec matrix_spec::within_band(int64_t lower_bandwidth, int64_t upper_bandwidth) const
    {
        matrix_spec spec = *this;
        spec.band_lower  = lower_bandwidth;
        spec.band_upper  = upper_bandwidth;
        return spec;
    }

    matrix_spec matrix_spec::with_dense_rows(int64_t count, int64_t row_nnz_of_each) const
    {
        matrix_spec spec   = *this;
        spec.dense_rows    = count;
        spec.dense_row_nnz = row_nnz_of_each;
        return spec;
    }

    matrix_spec matrix_spec::with_empty_rows(int percent) const
    {
        matrix_spec spec        = *this;
        spec.empty_rows_percent = percent;
        return spec;
    }

    matrix_spec matrix_spec::with_growth(int percent) const
    {
        matrix_spec spec    = *this;
        spec.growth_percent = percent;
        return spec;
    }

    matrix_spec matrix_spec::named(const std::string& new_label) const
    {
        matrix_spec spec = *this;
        spec.label       = new_label;
        return spec;
    }

    std::string matrix_spec::name() const
    {
        std::ostringstream os;
        os << (label.empty() ? pattern_token(*this) : label);

        const bool laplace
            = (pattern == matrix_pattern::laplace_2d || pattern == matrix_pattern::laplace_3d);
        if(label.empty() && !laplace)
        {
            os << "_" << size_token(*this);
        }
        if(band_lower >= 0)
        {
            os << "_within" << band_lower << "l" << band_upper << "u";
        }
        if(is_symmetric)
        {
            os << "_sym";
        }
        if(part == matrix_part::lower)
        {
            os << "_lower";
        }
        else if(part == matrix_part::upper)
        {
            os << "_upper";
        }
        if(is_dominant)
        {
            os << "_dominant";
        }
        if(is_unsorted)
        {
            os << "_unsorted";
        }
        if(!stencil_values)
        {
            switch(values)
            {
            case value_kind::integers:
                // The default, except for the Laplace patterns.
                if(laplace)
                {
                    os << "_integers";
                }
                break;
            case value_kind::positive_integers:
                os << "_positive";
                break;
            case value_kind::ones:
                os << "_ones";
                break;
            case value_kind::fractions:
                os << "_fractions";
                break;
            }
        }
        if(seed != default_seed)
        {
            os << "_seed" << seed;
        }
        os << (base == rocsparse_index_base_zero ? "_0b" : "_1b");
        return os.str();
    }

    // ----- patterns -----------------------------------------------------------
    matrix_spec empty_matrix(int64_t m, int64_t n)
    {
        matrix_spec spec;
        spec.pattern = matrix_pattern::empty;
        spec.m       = m;
        spec.n       = n;
        return spec;
    }

    matrix_spec dense(int64_t m, int64_t n)
    {
        matrix_spec spec;
        spec.pattern = matrix_pattern::dense;
        spec.m       = m;
        spec.n       = n;
        return spec;
    }

    matrix_spec diagonals(int64_t m, int64_t n, std::vector<int64_t> offsets)
    {
        std::sort(offsets.begin(), offsets.end());
        offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());

        matrix_spec spec;
        spec.pattern = matrix_pattern::diagonals;
        spec.m       = m;
        spec.n       = n;
        spec.offsets = std::move(offsets);
        return spec;
    }

    matrix_spec diagonal(int64_t m, int64_t n)
    {
        return diagonals(m, n, {0});
    }

    matrix_spec tridiagonal(int64_t m, int64_t n)
    {
        return diagonals(m, n, {-1, 0, 1});
    }

    matrix_spec banded(int64_t m, int64_t n, int64_t lower_bandwidth, int64_t upper_bandwidth)
    {
        if(lower_bandwidth < 0 || upper_bandwidth < 0)
        {
            throw std::invalid_argument("rocsparse_kit::banded: bandwidths must not be negative");
        }
        std::vector<int64_t> offsets;
        for(int64_t offset = -lower_bandwidth; offset <= upper_bandwidth; ++offset)
        {
            offsets.push_back(offset);
        }
        return diagonals(m, n, std::move(offsets));
    }

    matrix_spec laplace_2d(int64_t dimx, int64_t dimy, stencil shape)
    {
        matrix_spec spec;
        spec.pattern        = matrix_pattern::laplace_2d;
        spec.shape          = shape;
        spec.dimx           = dimx;
        spec.dimy           = dimy;
        spec.m              = dimx * dimy;
        spec.n              = dimx * dimy;
        spec.stencil_values = true;
        return spec;
    }

    matrix_spec laplace_3d(int64_t dimx, int64_t dimy, int64_t dimz, stencil shape)
    {
        matrix_spec spec;
        spec.pattern        = matrix_pattern::laplace_3d;
        spec.shape          = shape;
        spec.dimx           = dimx;
        spec.dimy           = dimy;
        spec.dimz           = dimz;
        spec.m              = dimx * dimy * dimz;
        spec.n              = dimx * dimy * dimz;
        spec.stencil_values = true;
        return spec;
    }

    matrix_spec random_uniform(int64_t m, int64_t n, int64_t nnz_per_row)
    {
        matrix_spec spec;
        spec.pattern = matrix_pattern::random_uniform;
        spec.m       = m;
        spec.n       = n;
        spec.row_nnz = nnz_per_row;
        return spec;
    }

    matrix_spec random_variable(int64_t m, int64_t n, int64_t min_row_nnz, int64_t max_row_nnz)
    {
        matrix_spec spec;
        spec.pattern     = matrix_pattern::random_variable;
        spec.m           = m;
        spec.n           = n;
        spec.row_nnz     = min_row_nnz;
        spec.row_nnz_max = max_row_nnz;
        return spec;
    }

    matrix_spec random_scattered(int64_t m, int64_t n, int64_t nnz)
    {
        matrix_spec spec;
        spec.pattern = matrix_pattern::random_scattered;
        spec.m       = m;
        spec.n       = n;
        spec.nnz     = nnz;
        return spec;
    }

    matrix_spec random_clustered(int64_t m, int64_t n, int64_t nnz)
    {
        matrix_spec spec;
        spec.pattern = matrix_pattern::random_clustered;
        spec.m       = m;
        spec.n       = n;
        spec.nnz     = nnz;
        return spec;
    }

    // The rule of rocsparse_init_csr_random (clients/common/rocsparse_init.cpp),
    // so that a test or benchmark that asks for a "random M x N" matrix gets one
    // of the size it always got.
    int64_t random_default_nnz(int64_t m, int64_t n)
    {
        if(m <= 0 || n <= 0)
        {
            return 0;
        }
        if(m < 32 && n < 32)
        {
            return std::min(std::max((m * n) / 4, m), m * n);
        }
        const double density
            = (m > 1000 || n > 1000) ? 2.0 / static_cast<double>(std::max(m, n)) : 0.02;
        return static_cast<int64_t>(static_cast<double>(m) * density * static_cast<double>(n));
    }

    matrix_spec random_sparse(int64_t m, int64_t n)
    {
        return random_clustered(m, n, random_default_nnz(m, n));
    }

    // ----- generation ---------------------------------------------------------
    sparsity make_sparsity(const matrix_spec& spec)
    {
        require(spec.m >= 0 && spec.n >= 0, "dimensions must not be negative");

        const bool laplace    = (spec.pattern == matrix_pattern::laplace_2d
                              || spec.pattern == matrix_pattern::laplace_3d);
        const bool randomized = (spec.pattern == matrix_pattern::random_uniform
                                 || spec.pattern == matrix_pattern::random_variable
                                 || spec.pattern == matrix_pattern::random_scattered
                                 || spec.pattern == matrix_pattern::random_clustered);

        require(!spec.stencil_values || laplace, "stencil values need a Laplace pattern");
        require(!spec.is_symmetric || spec.m == spec.n, "symmetric() needs a square matrix");
        require(spec.band_lower < 0 || randomized, "within_band() needs a random pattern");
        require((spec.band_lower < 0) == (spec.band_upper < 0),
                "within_band() needs two non-negative bandwidths");
        require(!randomized || (spec.m <= max_random_dimension && spec.n <= max_random_dimension),
                "random patterns are limited to 2^31 rows and columns");

        sparsity p;
        p.m = spec.m;
        p.n = spec.n;
        p.row_ptr.assign(static_cast<size_t>(spec.m) + 1, 0);

        switch(spec.pattern)
        {
        case matrix_pattern::empty:
            break;
        case matrix_pattern::dense:
            build_dense(spec, p);
            break;
        case matrix_pattern::diagonals:
            build_diagonals(spec, p);
            break;
        case matrix_pattern::laplace_2d:
        case matrix_pattern::laplace_3d:
            require(spec.dimx >= 0 && spec.dimy >= 0 && spec.dimz >= 0,
                    "grid dimensions must not be negative");
            build_laplace(spec, p);
            break;
        case matrix_pattern::random_uniform:
            build_from_row_lengths(spec, uniform_row_lengths(spec), p);
            break;
        case matrix_pattern::random_variable:
            build_from_row_lengths(spec, variable_row_lengths(spec), p);
            break;
        case matrix_pattern::random_scattered:
            build_from_row_lengths(spec, scattered_row_lengths(spec), p);
            break;
        case matrix_pattern::random_clustered:
            build_from_row_lengths(spec, clustered_row_lengths(spec), p);
            break;
        }

        if(spec.is_symmetric)
        {
            symmetrize(p);
        }

        if(spec.is_dominant)
        {
            filter(p, true, [](int64_t, int64_t) { return true; });

            // Computed on the whole pattern, before a triangle is cut out, so
            // that the lower or upper part of a symmetric matrix is the part of
            // a matrix that is dominant as a whole.
            const int64_t bound = spec.stencil_values ? 1 : magnitude_bound(spec.values);
            p.dominant_diagonal.resize(static_cast<size_t>(p.m));
            for(int64_t i = 0; i < p.m; ++i)
            {
                const int64_t entries      = p.row_ptr[i + 1] - p.row_ptr[i];
                const int64_t off_diagonal = entries - (i < p.n ? 1 : 0);
                p.dominant_diagonal[i]     = 1 + bound * off_diagonal;
            }
        }

        if(spec.part == matrix_part::lower)
        {
            filter(p, false, [](int64_t i, int64_t j) { return j <= i; });
        }
        else if(spec.part == matrix_part::upper)
        {
            filter(p, false, [](int64_t i, int64_t j) { return j >= i; });
        }

        if(spec.is_unsorted)
        {
            shuffle_rows(spec, p);
        }

        return p;
    }
}
