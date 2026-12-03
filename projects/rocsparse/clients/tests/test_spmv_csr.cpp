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
// Integration tests of rocsparse_spmv with a CSR matrix: y = alpha * op(A) * x + beta * y
// on the device, compared with a host reference.
//
// This file is the whole test. There is no YAML file, no generated data file
// and no matrix file behind it:
//
//   - the parameters are the tables at the bottom, built with
//     rocsparse_kit::cross();
//   - every matrix is generated (kit/matrix_generators.hpp, kit/matrix_presets.hpp);
//   - host data is std::vector, device data is hipMalloc + hipMemcpy through
//     rocsparse_kit::device_buffer, and every transfer is written out in run();
//   - the index and value types of a case are data in the case, mapped back to
//     C++ types by rocsparse_kit::dispatch().
//
// The bad-argument checks of rocsparse_spmv are unit tests:
// clients/unittests/unit_test_bad_arg_spmv.cpp.
//
// Test names keep the form of the YAML-driven suite,
//     <tier>/spmv_csr.level2/<I>_<J>_<A>_<X>_<Y>_<T>_<matrix>_<alpha>_<beta>_...
// so --gtest_filter patterns and the CTest categories apply unchanged.
//
// The tiers are quick, pre_checkin and nightly. A run with
// `rocsparse-test --yaml <file>` gets the table made for that file instead, see
// the end of this file and rocsparse_test_plain.hpp.
//

#include "kit/cases.hpp"
#include "kit/compare.hpp"
#include "kit/device_buffer.hpp"
#include "kit/enum_names.hpp"
#include "kit/graph_capture.hpp"
#include "kit/gtest_support.hpp"
#include "kit/handles.hpp"
#include "kit/matrix_generators.hpp"
#include "kit/matrix_presets.hpp"
#include "kit/sparse_types.hpp"
#include "kit/type_dispatch.hpp"
#include "kit/values.hpp"

#include "rocsparse_host.hpp"
#include "rocsparse_test_plain.hpp"

#include "rocsparse.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    using namespace rocsparse_kit;

    // ----- types ----------------------------------------------------------------
    // I: row pointers, J: column indices, A: matrix values, X: input vector,
    // Y: output vector, T: type the computation is carried out in.
    using type_ids = std::array<type_id, 6>;

    using index_types
        = type_list<types<int32_t, int32_t>, types<int64_t, int32_t>, types<int64_t, int64_t>>;

    using f32 = types<float, float, float, float>;
    using f64 = types<double, double, double, double>;
    using c32 = types<rocsparse_float_complex,
                      rocsparse_float_complex,
                      rocsparse_float_complex,
                      rocsparse_float_complex>;
    using c64 = types<rocsparse_double_complex,
                      rocsparse_double_complex,
                      rocsparse_double_complex,
                      rocsparse_double_complex>;

    // Mixed precisions, named <A>_<X>_<Y>_<T>.
    using i8_i8_i32_i32     = types<int8_t, int8_t, int32_t, int32_t>;
    using i8_i8_f32_f32     = types<int8_t, int8_t, float, float>;
    using f16_f16_f32_f32   = types<_Float16, _Float16, float, float>;
    using f16_f16_f16_f32   = types<_Float16, _Float16, _Float16, float>;
    using bf16_bf16_f32_f32 = types<rocsparse_bfloat16, rocsparse_bfloat16, float, float>;
    using bf16_bf16_bf16_f32
        = types<rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16, float>;
    using f32_f64_f64_f64 = types<float, double, double, double>;
    using f32_c32_c32_c32
        = types<float, rocsparse_float_complex, rocsparse_float_complex, rocsparse_float_complex>;
    using f64_c64_c64_c64 = types<double,
                                  rocsparse_double_complex,
                                  rocsparse_double_complex,
                                  rocsparse_double_complex>;
    using c32_c64_c64_c64 = types<rocsparse_float_complex,
                                  rocsparse_double_complex,
                                  rocsparse_double_complex,
                                  rocsparse_double_complex>;

    // Every combination this test can run. A case naming any other combination
    // fails; see TEST_P below.
    using supported_types = cross_t<index_types,
                                    type_list<f32,
                                              f64,
                                              c32,
                                              c64,
                                              i8_i8_i32_i32,
                                              i8_i8_f32_f32,
                                              f16_f16_f32_f32,
                                              f16_f16_f16_f32,
                                              bf16_bf16_f32_f32,
                                              bf16_bf16_bf16_f32,
                                              f32_f64_f64_f64,
                                              f32_c32_c32_c32,
                                              f64_c64_c64_c64,
                                              c32_c64_c64_c64>>;

    // The type axis of a case table: these value types with these index types.
    template <typename IndexList, typename... Values>
    std::vector<type_ids> type_axis()
    {
        return ids_of(cross_t<IndexList, type_list<Values...>>{});
    }

    using i32_only = type_list<types<int32_t, int32_t>>;

    // ----- the test case --------------------------------------------------------
    // alpha and beta as (real, imaginary). A real T uses the real parts only.
    struct scalars
    {
        double alpha_re;
        double alpha_im;
        double beta_re;
        double beta_im;
    };

    struct spmv_csr_case
    {
        type_ids              types{};
        matrix_spec           matrix;
        rocsparse_operation   trans       = rocsparse_operation_none;
        scalars               ab          = {1.0, 0.0, 0.0, 0.0};
        rocsparse_spmv_alg    alg         = rocsparse_spmv_alg_default;
        rocsparse_matrix_type matrix_type = rocsparse_matrix_type_general;
        rocsparse_fill_mode   uplo        = rocsparse_fill_mode_lower;
        // Call the preprocess stage before the compute stage.
        bool analysis = true;
        // Run the compute stage through a hipGraph.
        bool graph = false;
    };

    std::string name_of(const spmv_csr_case& c)
    {
        return join_name({index_name(c.types[0]),
                          index_name(c.types[1]),
                          data_name(c.types[2]),
                          data_name(c.types[3]),
                          data_name(c.types[4]),
                          data_name(c.types[5]),
                          c.matrix.name(),
                          name_token(c.ab.alpha_re),
                          name_token(c.ab.alpha_im),
                          name_token(c.ab.beta_re),
                          name_token(c.ab.beta_im),
                          name_token(c.trans),
                          name_token(c.uplo),
                          name_token(c.alg),
                          name_token(c.matrix_type),
                          c.analysis ? "" : "noanalysis",
                          c.graph ? "graph" : ""});
    }

    // Shown by GoogleTest for a failing case, instead of a dump of its bytes.
    void PrintTo(const spmv_csr_case& c, std::ostream* os)
    {
        *os << name_of(c);
    }

    // ----- the test -------------------------------------------------------------
    template <typename T>
    constexpr bool is_low_precision
        = std::is_same<T, _Float16>::value || std::is_same<T, rocsparse_bfloat16>::value;

    // Values for a vector of element type V that goes with a matrix of `kind`.
    // The 16-bit floating-point types hold integers exactly only up to 2048
    // (_Float16) and 256 (bfloat16), so they get ones. Matrices with fractional
    // values get positive vectors: with mixed signs the exact result can be
    // close to zero, where no relative tolerance holds.
    template <typename V>
    value_kind vector_values(value_kind matrix_values)
    {
        if(is_low_precision<V> || matrix_values == value_kind::ones)
        {
            return value_kind::ones;
        }
        return (matrix_values == value_kind::integers) ? value_kind::integers
                                                       : value_kind::positive_integers;
    }

    // The 16-bit cases multiply ones by ones, so their results are small
    // integers, which the 16-bit types hold exactly. They are held to the
    // tolerance of float rather than to the wide one those types have by
    // default, which would let a row sum that is off by one through.
    template <typename Y>
    constexpr double result_tolerance
        = is_low_precision<Y> ? numeric_traits<float>::tolerance : numeric_traits<Y>::tolerance;

    constexpr uint64_t seed_x = 1;
    constexpr uint64_t seed_y = 2;

    template <typename I, typename J, typename A, typename X, typename Y, typename T>
    void run(types<I, J, A, X, Y, T>, const spmv_csr_case& c)
    {
        // ----- host data ---------------------------------------------------------
        const matrix_spec spec
            = is_low_precision<A> ? c.matrix.with_values(value_kind::ones) : c.matrix;
        const csr_matrix<I, J, A> A_host = generate<I, J, A>(spec);

        if(c.matrix_type == rocsparse_matrix_type_symmetric)
        {
            ASSERT_EQ(A_host.m, A_host.n) << "a symmetric case needs a square matrix";
        }

        const bool   transposed = (c.trans != rocsparse_operation_none);
        const size_t x_size     = static_cast<size_t>(transposed ? A_host.m : A_host.n);
        const size_t y_size     = static_cast<size_t>(transposed ? A_host.n : A_host.m);

        const std::vector<X> x_host = make_vector<X>(x_size, vector_values<X>(spec.values), seed_x);
        const std::vector<Y> y_host = make_vector<Y>(y_size, vector_values<Y>(spec.values), seed_y);

        const T alpha = make_scalar<T>(c.ab.alpha_re, c.ab.alpha_im);
        const T beta  = make_scalar<T>(c.ab.beta_re, c.ab.beta_im);

        // ----- reference ---------------------------------------------------------
        std::vector<Y> y_expected = y_host;
        host_csrmv<T, I, J, A, X, Y>(c.trans,
                                     A_host.m,
                                     A_host.n,
                                     A_host.nnz,
                                     alpha,
                                     A_host.row_ptr.data(),
                                     A_host.col_ind.data(),
                                     A_host.val.data(),
                                     x_host.data(),
                                     beta,
                                     y_expected.data(),
                                     A_host.base,
                                     c.matrix_type,
                                     c.alg,
                                     false);

        // ----- device data -------------------------------------------------------
        const device_buffer<I> row_ptr(A_host.row_ptr);
        const device_buffer<J> col_ind(A_host.col_ind);
        const device_buffer<A> val(A_host.val);
        const device_buffer<X> x_device(x_host);
        device_buffer<Y>       y_device(y_host);
        const device_buffer<T> alpha_device(std::vector<T>{alpha});
        const device_buffer<T> beta_device(std::vector<T>{beta});

        // ----- rocSPARSE objects -------------------------------------------------
        const handle      h;
        const spmat_descr A_descr = spmat_descr::csr(
            A_host.m, A_host.n, A_host.nnz, row_ptr.ptr, col_ind.ptr, val.ptr, A_host.base);
        const dnvec_descr x_descr(static_cast<int64_t>(x_size), x_device.ptr);
        const dnvec_descr y_descr(static_cast<int64_t>(y_size), y_device.ptr);

        const rocsparse_matrix_type  matrix_type = c.matrix_type;
        const rocsparse_fill_mode    uplo        = c.uplo;
        const rocsparse_storage_mode storage
            = spec.is_unsorted ? rocsparse_storage_mode_unsorted : rocsparse_storage_mode_sorted;
        KIT_ASSERT_SUCCESS(rocsparse_spmat_set_attribute(
            A_descr, rocsparse_spmat_matrix_type, &matrix_type, sizeof(matrix_type)));
        KIT_ASSERT_SUCCESS(
            rocsparse_spmat_set_attribute(A_descr, rocsparse_spmat_fill_mode, &uplo, sizeof(uplo)));
        KIT_ASSERT_SUCCESS(rocsparse_spmat_set_attribute(
            A_descr, rocsparse_spmat_storage_mode, &storage, sizeof(storage)));

        const rocsparse_datatype compute_type = datatype_of<T>();
        size_t                   buffer_size  = 0;

        // One stage of rocsparse_spmv, with the scalars given by pointer.
        auto spmv = [&](const void*          alpha_ptr,
                        const void*          beta_ptr,
                        rocsparse_spmv_stage stage,
                        void*                buffer) {
            return rocsparse_spmv(h,
                                  c.trans,
                                  alpha_ptr,
                                  A_descr,
                                  x_descr,
                                  beta_ptr,
                                  y_descr,
                                  compute_type,
                                  c.alg,
                                  stage,
                                  &buffer_size,
                                  buffer);
        };

        // The compute stage, through a hipGraph if the case asks for it.
        auto compute = [&](const void* alpha_ptr, const void* beta_ptr, void* buffer) {
            auto call
                = [&] { return spmv(alpha_ptr, beta_ptr, rocsparse_spmv_stage_compute, buffer); };
            return c.graph ? run_in_graph(h, call) : call();
        };

        // ----- buffer size, then the optional analysis ---------------------------
        KIT_ASSERT_SUCCESS(rocsparse_set_pointer_mode(h, rocsparse_pointer_mode_host));
        KIT_ASSERT_SUCCESS(spmv(&alpha, &beta, rocsparse_spmv_stage_buffer_size, nullptr));
        const device_buffer<char> buffer(buffer_size);

        if(c.analysis)
        {
            KIT_ASSERT_SUCCESS(spmv(&alpha, &beta, rocsparse_spmv_stage_preprocess, buffer.ptr));
        }

        // ----- alpha and beta on the host ----------------------------------------
        KIT_ASSERT_SUCCESS(compute(&alpha, &beta, buffer.ptr));
        EXPECT_TRUE(is_near(y_expected, to_host(y_device), result_tolerance<Y>))
            << "with alpha and beta on the host";

        // ----- alpha and beta on the device --------------------------------------
        y_device.copy_from(y_host);
        KIT_ASSERT_SUCCESS(rocsparse_set_pointer_mode(h, rocsparse_pointer_mode_device));
        KIT_ASSERT_SUCCESS(compute(alpha_device.ptr, beta_device.ptr, buffer.ptr));
        KIT_ASSERT_SUCCESS(rocsparse_set_pointer_mode(h, rocsparse_pointer_mode_host));
        EXPECT_TRUE(is_near(y_expected, to_host(y_device), result_tolerance<Y>))
            << "with alpha and beta on the device";
    }

    class spmv_csr : public ::testing::TestWithParam<spmv_csr_case>
    {
    };

    TEST_P(spmv_csr, level2)
    {
        const spmv_csr_case& c = GetParam();
        const bool known = dispatch(supported_types{}, c.types, [&](auto tag) { run(tag, c); });
        ASSERT_TRUE(known) << "this combination of types is not in supported_types";
    }

    // ----- parameter tables -----------------------------------------------------
    using cases = std::vector<spmv_csr_case>;

    constexpr rocsparse_operation   none      = rocsparse_operation_none;
    constexpr rocsparse_operation   transpose = rocsparse_operation_transpose;
    constexpr rocsparse_operation   conjugate = rocsparse_operation_conjugate_transpose;
    constexpr rocsparse_spmv_alg    adaptive  = rocsparse_spmv_alg_csr_adaptive;
    constexpr rocsparse_spmv_alg    rowsplit  = rocsparse_spmv_alg_csr_rowsplit;
    constexpr rocsparse_spmv_alg    lrb       = rocsparse_spmv_alg_csr_lrb;
    constexpr rocsparse_spmv_alg    nnzsplit  = rocsparse_spmv_alg_csr_nnzsplit;
    constexpr rocsparse_matrix_type symmetric = rocsparse_matrix_type_symmetric;

    constexpr scalars quick_scalars   = {1.0, 1.0, -1.0, -0.5};
    constexpr scalars checkin_scalars = {0.0, 1.5, 1.0, 0.5};
    // For a real T, checkin_scalars is alpha = 0 and beta = 1, which leaves y
    // unchanged. The mixed-precision groups also run with this pair so that
    // their kernels compute something.
    constexpr scalars          real_scalars    = {2.0, 0.0, 1.0, 0.0};
    const std::vector<scalars> nightly_scalars = {{-0.5, 1.0, 0.5, -0.5}, {-1.0, 0.0, -0.5, 0.0}};

    // One spec per (m, n) pair, m varying slowest.
    template <typename Pattern>
    std::vector<matrix_spec>
        sizes(std::initializer_list<int64_t> ms, std::initializer_list<int64_t> ns, Pattern pattern)
    {
        std::vector<matrix_spec> specs;
        for(const int64_t m : ms)
        {
            for(const int64_t n : ns)
            {
                specs.push_back(pattern(m, n));
            }
        }
        return specs;
    }

    std::vector<matrix_spec> one_based(std::vector<matrix_spec> specs)
    {
        for(matrix_spec& spec : specs)
        {
            spec = spec.one_based();
        }
        return specs;
    }

    std::vector<matrix_spec> join(std::vector<matrix_spec> a, const std::vector<matrix_spec>& b)
    {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }

    // A symmetric matrix is given to rocSPARSE by one triangle: the routine
    // multiplies by the stored entries and by the transpose of the stored
    // off-diagonal entries. This keeps the triangle `uplo` names of each matrix.
    std::vector<matrix_spec> triangles(rocsparse_fill_mode uplo, std::vector<matrix_spec> specs)
    {
        for(matrix_spec& spec : specs)
        {
            spec = (uplo == rocsparse_fill_mode_lower) ? spec.lower() : spec.upper();
        }
        return specs;
    }

    auto types_are(std::vector<type_ids> values)
    {
        return axis(&spmv_csr_case::types, std::move(values));
    }

    auto matrices(std::vector<matrix_spec> values)
    {
        return axis(&spmv_csr_case::matrix, std::move(values));
    }

    spmv_csr_case with(rocsparse_spmv_alg alg, scalars ab)
    {
        spmv_csr_case c;
        c.alg = alg;
        c.ab  = ab;
        return c;
    }

    spmv_csr_case with_symmetric(rocsparse_spmv_alg alg, scalars ab, rocsparse_fill_mode uplo)
    {
        spmv_csr_case c = with(alg, ab);
        c.matrix_type   = symmetric;
        c.uplo          = uplo;
        return c;
    }

    // ----- the runs with --yaml -------------------------------------------------
    // What rocsparse_smoke.yaml, rocsparse_extended.yaml and
    // rocsparse_regression.yaml listed for this routine. See the instantiations
    // at the end of the file and rocsparse_test_plain.hpp.

    // Every index and value type on a small random matrix, with each of the
    // scalar pairs given for a complex T. A real T takes the distinct real parts.
    cases every_type(const std::vector<scalars>& complex_scalars)
    {
        std::vector<scalars> real_scalars_of;
        for(const scalars& ab : complex_scalars)
        {
            const scalars real   = {ab.alpha_re, 0.0, ab.beta_re, 0.0};
            const bool    is_new = std::none_of(
                real_scalars_of.begin(), real_scalars_of.end(), [&](const scalars& other) {
                    return other.alpha_re == real.alpha_re && other.beta_re == real.beta_re;
                });
            if(is_new)
            {
                real_scalars_of.push_back(real);
            }
        }

        return concat(cross(with(rocsparse_spmv_alg_default, {}),
                            types_are(type_axis<index_types, f32, f64>()),
                            matrices({random_sparse(50, 50)}),
                            axis(&spmv_csr_case::ab, real_scalars_of)),
                      cross(with(rocsparse_spmv_alg_default, {}),
                            types_are(type_axis<index_types, c32, c64>()),
                            matrices({random_sparse(50, 50)}),
                            axis(&spmv_csr_case::ab, complex_scalars)));
    }

    // alpha = (1, alpha_im) with each beta = (beta_re, beta_im).
    std::vector<scalars> scalar_grid(std::initializer_list<double> alpha_im,
                                     std::initializer_list<double> beta_re,
                                     std::initializer_list<double> beta_im)
    {
        std::vector<scalars> grid;
        for(const double ai : alpha_im)
        {
            for(const double br : beta_re)
            {
                for(const double bi : beta_im)
                {
                    grid.push_back({1.0, ai, br, bi});
                }
            }
        }
        return grid;
    }

    // The smallest run there is: it is what the TheRock CI runs on every
    // architecture, and what runs on an emulator. beta zero and non-zero.
    cases smoke_cases()
    {
        return every_type(scalar_grid({1.0}, {0.0, 1.9}, {0.0, 0.3}));
    }

    // The smoke cases with more scalars: beta equal to zero, to one and to
    // neither, in its real and in its imaginary part, with two values of alpha.
    cases extended_cases()
    {
        return every_type(scalar_grid({1.0, 1.2}, {0.0, 1.0, 1.9}, {0.0, 1.0, 0.3}));
    }

    // Two kernels on a real and two on a complex matrix, plain and transposed.
    // These need no particular hardware; some use LDS and atomic adds.
    cases regression_cases()
    {
        using namespace presets;

        cases real_kernels
            = cross(with(adaptive, {}),
                    types_are(type_axis<index_types, f32, f64>()),
                    matrices({like_nos4()}),
                    axis(&spmv_csr_case::alg, {adaptive, rowsplit}),
                    axis(&spmv_csr_case::trans, {none, transpose}),
                    axis(&spmv_csr_case::ab, {{1.0, 0.0, -1.0, 0.0}, {-0.5, 0.0, 0.5, 0.0}}));

        cases complex_kernels
            = cross(with(rowsplit, {}),
                    types_are(type_axis<index_types, c32, c64>()),
                    matrices({like_chevron2()}),
                    axis(&spmv_csr_case::alg, {rowsplit, lrb}),
                    axis(&spmv_csr_case::trans, {none, conjugate}),
                    axis(&spmv_csr_case::ab, {quick_scalars, {-0.5, -0.5, 0.5, 1.0}}));

        return concat(real_kernels, complex_kernels);
    }

    // ----- quick ----------------------------------------------------------------
    cases quick_cases()
    {
        using namespace presets;

        const std::initializer_list<int64_t> dims = {2048, 4096, 8192};

        // Random and tridiagonal, square and rectangular, plain and transposed.
        cases general = cross(
            with(adaptive, quick_scalars),
            types_are(type_axis<i32_only, f32>()),
            matrices(join(sizes(dims, dims, random_sparse), sizes(dims, dims, tridiagonal))),
            axis(&spmv_csr_case::trans, {none, transpose}));

        // The nine-point stencil on a square grid.
        cases grids = cross(with(adaptive, quick_scalars),
                            types_are(type_axis<i32_only, f32>()),
                            matrices({laplace_2d(400, 400, stencil::box),
                                      laplace_2d(700, 700, stencil::box),
                                      laplace_2d(1000, 1000, stencil::box)}),
                            axis(&spmv_csr_case::trans, {none, transpose}));

        // A narrow band with clustered diagonals, a wide dense band, and
        // diagonals far from the main one.
        cases bands = cross(with(adaptive, quick_scalars),
                            types_are(type_axis<i32_only, f32>()),
                            matrices({like_nos3(), like_qc2534(), like_mplate()}));

        // bfloat16 values with f32 output on the nnz-split kernel.
        cases bfloat16 = cross(with(nnzsplit, quick_scalars),
                               types_are(type_axis<i32_only, bf16_bf16_f32_f32>()),
                               matrices({random_sparse(32, 32)}));

        return concat(general, grids, bands, bfloat16);
    }

    // ----- pre_checkin ----------------------------------------------------------
    cases pre_checkin_cases()
    {
        using namespace presets;

        // rocsparse_spmv_alg_default must pick a kernel for every operation:
        // adaptive for none, row split for the transposes. With and without the
        // analysis stage, and with empty dimensions.
        cases default_alg = cross(with(rocsparse_spmv_alg_default, checkin_scalars),
                                  types_are(type_axis<index_types, f32, f64, c32, c64>()),
                                  matrices(one_based(sizes({0, 7111}, {0, 4441}, random_sparse))),
                                  axis(&spmv_csr_case::trans, {none, transpose, conjugate}),
                                  axis(&spmv_csr_case::analysis, {false, true}));

        cases no_analysis = cross(with(adaptive, checkin_scalars),
                                  types_are(type_axis<index_types, f32, f64, c32, c64>()),
                                  matrices({random_sparse(100, 100).one_based()}),
                                  axis(&spmv_csr_case::analysis, {false}));

        // Matrices with structure: long uniform rows, very short rows, a few
        // near-dense rows, bands, a short and very wide matrix.
        cases structured = cross(with(adaptive, checkin_scalars),
                                 types_are(type_axis<index_types, f32, f64>()),
                                 matrices({like_rma10(),
                                           like_mc2depi(),
                                           like_asic_320k(),
                                           like_nos1(),
                                           like_nos3(),
                                           like_nos5(),
                                           like_nos7(),
                                           like_bibd_22_8(),
                                           like_chebyshev4(),
                                           like_mac_econ_fwd500()}));

        cases complex_stencil
            = cross(with(rowsplit, checkin_scalars),
                    types_are(type_axis<index_types, c32, c64>()),
                    matrices({like_chevron2().one_based(), like_chevron3().one_based()}));

        cases complex_bands = cross(with(rowsplit, checkin_scalars),
                                    types_are(type_axis<index_types, c64>()),
                                    matrices({like_mplate().one_based()}));

        // The compute stage recorded into a hipGraph and replayed.
        cases graph = cross(with(adaptive, quick_scalars),
                            types_are(type_axis<index_types, f32, f64, c32, c64>()),
                            matrices({random_sparse(500, 842)}),
                            axis(&spmv_csr_case::analysis, {false}),
                            axis(&spmv_csr_case::graph, {true}));

        // Symmetric, see triangles().
        const rocsparse_fill_mode lower = rocsparse_fill_mode_lower;
        const rocsparse_fill_mode upper = rocsparse_fill_mode_upper;

        cases symmetric_empty
            = cross(with_symmetric(adaptive, checkin_scalars, upper),
                    types_are(type_axis<index_types, f32, f64, c32, c64>()),
                    matrices(triangles(upper, {random_sparse(0, 0).one_based()})));

        cases symmetric_structured = cross(with_symmetric(adaptive, checkin_scalars, lower),
                                           types_are(type_axis<index_types, f64>()),
                                           matrices(triangles(lower,
                                                              {like_rma10(),
                                                               like_mc2depi(),
                                                               like_nos1(),
                                                               like_nos3(),
                                                               like_nos5(),
                                                               like_nos7()})));

        cases symmetric_complex = cross(
            with_symmetric(rowsplit, checkin_scalars, upper),
            types_are(type_axis<index_types, c64>()),
            matrices(triangles(upper, {like_mplate().one_based(), like_chevron3().one_based()})));

        // Each kernel that takes a symmetric matrix, with a scalar pair that
        // makes a real T compute something, and with a matrix whose two
        // triangles hold the same values.
        cases symmetric_algs = concat(
            cross(with_symmetric(adaptive, real_scalars, lower),
                  types_are(type_axis<index_types, f64, c64>()),
                  matrices(triangles(lower, {random_sparse(3000, 3000).symmetric(), like_nos5()})),
                  axis(&spmv_csr_case::alg, {adaptive, rowsplit, nnzsplit})),
            cross(with_symmetric(adaptive, real_scalars, upper),
                  types_are(type_axis<index_types, f64, c64>()),
                  matrices(triangles(upper, {random_sparse(3000, 3000).symmetric().one_based()})),
                  axis(&spmv_csr_case::alg, {adaptive, rowsplit, nnzsplit})));

        // Mixed precisions.
        const std::vector<scalars> mixed_scalars = {checkin_scalars, real_scalars};

        cases f32_to_f64 = cross(with(adaptive, checkin_scalars),
                                 types_are(type_axis<index_types, f32_f64_f64_f64>()),
                                 matrices({random_sparse(50, 50)}),
                                 axis(&spmv_csr_case::ab, mixed_scalars));

        cases int8 = cross(with(adaptive, checkin_scalars),
                           types_are(type_axis<index_types, i8_i8_f32_f32, i8_i8_i32_i32>()),
                           matrices({random_sparse(50, 50)}),
                           axis(&spmv_csr_case::ab, mixed_scalars));

        cases float16 = cross(with(adaptive, checkin_scalars),
                              types_are(type_axis<index_types, f16_f16_f32_f32>()),
                              matrices(one_based(sizes({55, 145}, {65, 210}, random_sparse))),
                              axis(&spmv_csr_case::ab, mixed_scalars));

        // 16-bit input and output on each of the four kernels.
        cases low_precision
            = cross(with(adaptive, checkin_scalars),
                    types_are(type_axis<index_types, f16_f16_f16_f32, bf16_bf16_bf16_f32>()),
                    matrices(join(sizes({55, 145}, {65, 210}, random_sparse),
                                  one_based(sizes({55, 145}, {65, 210}, random_sparse)))),
                    axis(&spmv_csr_case::alg, {adaptive, lrb, rowsplit, nnzsplit}),
                    axis(&spmv_csr_case::ab, mixed_scalars));

        cases complex_mixed
            = cross(with(rowsplit, checkin_scalars),
                    types_are(type_axis<index_types, c32_c64_c64_c64, f32_c32_c32_c32>()),
                    matrices(sizes({16, 78}, {16, 93}, random_sparse)));

        // Patterns the file matrices never covered, on each of the four kernels:
        // dense, much wider than tall and the reverse, heavy-tailed row lengths
        // with near-dense and empty rows, columns anywhere in the row instead
        // of close to the diagonal, unsorted columns, and values that are not
        // integers, where the order of summation shows in the result.
        cases patterns = cross(
            with(adaptive, real_scalars),
            types_are(type_axis<i32_only, f32, f64>()),
            matrices({dense(37, 53),
                      banded(1200, 1100, 3, 9),
                      random_uniform(60, 9000, 2500),
                      random_uniform(9000, 60, 20),
                      random_variable(20000, 20000, 1, 300)
                          .with_dense_rows(3, 15000)
                          .with_empty_rows(10),
                      random_scattered(6000, 6000, 30000),
                      random_sparse(3000, 3000).unsorted(),
                      random_variable(5000, 5000, 4, 200).with_values(value_kind::fractions)}),
            axis(&spmv_csr_case::alg, {adaptive, lrb, rowsplit, nnzsplit}),
            axis(&spmv_csr_case::trans, {none, transpose}));

        // The tables of the runs with --yaml are part of this tier, so that they
        // are kept working by the runs without it. extended_cases() holds the
        // smoke cases.
        return concat(extended_cases(),
                      regression_cases(),
                      default_alg,
                      no_analysis,
                      structured,
                      complex_stencil,
                      complex_bands,
                      graph,
                      symmetric_empty,
                      symmetric_structured,
                      symmetric_complex,
                      symmetric_algs,
                      f32_to_f64,
                      int8,
                      float16,
                      low_precision,
                      complex_mixed,
                      patterns);
    }

    // ----- nightly --------------------------------------------------------------
    cases nightly_cases()
    {
        using namespace presets;

        const auto ab = axis(&spmv_csr_case::ab, nightly_scalars);

        const rocsparse_fill_mode lower = rocsparse_fill_mode_lower;
        const rocsparse_fill_mode upper = rocsparse_fill_mode_upper;

        // Large random matrices, square, wide and tall.
        cases large_adaptive
            = cross(with(adaptive, {}),
                    types_are(type_axis<index_types, f32, f64, c32, c64>()),
                    matrices(sizes({39385, 639102}, {29348, 710341}, random_sparse)),
                    ab);

        cases large_rowsplit
            = cross(with(rowsplit, {}),
                    types_are(type_axis<index_types, f32, f64>()),
                    matrices(sizes({39385, 639102}, {29348, 710341}, random_sparse)),
                    ab);

        cases structured = cross(with(rowsplit, {}),
                                 types_are(type_axis<index_types, f32, f64>()),
                                 matrices(one_based({like_bibd_22_8(),
                                                     like_bmwcra_1(),
                                                     like_amazon0312(),
                                                     like_chebyshev4(),
                                                     like_sme3dc(),
                                                     like_shipsec1(),
                                                     like_scircuit()})),
                                 ab);

        cases complex_stencil = cross(with(adaptive, {}),
                                      types_are(type_axis<index_types, c32, c64>()),
                                      matrices({like_chevron4()}),
                                      ab);

        std::vector<matrix_spec> symmetric_sizes;
        for(const int64_t n :
            {10354, 31057, 38564, 56748, 237462, 457294, 692846, 791842, 823710, 910387, 1029843})
        {
            symmetric_sizes.push_back(random_sparse(n, n));
        }
        cases symmetric_large = cross(with_symmetric(adaptive, {}, upper),
                                      types_are(type_axis<index_types, f32, f64, c32, c64>()),
                                      matrices(triangles(upper, symmetric_sizes)),
                                      axis(&spmv_csr_case::alg, {adaptive, rowsplit, nnzsplit}),
                                      ab);

        cases symmetric_structured = cross(with_symmetric(rowsplit, {}, lower),
                                           types_are(type_axis<index_types, f64>()),
                                           matrices(triangles(lower,
                                                              one_based({like_bmwcra_1(),
                                                                         like_amazon0312(),
                                                                         like_chebyshev4(),
                                                                         like_sme3dc(),
                                                                         like_shipsec1(),
                                                                         like_scircuit()}))),
                                           ab);

        cases symmetric_complex = cross(with_symmetric(adaptive, {}, lower),
                                        types_are(type_axis<index_types, c32, c64>()),
                                        matrices(triangles(lower, {like_chevron4()})),
                                        ab);

        cases complex_mixed
            = cross(with(adaptive, {}),
                    types_are(type_axis<index_types, c32_c64_c64_c64>()),
                    matrices(one_based({like_chebyshev4(), like_shipsec1(), like_scircuit()})),
                    ab);

        cases real_matrix_complex_vectors
            = cross(with(adaptive, {}),
                    types_are(type_axis<index_types, f64_c64_c64_c64>()),
                    matrices(one_based({like_chebyshev4(), like_shipsec1()})),
                    ab);

        return concat(large_adaptive,
                      large_rowsplit,
                      structured,
                      complex_stencil,
                      symmetric_large,
                      symmetric_structured,
                      symmetric_complex,
                      complex_mixed,
                      real_matrix_complex_vectors);
    }

    std::string param_name(const ::testing::TestParamInfo<spmv_csr_case>& info)
    {
        return name_of(info.param);
    }

    // Under --yaml with a file that none of the tables below is for, nothing is
    // left of the suite.
    GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(spmv_csr);

    using rocsparse_test_plain::tier;
    using rocsparse_test_plain::yaml_tier;

    // The runs without --yaml.
    INSTANTIATE_TEST_SUITE_P(quick, spmv_csr, ::testing::ValuesIn(tier(quick_cases())), param_name);
    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             spmv_csr,
                             ::testing::ValuesIn(tier(pre_checkin_cases())),
                             param_name);
    INSTANTIATE_TEST_SUITE_P(nightly,
                             spmv_csr,
                             ::testing::ValuesIn(tier(nightly_cases())),
                             param_name);

    // The runs with --yaml: one table for each of the three files.
    INSTANTIATE_TEST_SUITE_P(smoke,
                             spmv_csr,
                             ::testing::ValuesIn(yaml_tier("rocsparse_smoke.yaml", smoke_cases())),
                             param_name);
    INSTANTIATE_TEST_SUITE_P(extended,
                             spmv_csr,
                             ::testing::ValuesIn(yaml_tier("rocsparse_extended.yaml",
                                                           extended_cases())),
                             param_name);
    INSTANTIATE_TEST_SUITE_P(regression,
                             spmv_csr,
                             ::testing::ValuesIn(yaml_tier("rocsparse_regression.yaml",
                                                           regression_cases())),
                             param_name);
}
