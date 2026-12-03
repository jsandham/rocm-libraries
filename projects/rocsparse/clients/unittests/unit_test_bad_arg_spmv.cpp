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
// Argument validation of rocsparse_spmv with a CSR matrix.
//
// The numerical tests of the routine are the integration tests in
// clients/tests/test_spmv_csr.cpp. The argument checks of the legacy
// rocsparse_Xcsrmv entry points and of rocsparse_v2_spmv are in
// unit_test_device_level2_mv.cpp.
//
// Only the returned status is checked. Which argument the library names as the
// reason (rocsparse_argdescr_*, what auto_testing_bad_arg.hpp reads in
// rocsparse-test) cannot be read here: this binary compiles
// rocsparse_debug.cpp and rocsparse_argdescr.cpp in, so it switches and reads
// its own copy of that state, not the one librocsparse writes to.
//
#include "unit_test_utils.hpp"

#include "kit/cases.hpp"
#include "kit/device_buffer.hpp"
#include "kit/handles.hpp"
#include "kit/matrix_generators.hpp"
#include "kit/sparse_types.hpp"
#include "kit/type_dispatch.hpp"
#include "kit/values.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace
{
    using namespace rocsparse_kit;
    using rocsparse_ut::arg_checker;

    // I: row pointers, J: column indices, T: values, vectors and computation.
    using type_ids = std::array<type_id, 3>;

    using supported_types = cross_t<
        type_list<types<int32_t, int32_t>, types<int64_t, int32_t>, types<int64_t, int64_t>>,
        type_list<types<float>,
                  types<double>,
                  types<rocsparse_float_complex>,
                  types<rocsparse_double_complex>>>;

    std::string name_of(const type_ids& ids)
    {
        return join_name({index_name(ids[0]), index_name(ids[1]), data_name(ids[2])});
    }

    template <typename I, typename J, typename T>
    void run(types<I, J, T>)
    {
        // A small valid problem: every call below fails because of the one
        // argument that is replaced, not because of the data.
        const csr_matrix<I, J, T> A_host = generate<I, J, T>(tridiagonal(4, 5));
        const std::vector<T>      x_host = make_vector<T>(5, value_kind::integers, 1);
        const std::vector<T>      y_host = make_vector<T>(4, value_kind::integers, 2);

        const device_buffer<I> row_ptr(A_host.row_ptr);
        const device_buffer<J> col_ind(A_host.col_ind);
        const device_buffer<T> val(A_host.val);
        const device_buffer<T> x_device(x_host);
        const device_buffer<T> y_device(y_host);

        const handle      h;
        const spmat_descr A_descr = spmat_descr::csr(
            A_host.m, A_host.n, A_host.nnz, row_ptr.ptr, col_ind.ptr, val.ptr, A_host.base);
        const dnvec_descr x_descr(int64_t{5}, x_device.ptr);
        const dnvec_descr y_descr(int64_t{4}, y_device.ptr);

        const T alpha = make_scalar<T>(6.0);
        const T beta  = make_scalar<T>(2.0);

        // The arguments of rocsparse_spmv, in order.
        enum
        {
            HANDLE,
            TRANS,
            ALPHA,
            MAT,
            X,
            BETA,
            Y,
            COMPUTE_TYPE,
            ALG,
            STAGE,
            BUFFER_SIZE,
            TEMP_BUFFER
        };

        const rocsparse_handle            handle_arg  = h;
        const rocsparse_operation         trans       = rocsparse_operation_none;
        const void* const                 alpha_arg   = &alpha;
        const rocsparse_const_spmat_descr mat         = A_descr;
        const rocsparse_const_dnvec_descr x           = x_descr;
        const void* const                 beta_arg    = &beta;
        const rocsparse_dnvec_descr       y           = y_descr;
        const rocsparse_datatype          compute     = datatype_of<T>();
        const rocsparse_spmv_alg          alg         = rocsparse_spmv_alg_default;
        size_t                            buffer_size = 0;

        ASSERT_EQ(rocsparse_spmv(handle_arg,
                                 trans,
                                 alpha_arg,
                                 mat,
                                 x,
                                 beta_arg,
                                 y,
                                 compute,
                                 alg,
                                 rocsparse_spmv_stage_buffer_size,
                                 &buffer_size,
                                 nullptr),
                  rocsparse_status_success);

        // Never empty, so that the buffer pointer is a valid argument.
        const device_buffer<char> buffer(std::max<size_t>(buffer_size, 1));
        void* const               temp_buffer = buffer.ptr;

        ASSERT_EQ(rocsparse_spmv(handle_arg,
                                 trans,
                                 alpha_arg,
                                 mat,
                                 x,
                                 beta_arg,
                                 y,
                                 compute,
                                 alg,
                                 rocsparse_spmv_stage_preprocess,
                                 &buffer_size,
                                 temp_buffer),
                  rocsparse_status_success);

        // The arguments are validated before the stage is looked at, so the
        // checks hold in each of the three stages.
        for(const rocsparse_spmv_stage stage : {rocsparse_spmv_stage_buffer_size,
                                                rocsparse_spmv_stage_preprocess,
                                                rocsparse_spmv_stage_compute})
        {
            SCOPED_TRACE(::testing::Message() << "stage " << static_cast<int>(stage));

            const arg_checker bad([](auto... a) { return rocsparse_spmv(a...); },
                                  handle_arg,
                                  trans,
                                  alpha_arg,
                                  mat,
                                  x,
                                  beta_arg,
                                  y,
                                  compute,
                                  alg,
                                  stage,
                                  &buffer_size,
                                  temp_buffer);

            ASSERT_EQ(bad.valid(), rocsparse_status_success);

            // Each of the ten arguments that is invalid on its own: the handle,
            // the four enumerations and the five pointers.
            EXPECT_EQ(bad.sweep({BUFFER_SIZE, TEMP_BUFFER}), size_t{10});

            // buffer_size and temp_buffer are invalid together only: either
            // one may be null as long as the other one is not.
            bad.template check<TEMP_BUFFER>(static_cast<void*>(nullptr), rocsparse_status_success);
            if(stage != rocsparse_spmv_stage_buffer_size)
            {
                bad.template check<BUFFER_SIZE>(static_cast<size_t*>(nullptr),
                                                rocsparse_status_success);
            }

            EXPECT_EQ(rocsparse_spmv(handle_arg,
                                     trans,
                                     alpha_arg,
                                     mat,
                                     x,
                                     beta_arg,
                                     y,
                                     compute,
                                     alg,
                                     stage,
                                     nullptr,
                                     nullptr),
                      rocsparse_status_invalid_pointer);
        }
    }

    class BadArgSpmv : public ::testing::TestWithParam<type_ids>
    {
    };

    TEST_P(BadArgSpmv, rejects_each_invalid_argument)
    {
        const bool known = dispatch(supported_types{}, GetParam(), [](auto tag) { run(tag); });
        ASSERT_TRUE(known) << "this combination of types is not in supported_types";
    }

    INSTANTIATE_TEST_SUITE_P(csr,
                             BadArgSpmv,
                             ::testing::ValuesIn(ids_of(supported_types{})),
                             [](const ::testing::TestParamInfo<type_ids>& info) {
                                 return name_of(info.param);
                             });
}
