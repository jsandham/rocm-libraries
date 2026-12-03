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
// rocsparse-bench -f csrmv and -f csrmv_analysis: rocsparse_spmv with a CSR
// matrix.
//
// Host data is std::vector, device data is hipMalloc + hipMemcpy through
// rocsparse_kit::device_buffer, and the matrix comes from bench_support.hpp.
// The tests of the routine are clients/tests/test_spmv_csr.cpp.
//
#include "bench_spmv_csr.hpp"

#include "bench_support.hpp"

#include "kit/benchmark.hpp"
#include "kit/compare.hpp"
#include "kit/device_buffer.hpp"
#include "kit/handles.hpp"
#include "kit/sparse_types.hpp"
#include "kit/type_dispatch.hpp"
#include "kit/values.hpp"

#include "display.hpp"
#include "flops.hpp"
#include "gbyte.hpp"
#include "rocsparse_host.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    using namespace rocsparse_kit;

    constexpr uint64_t seed_x = 1;
    constexpr uint64_t seed_y = 2;

    // Everything both benchmarks set up: the matrix and the vectors on the host
    // and on the device, and the rocSPARSE objects over the device arrays.
    template <typename I, typename J, typename T>
    struct spmv_csr_problem
    {
        rocsparse_operation   trans;
        rocsparse_spmv_alg    alg;
        rocsparse_matrix_type matrix_type;
        T                     alpha;
        T                     beta;

        csr_matrix<I, J, T> A_host;
        std::vector<T>      x_host;
        std::vector<T>      y_host;

        device_buffer<I> row_ptr;
        device_buffer<J> col_ind;
        device_buffer<T> val;
        device_buffer<T> x_device;
        device_buffer<T> y_device;

        handle      h;
        spmat_descr A;
        dnvec_descr x;
        dnvec_descr y;

        size_t buffer_size = 0;

        explicit spmv_csr_problem(const Arguments& arg)
            : trans(arg.transA)
            , alg(arg.spmv_alg)
            , matrix_type(arg.matrix_type)
            , alpha(arg.get_alpha<T>())
            , beta(arg.get_beta<T>())
            , A_host(bench_csr_matrix<I, J, T>(arg))
            , x_host(make_vector<T>(x_size(), value_kind::integers, seed_x))
            , y_host(make_vector<T>(y_size(), value_kind::integers, seed_y))
            , row_ptr(A_host.row_ptr)
            , col_ind(A_host.col_ind)
            , val(A_host.val)
            , x_device(x_host)
            , y_device(y_host)
            , A(spmat_descr::csr(
                  A_host.m, A_host.n, A_host.nnz, row_ptr.ptr, col_ind.ptr, val.ptr, A_host.base))
            , x(static_cast<int64_t>(x_host.size()), x_device.ptr)
            , y(static_cast<int64_t>(y_host.size()), y_device.ptr)
        {
            const rocsparse_fill_mode    uplo    = arg.uplo;
            const rocsparse_storage_mode storage = arg.storage;
            throw_on_rocsparse_error(
                "rocsparse_spmat_set_attribute(matrix type)",
                rocsparse_spmat_set_attribute(
                    A, rocsparse_spmat_matrix_type, &matrix_type, sizeof(matrix_type)));
            throw_on_rocsparse_error(
                "rocsparse_spmat_set_attribute(fill mode)",
                rocsparse_spmat_set_attribute(A, rocsparse_spmat_fill_mode, &uplo, sizeof(uplo)));
            throw_on_rocsparse_error(
                "rocsparse_spmat_set_attribute(storage mode)",
                rocsparse_spmat_set_attribute(
                    A, rocsparse_spmat_storage_mode, &storage, sizeof(storage)));
            throw_on_rocsparse_error("rocsparse_set_pointer_mode",
                                     rocsparse_set_pointer_mode(h, rocsparse_pointer_mode_host));
        }

        size_t x_size() const
        {
            return static_cast<size_t>(trans == rocsparse_operation_none ? A_host.n : A_host.m);
        }

        size_t y_size() const
        {
            return static_cast<size_t>(trans == rocsparse_operation_none ? A_host.m : A_host.n);
        }

        // A matrix stored as one triangle must be square; the benchmark does
        // nothing otherwise.
        bool is_runnable() const
        {
            return !bench_stores_triangle(matrix_type) || A_host.m == A_host.n;
        }

        // One stage of rocsparse_spmv with alpha and beta on the host.
        // buffer_size is written by the buffer size stage.
        rocsparse_status spmv(rocsparse_spmv_stage stage, size_t* size, void* buffer)
        {
            return rocsparse_spmv(
                h, trans, &alpha, A, x, &beta, y, datatype_of<T>(), alg, stage, size, buffer);
        }

        // y = alpha * op(A) * x + beta * y on the host, from the initial y.
        std::vector<T> reference() const
        {
            std::vector<T> y_expected = y_host;
            host_csrmv<T, I, J, T, T, T>(trans,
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
                                         matrix_type,
                                         alg,
                                         false);
            return y_expected;
        }
    };

    // --verify: the result on the device must match the host reference.
    template <typename T>
    void verify(const std::vector<T>& expected, const std::vector<T>& actual, const char* what)
    {
        const mismatch_report report = compare_near(expected, actual);
        if(!report.ok())
        {
            throw std::runtime_error(std::string("verification failed ") + what + ": "
                                     + report.detail);
        }
    }
}

template <typename I, typename J, typename T>
void bench_spmv_csr(const Arguments& arg)
{
    spmv_csr_problem<I, J, T> p(arg);
    if(!p.is_runnable())
    {
        return;
    }

    // ----- buffer size, then the optional analysis -------------------------------
    throw_on_rocsparse_error("rocsparse_spmv(buffer size)",
                             p.spmv(rocsparse_spmv_stage_buffer_size, &p.buffer_size, nullptr));
    const device_buffer<char> buffer(p.buffer_size);

    if(arg.call_stage_analysis)
    {
        throw_on_rocsparse_error(
            "rocsparse_spmv(preprocess)",
            p.spmv(rocsparse_spmv_stage_preprocess, &p.buffer_size, buffer.ptr));
    }

    auto compute = [&] { return p.spmv(rocsparse_spmv_stage_compute, &p.buffer_size, buffer.ptr); };

    // ----- --verify --------------------------------------------------------------
    if(arg.unit_check)
    {
        const std::vector<T> y_expected = p.reference();

        throw_on_rocsparse_error("rocsparse_spmv(compute)", compute());
        verify(y_expected, to_host(p.y_device), "with alpha and beta on the host");

        // Again with alpha and beta on the device.
        const device_buffer<T> alpha_device(std::vector<T>{p.alpha});
        const device_buffer<T> beta_device(std::vector<T>{p.beta});
        p.y_device.copy_from(p.y_host);
        throw_on_rocsparse_error("rocsparse_set_pointer_mode",
                                 rocsparse_set_pointer_mode(p.h, rocsparse_pointer_mode_device));
        throw_on_rocsparse_error("rocsparse_spmv(compute)",
                                 rocsparse_spmv(p.h,
                                                p.trans,
                                                alpha_device.ptr,
                                                p.A,
                                                p.x,
                                                beta_device.ptr,
                                                p.y,
                                                datatype_of<T>(),
                                                p.alg,
                                                rocsparse_spmv_stage_compute,
                                                &p.buffer_size,
                                                buffer.ptr));
        throw_on_rocsparse_error("rocsparse_set_pointer_mode",
                                 rocsparse_set_pointer_mode(p.h, rocsparse_pointer_mode_host));
        verify(y_expected, to_host(p.y_device), "with alpha and beta on the device");
    }

    // ----- timing ----------------------------------------------------------------
    if(arg.timing)
    {
        const double time_us = median_time_us(p.h, bench_repetitions(arg), compute);

        const csr_matrix<I, J, T>& A            = p.A_host;
        const bool                 nonzero_beta = (p.beta != static_cast<T>(0));
        const double gflops = spmv_gflop_count(A.m, A.nnz, nonzero_beta) / time_us * 1e6;
        const double gbytes
            = csrmv_gbyte_count<T, T, T>(A.m, A.n, A.nnz, nonzero_beta) / time_us * 1e6;
        const double time_ms = time_us / 1e3;

        if(arg.sparsity_pattern_statistics)
        {
            const count_statistics rows    = row_statistics(A);
            const count_statistics columns = column_statistics(A);
            display_timing_info(display_key_t::trans_A,
                                rocsparse_operation2string(p.trans),
                                display_key_t::M,
                                A.m,
                                display_key_t::N,
                                A.n,
                                display_key_t::nnz,
                                A.nnz,
                                display_key_t::min_nnz_per_row,
                                rows.min,
                                display_key_t::max_nnz_per_row,
                                rows.max,
                                display_key_t::median_nnz_per_row,
                                rows.median,
                                display_key_t::min_nnz_per_col,
                                columns.min,
                                display_key_t::max_nnz_per_col,
                                columns.max,
                                display_key_t::median_nnz_per_col,
                                columns.median,
                                display_key_t::alpha,
                                p.alpha,
                                display_key_t::beta,
                                p.beta,
                                display_key_t::algorithm,
                                rocsparse_spmvalg2string(p.alg),
                                display_key_t::gflops,
                                gflops,
                                display_key_t::bandwidth,
                                gbytes,
                                display_key_t::time_ms,
                                time_ms);
        }
        else
        {
            display_timing_info(display_key_t::trans_A,
                                rocsparse_operation2string(p.trans),
                                display_key_t::M,
                                A.m,
                                display_key_t::N,
                                A.n,
                                display_key_t::nnz,
                                A.nnz,
                                display_key_t::alpha,
                                p.alpha,
                                display_key_t::beta,
                                p.beta,
                                display_key_t::algorithm,
                                rocsparse_spmvalg2string(p.alg),
                                display_key_t::gflops,
                                gflops,
                                display_key_t::bandwidth,
                                gbytes,
                                display_key_t::time_ms,
                                time_ms);
        }
    }
}

template <typename I, typename J, typename T>
void bench_spmv_csr_analysis(const Arguments& arg)
{
    spmv_csr_problem<I, J, T> p(arg);
    if(!p.is_runnable())
    {
        return;
    }

    // What is timed: ask for the buffer size, allocate the buffer, preprocess,
    // free the buffer.
    auto analysis = [&] {
        size_t buffer_size = 0;
        throw_on_rocsparse_error("rocsparse_spmv(buffer size)",
                                 p.spmv(rocsparse_spmv_stage_buffer_size, &buffer_size, nullptr));
        const device_buffer<char> buffer(buffer_size);
        throw_on_rocsparse_error("rocsparse_spmv(preprocess)",
                                 p.spmv(rocsparse_spmv_stage_preprocess, &buffer_size, buffer.ptr));
    };

    // The analysis is kept by the matrix descriptor. Setting the arrays again
    // drops it, so that the next call does the work again.
    auto reset = [&] {
        throw_on_rocsparse_error(
            "rocsparse_csr_set_pointers",
            rocsparse_csr_set_pointers(p.A, p.row_ptr.ptr, p.col_ind.ptr, p.val.ptr));
    };

    analysis();

    if(arg.timing)
    {
        const repetitions reps = bench_repetitions(arg);

        for(int i = 0; i < reps.warmup; ++i)
        {
            reset();
            analysis();
        }

        const double start = wall_time_us();
        for(int i = 0; i < reps.batches; ++i)
        {
            reset();
            analysis();
        }
        const double time_us = (wall_time_us() - start) / reps.batches;

        // The analysis moves no data that the flop and byte counts describe.
        const double gflops = 0;
        const double gbytes = 0;

        const csr_matrix<I, J, T>& A = p.A_host;
        display_timing_info(display_key_t::trans_A,
                            rocsparse_operation2string(p.trans),
                            display_key_t::M,
                            A.m,
                            display_key_t::N,
                            A.n,
                            display_key_t::nnz,
                            A.nnz,
                            display_key_t::alpha,
                            p.alpha,
                            display_key_t::beta,
                            p.beta,
                            display_key_t::algorithm,
                            rocsparse_spmvalg2string(p.alg),
                            display_key_t::gflops,
                            gflops,
                            display_key_t::bandwidth,
                            gbytes,
                            display_key_t::time_ms,
                            time_us / 1e3);
    }
}

#define INSTANTIATE(ITYPE, JTYPE, TTYPE)                                     \
    template void bench_spmv_csr<ITYPE, JTYPE, TTYPE>(const Arguments& arg); \
    template void bench_spmv_csr_analysis<ITYPE, JTYPE, TTYPE>(const Arguments& arg)

INSTANTIATE(int32_t, int32_t, float);
INSTANTIATE(int32_t, int32_t, double);
INSTANTIATE(int32_t, int32_t, rocsparse_float_complex);
INSTANTIATE(int32_t, int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, int32_t, float);
INSTANTIATE(int64_t, int32_t, double);
INSTANTIATE(int64_t, int32_t, rocsparse_float_complex);
INSTANTIATE(int64_t, int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, int64_t, float);
INSTANTIATE(int64_t, int64_t, double);
INSTANTIATE(int64_t, int64_t, rocsparse_float_complex);
INSTANTIATE(int64_t, int64_t, rocsparse_double_complex);

#undef INSTANTIATE
