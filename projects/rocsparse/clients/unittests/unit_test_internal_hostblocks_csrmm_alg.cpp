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
// Unit tests for the rocSPARSE internal csrmm_select_default_alg selector and
// its line_nnz_profile guard logic
// (library/src/level3/rocsparse_csrmm_default_alg.cpp). Split out of
// unit_test_internal_hostblocks.cpp by topic.
//
// NOTE ON TARGET: host-pure selector logic, but its include chain
// (rocsparse_csrmm.hpp -> rocsparse_common.hpp) requires the HIP compile mode,
// so this file builds into the GPU test binary (rocsparse-unit-test-device) and
// the defining TU rocsparse_csrmm_default_alg.cpp is compiled in via
// ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES. No kernels are launched.
//
// The selector only ever upgrades the *default algorithm* (rocsparse_csrmm_alg_default)
// to the nnz-split kernel, and only when the profile is present and the
// longest-line imbalance test (profile.max * cu_count >= 3 * profile.nnz)
// fires. An explicit non-default algorithm is always preserved. Every guard
// that keeps the historical row-split default is checked below.
//
#include "unit_test_utils.hpp"

#include "csrmm_panel_dispatch.hpp"
#include "rocsparse_csrmm.hpp" // csrmm_select_default_alg + line_nnz_profile

#include <gtest/gtest.h>

TEST(internal_hostblocks_csrmm_alg, panel_geometry)
{
    using namespace rocsparse;
    for(const bool column : {false, true})
    {
        for(const int n : {1,  2,  3,  4,  7,  8,  9,   15,  16,  17,  23,   24,  25,
                           31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 1024, 1025})
        {
            auto check = [&](auto tile) {
                using tile_type = decltype(tile);
                EXPECT_EQ(tile.column, column);
                EXPECT_LE(tile.width, static_cast<uint32_t>(n));
                if(tile.interleaved)
                {
                    EXPECT_EQ((n - 1) / tile.lanes + 1, tile.width);
                }
                if(tile.full)
                {
                    EXPECT_EQ(n % (tile.width * tile.lanes), 0u);
                }
                for(const uint32_t wave : {32u, 64u})
                {
                    const auto threads = csrmm_panel_threads<tile_type, csrmm_pass::direct>(wave);
                    EXPECT_EQ(threads, tile.groups * tile.lanes);
                    EXPECT_EQ(wave % threads, 0u);
                    EXPECT_EQ((csrmm_panel_threads<tile_type, csrmm_pass::split>(wave)), wave);
                }
                return rocsparse_status_success;
            };
            EXPECT_EQ(csrmm_dispatch_panel_basic<double>(column, 65536, n, 262144, check),
                      rocsparse_status_success);
            EXPECT_EQ(csrmm_dispatch_panel_basic<rocsparse_double_complex>(
                          column, 65536, n, 4194304, check),
                      rocsparse_status_success);
            auto check_split = [&](auto split, auto finish) {
                check(split);
                return check(finish);
            };
            if(!column)
            {
                EXPECT_EQ(csrmm_dispatch_atomic(4096, n, 65536, check_split),
                          rocsparse_status_success);
                EXPECT_EQ(csrmm_dispatch_atomic(4096, n, 524288, check_split),
                          rocsparse_status_success);
                EXPECT_EQ(csrmm_dispatch_atomic(4097, n, 40 * 4097, check_split),
                          rocsparse_status_success);
            }
            for(const bool column_C : {false, true})
            {
                for(const int m : {128, 4096, 4097, 65537})
                {
                    for(const bool accumulate : {false, true})
                    {
                        EXPECT_EQ(csrmm_dispatch_tuned<float>(
                                      column, column_C, accumulate, m, n, 512, m * 16, 16, check),
                                  rocsparse_status_success);
                    }
                    EXPECT_EQ(csrmm_dispatch_tuned<_Float16>(
                                  column, column_C, false, m, n, 512, m * 16, 0, check),
                              rocsparse_status_success);
                    EXPECT_EQ(
                        csrmm_dispatch_split_tuned(column, column_C, m, n, m * 16, 0, check_split),
                        rocsparse_status_success);
                    EXPECT_EQ(csrmm_dispatch_split_tuned(
                                  column, column_C, m, n, m * 16, m + 1, check_split),
                              rocsparse_status_success);
                }
            }
        }
    }
}

TEST(internal_hostblocks_csrmm_alg, split_workspace)
{
    // Row owners are padded independently of the compute value type.
    EXPECT_EQ(rocsparse::csrmm_limits_stride(1), 64);
    EXPECT_EQ(rocsparse::csrmm_limits_stride(64), 64);
    EXPECT_EQ(rocsparse::csrmm_limits_stride(65), 128);
    EXPECT_EQ(rocsparse::csrmm_limits_stride(255), 256);
    EXPECT_EQ(rocsparse::csrmm_limits_stride(256), 256);
    EXPECT_EQ(rocsparse::csrmm_limits_stride(257), 320);
    EXPECT_EQ(rocsparse::csrmm_limits_stride(int64_t(1) << 32), int64_t(1) << 32);
    size_t bytes = 4096;
    EXPECT_EQ(rocsparse::csrmm_batch_workspace(&bytes, 3), rocsparse_status_success);
    EXPECT_EQ(bytes, 12288u);
    bytes = std::numeric_limits<size_t>::max() / 3 + 1;
    EXPECT_EQ(rocsparse::csrmm_batch_workspace(&bytes, 3), rocsparse_status_invalid_size);
}

namespace
{
    // Compute-unit count large enough that the imbalance test fires for a
    // maximally imbalanced profile; used wherever a test needs a "big GPU".
    constexpr int32_t large_cu_count = 64;

    // The imbalance crossover constant baked into the selector: the default is
    // upgraded once profile.max * cu_count >= imbalance_C * profile.nnz.
    constexpr int64_t imbalance_C = 3;

    rocsparse_csrmm_alg select_alg(rocsparse_operation                trans_a,
                                   bool                               is_batched,
                                   int32_t                            cu_count,
                                   const rocsparse::line_nnz_profile& profile,
                                   rocsparse_csrmm_alg                start_alg)
    {
        rocsparse_csrmm_alg alg = start_alg;
        EXPECT_EQ(rocsparse::csrmm_select_default_alg(trans_a, is_batched, cu_count, profile, alg),
                  rocsparse_status_success);
        return alg;
    }

    // A profile that trips the imbalance test on a large GPU (max == nnz, so
    // max * cu_count = nnz * cu_count >= 3 * nnz for any cu_count >= 3).
    rocsparse::line_nnz_profile tripping_profile()
    {
        rocsparse::line_nnz_profile p{};
        p.known = true;
        p.nnz   = 100;
        p.max   = 100;
        return p;
    }
}

// An explicit (non-default) algorithm choice must be preserved even when the
// profile would otherwise trip the imbalance upgrade.
TEST(internal_hostblocks_csrmm_alg, explicit_alg_unchanged)
{
    EXPECT_EQ(select_alg(rocsparse_operation_none,
                         false,
                         large_cu_count,
                         tripping_profile(),
                         rocsparse_csrmm_alg_nnz_split),
              rocsparse_csrmm_alg_nnz_split);
}

// The selector auto-tunes ONLY the default algorithm. Every other explicit
// algorithm (row_split / nnz_split / merge_path) is returned unchanged, even
// under a profile that would trip the upgrade were the input the default.
TEST(internal_hostblocks_csrmm_alg, other_algorithms_preserved)
{
    const rocsparse::line_nnz_profile tripping = tripping_profile();
    for(rocsparse_csrmm_alg alg : {rocsparse_csrmm_alg_row_split,
                                   rocsparse_csrmm_alg_nnz_split,
                                   rocsparse_csrmm_alg_merge_path})
    {
        EXPECT_EQ(select_alg(rocsparse_operation_none, false, large_cu_count, tripping, alg), alg)
            << "explicit alg " << static_cast<int>(alg) << " must be preserved";
    }
}

TEST(internal_hostblocks_csrmm_alg, guards_keep_default)
{
    const rocsparse::line_nnz_profile tripping = tripping_profile();

    // Transposed multiply: profile is not applicable -> stays default.
    EXPECT_EQ(select_alg(rocsparse_operation_transpose,
                         false,
                         large_cu_count,
                         tripping,
                         rocsparse_csrmm_alg_default),
              rocsparse_csrmm_alg_default);

    // Batched multiply -> stays default.
    EXPECT_EQ(
        select_alg(
            rocsparse_operation_none, true, large_cu_count, tripping, rocsparse_csrmm_alg_default),
        rocsparse_csrmm_alg_default);

    // Unknown profile -> stays default.
    {
        rocsparse::line_nnz_profile unknown{};
        unknown.known = false;
        unknown.nnz   = 100;
        unknown.max   = 100;
        EXPECT_EQ(select_alg(rocsparse_operation_none,
                             false,
                             large_cu_count,
                             unknown,
                             rocsparse_csrmm_alg_default),
                  rocsparse_csrmm_alg_default);
    }

    // Non-positive nnz -> stays default.
    {
        rocsparse::line_nnz_profile zero_nnz{};
        zero_nnz.known = true;
        zero_nnz.nnz   = 0;
        zero_nnz.max   = 100;
        EXPECT_EQ(select_alg(rocsparse_operation_none,
                             false,
                             large_cu_count,
                             zero_nnz,
                             rocsparse_csrmm_alg_default),
                  rocsparse_csrmm_alg_default);
    }

    // Non-positive compute-unit count -> stays default.
    EXPECT_EQ(select_alg(rocsparse_operation_none, false, 0, tripping, rocsparse_csrmm_alg_default),
              rocsparse_csrmm_alg_default);
}

TEST(internal_hostblocks_csrmm_alg, short_rows_with_column_parallelism)
{
    // Even a uniform 64-row matrix trips the imbalance test on a 256-CU GPU.
    // The exemption must be inclusive, and must never override an explicit choice.
    const rocsparse::line_nnz_profile profile{true, 64 * 128, 128};
    auto                              select = [&](int64_t limit, rocsparse_csrmm_alg alg) {
        EXPECT_EQ(rocsparse::csrmm_select_default_alg(
                      rocsparse_operation_none, false, 256, profile, alg, limit),
                  rocsparse_status_success);
        return alg;
    };
    EXPECT_EQ(select(0, rocsparse_csrmm_alg_default), rocsparse_csrmm_alg_nnz_split);
    EXPECT_EQ(select(127, rocsparse_csrmm_alg_default), rocsparse_csrmm_alg_nnz_split);
    EXPECT_EQ(select(128, rocsparse_csrmm_alg_default), rocsparse_csrmm_alg_default);
    EXPECT_EQ(select(128, rocsparse_csrmm_alg_nnz_split), rocsparse_csrmm_alg_nnz_split);
}

TEST(internal_hostblocks_csrmm_alg, long_row_partials)
{
    auto select = [](int64_t nnz, int64_t longest, bool enabled) {
        rocsparse_csrmm_alg alg = rocsparse_csrmm_alg_default;
        EXPECT_EQ(rocsparse::csrmm_select_default_alg(
                      rocsparse_operation_none, false, 256, {true, nnz, longest}, alg, 0, enabled),
                  rocsparse_status_success);
        return alg;
    };
    // Eight chunks and exactly half a CU's share of the matrix.
    EXPECT_EQ(select(2048 * 512, 2048, true), rocsparse_csrmm_alg_nnz_split);
    EXPECT_EQ(select(2048 * 512 + 1, 2048, true), rocsparse_csrmm_alg_default);
    EXPECT_EQ(select(2047 * 512, 2047, true), rocsparse_csrmm_alg_default);
    EXPECT_EQ(select(2048 * 512, 2048, false), rocsparse_csrmm_alg_default);
}

TEST(internal_hostblocks_csrmm_alg, imbalance_threshold)
{
    // Balanced enough to keep row-split: max * cu = 1 * 1 = 1 < 3 * 100.
    {
        rocsparse::line_nnz_profile p{};
        p.known = true;
        p.nnz   = 100;
        p.max   = 1;
        EXPECT_EQ(select_alg(rocsparse_operation_none, false, 1, p, rocsparse_csrmm_alg_default),
                  rocsparse_csrmm_alg_default);
    }

    // Just below the crossover: max * cu = 100 * 2 = 200 < 3 * 100 = 300.
    {
        rocsparse::line_nnz_profile p{};
        p.known = true;
        p.nnz   = 100;
        p.max   = 100;
        EXPECT_EQ(select_alg(rocsparse_operation_none, false, 2, p, rocsparse_csrmm_alg_default),
                  rocsparse_csrmm_alg_default);
    }

    // Exactly at the crossover (>=): 100 * 3 = 300 >= 300 -> upgrade to nnz-split.
    {
        rocsparse::line_nnz_profile p{};
        p.known                    = true;
        p.nnz                      = 100;
        p.max                      = 100;
        const int32_t crossover_cu = static_cast<int32_t>(imbalance_C); // 3
        EXPECT_EQ(
            select_alg(
                rocsparse_operation_none, false, crossover_cu, p, rocsparse_csrmm_alg_default),
            rocsparse_csrmm_alg_nnz_split);
    }

    // Clearly imbalanced -> nnz-split.
    {
        rocsparse::line_nnz_profile p{};
        p.known = true;
        p.nnz   = 100;
        p.max   = 90;
        EXPECT_EQ(
            select_alg(
                rocsparse_operation_none, false, large_cu_count, p, rocsparse_csrmm_alg_default),
            rocsparse_csrmm_alg_nnz_split);
    }
}
