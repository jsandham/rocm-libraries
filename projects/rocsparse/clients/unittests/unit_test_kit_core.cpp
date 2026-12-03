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
// Tests of the test kit itself (clients/kit), the part that needs no device:
// case tables, type dispatch, comparison and deterministic values. A test suite
// built on helpers is only as trustworthy as the helpers, so these are tested
// like library code.
//
#include "kit/cases.hpp"
#include "kit/compare.hpp"
#include "kit/enum_names.hpp"
#include "kit/type_dispatch.hpp"
#include "kit/values.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace
{
    using namespace rocsparse_kit;

    // ----- cases.hpp ------------------------------------------------------------
    struct sample_case
    {
        int    m     = 0;
        double alpha = 0.0;
        char   tag   = 'a';
    };

    TEST(kit_cases, cross_expands_every_combination_first_axis_slowest)
    {
        const std::vector<sample_case> cases = cross(sample_case{},
                                                     axis(&sample_case::m, {1, 2, 3}),
                                                     axis(&sample_case::alpha, {0.5, -1.0}));

        ASSERT_EQ(cases.size(), 6u);
        const int    expected_m[]     = {1, 1, 2, 2, 3, 3};
        const double expected_alpha[] = {0.5, -1.0, 0.5, -1.0, 0.5, -1.0};
        for(size_t i = 0; i < cases.size(); ++i)
        {
            EXPECT_EQ(cases[i].m, expected_m[i]) << "case " << i;
            EXPECT_EQ(cases[i].alpha, expected_alpha[i]) << "case " << i;
        }
    }

    TEST(kit_cases, cross_keeps_the_prototype_for_members_without_an_axis)
    {
        sample_case prototype;
        prototype.tag = 'z';
        prototype.m   = 7;

        const std::vector<sample_case> cases
            = cross(prototype, axis(&sample_case::alpha, {1.0, 2.0}));
        ASSERT_EQ(cases.size(), 2u);
        for(const sample_case& c : cases)
        {
            EXPECT_EQ(c.tag, 'z');
            EXPECT_EQ(c.m, 7);
        }
    }

    TEST(kit_cases, cross_without_axes_is_the_prototype)
    {
        EXPECT_EQ(cross(sample_case{}).size(), 1u);
    }

    TEST(kit_cases, an_axis_without_values_yields_no_case)
    {
        const std::vector<sample_case> cases
            = cross(sample_case{},
                    axis(&sample_case::m, {1, 2}),
                    axis(&sample_case::alpha, std::vector<double>{}));
        EXPECT_TRUE(cases.empty());
    }

    TEST(kit_cases, concat_appends_in_order)
    {
        const std::vector<sample_case> a = cross(sample_case{}, axis(&sample_case::m, {1, 2}));
        const std::vector<sample_case> b = cross(sample_case{}, axis(&sample_case::m, {3}));
        const std::vector<sample_case> c = concat(a, b, a);

        ASSERT_EQ(c.size(), 5u);
        const int expected_m[] = {1, 2, 3, 1, 2};
        for(size_t i = 0; i < c.size(); ++i)
        {
            EXPECT_EQ(c[i].m, expected_m[i]);
        }
    }

    TEST(kit_cases, number_tokens_follow_the_yaml_suite)
    {
        EXPECT_EQ(name_token(-0.5), "n0p5");
        EXPECT_EQ(name_token(2.0), "2");
        EXPECT_EQ(name_token(0.0), "0");
        EXPECT_EQ(name_token(1.5), "1p5");
        EXPECT_EQ(name_token(-1.0), "n1");
    }

    TEST(kit_cases, tokens_have_only_characters_googletest_accepts)
    {
        EXPECT_EQ(name_token(std::string("a-b c.d/e")), "a_b_c_d_e");

        for(const double value : {1e-7, -3.25e12, 123456789.0})
        {
            for(const char c : name_token(value))
            {
                const bool valid = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')
                                   || (c >= 'A' && c <= 'Z') || c == '_';
                EXPECT_TRUE(valid) << "character '" << c << "' in the token of " << value;
            }
        }
    }

    TEST(kit_cases, join_name_skips_empty_tokens)
    {
        EXPECT_EQ(join_name({"a", "", "b", ""}), "a_b");
        EXPECT_EQ(join_name({}), "");
    }

    TEST(kit_cases, enum_tokens)
    {
        EXPECT_EQ(name_token(rocsparse_operation_none), "NT");
        EXPECT_EQ(name_token(rocsparse_operation_transpose), "T");
        EXPECT_EQ(name_token(rocsparse_operation_conjugate_transpose), "CT");
        EXPECT_EQ(name_token(rocsparse_fill_mode_upper), "U");
        EXPECT_EQ(name_token(rocsparse_matrix_type_symmetric), "symmetric");
        EXPECT_EQ(name_token(rocsparse_spmv_alg_csr_nnzsplit), "csrnnzsplit");
        // 0 is a value of the enumeration's underlying range, but not an operation.
        EXPECT_THROW(name_token(static_cast<rocsparse_operation>(0)), std::invalid_argument);
    }

    // ----- type_dispatch.hpp ----------------------------------------------------
    TEST(kit_type_dispatch, ids_and_names)
    {
        EXPECT_EQ(id_of<int32_t>(), type_id::i32);
        EXPECT_EQ(id_of<rocsparse_double_complex>(), type_id::c64);
        EXPECT_EQ(id_of<rocsparse_bfloat16>(), type_id::bf16);

        EXPECT_STREQ(index_name(type_id::i64), "i64");
        EXPECT_STREQ(data_name(type_id::f32), "f32_r");
        EXPECT_STREQ(data_name(type_id::c64), "f64_c");
        EXPECT_STREQ(data_name(type_id::bf16), "bf16_r");
        EXPECT_STREQ(data_name(type_id::i8), "i8_r");

        EXPECT_EQ(indextype_of<int64_t>(), rocsparse_indextype_i64);
        EXPECT_EQ(datatype_of<float>(), rocsparse_datatype_f32_r);
        EXPECT_EQ(datatype_of<_Float16>(), rocsparse_datatype_f16_r);
        EXPECT_EQ(datatype_of<rocsparse_float_complex>(), rocsparse_datatype_f32_c);

        EXPECT_THROW(index_name(type_id::f32), std::invalid_argument);
        EXPECT_THROW(indextype_of(type_id::f64), std::invalid_argument);
        EXPECT_THROW(datatype_of(type_id::i64), std::invalid_argument);
    }

    using sample_list
        = type_list<types<int32_t, float>, types<int64_t, double>, types<int32_t, double>>;

    struct record_types
    {
        std::vector<std::string>* seen;

        template <typename I, typename T>
        void operator()(types<I, T>) const
        {
            seen->push_back(std::string(index_name(id_of<I>())) + "/" + data_name(id_of<T>()));
        }
    };

    TEST(kit_type_dispatch, dispatch_calls_the_matching_entry_once)
    {
        std::vector<std::string> seen;
        EXPECT_TRUE(dispatch(sample_list{},
                             std::array<type_id, 2>{{type_id::i64, type_id::f64}},
                             record_types{&seen}));
        ASSERT_EQ(seen.size(), 1u);
        EXPECT_EQ(seen[0], "i64/f64_r");
    }

    TEST(kit_type_dispatch, dispatch_reports_an_unlisted_combination)
    {
        std::vector<std::string> seen;
        EXPECT_FALSE(dispatch(sample_list{},
                              std::array<type_id, 2>{{type_id::i64, type_id::f32}},
                              record_types{&seen}));
        EXPECT_TRUE(seen.empty());

        EXPECT_TRUE(is_listed(sample_list{}, std::array<type_id, 2>{{type_id::i32, type_id::f64}}));
        EXPECT_FALSE(
            is_listed(sample_list{}, std::array<type_id, 2>{{type_id::f64, type_id::i32}}));
    }

    TEST(kit_type_dispatch, cross_lists_every_pair_first_list_slowest)
    {
        using indices = type_list<types<int32_t, int32_t>, types<int64_t, int64_t>>;
        using values  = type_list<types<float>, types<double>, types<rocsparse_float_complex>>;
        using all     = cross_t<indices, values>;

        EXPECT_EQ(all::size, 6u);

        const std::vector<std::array<type_id, 3>> ids = ids_of(all{});
        ASSERT_EQ(ids.size(), 6u);
        EXPECT_EQ(ids[0], (std::array<type_id, 3>{{type_id::i32, type_id::i32, type_id::f32}}));
        EXPECT_EQ(ids[2], (std::array<type_id, 3>{{type_id::i32, type_id::i32, type_id::c32}}));
        EXPECT_EQ(ids[3], (std::array<type_id, 3>{{type_id::i64, type_id::i64, type_id::f32}}));

        // Every listed combination dispatches.
        for(const std::array<type_id, 3>& id : ids)
        {
            EXPECT_TRUE(is_listed(all{}, id));
        }
    }

    TEST(kit_type_dispatch, join_concatenates_lists)
    {
        using joined = join_t<type_list<types<float>>, type_list<types<double>, types<int8_t>>>;
        EXPECT_EQ(joined::size, 3u);
        EXPECT_EQ(ids_of(joined{})[2], (std::array<type_id, 1>{{type_id::i8}}));
    }

    // ----- values.hpp -----------------------------------------------------------
    // The generated data must be the same on every platform and in every
    // release: a test name identifies its data. These constants pin the hash;
    // changing them changes every generated matrix and vector.
    TEST(kit_values, the_hash_is_pinned)
    {
        EXPECT_EQ(mix64(0), 0xE220A8397B1DCDAFull);
        EXPECT_EQ(mix64(1), 0x910A2DEC89025CC1ull);
        EXPECT_EQ(hash64(1, 2, 3), mix64(mix64(mix64(1) ^ 2) ^ 3));
    }

    TEST(kit_values, bounded_stays_in_range_and_covers_it)
    {
        std::set<uint64_t> seen;
        hash_stream        stream(42, 0, 0);
        for(int i = 0; i < 2000; ++i)
        {
            const uint64_t v = stream.below(7);
            ASSERT_LT(v, 7u);
            seen.insert(v);
        }
        EXPECT_EQ(seen.size(), 7u);

        EXPECT_EQ(bounded(std::numeric_limits<uint64_t>::max(), 10), 9u);
        EXPECT_EQ(bounded(0, 10), 0u);
        EXPECT_EQ(bounded(uint64_t(1) << 63, uint64_t(1) << 40), uint64_t(1) << 39);
    }

    TEST(kit_values, streams_repeat_and_differ_by_position)
    {
        hash_stream    a(5, 1, 2);
        hash_stream    b(5, 1, 2);
        hash_stream    c(5, 2, 1);
        const uint64_t first = a.next();
        EXPECT_EQ(first, b.next());
        EXPECT_NE(first, c.next());
        EXPECT_NE(first, a.next());
    }

    TEST(kit_values, value_kinds_stay_in_their_ranges)
    {
        bool negative = false;
        bool fraction = false;
        for(uint64_t i = 0; i < 4000; ++i)
        {
            const uint64_t h = hash64(9, i, 0);

            const double integer = make_value<double>(value_kind::integers, h);
            EXPECT_EQ(integer, std::trunc(integer));
            EXPECT_NE(integer, 0.0);
            EXPECT_LE(std::abs(integer), 8.0);
            negative = negative || integer < 0.0;

            const double positive = make_value<double>(value_kind::positive_integers, h);
            EXPECT_EQ(positive, std::trunc(positive));
            EXPECT_GE(positive, 1.0);
            EXPECT_LE(positive, 8.0);

            EXPECT_EQ(make_value<float>(value_kind::ones, h), 1.0f);

            const double fractional = make_value<double>(value_kind::fractions, h);
            EXPECT_GE(fractional, 0.5);
            EXPECT_LT(fractional, 1.5);
            fraction = fraction || fractional != std::trunc(fractional);

            const rocsparse_double_complex z
                = make_value<rocsparse_double_complex>(value_kind::integers, h);
            EXPECT_EQ(real_part(z), integer);
            EXPECT_NE(imag_part(z), 0.0);
            EXPECT_LE(std::abs(real_part(z)) + std::abs(imag_part(z)),
                      static_cast<double>(magnitude_bound(value_kind::integers)));
        }
        EXPECT_TRUE(negative);
        EXPECT_TRUE(fraction);
    }

    TEST(kit_values, a_real_scalar_drops_the_imaginary_part)
    {
        EXPECT_EQ(make_scalar<float>(1.5, 2.0), 1.5f);
        EXPECT_EQ(make_scalar<int8_t>(-3.0, 1.0), -3);

        const rocsparse_float_complex z = make_scalar<rocsparse_float_complex>(1.5, -2.0);
        EXPECT_EQ(real_part(z), 1.5f);
        EXPECT_EQ(imag_part(z), -2.0f);
    }

    TEST(kit_values, bfloat16_round_trip)
    {
        // Values with at most 8 significant bits are exact.
        for(const float value : {0.0f, 1.0f, -1.0f, 0.5f, 255.0f, -37.0f, 1.5f})
        {
            EXPECT_EQ(to_float(to_bfloat16(value)), value);
            EXPECT_EQ(to_float(make_scalar<rocsparse_bfloat16>(value)), value);
        }
        // 257 = 0x101 needs 9 bits: it rounds to the even neighbour, 256.
        EXPECT_EQ(to_float(to_bfloat16(257.0f)), 256.0f);
        EXPECT_EQ(to_float(to_bfloat16(259.0f)), 260.0f);
        EXPECT_TRUE(std::isinf(to_float(to_bfloat16(std::numeric_limits<float>::infinity()))));
        EXPECT_TRUE(std::isnan(to_float(to_bfloat16(std::numeric_limits<float>::quiet_NaN()))));
    }

    TEST(kit_values, vectors_are_reproducible)
    {
        const std::vector<double> a = make_vector<double>(100, value_kind::integers, 3);
        const std::vector<double> b = make_vector<double>(100, value_kind::integers, 3);
        const std::vector<double> c = make_vector<double>(100, value_kind::integers, 4);
        EXPECT_EQ(a, b);
        EXPECT_NE(a, c);
        EXPECT_TRUE(make_vector<float>(0, value_kind::ones, 1).empty());
    }

    // ----- compare.hpp ----------------------------------------------------------
    TEST(kit_compare, equal_vectors_match)
    {
        const std::vector<double> v = {1.0, -2.0, 0.0, 1e300};
        const mismatch_report     r = compare_near(v, v);
        EXPECT_TRUE(r.ok());
        EXPECT_TRUE(static_cast<bool>(r));
        EXPECT_EQ(r.compared, 4u);
        EXPECT_EQ(r.mismatches, 0u);
        EXPECT_EQ(r.worst_ratio, 0.0);
        EXPECT_TRUE(compare_exact(v, v).ok());
    }

    TEST(kit_compare, the_bound_is_relative_with_the_slack_of_the_yaml_suite)
    {
        const double             tolerance = numeric_traits<float>::tolerance; // 1e-3
        const std::vector<float> expected  = {1000.0f};

        // Allowed: tolerance_slack * |expected| * tolerance = 4.
        EXPECT_TRUE(compare_near(expected, std::vector<float>{1003.9f}).ok());
        EXPECT_FALSE(compare_near(expected, std::vector<float>{1004.1f}).ok());
        EXPECT_TRUE(compare_near(expected, std::vector<float>{996.1f}).ok());
        EXPECT_FALSE(compare_near(expected, std::vector<float>{995.9f}).ok());

        // A tighter tolerance can be asked for.
        EXPECT_FALSE(compare_near(expected, std::vector<float>{1003.9f}, tolerance / 100).ok());
    }

    TEST(kit_compare, near_zero_the_bound_is_absolute)
    {
        const double floor = tolerance_slack * 10.0 * std::numeric_limits<double>::epsilon();
        EXPECT_TRUE(compare_near(std::vector<double>{0.0}, std::vector<double>{0.5 * floor}).ok());
        EXPECT_FALSE(compare_near(std::vector<double>{0.0}, std::vector<double>{2.0 * floor}).ok());
    }

    TEST(kit_compare, the_report_counts_and_locates_mismatches)
    {
        const std::vector<double> expected = {1.0, 2.0, 3.0, 4.0, 5.0};
        const std::vector<double> actual   = {1.0, 2.5, 3.0, 40.0, 5.0};

        const mismatch_report r = compare_near(expected, actual);
        EXPECT_FALSE(r.ok());
        EXPECT_EQ(r.compared, 5u);
        EXPECT_EQ(r.mismatches, 2u);
        EXPECT_EQ(r.first_index, 1u);
        EXPECT_EQ(r.worst_index, 3u);
        EXPECT_GT(r.worst_ratio, 1.0);
        EXPECT_NE(r.detail.find("2 of 5"), std::string::npos) << r.detail;
        EXPECT_NE(r.detail.find("index 1"), std::string::npos) << r.detail;
        EXPECT_NE(r.detail.find("index 3"), std::string::npos) << r.detail;
    }

    TEST(kit_compare, a_size_mismatch_is_a_mismatch)
    {
        const mismatch_report r
            = compare_near(std::vector<float>{1.0f}, std::vector<float>{1.0f, 2.0f});
        EXPECT_FALSE(r.ok());
        EXPECT_NE(r.detail.find("size mismatch"), std::string::npos) << r.detail;
    }

    TEST(kit_compare, empty_vectors_match)
    {
        EXPECT_TRUE(compare_near(std::vector<double>{}, std::vector<double>{}).ok());
    }

    TEST(kit_compare, nan_and_infinity)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        EXPECT_TRUE(compare_near(std::vector<double>{nan}, std::vector<double>{nan}).ok());
        EXPECT_FALSE(compare_near(std::vector<double>{nan}, std::vector<double>{1.0}).ok());
        // A NaN where a number is expected is never within tolerance.
        EXPECT_FALSE(compare_near(std::vector<double>{1.0}, std::vector<double>{nan}).ok());
        EXPECT_FALSE(compare_near(std::vector<double>{0.0}, std::vector<double>{nan}).ok());

        EXPECT_TRUE(compare_near(std::vector<double>{inf}, std::vector<double>{inf}).ok());
        EXPECT_FALSE(compare_near(std::vector<double>{inf}, std::vector<double>{1e308}).ok());
        EXPECT_FALSE(compare_near(std::vector<double>{1.0}, std::vector<double>{inf}).ok());
    }

    TEST(kit_compare, integers_compare_exactly)
    {
        EXPECT_TRUE(
            compare_near(std::vector<int32_t>{1, -2, 3}, std::vector<int32_t>{1, -2, 3}).ok());
        EXPECT_FALSE(
            compare_near(std::vector<int32_t>{1000000}, std::vector<int32_t>{1000001}).ok());
        EXPECT_FALSE(compare_near(std::vector<int8_t>{0}, std::vector<int8_t>{1}).ok());
    }

    TEST(kit_compare, exact_allows_no_rounding)
    {
        const std::vector<float> expected = {1.0f};
        const std::vector<float> actual   = {std::nextafter(1.0f, 2.0f)};
        EXPECT_TRUE(compare_near(expected, actual).ok());
        EXPECT_FALSE(compare_exact(expected, actual).ok());
    }

    TEST(kit_compare, complex_values_use_the_modulus)
    {
        using complex                       = rocsparse_float_complex;
        const std::vector<complex> expected = {make_scalar<complex>(3.0, 4.0)}; // modulus 5
        // Allowed: 4 * 5 * 1e-3 = 0.02.
        EXPECT_TRUE(
            compare_near(expected, std::vector<complex>{make_scalar<complex>(3.0, 4.015)}).ok());
        const mismatch_report r
            = compare_near(expected, std::vector<complex>{make_scalar<complex>(3.0, 4.03)});
        EXPECT_FALSE(r.ok());
        EXPECT_NE(r.detail.find("(3, 4)"), std::string::npos) << r.detail;
    }

    TEST(kit_compare, sixteen_bit_types)
    {
        // _Float16: tolerance 1e-2, so 4% of slack.
        EXPECT_TRUE(compare_near(std::vector<_Float16>{static_cast<_Float16>(100.0)},
                                 std::vector<_Float16>{static_cast<_Float16>(103.0)})
                        .ok());
        EXPECT_FALSE(compare_near(std::vector<_Float16>{static_cast<_Float16>(100.0)},
                                  std::vector<_Float16>{static_cast<_Float16>(106.0)})
                         .ok());

        // bfloat16: tolerance 5e-2, so 20% of slack.
        EXPECT_TRUE(compare_near(std::vector<rocsparse_bfloat16>{to_bfloat16(100.0f)},
                                 std::vector<rocsparse_bfloat16>{to_bfloat16(112.0f)})
                        .ok());
        EXPECT_FALSE(compare_near(std::vector<rocsparse_bfloat16>{to_bfloat16(100.0f)},
                                  std::vector<rocsparse_bfloat16>{to_bfloat16(128.0f)})
                         .ok());
    }
}
