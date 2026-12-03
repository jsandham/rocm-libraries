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
// Element-wise comparison of two std::vector. The result is a plain report (how
// many elements differ, where the first one is, and how far off the worst one
// is), produced once per comparison rather than once per element. Nothing here
// depends on GoogleTest; kit/gtest_support.hpp turns a report into an assertion.
//
#pragma once

#include "values.hpp"

#include "rocsparse.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace rocsparse_kit
{
    // ----- per-type numeric properties ----------------------------------------
    // Relative tolerance and machine epsilon, by element type. The tolerances
    // are the ones the YAML-driven suite uses (clients/include/rocsparse_check.hpp),
    // so a routine migrated to the plain tests is held to the same bound.
    template <typename T, typename = void>
    struct numeric_traits
    {
        // Integer types compare exactly.
        static constexpr double tolerance = 0.0;
        static constexpr double epsilon   = 0.0;
    };

    template <>
    struct numeric_traits<_Float16>
    {
        static constexpr double tolerance = 1.0e-2;
        static constexpr double epsilon   = 0x1p-10;
    };

    template <>
    struct numeric_traits<rocsparse_bfloat16>
    {
        // 7-bit mantissa, and accumulation order differs between host and device.
        static constexpr double tolerance = 5.0e-2;
        static constexpr double epsilon   = 0x1p-7;
    };

    template <>
    struct numeric_traits<float>
    {
        static constexpr double tolerance = 1.0e-3;
        static constexpr double epsilon   = std::numeric_limits<float>::epsilon();
    };

    template <>
    struct numeric_traits<double>
    {
        static constexpr double tolerance = 1.0e-10;
        static constexpr double epsilon   = std::numeric_limits<double>::epsilon();
    };

    template <>
    struct numeric_traits<rocsparse_float_complex> : numeric_traits<float>
    {
    };

    template <>
    struct numeric_traits<rocsparse_double_complex> : numeric_traits<double>
    {
    };

    // An element may be off by up to this many tolerances before it counts as a
    // mismatch. The YAML-driven near_check accepts the same slack (it retries
    // with a multiplier of up to 4 and only warns).
    constexpr double tolerance_slack = 4.0;

    // ----- conversion to a common representation ------------------------------
    inline std::complex<double> as_complex(rocsparse_float_complex v)
    {
        return {static_cast<double>(real_part(v)), static_cast<double>(imag_part(v))};
    }

    inline std::complex<double> as_complex(rocsparse_double_complex v)
    {
        return {real_part(v), imag_part(v)};
    }

    inline std::complex<double> as_complex(rocsparse_bfloat16 v)
    {
        return {static_cast<double>(to_float(v)), 0.0};
    }

    template <typename T, typename = typename std::enable_if<std::is_arithmetic<T>::value>::type>
    std::complex<double> as_complex(T v)
    {
        return {static_cast<double>(v), 0.0};
    }

    inline std::complex<double> as_complex(_Float16 v)
    {
        return {static_cast<double>(v), 0.0};
    }

    // ----- report -------------------------------------------------------------
    struct mismatch_report
    {
        size_t      compared    = 0; // elements compared
        size_t      mismatches  = 0; // elements outside the bound
        size_t      first_index = 0; // index of the first one, if any
        size_t      worst_index = 0; // index of the largest error relative to its bound
        double      worst_ratio = 0.0; // |expected - actual| / bound at worst_index
        std::string detail; // empty when everything matched

        bool ok() const
        {
            return detail.empty();
        }

        explicit operator bool() const
        {
            return ok();
        }
    };

    namespace detail
    {
        inline bool has_nan(const std::complex<double>& v)
        {
            return std::isnan(v.real()) || std::isnan(v.imag());
        }

        inline bool has_inf(const std::complex<double>& v)
        {
            return std::isinf(v.real()) || std::isinf(v.imag());
        }

        inline void print(std::ostream& os, const std::complex<double>& v, bool show_imag)
        {
            if(show_imag)
            {
                os << "(" << v.real() << ", " << v.imag() << ")";
            }
            else
            {
                os << v.real();
            }
        }

        template <typename T>
        mismatch_report compare(const std::vector<T>& expected,
                                const std::vector<T>& actual,
                                double                tolerance,
                                bool                  exact)
        {
            mismatch_report report;

            if(expected.size() != actual.size())
            {
                std::ostringstream os;
                os << "size mismatch: expected " << expected.size() << " elements, got "
                   << actual.size();
                report.mismatches = std::max(expected.size(), actual.size());
                report.detail     = os.str();
                return report;
            }

            const bool   show_imag = is_complex<T>::value;
            const double floor     = 10.0 * numeric_traits<T>::epsilon;

            std::complex<double> first_expected{};
            std::complex<double> first_actual{};
            double               first_bound = 0.0;

            report.compared = expected.size();
            for(size_t i = 0; i < expected.size(); ++i)
            {
                const std::complex<double> e = as_complex(expected[i]);
                const std::complex<double> a = as_complex(actual[i]);

                bool   matches;
                double bound = 0.0;
                double ratio = 0.0;
                if(has_nan(e))
                {
                    matches = has_nan(a);
                    ratio   = matches ? 0.0 : std::numeric_limits<double>::infinity();
                }
                else if(has_inf(e))
                {
                    matches = has_inf(a);
                    ratio   = matches ? 0.0 : std::numeric_limits<double>::infinity();
                }
                else
                {
                    bound
                        = exact ? 0.0 : tolerance_slack * std::max(std::abs(e) * tolerance, floor);
                    const double error = std::abs(e - a);
                    // Written as error <= bound, not !(error > bound), so that a NaN
                    // in actual is a mismatch.
                    matches = (error <= bound);
                    ratio   = (error == 0.0)  ? 0.0
                              : (bound > 0.0) ? error / bound
                                              : std::numeric_limits<double>::infinity();
                    if(!matches && !(ratio > 1.0))
                    {
                        ratio = std::numeric_limits<double>::infinity();
                    }
                }

                if(ratio > report.worst_ratio)
                {
                    report.worst_ratio = ratio;
                    report.worst_index = i;
                }

                if(!matches)
                {
                    if(report.mismatches == 0)
                    {
                        report.first_index = i;
                        first_expected     = e;
                        first_actual       = a;
                        first_bound        = bound;
                    }
                    ++report.mismatches;
                }
            }

            if(report.mismatches > 0)
            {
                std::ostringstream os;
                os.precision(17);
                os << report.mismatches << " of " << report.compared
                   << " elements differ; first at index " << report.first_index << ": expected ";
                print(os, first_expected, show_imag);
                os << ", got ";
                print(os, first_actual, show_imag);
                os << " (|difference| " << std::abs(first_expected - first_actual) << ", allowed "
                   << first_bound << "); worst at index " << report.worst_index << ", "
                   << report.worst_ratio << " times the allowed difference";
                report.detail = os.str();
            }

            return report;
        }
    }

    // Compares actual against expected, element by element.
    //
    // An element matches when |expected - actual| <= tolerance_slack * bound, with
    // bound = max(|expected| * tolerance, 10 * epsilon). A NaN (or infinite)
    // expected value matches only a NaN (or infinite) actual value. Integer types
    // have tolerance = epsilon = 0, so they must be equal.
    template <typename T>
    mismatch_report compare_near(const std::vector<T>& expected,
                                 const std::vector<T>& actual,
                                 double                tolerance = numeric_traits<T>::tolerance)
    {
        return detail::compare(expected, actual, tolerance, false);
    }

    // Every element must compare equal (NaN matches NaN).
    template <typename T>
    mismatch_report compare_exact(const std::vector<T>& expected, const std::vector<T>& actual)
    {
        return detail::compare(expected, actual, 0.0, true);
    }
}
