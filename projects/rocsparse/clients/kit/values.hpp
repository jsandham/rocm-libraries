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
// Deterministic test values.
//
// Every generated number is a pure function of a seed and a position, computed
// with integer arithmetic only. There is no global random state to seed and no
// <random> distribution (their output differs between standard libraries), so a
// test sees the same data on every platform and in every order of execution,
// and a failure is reproducible from the test name alone.
//
#pragma once

#include "rocsparse.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace rocsparse_kit
{
    // ----- hashing ------------------------------------------------------------
    // Finalizer of splitmix64: a bijection on 64-bit integers that turns
    // consecutive inputs into well-mixed outputs.
    constexpr uint64_t mix64(uint64_t x)
    {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    // Hash of a seed and two coordinates.
    constexpr uint64_t hash64(uint64_t seed, uint64_t a, uint64_t b)
    {
        return mix64(mix64(mix64(seed) ^ a) ^ b);
    }

    // Maps a hash to [0, range) without the bias of the modulo operator: the
    // high 64 bits of the 128-bit product hash * range.
    constexpr uint64_t bounded(uint64_t hash, uint64_t range)
    {
        const uint64_t hash_lo  = hash & 0xFFFFFFFFull;
        const uint64_t hash_hi  = hash >> 32;
        const uint64_t range_lo = range & 0xFFFFFFFFull;
        const uint64_t range_hi = range >> 32;
        const uint64_t lo_lo    = hash_lo * range_lo;
        const uint64_t hi_lo    = hash_hi * range_lo;
        const uint64_t lo_hi    = hash_lo * range_hi;
        const uint64_t hi_hi    = hash_hi * range_hi;
        const uint64_t carry
            = ((lo_lo >> 32) + (hi_lo & 0xFFFFFFFFull) + (lo_hi & 0xFFFFFFFFull)) >> 32;
        return hi_hi + (hi_lo >> 32) + (lo_hi >> 32) + carry;
    }

    // A sequence of hashes; used where one position needs several numbers.
    class hash_stream
    {
        uint64_t m_state;

    public:
        constexpr hash_stream(uint64_t seed, uint64_t a, uint64_t b)
            : m_state(hash64(seed, a, b))
        {
        }

        constexpr uint64_t next()
        {
            m_state += 0x9E3779B97F4A7C15ull;
            return mix64(m_state);
        }

        // Uniform in [0, range).
        constexpr uint64_t below(uint64_t range)
        {
            return bounded(next(), range);
        }
    };

    // ----- scalars of any element type ----------------------------------------
    template <typename T>
    struct is_complex : std::false_type
    {
    };
    template <>
    struct is_complex<rocsparse_float_complex> : std::true_type
    {
    };
    template <>
    struct is_complex<rocsparse_double_complex> : std::true_type
    {
    };

    // rocsparse-complex-types.h and rocsparse_bfloat16.h define full arithmetic
    // classes when compiled as HIP code (hipcc, -x hip) and plain C structs for a
    // host-only compiler such as the one that builds rocsparse-unit-test. The
    // helpers below work with both, so the kit can be used from either.
#if defined(__HIPCC__) && __cplusplus >= 201402L
    inline float real_part(const rocsparse_float_complex& z)
    {
        return std::real(z);
    }
    inline float imag_part(const rocsparse_float_complex& z)
    {
        return std::imag(z);
    }
    inline double real_part(const rocsparse_double_complex& z)
    {
        return std::real(z);
    }
    inline double imag_part(const rocsparse_double_complex& z)
    {
        return std::imag(z);
    }
#else
    inline float real_part(const rocsparse_float_complex& z)
    {
        return z.x;
    }
    inline float imag_part(const rocsparse_float_complex& z)
    {
        return z.y;
    }
    inline double real_part(const rocsparse_double_complex& z)
    {
        return z.x;
    }
    inline double imag_part(const rocsparse_double_complex& z)
    {
        return z.y;
    }
#endif

    // bfloat16 is the upper half of an IEEE single.
    inline float to_float(rocsparse_bfloat16 v)
    {
        const uint32_t bits = static_cast<uint32_t>(v.data) << 16;
        float          f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    // Rounds to nearest, ties to even.
    inline rocsparse_bfloat16 to_bfloat16(float f)
    {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        if((bits & 0x7F800000u) != 0x7F800000u) // leave infinity and NaN alone
        {
            bits += 0x7FFFu + ((bits >> 16) & 1u);
        }
        rocsparse_bfloat16 v;
        v.data = static_cast<uint16_t>(bits >> 16);
        return v;
    }

    // The value re + i * im as a T. A real T drops the imaginary part, which is
    // how one (alpha, beta) pair of a case table serves real and complex types.
    template <typename T>
    T make_scalar(double re, double im = 0.0)
    {
        if constexpr(std::is_same<T, rocsparse_float_complex>::value)
        {
            return T{static_cast<float>(re), static_cast<float>(im)};
        }
        else if constexpr(std::is_same<T, rocsparse_double_complex>::value)
        {
            return T{re, im};
        }
        else if constexpr(std::is_same<T, rocsparse_bfloat16>::value)
        {
            static_cast<void>(im);
            return to_bfloat16(static_cast<float>(re));
        }
        else
        {
            static_cast<void>(im);
            return static_cast<T>(re);
        }
    }

    // ----- value kinds --------------------------------------------------------
    enum class value_kind
    {
        // Non-zero integers in [-8, 8], in both parts of a complex number. Sums
        // and products of these are exact in every floating-point type as long
        // as they stay below 2^mantissa, so host and device results agree to the
        // last bit whatever the order of summation.
        integers,
        // Integers in [1, 8]: for tests that must not cancel.
        positive_integers,
        // The value one. The only choice that is safe for long rows in the
        // 16-bit floating-point types.
        ones,
        // Non-integers in [0.5, 1.5) (complex: both parts), to exercise rounding.
        // Results then depend on the order of summation, within the tolerance.
        fractions
    };

    // The value a hash stands for.
    template <typename T>
    T make_value(value_kind kind, uint64_t hash)
    {
        switch(kind)
        {
        case value_kind::integers:
        {
            const int re = (1 + static_cast<int>(hash & 7u)) * ((hash & 8u) ? -1 : 1);
            const int im
                = (1 + static_cast<int>((hash >> 32) & 7u)) * ((hash & (8ull << 32)) ? -1 : 1);
            return make_scalar<T>(re, im);
        }
        case value_kind::positive_integers:
        {
            const int re = 1 + static_cast<int>(hash & 7u);
            const int im = 1 + static_cast<int>((hash >> 32) & 7u);
            return make_scalar<T>(re, im);
        }
        case value_kind::ones:
        {
            return make_scalar<T>(1.0);
        }
        case value_kind::fractions:
        {
            // 20 bits of the hash per part: exact in a double, inexact in the
            // products the routine under test forms.
            const double re = 0.5 + static_cast<double>(hash & 0xFFFFFu) / 1048576.0;
            const double im = 0.5 + static_cast<double>((hash >> 32) & 0xFFFFFu) / 1048576.0;
            return make_scalar<T>(re, im);
        }
        }
        return T{};
    }

    // An upper bound on |re| + |im| of any value of this kind.
    constexpr int64_t magnitude_bound(value_kind kind)
    {
        return (kind == value_kind::ones) ? 1 : (kind == value_kind::fractions) ? 3 : 16;
    }

    // A dense vector of n values; element i is make_value(kind, hash64(seed, i, 0)).
    template <typename T>
    std::vector<T> make_vector(size_t n, value_kind kind, uint64_t seed)
    {
        std::vector<T> v(n);
        for(size_t i = 0; i < n; ++i)
        {
            v[i] = make_value<T>(kind, hash64(seed, i, 0));
        }
        return v;
    }
}
