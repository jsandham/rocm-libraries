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
// Types as test-case data.
//
// A parameterized test stores which index and value types it runs with as
// type_id values, next to its other parameters. One call to dispatch() maps
// those ids back to C++ types and invokes a function template with them. This
// replaces the YAML `indextype` / `precision` anchors and the per-routine lists
// of explicit template instantiations: the set of supported combinations is a
// single type_list in the test file.
//
//     using rocsparse_kit::types;
//
//     template <typename I, typename T>
//     void run(types<I, T>, const my_case& c);
//
//     using supported = rocsparse_kit::type_list<types<int32_t, float>,
//                                                types<int64_t, double>>;
//
//     const bool known = rocsparse_kit::dispatch(
//         supported{}, c.type_ids, [&](auto tag) { run(tag, c); });
//     ASSERT_TRUE(known); // an unlisted combination must fail, never pass silently
//
#pragma once

#include "rocsparse.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocsparse_kit
{
    enum class type_id : uint8_t
    {
        i8,
        i32,
        i64,
        f16,
        bf16,
        f32,
        f64,
        c32,
        c64
    };

    // ----- C++ type -> type_id ------------------------------------------------
    template <typename T>
    struct type_id_of;

#define ROCSPARSE_KIT_TYPE_ID(TYPE, ID)               \
    template <>                                       \
    struct type_id_of<TYPE>                           \
    {                                                 \
        static constexpr type_id value = type_id::ID; \
    }

    ROCSPARSE_KIT_TYPE_ID(int8_t, i8);
    ROCSPARSE_KIT_TYPE_ID(int32_t, i32);
    ROCSPARSE_KIT_TYPE_ID(int64_t, i64);
    ROCSPARSE_KIT_TYPE_ID(_Float16, f16);
    ROCSPARSE_KIT_TYPE_ID(rocsparse_bfloat16, bf16);
    ROCSPARSE_KIT_TYPE_ID(float, f32);
    ROCSPARSE_KIT_TYPE_ID(double, f64);
    ROCSPARSE_KIT_TYPE_ID(rocsparse_float_complex, c32);
    ROCSPARSE_KIT_TYPE_ID(rocsparse_double_complex, c64);

#undef ROCSPARSE_KIT_TYPE_ID

    template <typename T>
    constexpr type_id id_of()
    {
        return type_id_of<T>::value;
    }

    // ----- type_id -> rocSPARSE enums and names -------------------------------
    // The names are the tokens the YAML-driven suite puts in its test names
    // (i32, f64_r, f32_c, ...), so existing --gtest_filter patterns keep working:
    // the gfx1151 CI job, for instance, excludes *f64_r* and *f64_c*.
    inline const char* index_name(type_id id)
    {
        switch(id)
        {
        case type_id::i32:
            return "i32";
        case type_id::i64:
            return "i64";
        default:
            throw std::invalid_argument("rocsparse_kit::index_name: not an index type");
        }
    }

    inline const char* data_name(type_id id)
    {
        switch(id)
        {
        case type_id::i8:
            return "i8_r";
        case type_id::i32:
            return "i32_r";
        case type_id::i64:
            return "i64_r";
        case type_id::f16:
            return "f16_r";
        case type_id::bf16:
            return "bf16_r";
        case type_id::f32:
            return "f32_r";
        case type_id::f64:
            return "f64_r";
        case type_id::c32:
            return "f32_c";
        case type_id::c64:
            return "f64_c";
        }
        throw std::invalid_argument("rocsparse_kit::data_name: unknown type_id");
    }

    inline rocsparse_indextype indextype_of(type_id id)
    {
        switch(id)
        {
        case type_id::i32:
            return rocsparse_indextype_i32;
        case type_id::i64:
            return rocsparse_indextype_i64;
        default:
            throw std::invalid_argument("rocsparse_kit::indextype_of: not an index type");
        }
    }

    inline rocsparse_datatype datatype_of(type_id id)
    {
        switch(id)
        {
        case type_id::i8:
            return rocsparse_datatype_i8_r;
        case type_id::i32:
            return rocsparse_datatype_i32_r;
        case type_id::f16:
            return rocsparse_datatype_f16_r;
        case type_id::bf16:
            return rocsparse_datatype_bf16_r;
        case type_id::f32:
            return rocsparse_datatype_f32_r;
        case type_id::f64:
            return rocsparse_datatype_f64_r;
        case type_id::c32:
            return rocsparse_datatype_f32_c;
        case type_id::c64:
            return rocsparse_datatype_f64_c;
        default:
            throw std::invalid_argument("rocsparse_kit::datatype_of: not a rocSPARSE data type");
        }
    }

    template <typename T>
    rocsparse_indextype indextype_of()
    {
        return indextype_of(id_of<T>());
    }

    template <typename T>
    rocsparse_datatype datatype_of()
    {
        return datatype_of(id_of<T>());
    }

    // ----- compile-time type tuples -------------------------------------------
    // types<I, J, T> names one supported combination and doubles as the tag
    // passed to the dispatched function, which deduces the types from it.
    template <typename... Ts>
    struct types
    {
        static constexpr size_t size = sizeof...(Ts);

        static constexpr std::array<type_id, sizeof...(Ts)> ids()
        {
            return {{id_of<Ts>()...}};
        }
    };

    // A list of combinations.
    template <typename... Tuples>
    struct type_list
    {
        static constexpr size_t size = sizeof...(Tuples);
    };

    namespace detail
    {
        template <typename A, typename B>
        struct concat_types;

        template <typename... As, typename... Bs>
        struct concat_types<types<As...>, types<Bs...>>
        {
            using type = types<As..., Bs...>;
        };

        template <typename... Lists>
        struct join_lists;

        template <>
        struct join_lists<>
        {
            using type = type_list<>;
        };

        template <typename... As>
        struct join_lists<type_list<As...>>
        {
            using type = type_list<As...>;
        };

        template <typename... As, typename... Bs, typename... Rest>
        struct join_lists<type_list<As...>, type_list<Bs...>, Rest...>
        {
            using type = typename join_lists<type_list<As..., Bs...>, Rest...>::type;
        };

        template <typename A, typename ListB>
        struct prepend_types;

        template <typename A, typename... Bs>
        struct prepend_types<A, type_list<Bs...>>
        {
            using type = type_list<typename concat_types<A, Bs>::type...>;
        };

        template <typename ListA, typename ListB>
        struct cross_types;

        template <typename... As, typename ListB>
        struct cross_types<type_list<As...>, ListB>
        {
            using type = typename join_lists<typename prepend_types<As, ListB>::type...>::type;
        };
    }

    // join_t<type_list<A, B>, type_list<C>> is type_list<A, B, C>.
    template <typename... Lists>
    using join_t = typename detail::join_lists<Lists...>::type;

    // cross_t<type_list<types<I, J>...>, type_list<types<T>...>> lists every
    // types<I, J, T>, the first list varying slowest.
    template <typename ListA, typename ListB>
    using cross_t = typename detail::cross_types<ListA, ListB>::type;

    // ----- run-time dispatch --------------------------------------------------
    // Calls f(types<...>{}) for the entry of the list whose ids equal `ids` and
    // returns true. Returns false, without calling f, if no entry matches; the
    // caller must treat that as a failure.
    template <typename... Tuples, size_t N, typename F>
    bool dispatch(type_list<Tuples...>, const std::array<type_id, N>& ids, F&& f)
    {
        static_assert(((Tuples::size == N) && ...),
                      "every entry of the type_list must have as many types as there are ids");
        return ((Tuples::ids() == ids ? (static_cast<void>(f(Tuples{})), true) : false) || ...);
    }

    // True if the list has an entry with these ids.
    template <typename... Tuples, size_t N>
    bool is_listed(type_list<Tuples...> list, const std::array<type_id, N>& ids)
    {
        return dispatch(list, ids, [](auto) {});
    }

    // The ids of every entry, in list order: the type axis of a case table.
    template <typename First, typename... Rest>
    std::vector<std::array<type_id, First::size>> ids_of(type_list<First, Rest...>)
    {
        return {First::ids(), Rest::ids()...};
    }
}
