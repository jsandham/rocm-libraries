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
// Building tables of test cases in C++.
//
// A YAML test entry lists values per parameter and the generator expands their
// cartesian product. cross() does the same for a plain case struct: start from
// a prototype, name the members that vary and the values they take.
//
//     struct my_case { int m; int n; rocsparse_operation trans; };
//
//     std::vector<my_case> cases = rocsparse_kit::cross(
//         my_case{0, 0, rocsparse_operation_none},
//         rocsparse_kit::axis(&my_case::m, {10, 20}),
//         rocsparse_kit::axis(&my_case::trans,
//                             {rocsparse_operation_none, rocsparse_operation_transpose}));
//
// Parameters that vary together (M and N, alpha and beta, a tuple of types) are
// one struct member, so that they form one axis. The first axis varies slowest.
// The result feeds ::testing::ValuesIn. Nothing here depends on GoogleTest.
//
#pragma once

#include <cstddef>
#include <initializer_list>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace rocsparse_kit
{
    // One varying member of Case and the values it takes.
    template <typename Case, typename Member>
    struct case_axis
    {
        Member Case::*      member;
        std::vector<Member> values;
    };

    template <typename Case, typename Member>
    case_axis<Case, Member> axis(Member Case::*member, std::vector<Member> values)
    {
        return {member, std::move(values)};
    }

    template <typename Case, typename Member>
    case_axis<Case, Member> axis(Member Case::*member, std::initializer_list<Member> values)
    {
        return {member, std::vector<Member>(values)};
    }

    namespace detail
    {
        template <typename Case, typename Member>
        std::vector<Case> expand(const std::vector<Case>& cases, const case_axis<Case, Member>& a)
        {
            std::vector<Case> expanded;
            expanded.reserve(cases.size() * a.values.size());
            for(const Case& c : cases)
            {
                for(const Member& value : a.values)
                {
                    expanded.push_back(c);
                    expanded.back().*(a.member) = value;
                }
            }
            return expanded;
        }
    }

    // Every combination of the axis values, applied to a copy of `prototype`.
    // An axis without values yields no case at all, like an empty YAML list.
    template <typename Case, typename... Members>
    std::vector<Case> cross(const Case& prototype, const case_axis<Case, Members>&... axes)
    {
        std::vector<Case> cases{prototype};
        static_cast<void>(std::initializer_list<int>{(cases = detail::expand(cases, axes), 0)...});
        return cases;
    }

    // Appends tables, to assemble one test tier from several cross() products.
    template <typename Case, typename... Tables>
    std::vector<Case> concat(std::vector<Case> first, const Tables&... rest)
    {
        static_cast<void>(std::initializer_list<int>{
            (first.insert(first.end(), rest.begin(), rest.end()), 0)...});
        return first;
    }

    // ----- pieces of a GoogleTest parameter name ------------------------------
    // GoogleTest accepts only alphanumerics and underscores in a parameter name.

    // Replaces every other character with an underscore.
    inline std::string name_token(const std::string& text)
    {
        std::string token = text;
        for(char& c : token)
        {
            const bool keep
                = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            if(!keep)
            {
                c = '_';
            }
        }
        return token;
    }

    // Formats a number the way the YAML-driven suite does: "n" for the minus
    // sign and "p" for the decimal point, so -0.5 becomes n0p5 and 2 becomes 2.
    inline std::string name_token(double value)
    {
        std::ostringstream os;
        os << value;
        std::string token = os.str();
        for(char& c : token)
        {
            if(c == '-')
            {
                c = 'n';
            }
            else if(c == '.')
            {
                c = 'p';
            }
            else if(c == '+')
            {
                c = '_';
            }
        }
        return token;
    }

    // Joins the non-empty tokens with underscores.
    inline std::string join_name(std::initializer_list<std::string> tokens)
    {
        std::string name;
        for(const std::string& token : tokens)
        {
            if(token.empty())
            {
                continue;
            }
            if(!name.empty())
            {
                name += '_';
            }
            name += token;
        }
        return name;
    }
}
