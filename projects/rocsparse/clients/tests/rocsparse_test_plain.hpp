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
// Plain GoogleTest suites and `rocsparse-test --yaml <file>`.
//
// --yaml restricts a run to the tests that a YAML file lists. The smoke,
// regression and extended runs of rtest.xml work this way, with no
// --gtest_filter, and rocsparse_smoke.yaml is what the TheRock CI runs. A
// plain suite has no YAML entry, so without a rule of its own it would run in
// full in each of them, nightly cases included.
//
// The rule: a table of cases is either for the runs without --yaml, or for the
// run with one particular YAML file.
//
//     // Under --yaml with a file that none of the tables is for, nothing is left.
//     GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(spmv_csr);
//
//     using rocsparse_test_plain::tier;
//     using rocsparse_test_plain::yaml_tier;
//
//     INSTANTIATE_TEST_SUITE_P(quick, spmv_csr, ::testing::ValuesIn(tier(quick_cases())), name);
//     INSTANTIATE_TEST_SUITE_P(
//         smoke,
//         spmv_csr,
//         ::testing::ValuesIn(yaml_tier("rocsparse_smoke.yaml", smoke_cases())),
//         name);
//
// GoogleTest evaluates the generators when it registers the tests, which is
// after the command line has been read, so the cases of a table that does not
// apply are not registered at all: they are not listed, not counted and not
// reported as skipped.
//
// A table made for a YAML run is seen by nobody else. Make it part of a tier as
// well (pre_checkin, as a rule), so that the usual runs keep it working.
//
#pragma once

namespace rocsparse_test_plain
{
    // True when rocsparse-test was started with --yaml.
    bool yaml_selects_tests();

    // True when rocsparse-test was started with --yaml <any path>/<file>.
    bool yaml_file_is(const char* file);

    // `cases` in a run without --yaml, an empty table otherwise.
    template <typename Cases>
    Cases tier(Cases cases)
    {
        if(yaml_selects_tests())
        {
            cases.clear();
        }
        return cases;
    }

    // `cases` in a run with --yaml <any path>/<file>, an empty table otherwise.
    template <typename Cases>
    Cases yaml_tier(const char* file, Cases cases)
    {
        if(!yaml_file_is(file))
        {
            cases.clear();
        }
        return cases;
    }
}
