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
// Generated stand-ins for the SuiteSparse matrices the YAML-driven tests read
// from files.
//
// A stand-in is not the original matrix. It reproduces the structural property
// the original was in the suite for: its size, how many non-zeros a row has and
// how much that varies, how far from the diagonal they reach, whether a few
// rows are nearly dense or empty. Those are the properties that decide which
// kernel and which code path a sparse routine takes. The figures quoted for
// each original (rows, non-zeros per row as min / median / mean / max) were
// measured on the files.
//
// A routine that needs a property not listed here (a particular spectrum, say)
// needs a generator for that property, not a file.
//
#pragma once

#include "matrix_generators.hpp"

namespace rocsparse_kit
{
    namespace presets
    {
        // ----- banded and stencil matrices ------------------------------------
        // nos1: 237 rows, 2 / 5 / 4.3 / 5 per row, bandwidth 4. Symmetric.
        inline matrix_spec like_nos1()
        {
            return diagonals(237, 237, {-4, -1, 0, 1, 4}).symmetric().named("like_nos1");
        }

        // nos2: nos1 with 957 rows.
        inline matrix_spec like_nos2()
        {
            return diagonals(957, 957, {-4, -1, 0, 1, 4}).symmetric().named("like_nos2");
        }

        // nos3: 960 rows, 6 / 18 / 16.5 / 18 per row, bandwidth 43. Symmetric.
        inline matrix_spec like_nos3()
        {
            return diagonals(
                       960,
                       960,
                       {-43, -42, -41, -22, -21, -20, -2, -1, 0, 1, 2, 20, 21, 22, 41, 42, 43})
                .symmetric()
                .named("like_nos3");
        }

        // nos4: 100 rows, 2 / 7 / 5.9 / 7 per row, bandwidth 13. Symmetric.
        inline matrix_spec like_nos4()
        {
            return diagonals(100, 100, {-13, -12, -1, 0, 1, 12, 13}).symmetric().named("like_nos4");
        }

        // nos5: 468 rows, 7 / 11 / 11.1 / 23 per row, bandwidth 178. Symmetric.
        inline matrix_spec like_nos5()
        {
            return diagonals(468, 468, {-178, -91, -90, -3, -2, -1, 0, 1, 2, 3, 90, 91, 178})
                .symmetric()
                .named("like_nos5");
        }

        // nos6: 675 rows, 3 / 5 / 4.8 / 5 per row: a five-point stencil.
        inline matrix_spec like_nos6()
        {
            return laplace_2d(27, 25).named("like_nos6");
        }

        // nos7: 729 rows, 4 / 7 / 6.3 / 7 per row, bandwidth 81: a seven-point
        // stencil on a 9 x 9 x 9 grid.
        inline matrix_spec like_nos7()
        {
            return laplace_3d(9, 9, 9).named("like_nos7");
        }

        // qc2534: 2534 rows, 183 in every row, bandwidth 181. Complex in the
        // original; a wide dense band.
        inline matrix_spec like_qc2534()
        {
            return banded(2534, 2534, 91, 91).named("like_qc2534");
        }

        // mplate: 5962 rows, 4 / 23 / 23.8 / 36 per row, bandwidth 3354. Complex
        // symmetric in the original; clusters of diagonals far from the main one.
        inline matrix_spec like_mplate()
        {
            return diagonals(5962, 5962, {-3354, -3353, -1678, -1677, -60,  -59,  -58, -4,
                                          -3,    -2,    -1,    0,     1,    2,    3,   4,
                                          58,    59,    60,    1677,  1678, 3353, 3354})
                .symmetric()
                .named("like_mplate");
        }

        // mc2depi: 525825 rows, 2 / 4 / 4.0 / 4 per row, bandwidth 513: many very
        // short rows.
        inline matrix_spec like_mc2depi()
        {
            return diagonals(525825, 525825, {-513, -1, 0, 257}).named("like_mc2depi");
        }

        // Chevron2, Chevron3, Chevron4: 90249, 381381 and 711450 rows, 2 / 9 / 9.0
        // / 9 per row, bandwidth 202, 382 and 511. Complex in the original; a
        // nine-point stencil on a grid that many columns wide.
        inline matrix_spec like_chevron(int64_t rows, int64_t grid_width, const char* label)
        {
            const int64_t w = grid_width;
            return diagonals(rows, rows, {-w - 1, -w, -w + 1, -1, 0, 1, w - 1, w, w + 1})
                .named(label);
        }

        inline matrix_spec like_chevron2()
        {
            return like_chevron(90249, 201, "like_chevron2");
        }

        inline matrix_spec like_chevron3()
        {
            return like_chevron(381381, 381, "like_chevron3");
        }

        inline matrix_spec like_chevron4()
        {
            return like_chevron(711450, 510, "like_chevron4");
        }

        // ----- finite-element matrices: dozens of non-zeros per row -----------
        // rma10: 46835 rows, 4 / 46 / 50.7 / 145 per row.
        inline matrix_spec like_rma10()
        {
            return random_variable(46835, 46835, 25, 145).named("like_rma10");
        }

        // bmwcra_1: 148770 rows, 24 / 81 / 71.5 / 351 per row.
        inline matrix_spec like_bmwcra_1()
        {
            return random_variable(148770, 148770, 50, 351).with_growth(125).named("like_bmwcra_1");
        }

        // sme3Dc: 42930 rows, 24 / 69 / 73.3 / 405 per row.
        inline matrix_spec like_sme3dc()
        {
            return random_variable(42930, 42930, 33, 405).named("like_sme3dc");
        }

        // shipsec1: 140874 rows, 24 / 54 / 55.5 / 102 per row, bandwidth 5237.
        inline matrix_spec like_shipsec1()
        {
            return random_variable(140874, 140874, 39, 102)
                .with_growth(125)
                .within_band(5237, 5237)
                .named("like_shipsec1");
        }

        // ----- highly variable row lengths ------------------------------------
        // ASIC_320k: 321821 rows, 1 / 5 / 8.2 / 203800 per row. A circuit: short
        // rows, a tail of longer ones, and two rows that span most of the matrix.
        inline matrix_spec like_asic_320k()
        {
            return random_variable(321821, 321821, 3, 2000)
                .with_dense_rows(2, 203800)
                .named("like_asic_320k");
        }

        // scircuit: 170998 rows, 1 / 5 / 5.6 / 353 per row.
        inline matrix_spec like_scircuit()
        {
            return random_variable(170998, 170998, 3, 353).named("like_scircuit");
        }

        // Chebyshev4: 68121 rows, 9 / 25 / 78.9 / 68121 per row. One row in thirty
        // has ten times the mean and some rows are completely dense.
        inline matrix_spec like_chebyshev4()
        {
            return random_variable(68121, 68121, 9, 1400)
                .with_growth(200)
                .with_dense_rows(30, 68121)
                .named("like_chebyshev4");
        }

        // mac_econ_fwd500: 206500 rows, 1 / 5 / 6.2 / 44 per row, bandwidth 2056.
        inline matrix_spec like_mac_econ_fwd500()
        {
            return random_variable(206500, 206500, 3, 44)
                .within_band(1242, 2056)
                .named("like_mac_econ_fwd500");
        }

        // amazon0312: 400727 rows, 0 / 10 / 8.0 / 10 per row; 3% of the rows are
        // empty. A graph.
        inline matrix_spec like_amazon0312()
        {
            return random_variable(400727, 400727, 6, 10)
                .with_empty_rows(3)
                .named("like_amazon0312");
        }

        // ----- rectangular ----------------------------------------------------
        // bibd_22_8: 231 rows, 319770 columns, 38760 in every row: few, very
        // long rows and far more columns than rows.
        inline matrix_spec like_bibd_22_8()
        {
            return random_uniform(231, 319770, 38760).named("like_bibd_22_8");
        }
    }
}
