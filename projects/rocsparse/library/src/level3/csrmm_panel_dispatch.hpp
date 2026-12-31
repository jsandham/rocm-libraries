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
#pragma once

#include "rocsparse.h"

#include <type_traits>

namespace rocsparse
{
    // Only these combinations have a measured, shape-specific dispatch policy.
    template <typename I, typename J, typename A>
    static constexpr bool csrmm_panel_tuned
        = std::is_same_v<I, int32_t> && std::is_same_v<J, int32_t>
          && (std::is_same_v<A, _Float16> || std::is_same_v<A, rocsparse_bfloat16>);

    template <uint32_t G, uint32_t L, uint32_t W, bool COL = false, bool FULL = false>
    struct csrmm_tile
    {
        static constexpr uint32_t groups      = G;
        static constexpr uint32_t lanes       = L;
        static constexpr uint32_t width       = W;
        static constexpr bool     column      = COL;
        static constexpr bool     full        = FULL;
        static constexpr bool     interleaved = false;
    };

    // A row spanning 16..63 columns can underfill a 64-column vector
    // panel. Give each lane every eighth column, with one partial group.
    template <uint32_t G, uint32_t W, bool FULL = false>
    struct csrmm_interleaved : csrmm_tile<G, 8, W, false, FULL>
    {
        static constexpr bool interleaved = true;
    };

    // Shared by direct and finishing passes for the other CSRMM combinations.
    // Limit input vectors to 16 bytes and accumulators to eight elements.
    // For narrow problems use scalar panels so the tail cannot cross a row.
    template <typename A, typename J, typename I, typename Launch>
    inline rocsparse_status csrmm_dispatch_panel_basic(bool column, J m, J n, I nnz, Launch launch)
    {
        constexpr uint32_t width = sizeof(A) <= 2 ? 8 : 16 / sizeof(A);
        if constexpr(width > 1)
        {
            if(n < static_cast<J>(width))
            {
                return column ? launch(csrmm_tile<8, 1, 1, true>{}) : launch(csrmm_tile<8, 1, 1>{});
            }
        }
        if(column)
        {
            if(m > 4096 && nnz / m < 12)
            {
                return launch(csrmm_tile<2, 1, width, true>{});
            }
            return launch(csrmm_tile<8, 1, width, true>{});
        }
        // For wide row-major panels, reuse the same column indices across
        // more vectors. Short rows do not need eight reduction groups.
        if(n > static_cast<J>(4 * width) && m > 4096)
        {
            return nnz / m < 32 ? launch(csrmm_tile<2, 16, width>{})
                                : launch(csrmm_tile<4, 8, width>{});
        }
        if(m > 4096 && nnz / m < 12)
        {
            return launch(csrmm_tile<2, 4, width>{});
        }
        return launch(csrmm_tile<8, 4, width>{});
    }

    enum class csrmm_pass
    {
        direct,
        split,
        finish
    };

    // Long chunks use one native wave. Shorter rows use logical subgroups
    // that divide both wave sizes. Use the same mapping to size the grid
    // and the device reduction without instantiating both wave sizes.
    template <typename Tile, csrmm_pass PASS>
    __host__ __device__ constexpr uint32_t csrmm_panel_threads(uint32_t wave_size)
    {
        constexpr uint32_t threads = Tile::groups * Tile::lanes;
        static_assert(threads > 0 && threads <= 32 && (threads & (threads - 1)) == 0);
        return PASS == csrmm_pass::split ? wave_size : threads;
    }

    template <uint32_t G, typename Launch>
    inline rocsparse_status csrmm_dispatch_interleaved(int32_t n, Launch launch)
    {
        switch((n - 1) / 8)
        {
        case 1:
            return launch(csrmm_interleaved<G, 2, true>{});
        case 2:
            return n == 24 ? launch(csrmm_interleaved<G, 3, true>{})
                           : launch(csrmm_interleaved<G, 3>{});
        case 3:
            return launch(csrmm_interleaved<G, 4>{});
        case 4:
            return launch(csrmm_interleaved<G, 5>{});
        case 5:
            return launch(csrmm_interleaved<G, 6>{});
        case 6:
            return launch(csrmm_interleaved<G, 7>{});
        default:
            return launch(csrmm_interleaved<G, 8>{});
        }
    }

    // G x L x W: reduce G nonzeros in parallel, with L lanes each producing
    // W consecutive columns, or every Lth column for interleaved tiles.
    template <typename C, typename Launch>
    inline rocsparse_status csrmm_dispatch_tuned(bool    column,
                                                 bool    column_C,
                                                 bool    accumulate,
                                                 int32_t m,
                                                 int32_t n,
                                                 int32_t k,
                                                 int32_t nnz,
                                                 int64_t peak,
                                                 Launch  launch)
    {
        const auto fallback = [&]() {
            if(column)
            {
                if(n <= 32 && !(n == 32 && m <= 4096))
                {
                    return launch(csrmm_tile<1, 8, 1, true>{});
                }
                // Shorter panels help when we also have to read FP32 C.
                // Keep the wider vector store for the beta-zero path.
                if(accumulate && !column_C && std::is_same_v<C, float> && m > 4096 && n % 8 != 0
                   && nnz <= 40LL * m)
                {
                    return launch(csrmm_tile<4, 2, 4, true>{});
                }
                if(m > 4096 && nnz <= 16LL * m && n % 8 != 0)
                {
                    return launch(csrmm_tile<4, 1, 8, true>{});
                }
                return n % 8 == 0 ? launch(csrmm_tile<8, 1, 8, true, true>{})
                                  : launch(csrmm_tile<8, 1, 8, true>{});
            }
            if(m <= 4096 || nnz > 128LL * m || peak > 1024)
            {
                return csrmm_dispatch_interleaved<4>(n, launch);
            }
            return nnz <= 16LL * m && peak > 0 && peak <= 128
                       ? csrmm_dispatch_interleaved<1>(n, launch)
                       : csrmm_dispatch_interleaved<2>(n, launch);
        };
        const int64_t output_size = int64_t(m) * n;
        const bool    short_rows  = nnz <= 16LL * m;
        const bool regular = peak > 0 && (peak <= 8 || (peak <= 16 && 8LL * nnz >= 7 * peak * m));
        if(column && !column_C && m > 4096)
        {
            // Spread row-major stores across columns. The generic kernel
            // wins on small grids, short rows and very thin tails.
            if(short_rows && n > 1 && n < 16)
            {
                return fallback();
            }
            if(n >= 16)
            {
                // For short rows a scattered FP32 store costs more than
                // the panel saves. Low precision halves that traffic.
                const bool dense_rows = nnz >= 64LL * m;
                if(8LL * k < m || (dense_rows && n >= 32 && (m <= 32768 || n % 8 == 1))
                   || (!dense_rows && (n < 40 || std::is_same_v<C, float>)))
                {
                    return fallback();
                }
                return n < 64 ? launch(csrmm_tile<4, 2, 4, true>{})
                              : launch(csrmm_tile<4, 2, 8, true>{});
            }
        }
        if(column)
        {
            if(m > 4096 && peak > 0 && 8LL * k >= m)
            {
                // A bound on the longest row lets us pack short rows into
                // a wave without serializing the occasional long row.
                if(regular)
                {
                    if(n >= 8)
                    {
                        return launch(csrmm_tile<1, 1, 8, true>{});
                    }
                    if(n >= 4)
                    {
                        return launch(csrmm_tile<1, 1, 4, true>{});
                    }
                }
                if(n >= 8 && peak <= 32 && nnz < 6LL * m && (n % 8 == 0 || n % 8 >= 4))
                {
                    return launch(csrmm_tile<2, 1, 8, true>{});
                }
                if(n >= 32 && !short_rows && (peak <= 1024 || nnz > 32LL * m))
                {
                    return peak > 256 || nnz > 64LL * m ? launch(csrmm_tile<8, 1, 8, true>{})
                                                        : launch(csrmm_tile<4, 1, 8, true>{});
                }
            }
            // Column-major B is strided across the panel. For large grids of
            // short rows use a narrower panel to limit strided reads.
            if(n < 4)
            {
                if(m <= 1024)
                {
                    return launch(csrmm_tile<32, 1, 1, true>{});
                }
                if(n == 1 || m <= 4096 || nnz > 32LL * m)
                {
                    return launch(csrmm_tile<8, 1, 1, true>{});
                }
            }
            else if(n < 32 && (m <= 2048 || !short_rows))
            {
                if(m <= 128 || (m <= 512 && !short_rows))
                {
                    return launch(csrmm_tile<32, 1, 4, true>{});
                }
                // Avoid rereading short rows for just one extra column or
                // for a large rectangular B with limited cache reuse.
                if(m >= 16384 && (k > 2LL * m || (nnz <= 48LL * m && (n % 4 == 1 || n <= 8))))
                {
                    return fallback();
                }
                return short_rows ? launch(csrmm_tile<4, 1, 4, true>{})
                                  : launch(csrmm_tile<8, 1, 4, true>{});
            }
            else if(n > 32 && n % 8 != 0)
            {
                if(!column_C && output_size > 32768 && (nnz < 128LL * m || m > 1024))
                {
                    return fallback();
                }
                // Fuse the tail when a second launch or another traversal
                // of a long row is costly. Aligned panels already launch once.
                if(output_size <= 65536 || nnz > 64LL * m)
                {
                    if(short_rows && output_size > 32768)
                    {
                        return launch(csrmm_tile<4, 1, 8, true>{});
                    }
                    return launch(csrmm_tile<8, 1, 8, true>{});
                }
                if(output_size <= 131072)
                {
                    return launch(csrmm_tile<4, 1, 8, true>{});
                }
            }
            return fallback();
        }

        // For column-major C, trade panel width for coalescing across rows.
        if(column_C && m >= 1024 && n >= 16)
        {
            if((m > 4096 && n >= 64) || (m > 2048 && regular))
            {
                return short_rows ? launch(csrmm_tile<1, 4, 8>{}) : launch(csrmm_tile<2, 4, 8>{});
            }
            if(n < 64 && n != 32)
            {
                // Striped lanes would scatter stores across eight columns.
                // Instead pack more rows per wave for contiguous C writes.
                if(m > 4096 && peak > 0 && peak <= 512)
                {
                    return nnz <= 128LL * m ? launch(csrmm_tile<1, 4, 8>{})
                                            : launch(csrmm_tile<4, 4, 8>{});
                }
                return fallback();
            }
        }

        // With a tight bound on the row length the intermediate widths
        // also benefit from sharing a wave across several complete rows.
        if(m > 4096 && peak > 0 && peak <= 8 && n >= 16 && n <= 64)
        {
            return n <= 32 ? launch(csrmm_tile<1, 4, 8>{}) : launch(csrmm_tile<1, 8, 8>{});
        }
        // Small grids need more independent waves, not more columns per wave.
        // For sparse rows, switch to a 32-column panel earlier to fill the lanes.
        const bool few_rows
            = m <= 128 || (m <= 512 && nnz > 32LL * m) || (m <= 1024 && peak >= 256);
        if(few_rows || (m <= 4096 && (n >= 64 || n == 32)))
        {
            if(n < 8)
            {
                return launch(csrmm_tile<32, 1, 1>{});
            }
            if(output_size <= (short_rows ? 65536 : 131072))
            {
                return n % 8 == 0 ? launch(csrmm_tile<32, 1, 8, false, true>{})
                                  : launch(csrmm_tile<32, 1, 8>{});
            }
            return n % 32 == 0 ? launch(csrmm_tile<8, 4, 8, false, true>{})
                               : launch(csrmm_tile<8, 4, 8>{});
        }

        // Narrow outputs: pack multiple independent rows into each wave.
        if(n == 1)
        {
            return m <= 1024 ? launch(csrmm_tile<32, 1, 1>{}) : launch(csrmm_tile<8, 1, 1>{});
        }
        if(n < 4)
        {
            return launch(csrmm_tile<4, 2, 2>{});
        }
        if(n <= 8)
        {
            return launch(csrmm_tile<4, 2, 4>{});
        }
        if(n <= 16)
        {
            if(n == 16 && nnz <= 32LL * m && m <= 65536)
            {
                return fallback();
            }
            return launch(csrmm_tile<4, 2, 8>{});
        }
        // A nearly full final vector amortizes the extra reduction lanes.
        if(m > 4096 && n < 32 && n % 8 >= 6 && nnz > 32LL * m && nnz <= 128LL * m)
        {
            return launch(csrmm_tile<4, 4, 8>{});
        }
        if(n < 64 && (n % 8 != 0 || n == 24))
        {
            // Use more reduction lanes on small grids of long rows.
            const bool use_tile = (m <= 2048 || (m <= 4096 && n < 32)) && nnz >= 96LL * m;
            return use_tile ? launch(csrmm_tile<8, 4, 8>{}) : fallback();
        }
        if(n == 32)
        {
            return launch(csrmm_tile<4, 4, 8>{});
        }
        if(n <= 64)
        {
            return short_rows ? launch(csrmm_tile<2, 8, 8>{}) : launch(csrmm_tile<4, 8, 8>{});
        }
        // On wide outputs, trade reduction parallelism for reuse of CSR
        // offsets and values. A very short row needs no cross-lane reduction.
        // Use a 64-column tile if a single wide panel would be underfilled,
        // or if the last 256-column panel would be at most a quarter full.
        if(nnz <= 32LL * m && (n <= 192 || (n - 1) % 256 < 64))
        {
            return launch(csrmm_tile<1, 8, 8>{});
        }
        if(short_rows)
        {
            return launch(csrmm_tile<1, 32, 8>{});
        }
        if(nnz <= 32LL * m)
        {
            return launch(csrmm_tile<2, 16, 8>{});
        }
        return launch(csrmm_tile<2, 8, 8>{});
    }

    // FP32 output with contiguous B and C. Assign the short rows fewer
    // groups because the split pass can update long rows independently.
    template <typename Launch>
    inline rocsparse_status csrmm_dispatch_atomic(int32_t m, int32_t n, int32_t nnz, Launch launch)
    {
        // A chunk wave can share each nonzero across more columns on
        // denser inputs. Keep enough waves for small output grids.
        if(nnz >= 40LL * m)
        {
            if(n >= 4 && n < 16)
            {
                return launch(csrmm_tile<16, 2, 4>{}, csrmm_tile<4, 4, 4>{});
            }
            if(n >= 128 && m > 4096)
            {
                return launch(csrmm_tile<4, 8, 8>{}, csrmm_tile<2, 8, 8>{});
            }
        }
        const bool dense = nnz >= 128LL * m;
        if(n == 1 || (dense && n < 4))
        {
            return launch(csrmm_tile<32, 1, 1>{}, csrmm_tile<8, 1, 1>{});
        }
        if(n <= 4)
        {
            return launch(csrmm_tile<32, 1, 2>{}, csrmm_tile<4, 2, 2>{});
        }
        if(n < 8)
        {
            return launch(csrmm_tile<32, 1, 4>{}, csrmm_tile<2, 2, 4>{});
        }
        if(n < 16)
        {
            return launch(csrmm_tile<32, 1, 4>{}, csrmm_tile<2, 4, 4>{});
        }
        if(dense)
        {
            return n < 64 ? launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<8, 4, 8>{})
                          : launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<4, 8, 8>{});
        }
        if(n <= 32)
        {
            return launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<4, 4, 8>{});
        }
        return n <= 64 ? launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<2, 8, 8>{})
                       : launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<2, 16, 8>{});
    }

    template <typename Launch>
    inline rocsparse_status csrmm_dispatch_split_tuned(bool    column_B,
                                                       bool    column_C,
                                                       int32_t m,
                                                       int32_t n,
                                                       int32_t nnz,
                                                       int64_t peak,
                                                       Launch  launch)
    {
        if(column_B)
        {
            // For sparse rows and row-major C, coalesce the final
            // writes across four vectors instead of one.
            if(!column_C && m > 4096 && n >= 8 && nnz < 16LL * m)
            {
                return n < 32 ? launch(csrmm_tile<32, 1, 4, true>{}, csrmm_tile<2, 4, 4, true>{})
                              : launch(csrmm_tile<32, 1, 4, true>{}, csrmm_tile<4, 4, 4, true>{});
            }
            // Most rows on the finishing pass are short. In very
            // sparse graphs, pack sixteen rows into a single wave.
            if(nnz < 4LL * m)
            {
                return n < 4 ? launch(csrmm_tile<32, 1, 1, true>{}, csrmm_tile<2, 1, 1, true>{})
                             : launch(csrmm_tile<32, 1, 4, true>{}, csrmm_tile<2, 1, 4, true>{});
            }
            return n < 4 ? launch(csrmm_tile<32, 1, 1, true>{}, csrmm_tile<8, 1, 1, true>{})
                         : launch(csrmm_tile<32, 1, 4, true>{}, csrmm_tile<8, 1, 4, true>{});
        }
        // The second pass visits every row, even on a graph where a few
        // very long rows prompted splitting. Limit idle columns on narrow
        // outputs, and give short rows fewer reduction groups on wide ones.
        if(n == 1)
        {
            return launch(csrmm_tile<32, 1, 1>{}, csrmm_tile<8, 1, 1>{});
        }
        if(n < 4)
        {
            return launch(csrmm_tile<32, 1, 2>{}, csrmm_tile<4, 2, 2>{});
        }
        if(n < 8)
        {
            return launch(csrmm_tile<32, 1, 4>{}, csrmm_tile<4, 2, 4>{});
        }
        if(n < 16)
        {
            return launch(csrmm_tile<32, 1, 8>{}, csrmm_tile<4, 2, 8>{});
        }
        if(nnz <= 40LL * m && nnz >= 2LL * m)
        {
            if(n <= 32)
            {
                return launch(csrmm_tile<16, 2, 8>{}, csrmm_tile<4, 4, 8>{});
            }
            // A single row with over 1/16 of the entries can dominate
            // the final sum. Use a whole wave to reduce its partials.
            if(peak > nnz / 16)
            {
                return launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<4, 8, 8>{});
            }
            if(n <= 64)
            {
                return launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<2, 8, 8>{});
            }
            return launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<2, 16, 8>{});
        }
        if(n <= 128)
        {
            return launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<8, 4, 8>{});
        }
        return launch(csrmm_tile<8, 4, 8>{}, csrmm_tile<4, 8, 8>{});
    }
}
