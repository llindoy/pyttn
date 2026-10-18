/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

#ifndef PYTTN_TTNS_LIB_CORE_BLOCK_PAIR_DRIVER_HPP_
#define PYTTN_TTNS_LIB_CORE_BLOCK_PAIR_DRIVER_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include <linalg/linalg_forward_decl.hpp>
#include <common/work_dispatcher.hpp>

namespace ttns
{
    // Index lists of the block-pair drivers, kept so that repeated calls reuse their capacity.  Calls sharing one must not overlap.
    struct block_pair_scratch
    {
        std::vector<std::array<size_t, 2>> pairs, items, assign;
        std::vector<size_t> row_begin, row_id, item_offset, row_work, row_s1, row_s2, nw, base, task_begin;
    };

    // The block pairs (row, ci) of a blocked contraction for which keep(row, col) holds, in row-major order.  col is the input block
    // the ci-th contraction of output block row reads.
    template <typename cinf_type, typename Keep>
    inline void build_block_pairs(const cinf_type &cinf, size_t nrows, Keep &&keep, std::vector<std::array<size_t, 2>> &pairs)
    {
        pairs.clear();
        for (size_t row = 0; row < nrows; ++row)
        {
            for (size_t ci = 0; ci < cinf[row].size(); ++ci)
            {
                if (keep(row, cinf[row][ci].col())){pairs.push_back({{row, ci}});}
            }
        }
    }

    // Evaluate block pairs that each write an output of their own.  setup(row, ci, ti) runs once per pair, then
    // item(row, ci, ind, ti) once for every term ind in [range(row, ci)[0], range(row, ci)[1]).  items is scratch for the term list.
    template <typename backend, typename Range, typename Setup, typename Item>
    inline void run_block_pairs(const std::vector<std::array<size_t, 2>> &pairs, std::vector<std::array<size_t, 2>> &items, size_t nworkers,
                                Range &&range, Setup &&setup, Item &&item)
    {
        using size_type = typename linalg::traits<backend>::size_type;
        const size_type npairs = pairs.size();
        if (npairs == 0){return;}

        items.clear();
        for (size_type p = 0; p < npairs; ++p)
        {
            const auto r = range(pairs[p][0], pairs[p][1]);
            for (size_type ind = r[0]; ind < r[1]; ++ind){items.push_back({{static_cast<size_t>(p), static_cast<size_t>(ind)}});}
        }

        dispatch_work_items<backend>(npairs, size_type(nworkers), 0, [&](size_type p, size_type ti){setup(pairs[p][0], pairs[p][1], ti);});

        const size_type chunk = items.empty() ? size_type(1) : std::max<size_type>(size_type(1), size_type(items.size()) / npairs);
        dispatch_work_items<backend>(size_type(items.size()), size_type(nworkers), 0, chunk, [&](size_type k, size_type ti)
        {
            const auto &pair = pairs[items[k][0]];
            item(pair[0], pair[1], items[k][1], ti);
        });
    }

    // Evaluate block pairs that accumulate into the output block of their row.  The pairs must be grouped by row, as
    // build_block_pairs leaves them in scratch.pairs.  ops gives
    //   block_items(row, ci), block_shape(row, ci)        the term count of a pair and the shape of its result
    //   reset_scratch(slot, s1, s2), reset_slot(...)      prepare the scratch, or the result slot, of a task
    //   output(row), slot_result(slot)                    what a task accumulates into
    //   block_step(row, ci, slot, acc)                    the dense part of a pair
    //   apply_item(row, ci, k, slot, acc)                 term k of a pair
    //   reduce(row, slot)                                 add a result slot to the output of its row
    template <typename backend, typename ops_type>
    inline void run_block_pairs_accumulate(block_pair_scratch &scratch, size_t nworkers, ops_type &ops)
    {
        using size_type = typename linalg::traits<backend>::size_type;
        const auto &blocks = scratch.pairs;
        auto &row_begin = scratch.row_begin, &row_id = scratch.row_id, &item_offset = scratch.item_offset, &row_work = scratch.row_work;
        auto &row_s1 = scratch.row_s1, &row_s2 = scratch.row_s2, &nw = scratch.nw, &base = scratch.base, &task_begin = scratch.task_begin;
        auto &assign = scratch.assign; // (row index, stride offset j)

        const size_t nblocks = blocks.size();
        if (nblocks == 0)
        {
            return;
        }
        nworkers = std::max<size_t>(size_t(1), nworkers);

        // 1. group the block list by output row.  The list is built row-major by every call site, so each row owns one contiguous stretch.
        row_begin.clear();
        row_id.clear();
        for (size_t b = 0; b < nblocks; ++b)
        {
            if (b == 0 || blocks[b][0] != blocks[b - 1][0])
            {
                row_begin.push_back(b);
                row_id.push_back(blocks[b][0]);
            }
        }
        row_begin.push_back(nblocks);
        const size_t nrows = row_id.size();

        // 2. per row: the item count of each of its blocks (as offsets into
        //    the row's concatenated item list), the row's total item count,
        //    and the accumulator shape
        item_offset.assign(nblocks, 0);
        row_work.assign(nrows, 0);
        row_s1.assign(nrows, 0);
        row_s2.assign(nrows, 0);
        for (size_t r = 0; r < nrows; ++r)
        {
            size_t off = 0, s1 = 0, s2 = 0;
            for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
            {
                item_offset[b] = off;
                off += ops.block_items(blocks[b][0], blocks[b][1]);
                const auto s = ops.block_shape(blocks[b][0], blocks[b][1]);
                s1 = std::max(s1, s[0]);
                s2 = std::max(s2, s[1]);
            }
            row_work[r] = off;
            row_s1[r] = s1;
            row_s2[r] = s2;
        }

        // 3. hand the worker budget out over the rows, then build the task list.  Task t always owns accumulator slot t.
        nw.assign(nrows, 1);
        base.assign(nrows, 0);
        assign.clear();
        size_t ntasks = 0;

        if (nworkers >= nrows)
        {
            // Greedily give each spare worker to whichever row currently has
            // the most items per worker, so the busiest rows split furthest.
            for (size_t e = nrows; e < nworkers; ++e)
            {
                size_t best = 0;
                for (size_t r = 1; r < nrows; ++r)
                {
                    if (row_work[r] * nw[best] > row_work[best] * nw[r])
                    {
                        best = r;
                    }
                }
                if (row_work[best] <= nw[best])
                {
                    break; // no row has an item left to split off
                }
                ++nw[best];
            }

            size_t slot = 0;
            for (size_t r = 0; r < nrows; ++r)
            {
                base[r] = slot;
                slot += nw[r];
            }
            ntasks = slot;
            task_begin.resize(ntasks + 1);
            assign.reserve(ntasks);
            for (size_t r = 0; r < nrows; ++r)
            {
                for (size_t j = 0; j < nw[r]; ++j)
                {
                    task_begin[base[r] + j] = assign.size();
                    assign.push_back({{r, j}});
                }
            }
            task_begin[ntasks] = assign.size();
        }
        else
        {
            // Fewer workers than rows: one slot per worker
            ntasks = nworkers;
            task_begin.resize(ntasks + 1);
            assign.reserve(nrows);
            for (size_t t = 0; t < ntasks; ++t)
            {
                task_begin[t] = assign.size();
                for (size_t r = t; r < nrows; r += ntasks)
                {
                    base[r] = t;
                    nw[r] = 1;
                    assign.push_back({{r, size_t(0)}});
                }
            }
            task_begin[ntasks] = assign.size();
        }

        // 4. Dispatch.  One task per slot, so a chunk hint of one is exactly right.  The caller has zeroed the outputs.
        dispatch_work_items<backend>(static_cast<size_type>(ntasks), static_cast<size_type>(nworkers), size_type(0), size_type(1), [&](size_type t, size_type)
                                     {
            const size_t slot = t;
            for (size_t a = task_begin[t]; a < task_begin[t + 1]; ++a)
            {
                const size_t r = assign[a][0];
                const size_t j = assign[a][1];

                if (nw[r] == 1)
                {
                    // this task is the only writer of the row: every item accumulates straight into the output
                    auto out = ops.output(row_id[r]);
                    ops.reset_scratch(slot, row_s1[r], row_s2[r]);
                    for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
                    {
                        ops.block_step(blocks[b][0], blocks[b][1], slot, out);
                        const size_t nitems = (b + 1 < row_begin[r + 1] ? item_offset[b + 1] : row_work[r]) - item_offset[b];
                        for (size_t k = 0; k < nitems; ++k)
                        {
                            ops.apply_item(blocks[b][0], blocks[b][1], k, slot, out);
                        }
                    }
                    continue;
                }

                // a row split over several tasks: each accumulates in its own slot, summed into the output in step 5
                ops.reset_slot(slot, row_s1[r], row_s2[r]);
                auto acc = ops.slot_result(slot);

                // the dense-section pass of every block of this row is done once, by the row's first task, into its slot.
                if (j == 0)
                {
                    for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
                    {
                        ops.block_step(blocks[b][0], blocks[b][1], slot, acc);
                    }
                }

                size_t b = row_begin[r];
                for (size_t k = j; k < row_work[r]; k += nw[r])
                {
                    while (b + 1 < row_begin[r + 1] && item_offset[b + 1] <= k)
                    {
                        ++b;
                    }
                    ops.apply_item(blocks[b][0], blocks[b][1], k - item_offset[b], slot, acc);
                }
            } });

        // 5. reduce the rows that were split across several tasks.
        for (size_t r = 0; r < nrows; ++r)
        {
            if (nw[r] > 1)
            {
                for (size_t j = 0; j < nw[r]; ++j)
                {
                    ops.reduce(row_id[r], base[r] + j);
                }
            }
        }
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_BLOCK_PAIR_DRIVER_HPP_
