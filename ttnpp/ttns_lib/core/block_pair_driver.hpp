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
#include <numeric>
#include <vector>

#include <linalg/linalg_forward_decl.hpp>
#include <common/work_dispatcher.hpp>

namespace ttns
{
    // Index lists of the block-pair drivers, kept so that repeated calls reuse their capacity.  Calls sharing one must not overlap.
    struct block_pair_scratch
    {
        std::vector<std::array<size_t, 2>> pairs, items;
        std::vector<std::array<size_t, 3>> units;
        std::vector<size_t> row_begin, row_id, item_offset, row_work, row_s1, row_s2, nw, base, owner, slot_begin, order;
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
    //   reset_scratch(slot, s1, s2), reset_slot(...)      prepare the scratch, or the result, of a slot
    //   output(row), slot_result(slot)                    what a slot accumulates into
    //   block_step(row, ci, slot, acc)                    the dense part of a pair
    //   apply_item(row, ci, k, slot, acc)                 term k of a pair
    // The work items are the dense part of each pair and the terms of each pair, in row-major order.  A row split over several
    // slots is accumulated in their results and summed into its output in slot order, so the order of the sums does not depend
    // on which thread ran which slot.
    template <typename backend, typename ops_type>
    inline void run_block_pairs_accumulate(block_pair_scratch &scratch, size_t nworkers, ops_type &ops)
    {
        const auto &blocks = scratch.pairs;
        auto &row_begin = scratch.row_begin, &row_id = scratch.row_id, &item_offset = scratch.item_offset, &row_work = scratch.row_work;
        auto &row_s1 = scratch.row_s1, &row_s2 = scratch.row_s2, &nw = scratch.nw, &base = scratch.base;
        auto &units = scratch.units; // (row index, block, term or npos)
        auto &owner = scratch.owner, &slot_begin = scratch.slot_begin, &order = scratch.order;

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

        // 3. hand the worker budget out over the rows.  A row r owns slots [base[r], base[r] + nw[r]).
        nw.assign(nrows, 1);
        base.assign(nrows, 0);
        size_t nslots = 0;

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
            for (size_t r = 0; r < nrows; ++r)
            {
                base[r] = nslots;
                nslots += nw[r];
            }
        }
        else
        {
            // Fewer workers than rows: the rows go round robin over one slot per worker
            nslots = nworkers;
            for (size_t r = 0; r < nrows; ++r){base[r] = r % nslots;}
        }

        // one slot: the rows in order, each accumulated straight into its output, the dense part of each block before its terms
        if (nslots == 1)
        {
            for (size_t r = 0; r < nrows; ++r)
            {
                ops.reset_scratch(0, row_s1[r], row_s2[r]);
                auto out = ops.output(row_id[r]);
                for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
                {
                    ops.block_step(blocks[b][0], blocks[b][1], 0, out);
                    const size_t end = (b + 1 < row_begin[r + 1] ? item_offset[b + 1] : row_work[r]);
                    for (size_t k = item_offset[b]; k < end; ++k){ops.apply_item(blocks[b][0], blocks[b][1], k - item_offset[b], 0, out);}
                }
            }
            return;
        }

        // 4. the work items and their slots.  A row on one slot interleaves the dense part of each block with its terms; a split
        //    row's first slot takes the dense parts of all of its blocks, then its terms go round robin over its slots.
        const size_t npos = size_t(-1);
        units.clear();
        owner.clear();
        for (size_t r = 0; r < nrows; ++r)
        {
            if (nw[r] > 1)
            {
                for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b){units.push_back({{r, b, npos}}); owner.push_back(base[r]);}
            }
            size_t k = 0;
            for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
            {
                if (nw[r] == 1){units.push_back({{r, b, npos}}); owner.push_back(base[r]);}
                const size_t end = (b + 1 < row_begin[r + 1] ? item_offset[b + 1] : row_work[r]);
                for (; k < end; ++k){units.push_back({{r, b, k - item_offset[b]}}); owner.push_back(base[r] + k % nw[r]);}
            }
        }

        // 5. the units of each slot in ascending order: those of slot s are units[order[slot_begin[s] .. slot_begin[s + 1])]
        slot_begin.assign(nslots + 1, 0);
        for (size_t o : owner){++slot_begin[o + 1];}
        std::partial_sum(slot_begin.begin(), slot_begin.end(), slot_begin.begin());
        order.resize(owner.size());
        for (size_t i = 0; i < owner.size(); ++i){order[slot_begin[owner[i]]++] = i;}
        for (size_t s = nslots; s > 0; --s){slot_begin[s] = slot_begin[s - 1];}
        slot_begin[0] = 0;

        // 6. run the slots: each prepares its scratch, or its result, as it starts a row.  The caller has zeroed the outputs.
        backend::parallel_slots(nslots, nworkers, [&](size_t slot)
        {
            for (size_t k = slot_begin[slot]; k < slot_begin[slot + 1];)
            {
                const size_t r = units[order[k]][0];
                if (nw[r] == 1){ops.reset_scratch(slot, row_s1[r], row_s2[r]);}
                else {ops.reset_slot(slot, row_s1[r], row_s2[r]);}
                auto acc = nw[r] == 1 ? ops.output(row_id[r]) : ops.slot_result(slot);
                for (; k < slot_begin[slot + 1] && units[order[k]][0] == r; ++k)
                {
                    const auto &u = units[order[k]];
                    if (u[2] == npos){ops.block_step(blocks[u[1]][0], blocks[u[1]][1], slot, acc);}
                    else {ops.apply_item(blocks[u[1]][0], blocks[u[1]][1], u[2], slot, acc);}
                }
            }
        });

        // 7. sum the rows split over several slots
        for (size_t r = 0; r < nrows; ++r)
        {
            if (nw[r] > 1)
            {
                auto out = ops.output(row_id[r]);
                reduce_slots(nw[r], [&](size_t j){return ops.slot_result(base[r] + j);}, out);
            }
        }
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_BLOCK_PAIR_DRIVER_HPP_
