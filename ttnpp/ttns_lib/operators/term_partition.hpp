/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

#ifndef PYTTN_TTNS_LIB_OPERATORS_TERM_PARTITION_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_TERM_PARTITION_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace ttns
{

    /**
     * One group of a sparse_section's sub-terms that share a contraction
     * pattern, i.e. the same sorted, identity-pruned list of modes.
     *
     * For an spf-side group (sparse_section::pattern_groups()) a "sub-term" is
     * one entry `spf_indexing()[i]` of one term `ind`; `modes` is that entry's
     * list of child indices (already ascending - operator_contraction_info
     * builds it that way), `members` records every `(ind, i)` pair sharing this
     * mode list, and `operand_index` records, for each member and each mode (in
     * the same order as `modes`), the child's operator index (`cri`) that
     * member contracts against that mode - `operand_index[m * modes.size() +
     * k]` is the `cri` member `m` uses at `modes[k]`, i.e. it is exactly the
     * second component of `spf_indexing()[i][k]`.
     *
     * For an mf-side group (sparse_section::mf_pattern_groups()) a "sub-term"
     * is one entry `mf_indexing()[it]` of one term `ind`; the group key is the
     * PAIR (sibling pattern, parent_index), so two sub-terms with the same
     * sibling modes but different `parent_index` land in different groups -
     * `parent_index` carries that second key component and is otherwise unused
     * (left at its default 0) for spf-side groups. `modes` is the ascending
     * list of sibling child indices and `operand_index` the matching `cri` of
     * each sibling, i.e. the second component of `mf_indexing()[it].sibling_index(k)`.
     *
     * The empty pattern (every mode of a sub-term collapsed to the identity, so
     * `modes` would be empty) is never grouped here - those sub-terms are
     * identity members, listed separately (sparse_section::identity_spf_members()
     * / identity_mf_members()) so that nothing evaluated today is lost from the
     * index, only re-homed.
     */
    struct pattern_group
    {
        using size_type = std::size_t;

        std::vector<size_type> modes;
        std::vector<std::array<size_type, 2>> members; // {ind, i} (spf) or {ind, it} (mf)
        std::vector<size_type> operand_index;           // members.size() * modes.size(), row major
        size_type parent_index = 0;                     // meaningful only for mf_pattern_groups()

        size_type nmembers() const { return members.size(); }
        size_type nmodes() const { return modes.size(); }

        /// The cri (child term index) member `m` uses at mode position `k`
        /// within this group's `modes` list.
        size_type operand(size_type m, size_type k) const
        {
            return operand_index[m * modes.size() + k];
        }
    };

    /// One contiguous batch-dispatch unit: the member range `[begin, end)` of
    /// one pattern group. `group` indexes `pattern_groups()` (or
    /// `mf_pattern_groups()`) for `0 <= group < groups.size()`; a `group`
    /// equal to `groups.size()` (one past the last real group) instead
    /// indexes the identity-member list that was partitioned alongside them
    /// (`identity_spf_members()` / `identity_mf_members()`), so identity
    /// sub-terms - which are never contracted, only copied - still surface as
    /// their own chunk(s) for the Krylov/spf loops to dispatch on.
    struct term_chunk
    {
        using size_type = std::size_t;
        size_type group;
        size_type begin;
        size_type end;

        size_type size() const { return end - begin; }
    };

    /// A full covering of a set of pattern groups (plus a trailing identity
    /// block) into batch dispatch chunks, produced by
    /// sparse_section::partition()/mf_partition(). Deliberately NOT cached on
    /// the section - it depends on the runtime batch size, so it is cheap to
    /// recompute (an O(members) pass with no allocation beyond the result)
    /// rather than kept in sync with one.
    struct term_partition
    {
        std::vector<term_chunk> chunks;
    };

    /// Per (local) sparse term `ind`: the union of parent-side mf indices it
    /// feeds and the union of child `{mode, cri}` operands it consumes - the
    /// bipartite term/operand edge set a future multi-device partitioner cuts.
    /// See sparse_section::term_incidence().
    struct term_incidence_entry
    {
        using size_type = std::size_t;
        std::vector<size_type> parent_indices;                // union over it of mf_indexing()[it].parent_index()
        std::vector<std::array<size_type, 2>> child_operands; // union over i of spf_indexing()[i]
    };

    namespace detail
    {
        /// Append batch_size(-or-smaller) chunks covering [0, nmembers) of
        /// group `group_id` to `out`. batch_size == 0 means "one chunk".
        inline void append_chunks(std::size_t group_id, std::size_t nmembers, std::size_t batch_size, std::vector<term_chunk> &out)
        {
            if (nmembers == 0)
            {
                return;
            }
            std::size_t bs = (batch_size == 0) ? nmembers : batch_size;
            for (std::size_t b = 0; b < nmembers; b += bs)
            {
                std::size_t e = std::min(nmembers, b + bs);
                out.push_back(term_chunk{group_id, b, e});
            }
        }
    } // namespace detail

    /**
     * Partition `groups` (each split independently into chunks of at most
     * `batch_size` members) plus a trailing block of `identity_count`
     * ungrouped members (chunked the same way, as pseudo-group
     * `groups.size()`) into batch dispatch chunks.
     *
     * Cheap and uncached by design (see term_partition); chunk count is
     * exactly sum(ceil(|group| / batch_size)) over the real groups plus
     * ceil(identity_count / batch_size).
     */
    inline term_partition partition_groups(const std::vector<pattern_group> &groups, std::size_t identity_count, std::size_t batch_size)
    {
        term_partition result;
        result.chunks.reserve(groups.size() + 1);
        for (std::size_t g = 0; g < groups.size(); ++g)
        {
            detail::append_chunks(g, groups[g].nmembers(), batch_size, result.chunks);
        }
        detail::append_chunks(groups.size(), identity_count, batch_size, result.chunks);
        return result;
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_TERM_PARTITION_HPP_
