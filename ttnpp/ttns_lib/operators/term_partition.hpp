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
    //sparse sections tensor application patterns
    struct pattern_group
    {
        using size_type = std::size_t;

        std::vector<size_type> modes;
        std::vector<std::array<size_type, 2>> members;  // {ind, i} (spf) or {ind, it} (mf)
        std::vector<size_type> term_index;              // members.size() * modes.size(), row major
        size_type parent_index = 0;                     // meaningful only for mf_pattern_groups()

        size_type nmembers() const { return members.size(); }
        size_type nmodes() const { return modes.size(); }

        size_type term(size_type m, size_type k) const{return term_index[m * modes.size() + k];}
    };

    /// A batch dispatch unit
    struct term_chunk
    {
        using size_type = std::size_t;
        size_type group;
        size_type begin;
        size_type end;

        size_type size() const { return end - begin; }
    };

    /// The terms partitioned into separate chunks that can be applied
    struct term_partition
    {
        std::vector<term_chunk> chunks;
    };

    struct term_incidence_entry
    {
        using size_type = std::size_t;
        std::vector<size_type> parent_indices;                // union over it of mf_indexing()[it].parent_index()
        std::vector<std::array<size_type, 2>> child_terms;  // union over i of spf_indexing()[i]
    };

    namespace detail
    {
        inline void append_chunks(std::size_t group_id, std::size_t nmembers, std::size_t batch_size, std::vector<term_chunk> &out)
        {
            if (nmembers == 0){return;}
            std::size_t bs = (batch_size == 0) ? nmembers : batch_size;
            for (std::size_t b = 0; b < nmembers; b += bs)
            {
                std::size_t e = std::min(nmembers, b + bs);
                out.push_back(term_chunk{group_id, b, e});
            }
        }
    } // namespace detail


    //partition groups into batched units
    inline term_partition partition_groups(const std::vector<pattern_group> &groups, std::size_t identity_count, std::size_t batch_size)
    {
        term_partition result;
        result.chunks.reserve(groups.size() + 1);
        for (std::size_t g = 0; g < groups.size(); ++g){detail::append_chunks(g, groups[g].nmembers(), batch_size, result.chunks);}
        detail::append_chunks(groups.size(), identity_count, batch_size, result.chunks);
        return result;
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_TERM_PARTITION_HPP_
