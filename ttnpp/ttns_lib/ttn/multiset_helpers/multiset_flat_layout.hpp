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

#ifndef PYTTN_TTNS_LIB_TTN_MULTISET_FLAT_LAYOUT_HPP_
#define PYTTN_TTNS_LIB_TTN_MULTISET_FLAT_LAYOUT_HPP_

#include <common/exception_handling.hpp>
#include <cstddef>
#include <limits>
#include <vector>

namespace ttns
{
    // One set's block of a flat multiset vector.
    struct multiset_flat_set_block
    {
        using size_type = std::size_t;

        size_type global_set_id = 0;
        size_type offset = 0;
        size_type size = 0;
        std::vector<size_type> shape;         // the shape the block is stored at, which is what kernels and views see
        std::vector<size_type> logical_shape; // the part of it that is not zero padding; empty when that is all of it
    };

    // How the sets of a multiset node (or of a set of bond matrices) are laid out in one flat vector.
    struct multiset_flat_layout
    {
        using size_type = std::size_t;
        using block_type = multiset_flat_set_block;

        std::vector<block_type> blocks;       // indexed by set id
        std::vector<size_type> storage_order; // the set ids in increasing offset; empty when that is set order
        size_type total_size = 0;
        size_type generation = 0;             // changed by the owner of the layout whenever the layout changes

        size_type nset() const { return blocks.size(); }

        // the blocks are indexed by set id and, taken in storage order, tile [0, total_size) with no gap and no overlap
        void validate() const
        {
            ASSERT(storage_order.empty() || storage_order.size() == blocks.size(), "A multiset flat layout storage order must name every set.");
            size_type expected_offset = 0;
            for (size_type pos = 0; pos < blocks.size(); ++pos)
            {
                const size_type id = storage_order.empty() ? pos : storage_order[pos];
                ASSERT(id < blocks.size() && blocks[id].global_set_id == id, "A multiset flat layout must be indexed by global set id.");
                const auto &b = blocks[id];
                ASSERT(b.offset == expected_offset, "A multiset flat layout must have contiguous non-overlapping offsets.");
                ASSERT(expected_offset <= std::numeric_limits<size_type>::max() - b.size, "A multiset flat layout has overflowing offsets.");
                if (b.shape.size() == 2)
                {
                    ASSERT(b.shape[0] == 0 || b.shape[1] <= std::numeric_limits<size_type>::max() / b.shape[0], "A multiset flat layout has overflowing block dimensions.");
                    ASSERT(b.size == b.shape[0] * b.shape[1], "A multiset flat layout block size does not match its shape.");
                }
                for (size_type d = 0; d < b.logical_shape.size(); ++d)
                {
                    ASSERT(b.logical_shape.size() == b.shape.size() && b.logical_shape[d] <= b.shape[d], "A multiset flat layout block has a logical shape that does not fit its shape.");
                }
                expected_offset += b.size;
            }
            ASSERT(total_size == expected_offset, "A multiset flat layout total size does not match its blocks.");
        }

        const block_type &operator[](size_type global_set_id) const
        {
            ASSERT(global_set_id < blocks.size(), "A multiset flat layout set id is out of bounds.");
            return blocks[global_set_id];
        }
    };
}

#endif // PYTTN_TTNS_LIB_TTN_MULTISET_FLAT_LAYOUT_HPP_
