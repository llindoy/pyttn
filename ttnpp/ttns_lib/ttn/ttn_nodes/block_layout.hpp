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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODES_BLOCK_LAYOUT_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODES_BLOCK_LAYOUT_HPP_

#include <common/exception_handling.hpp>
#include <cstddef>
#include <limits>
#include <vector>

namespace ttns
{
    // One block of a flat vector.
    struct block_desc
    {
        using size_type = std::size_t;

        size_type key = 0;                    // what the block holds; its index in the layout (the set id of a multiset node)
        size_type offset = 0;
        size_type size = 0;
        std::vector<size_type> shape;         // the shape the block is stored at, which is what kernels and views see
        std::vector<size_type> logical_shape; // the part of it that is not zero padding; empty when that is all of it
    };

    // How the blocks of a node (or of a set of bond matrices) are laid out in one flat vector.
    struct block_layout
    {
        using size_type = std::size_t;
        using block_type = block_desc;

        std::vector<block_type> blocks;       // indexed by key
        std::vector<size_type> storage_order; // the keys in increasing offset; empty when that is key order
        size_type total_size = 0;
        size_type generation = 0;             // changed by the owner of the layout whenever the layout changes

        size_type nblocks() const { return blocks.size(); }

        // the blocks are indexed by key and, taken in storage order, tile [0, total_size) with no gap and no overlap
        void validate() const
        {
            ASSERT(storage_order.empty() || storage_order.size() == blocks.size(), "A block layout storage order must name every block.");
            size_type expected_offset = 0;
            for (size_type pos = 0; pos < blocks.size(); ++pos)
            {
                const size_type id = storage_order.empty() ? pos : storage_order[pos];
                ASSERT(id < blocks.size() && blocks[id].key == id, "A block layout must be indexed by block key.");
                const auto &b = blocks[id];
                ASSERT(b.offset == expected_offset, "A block layout must have contiguous non-overlapping offsets.");
                ASSERT(expected_offset <= std::numeric_limits<size_type>::max() - b.size, "A block layout has overflowing offsets.");
                if (b.shape.size() == 2)
                {
                    ASSERT(b.shape[0] == 0 || b.shape[1] <= std::numeric_limits<size_type>::max() / b.shape[0], "A block layout has overflowing block dimensions.");
                    ASSERT(b.size == b.shape[0] * b.shape[1], "A block layout block size does not match its shape.");
                }
                for (size_type d = 0; d < b.logical_shape.size(); ++d)
                {
                    ASSERT(b.logical_shape.size() == b.shape.size() && b.logical_shape[d] <= b.shape[d], "A block layout block has a logical shape that does not fit its shape.");
                }
                expected_offset += b.size;
            }
            ASSERT(total_size == expected_offset, "A block layout total size does not match its blocks.");
        }

        const block_type &operator[](size_type key) const
        {
            ASSERT(key < blocks.size(), "A block layout key is out of bounds.");
            return blocks[key];
        }
    };
}

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_BLOCK_LAYOUT_HPP_
