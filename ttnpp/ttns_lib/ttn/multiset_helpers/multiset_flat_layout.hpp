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
    // A stable description of one set block in a flat multiset vector.
    struct multiset_flat_set_block
    {
        using size_type = std::size_t;

        size_type global_set_id = 0;
        size_type offset = 0;
        size_type size = 0;
        std::vector<size_type> shape;
    };

    struct multiset_flat_layout
    {
        using size_type = std::size_t;
        using block_type = multiset_flat_set_block;

        std::vector<block_type> blocks;
        size_type total_size = 0;

        size_type nset() const { return blocks.size(); }

        void validate() const
        {
            size_type expected_offset = 0;
            for (size_type id = 0; id < blocks.size(); ++id)
            {
                ASSERT(blocks[id].global_set_id == id,
                       "A multiset flat layout must be ordered by global set id.");
                ASSERT(blocks[id].offset == expected_offset,
                       "A multiset flat layout must have contiguous non-overlapping offsets.");
                ASSERT(expected_offset <= std::numeric_limits<size_type>::max() - blocks[id].size,
                       "A multiset flat layout has overflowing offsets.");
                if (blocks[id].shape.size() == 2)
                {
                    ASSERT(blocks[id].shape[0] == 0 ||
                               blocks[id].shape[1] <= std::numeric_limits<size_type>::max() / blocks[id].shape[0],
                           "A multiset flat layout has overflowing block dimensions.");
                    ASSERT(blocks[id].size == blocks[id].shape[0] * blocks[id].shape[1],
                           "A multiset flat layout block size does not match its shape.");
                }
                expected_offset += blocks[id].size;
            }
            ASSERT(total_size == expected_offset,
                   "A multiset flat layout total size does not match its blocks.");
        }

        const block_type &operator[](size_type global_set_id) const
        {
            ASSERT(global_set_id < blocks.size(), "A multiset flat layout set id is out of bounds.");
            ASSERT(blocks[global_set_id].global_set_id == global_set_id,
                   "A multiset flat layout must be ordered by global set id before indexed access.");
            return blocks[global_set_id];
        }
    };
}

#endif // PYTTN_TTNS_LIB_TTN_MULTISET_FLAT_LAYOUT_HPP_
