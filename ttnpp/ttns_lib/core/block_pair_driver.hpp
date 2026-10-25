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
    // The block pair list of the multiset updates, kept so that repeated calls reuse its capacity.  Calls sharing one must not overlap.
    struct block_pair_scratch
    {
        std::vector<std::array<size_t, 2>> pairs;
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
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_BLOCK_PAIR_DRIVER_HPP_
