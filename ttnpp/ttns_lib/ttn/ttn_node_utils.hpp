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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_

#include <vector>
#include <linalg/linalg.hpp>
#include "ttn_nodes/ttn_node.hpp"

namespace ttns
{
    namespace ttn_algebra_detail
    {
        template <typename T, typename backend>
        ttn_node_data<T, backend> apply_child_factors(const ttn_node_data<T, backend> &a, const std::vector<const linalg::matrix<T, backend> *> &factors)
        {
            using size_type = typename backend::size_type;
            ttn_node_data<T, backend> cur = a;
            for (size_type mode = 0; mode < cur.nmodes(); ++mode)
            {
                if (mode >= factors.size() || factors[mode] == nullptr)
                {
                    continue;
                }
                const auto &R = *factors[mode];
                ASSERT(R.shape(1) == cur.dim(mode), "Failed to apply child factor.  The carried factor's column count does not match the merged tensor's child axis size.");

                auto pa_3 = cur.as_rank_3(mode);
                std::vector<size_type> dims(cur.nmodes());
                for (size_type i = 0; i < cur.nmodes(); ++i)
                {
                    dims[i] = (i == mode) ? R.shape(0) : cur.dim(i);
                }

                ttn_node_data<T, backend> next;
                next.reallocate(cur.hrank(), dims);
                next.resize(cur.hrank(), dims);

                auto pt_3 = next.as_rank_3(mode);
                CALL_AND_HANDLE(pt_3 = contract_mode(R, pa_3), "Failed to contract carried factor into merged tensor.");

                cur = std::move(next);
            }
            return cur;
        }

        // The same fold as apply_child_factors without allocating: the factors are contracted into
        // two grow-only caller-owned buffers in turn, and the result is one of them (or a itself).
        template <typename T, typename backend>
        const ttn_node_data<T, backend> &apply_child_factors_into(const ttn_node_data<T, backend> &a, const std::vector<const linalg::matrix<T, backend> *> &factors,
                                                                 ttn_node_data<T, backend> &buf0, ttn_node_data<T, backend> &buf1, std::vector<typename backend::size_type> &dims)
        {
            using size_type = typename backend::size_type;
            const ttn_node_data<T, backend> *cur = &a;
            ttn_node_data<T, backend> *bufs[2] = {&buf0, &buf1};
            size_type which = 0;
            for (size_type mode = 0; mode < cur->nmodes(); ++mode)
            {
                if (mode >= factors.size() || factors[mode] == nullptr){continue;}
                const auto &R = *factors[mode];
                ASSERT(R.shape(1) == cur->dim(mode), "Failed to apply child factor.  The carried factor's column count does not match the merged tensor's child axis size.");

                dims.resize(cur->nmodes());
                for (size_type i = 0; i < cur->nmodes(); ++i){dims[i] = (i == mode) ? R.shape(0) : cur->dim(i);}

                ttn_node_data<T, backend> &next = *bufs[which];
                next.resize(cur->hrank(), dims);
                auto pa_3 = cur->as_rank_3(mode);
                auto pt_3 = next.as_rank_3(mode);
                CALL_AND_HANDLE(pt_3 = contract_mode(R, pa_3), "Failed to contract carried factor into merged tensor.");
                cur = &next;
                which ^= 1;
            }
            return *cur;
        }
    } // namespace ttn_algebra_detail
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_
