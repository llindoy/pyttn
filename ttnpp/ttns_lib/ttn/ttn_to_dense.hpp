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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_TO_DENSE_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_TO_DENSE_HPP_

#include <vector>
#include <linalg/linalg.hpp>
#include <linalg/backends/dispatch.hpp>
#include "ttn.hpp"
#include "ttnTraits.hpp"
#include "ms_ttn.hpp"
#include "multiset_ttn_slice.hpp"
#include "ttn_node_utils.hpp"

namespace ttns
{
    namespace to_dense_detail
    {
        template <typename T, typename backend>
        inline const ttn<T, backend> &navigable_tree(const ttn<T, backend> &A) { return A; }

        template <typename T, typename backend, bool CONST>
        inline const ms_ttn<T, backend> &navigable_tree(const multiset_ttn_slice<T, backend, CONST> &A) { return A.obj(); }
    } // namespace to_dense_detail

    // Contracts a ttn state down to its full dense amplitude vector
    template <typename ttn_type>
    void to_dense(const ttn_type &A, linalg::vector<typename ttn_traits<ttn_type>::value_type, typename ttn_traits<ttn_type>::backend_type> &state)
    {
        using T = typename ttn_traits<ttn_type>::value_type;
        using backend = typename ttn_traits<ttn_type>::backend_type;
        using size_type = typename backend::size_type;
        size_type N = A.size();

        const auto &nav = to_dense_detail::navigable_tree(A);

        std::vector<linalg::matrix<T, backend>> dense(N);
        for (size_type ii = N; ii-- > 0;)
        {
            size_type ni = ii;
            const auto &node = A[ni];
            const auto &a = node.dataview(0);
            if (node.is_leaf())
            {
                dense[ni] = a.as_matrix();
            }
            else
            {
                size_type nch = nav[ni].size();
                std::vector<const linalg::matrix<T, backend> *> factors(nch, nullptr);
                for (size_type c = 0; c < nch; ++c)
                {
                    size_type cid = nav[ni][c].id();
                    factors[c] = &dense[cid];
                }
                CALL_AND_HANDLE(
                    (dense[ni] = ttn_algebra_detail::apply_child_factors(a, factors).as_matrix()),
                    "Failed to contract child dense states into parent node while converting ttn to dense form.");
            }
        }

        const auto &root_dense = dense[0];
        ASSERT(root_dense.shape(1) == 1, "Failed to convert ttn to dense form.  The root node's hrank must be 1 for a single, normalised quantum state.");

        size_type F = root_dense.shape(0);
        state.resize(F);
        CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.copy(root_dense.read(), F, state.write()); }), "Failed to copy the contracted dense state into the result vector.");
    }

    // Multiset generalisation: contracts each set of an ms_ttn down to its own dense amplitude vector
    template <typename T, typename backend>
    void to_dense(const ms_ttn<T, backend> &A, linalg::matrix<T, backend> &state)
    {
        using size_type = typename backend::size_type;
        size_type nset = A.nset();

        std::vector<linalg::vector<T, backend>> per_set(nset);
        size_type F = 0;
        for (size_type i = 0; i < nset; ++i)
        {
            CALL_AND_HANDLE(to_dense(A.slice(i), per_set[i]), "Failed to convert ms_ttn set to dense form.");
            if (i == 0)
            {
                F = per_set[i].size();
            }
            else
            {
                ASSERT(per_set[i].size() == F, "Failed to convert ms_ttn to dense form.  Not every set has the same dense dimension.");
            }
        }

        state.resize(nset, F);
        // every row of state is written by the copies
        linalg::dispatch<backend>([&](auto ops)
        {
            auto *dest = state.write();
            for (size_type i = 0; i < nset; ++i)
            {
                CALL_AND_HANDLE(ops.copy(per_set[i].read(), F, dest + i * F), "Failed to copy a set's dense state into the result matrix.");
            }
        });
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_TO_DENSE_HPP_
