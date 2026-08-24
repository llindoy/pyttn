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

#ifndef PYTTN_TTNS_LIB_TTN_ALGEBRA_BOND_CAPACITY_PROBE_HPP_
#define PYTTN_TTNS_LIB_TTN_ALGEBRA_BOND_CAPACITY_PROBE_HPP_

#include "ttn_expression_traits.hpp"
#include "../../sweeping_algorithm/environment/sop_environment_traits.hpp"
#include "../tree/ntree.hpp"
#include "../tree/ntree_builder.hpp"

namespace ttns
{
    namespace bond_capacity_probe_detail
    {
        template <typename node_type>
        void update_running_max(const node_type &tnode, ntree_node<ntree<std::size_t>> &anode)
        {
            if (!tnode.is_root())
            {
                std::size_t d = tnode.maxhrank();
                if (d > anode.value())
                {
                    anode.value() = d;
                }
            }
            if (tnode.is_leaf())
            {
                return;
            }
            ASSERT(anode.size() == tnode.size(), "Capacity ntree structure does not match the ttn/ms_ttn's own topology.");
            for (std::size_t i = 0; i < tnode.size(); ++i)
            {
                update_running_max(tnode[i], anode[i]);
            }
        }

        inline void combine_clamped(ntree_node<ntree<std::size_t>> &result, const ntree_node<ntree<std::size_t>> &running_max,
                                    const ntree_node<ntree<std::size_t>> &capacity, std::size_t min_dim)
        {
            if (!result.is_root() && !result.is_leaf())
            {
                std::size_t v = running_max.value();
                if (v < min_dim)
                {
                    v = min_dim;
                }
                if (v > capacity.value())
                {
                    v = capacity.value();
                }
                result.value() = v;
            }
            for (std::size_t i = 0; i < result.size(); ++i)
            {
                combine_clamped(result[i], running_max[i], capacity[i], min_dim);
            }
        }

        // reset the accumulator to hold zeros
        inline void zero_accumulator(ntree_node<ntree<std::size_t>> &node)
        {
            if (!node.is_root() && !node.is_leaf())
            {
                node.value() = 0;
            }
            for (std::size_t i = 0; i < node.size(); ++i)
            {
                zero_accumulator(node[i]);
            }
        }
    } // namespace bond_capacity_probe_detail

    // Computes H^k|psi0> for k=1..max_order and constructs an ntree capable of storing the tensor network with sufficiently large bond dimension to store any of these
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    ntree<std::size_t> bond_capacity_probe(
        const ttn_class<T, backend> &psi0,
        const typename sop_environment_traits<ttn_class<T, backend>>::environment_type &H,
        const ntree<std::size_t> &capacity,
        std::size_t max_order = 2,
        typename linalg::get_real_type<T>::type tol = 1e-10,
        std::size_t min_dim = 2,
        std::size_t probe_nbond = 0)
    {
        using ttn_type = ttn_class<T, backend>;
        using traits = ttn_expression_traits<ttn_type>;

        ntree<std::size_t> cap(capacity);
        ntree_builder<std::size_t>::sanitise_tree(cap, true);

        ntree<std::size_t> running_max(cap);
        bond_capacity_probe_detail::zero_accumulator(running_max.root());
        CALL_AND_RETHROW(bond_capacity_probe_detail::update_running_max(psi0.root(), running_max.root()));

        if (max_order > 0)
        {
            ttn_type psi_k;
            CALL_AND_RETHROW(psi_k = traits::apply_with_tol(H, psi0, tol, probe_nbond));
            CALL_AND_RETHROW(bond_capacity_probe_detail::update_running_max(psi_k.root(), running_max.root()));
            for (std::size_t k = 1; k < max_order; ++k)
            {
                CALL_AND_RETHROW(psi_k = traits::apply_with_tol(H, psi_k, tol, probe_nbond));
                CALL_AND_RETHROW(bond_capacity_probe_detail::update_running_max(psi_k.root(), running_max.root()));
            }
        }

        ntree<std::size_t> result(cap);
        bond_capacity_probe_detail::combine_clamped(result.root(), running_max.root(), cap.root(), min_dim);
        return result;
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ALGEBRA_BOND_CAPACITY_PROBE_HPP_
