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

#ifndef PYTTN_TTNS_LIB_CORE_CONTRACTION_PLANS_HPP_
#define PYTTN_TTNS_LIB_CORE_CONTRACTION_PLANS_HPP_

#include <array>
#include <cstddef>
#include <vector>

#include "sop_terms.hpp"

namespace ttns
{

    // The contraction types a plan can represent
    enum class plan_kind : std::size_t { spf, mf, action, bond, mel, trace };
    inline constexpr std::size_t nplan_kinds = 6;

    // The contraction plans for a given node
    template <typename T, typename backend>
    struct node_plans{std::array<typename sop_terms<T, backend>::plan_type, 4 * nplan_kinds> terms;};

    // The contraction plans for all nodes in a ttn
    template <typename T, typename backend>
    class plan_storage
    {
    public:
        plan_storage() = default;
        plan_storage(const plan_storage &o) { resize(o.size()); }
        plan_storage(plan_storage &&o) { resize(o.size()); }
        plan_storage &operator=(const plan_storage &o) { m_nodes.clear(); resize(o.size()); return *this; }
        plan_storage &operator=(plan_storage &&o) { m_nodes.clear(); resize(o.size()); return *this; }

        void resize(std::size_t n){if (m_nodes.size() != n){m_nodes = std::vector<node_plans<T, backend>>(n);}}
        std::size_t size() const {return m_nodes.size();}
        node_plans<T, backend> &operator[](std::size_t i){return m_nodes[i];}

    private:
        std::vector<node_plans<T, backend>> m_nodes;
    };

    // The plan of this kind and options variant at node id
    template <typename T, typename backend>
    typename sop_terms<T, backend>::plan_type &plan_of(plan_storage<T, backend> *plans, std::size_t id, plan_kind kind, std::size_t variant, typename sop_terms<T, backend>::plan_type &transient)
    {
        if (plans == nullptr || id >= plans->size()){transient.forget(); return transient;}
        return (*plans)[id].terms[4 * std::size_t(kind) + variant];
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_CONTRACTION_PLANS_HPP_
