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

#include <linalg/algebra/opexpr/terms.hpp>
#include "../operators/site_operators/site_operator.hpp"

namespace ttns
{

    // The contraction types a plan can represent (block: a matrix element or trace; lower and upper: two site energy terms; leaf: the
    // site operators of a leaf applied to it)
    enum class plan_kind : std::size_t { spf, mf, action, bond, block, lower, upper, leaf };
    // the options variants of a kind (spf and mf: overlaps and time dependent only; action and bond: overlaps; block: leaf and conjugate)
    constexpr std::size_t nvariants(plan_kind k) { return k == plan_kind::spf || k == plan_kind::mf || k == plan_kind::block ? 4 : k == plan_kind::action || k == plan_kind::bond ? 2 : 1; }

    template <typename T, typename backend>
    using contraction_plan = linalg::opexpr::plan<T, backend, site_operator<T, backend>>;

    // The contraction plans of a node, one per variant of each kind K its owner runs, reached only through plan_of
    template <typename T, typename backend, plan_kind... K>
    class node_plans
    {
        static constexpr std::size_t offset(plan_kind k)
        {
            const plan_kind kinds[] = {K...};
            std::size_t o = 0;
            for (plan_kind x : kinds){if (x == k){return o;} o += nvariants(x);}
            return std::size_t(-1);
        }

    public:
        using plan_type = contraction_plan<T, backend>;
        // The plan of kind k and options variant v
        template <plan_kind k>
        plan_type &slot(std::size_t v)
        {
            static_assert(offset(k) != std::size_t(-1), "The owner of these plans does not run statements of this kind.");
            ASSERT(v < nvariants(k), "A plan's variant is out of range for its kind.");
            return m_terms[offset(k) + v];
        }

    private:
        std::array<plan_type, (nvariants(K) + ...)> m_terms;
    };

    // The plans N of all nodes in a ttn (rows: per node, the rows of its sets that keep their own plans)
    template <typename N>
    class node_storage
    {
    public:
        using node_type = N;
        void resize(std::size_t n, std::size_t rows = 1){if (size() != n || m_rows != rows){m_rows = rows; m_nodes = std::vector<node_type>(n * rows);}}
        std::size_t size() const {return m_rows == 0 ? 0 : m_nodes.size() / m_rows;}
        // the plans of node id for row (null: none kept)
        node_type *at(std::size_t id, std::size_t row) { return id < size() && row < m_rows ? &m_nodes[id * m_rows + row] : nullptr; }

    private:
        std::vector<node_type> m_nodes;
        std::size_t m_rows = 1;
    };

    template <typename T, typename backend, plan_kind... K>
    using plan_storage = node_storage<node_plans<T, backend, K...>>;
    // the recorded programs of a node's raw indexed statements, one per statement it runs
    template <typename T, typename backend>
    using indexed_plan_storage = node_storage<std::vector<linalg::indexed::plan<T, backend>>>;

    // The plans of node id (and set row) among plans (null: none kept).
    template <typename P>
    typename P::node_type *plans_at(P *plans, std::size_t id, std::size_t row = 0) { return plans != nullptr ? plans->at(id, row) : nullptr; }

    // The plan of kind k and options variant v among a node's plans (none kept: the transient plan, forgotten).
    template <plan_kind k, typename NP>
    typename NP::plan_type &plan_of(NP *plans, std::size_t v, typename NP::plan_type &transient)
    {
        if (plans == nullptr){transient.forget(); return transient;}
        return plans->template slot<k>(v);
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_CONTRACTION_PLANS_HPP_
