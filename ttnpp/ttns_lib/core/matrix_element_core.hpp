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

#ifndef PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_CORE_HPP_
#define PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_CORE_HPP_

#include <vector>
#include <linalg/linalg.hpp>
#include "observable_node.hpp"
#include "matrix_element_buffer.hpp"
#include <linalg/algebra/indexed/indexed.hpp>

namespace ttns
{
    // The block of a matrix element at one node, res[r] = op(B) (x_j E_j) K: its bra B, ket K and the factor E_j on each leg (at a
    // branch the block res[j][r] of child j, none where is_id says the child is the identity; at a leaf the matrix m or else the site
    // operator op, none: the identity).  One pair, one output and one term.
    template <typename T, typename backend>
    class node_block
    {
    public:
        using hdata = ttn_node_data<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        using observable_node = typename tree<observable_node_data<T, backend>>::node_type;
        using boolnode = typename tree<bool>::node_type;
        using space_type = linalg::opexpr::index_space<>;
        using plan_type = contraction_plan<T, backend>;
        using factor_type = linalg::opexpr::leg_factor<T, backend, site_op>;

        node_block(const hdata &b, const hdata &k, observable_node &res, std::size_t r, const boolnode *is_id, const site_op *op, const mat *m, bool site_product = false)
            : m_b(b), m_k(k), m_res(res), m_r(r), m_is_id(is_id), m_op(op != nullptr && !op->is_identity() ? op : nullptr), m_m(m), m_site_product(site_product) {}
        node_block(const node_block &) = delete;

        struct legs : linalg::opexpr::family<legs>
        {
            const node_block *H;
            std::size_t nlegs() const { return H->nfactors(); }
            factor_type factor(std::size_t, std::size_t j) const { return H->factor_at(j); }
        };
        template <bool bra>
        struct sets : linalg::opexpr::family<sets<bra>>
        {
            const node_block *H;
            auto block(std::size_t) const { return (bra ? H->m_b : H->m_k).as_matrix(); }
            const std::vector<std::size_t> &legs(std::size_t) const { return H->legs_of(bra ? H->m_b : H->m_k); }
            const sets<true> &traced() const { return H->m_B; }   // the trace closes the ket with the bra's transpose
            const node_block &provider() const { return *H; }
        };

        // B[a], E[r] and K[b] of the one pair and term
        auto elements() const
        {
            auto [a, b, t, r] = m_space.index();
            (void)t;
            return std::make_tuple(m_B[a], m_E[r], m_K[b]);
        }

        // The block statement s, out = op(B) (x_j E_j) K (dag(B): the adjoint).  A leaf without a factor is one product, and so on the CPU
        // (elsewhere with site_product: a contraction of every node) is one with a factor once it is applied to the ket in the buffer's HA;
        // the rest are the opexpr plan of their block kind (leaf, conjugate) among the node plans s.plan (null: the buffer's transient plan).
        template <typename S>
        void run(S &s) const
        {
            static_assert(S::op == linalg::opexpr::assign::set && std::is_same<std::decay_t<decltype(s.rhs.dense)>, linalg::opexpr::none>::value, "A block is assigned one term.");
            constexpr bool conjugate = linalg::opexpr::is_dag_type<std::decay_t<decltype(s.rhs.sum.x.bra)>>::value;
            auto &buf = s.ctx;
            mat &out = s.target.x;
            const bool leaf = m_res.is_leaf();
            if (leaf && m_m == nullptr && m_op == nullptr){CALL_AND_RETHROW(product<conjugate>(out, m_k.as_matrix())); return;}
            if (leaf && (!linalg::indexed::lowers_to_grouped_gemm<backend>::value || m_site_product))
            {
                auto &HA = buf.HA[0];
                if (m_m != nullptr){CALL_AND_HANDLE(HA = (*m_m) * m_k.as_matrix(), "Failed to apply a matrix to the ket.");}
                else{CALL_AND_HANDLE(m_op->apply(m_k.as_matrix(), HA), "Failed to apply the site operator to the ket.");}
                CALL_AND_RETHROW(product<conjugate>(out, HA));
                return;
            }
            plan_type &p = plan_of<plan_kind::block>(s.plan, 2 * std::size_t(leaf) + std::size_t(!conjugate), buf.transient_plan);
            CALL_AND_RETHROW(key(buf.key));
            if (p.rebind(buf.key)){CALL_AND_RETHROW(flatten(p, conjugate));CALL_AND_RETHROW(p.make());}
            CALL_AND_RETHROW(operands(buf.operands, out));
            buf.action_context.set_nthreads(1);
            CALL_AND_RETHROW(p.evaluate(buf.action_context, buf.operands));
        }

    private:
        using factor = linalg::opexpr::factor;
        bool same() const { return &m_b == &m_k; }
        std::size_t nfactors() const { return m_res.is_leaf() ? 1 : m_k.nmodes(); }

        // the factor on leg j: a child's block (none: the identity), or the leaf's matrix, diagonal or general site operator
        factor_type factor_at(std::size_t j) const
        {
            using terms = sop_terms<T, backend>;
            if (!m_res.is_leaf()){return {m_is_id != nullptr && (*m_is_id)[j]() ? nullptr : &m_res[j]()[m_r], nullptr, nullptr};}
            if (m_m != nullptr || m_op == nullptr){return {m_m, nullptr, nullptr};}
            if (terms::as_diagonal(*m_op)){return {nullptr, &terms::diagonal_of(*m_op), nullptr};}
            return {nullptr, nullptr, m_op};
        }

        // the legs of a set appended to v: its modes (a leaf's one) then its hrank
        void append_legs(std::vector<std::size_t> &v, const hdata &x) const
        {
            if (m_res.is_leaf()){v.push_back(x.as_matrix().shape(0));}
            else{v.insert(v.end(), x.dims().begin(), x.dims().end());}
            v.push_back(x.hrank());
        }
        const std::vector<std::size_t> &legs_of(const hdata &x) const { m_legs.clear(); append_legs(m_legs, x); return m_legs; }

        template <bool conjugate, typename X>
        void product(mat &out, const X &x) const
        {
            if constexpr (conjugate){CALL_AND_HANDLE(out = adjoint(m_b.as_matrix()) * x, "Failed to contract a leaf.");}
            else{CALL_AND_HANDLE(out = linalg::trans(m_b.as_matrix()) * x, "Failed to contract a leaf.");}
        }

        // what the plan is made of: whether the sets are one, their legs and the kind of factor on each leg
        void key(std::vector<std::size_t> &k) const
        {
            k.assign({std::size_t(same())});
            for (const hdata *x : {&m_k, &m_b}){append_legs(k, *x);}
            for (std::size_t j = 0; j < nfactors(); ++j){k.push_back(std::size_t(factor_at(j).kind()));}
        }

        // the one term: the ket (set 0), the bra (set 0 or 1), the factors on the legs and the given output
        void flatten(plan_type &pl, bool conjugate) const
        {
            linalg::opexpr::term_list &t = pl.terms;
            t.clear();
            pl.owned.clear();
            const std::size_t L = nfactors() + 1;
            t.nlegs = L; t.open = L - 1; t.bra = true; t.conjugate = conjugate; t.accumulate = false;
            t.ket.push_back(0);
            t.bra_set.push_back(same() ? 0 : 1);
            for (const hdata *x : {&m_k, &m_b}){append_legs(t.dims, *x);}
            linalg::opexpr::leg *lg = t.add(0, t.output({{0, 0, 0, 0}}, m_b.hrank(), m_k.hrank(), true), {{0, 0, 0, 0}});
            for (std::size_t j = 0; j + 1 < L; ++j){const factor f = factor_at(j).kind(); if (f != factor::none){lg[j] = {f, t.ref({{j, 0, 0, 0}})};}}
        }

        void operands(linalg::opexpr::operands<T, backend> &x, mat &out) const
        {
            x.clear();
            for (std::size_t j = 0; j < nfactors(); ++j){const auto f = factor_at(j); if (f.kind() != factor::none){x.refs.push_back(f.m != nullptr ? static_cast<const void *>(f.m) : f.d != nullptr ? static_cast<const void *>(f.d) : f.g);}}
            x.sets.push_back(m_k.as_matrix().storage());
            if (!same()){x.sets.push_back(m_b.as_matrix().storage());}
            x.outs.push_back(out.storage());
            x.coeffs.push_back(T(1.0));
        }

        const hdata &m_b, &m_k;
        observable_node &m_res;
        std::size_t m_r;
        const boolnode *m_is_id;
        const site_op *m_op;
        const mat *m_m;
        bool m_site_product;
        mutable std::vector<std::size_t> m_legs;
        space_type m_space{{}, {0, 1}, {0, 1}};
        legs m_E{{}, this};
        sets<true> m_B{{}, this};
        sets<false> m_K{{}, this};
    };

    // The contraction of one node of a matrix element (conjugate) or of the TTNDO trace: a block statement through the node's plans.
    template <typename T, typename backend>
    struct matrix_element_engine
    {
        using hdata = ttn_node_data<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        using observable_node = typename node_block<T, backend>::observable_node;
        using boolnode = typename node_block<T, backend>::boolnode;

        // res[r] = op(B) (x_j E_j) K (see node_block), op the adjoint (conjugate) or the transpose.
        template <bool conjugate, typename buffer_type>
        static void contract(buffer_type &buf, plan_storage<T, backend, plan_kind::block> *plans, const hdata &b, const hdata &k, observable_node &res, std::size_t r, const boolnode *is_id, const site_op *op = nullptr, const mat *m = nullptr, bool site_product = false)
        {
            using namespace linalg::opexpr;
            try
            {
                ASSERT(op == nullptr || op->size() == k.dimen(), "The dimension of the operator must be the same as the dimension of the primitive dimensions of the ttn node.");
                CALL_AND_HANDLE(res()[r].resize(b.hrank(), k.hrank()), "Failed to resize matel object.");
                const node_block<T, backend> H(b, k, res, r, is_id, op, m, site_product);
                const auto [B, E, K] = H.elements();
                if constexpr (conjugate){into(res()[r]) = dag(B) * kron(E) * K | with(buf, plans_at(plans, res.id()));}
                else{into(res()[r]) = trace(kron(E) * K) | with(buf, plans_at(plans, res.id()));}
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing the contraction of a node of a matrix element.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the contraction of a node of a matrix element.");
            }
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_CORE_HPP_//
