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

#ifndef PYTTN_TTNS_LIB_CORE_SOP_TERMS_HPP_
#define PYTTN_TTNS_LIB_CORE_SOP_TERMS_HPP_

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include <linalg/algebra/opexpr/terms.hpp>
#include "../operators/sop_operator.hpp"
#include "../operators/site_operators/matrix_operators.hpp"
#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include "sop_env_node.hpp"
#include "block_pair_driver.hpp"
#include "prepare_inputs.hpp"

namespace ttns
{
    // x as a matrix: its as_matrix() view (node data), or x itself (a matrix or matrix view)
    template <typename X, typename = void> struct has_as_matrix : std::false_type {};
    template <typename X> struct has_as_matrix<X, std::void_t<decltype(std::declval<X &>().as_matrix())>> : std::true_type {};
    template <typename X>
    decltype(auto) as_matrix_of(X &x)
    {
        if constexpr (has_as_matrix<X>::value){return x.as_matrix();}
        else{return (x);}
    }

    template <typename X> struct is_vector : std::false_type {};
    template <typename X, typename A> struct is_vector<std::vector<X, A>> : std::true_type {};

    // How the environment updates and the actions reach the blocks of a node: a multiset node has a block per set pair (row, ci),
    // whose ket set is the pair's column; a single set node is the one pair (0, 0) of its one set (a tree node: its data).  The actions'
    // inputs and outputs are vectors of the sets' views (elem, out), or a single set's own matrix.
    template <bool multiset>
    struct env_access;

    template <>
    struct env_access<true>
    {
        template <typename C> static const auto &info(const C &c, std::size_t r, std::size_t k){return c[r][k];}
        template <typename C> static std::size_t col(const C &c, std::size_t r, std::size_t k){return c[r][k].col();}
        template <typename N> static decltype(auto) block(N &E, std::size_t r, std::size_t k){return E()(r, k);}
        template <typename N> static decltype(auto) child(N &E, std::size_t j, std::size_t r, std::size_t k){return E[j]()(r, k);}
        template <typename N> static const auto &set(const N &A, std::size_t s){return A(s);}
        template <typename V> static decltype(auto) elem(const V &v, std::size_t s){return v[s];}
        template <typename R> static decltype(auto) out(R &res, std::size_t r){return res[r];}
    };

    template <>
    struct env_access<false>
    {
        template <typename C> static const auto &info(const C &c, std::size_t, std::size_t){return c;}
        template <typename C> static std::size_t col(const C &, std::size_t, std::size_t){return 0;}
        template <typename N> static decltype(auto) block(N &E, std::size_t, std::size_t){return E();}
        template <typename N> static decltype(auto) child(N &E, std::size_t j, std::size_t, std::size_t){return E[j]();}
        template <typename D> static decltype(auto) set(const D &A, std::size_t){if constexpr (has_as_matrix<D>::value){return (A);} else{return A();}}
        template <typename V> static decltype(auto) elem(const V &v, std::size_t){if constexpr (is_vector<V>::value){return (v[0]);} else{return (v);}}
        template <typename R> static decltype(auto) out(R &res, std::size_t){if constexpr (is_vector<R>::value){return (res[0]);} else{return (res);}}
    };

    // How an environment update runs: whether the overlaps are computed as well (and only the time dependent terms skipped otherwise),
    // the threads, and which set pairs of a multiset operator it updates: those the selection touches, or the one block (row, ci) into a
    // single set environment.
    struct update_options
    {
        bool compute_identity = false, update_all = true;
        std::size_t nthreads = 1;
        const multiset_action_selection *selection = nullptr;
        std::array<std::size_t, 2> block{{std::size_t(-1), std::size_t(-1)}};
    };

    // the set pairs (row, ci) an update of the operator node cinf runs over (a single set node: its one pair), in scratch
    template <typename C>
    const std::vector<std::array<std::size_t, 2>> &update_pairs(const C &cinf, const update_options &o, std::vector<std::array<std::size_t, 2>> &scratch)
    {
        if (o.block[0] != std::size_t(-1)){scratch.assign(1, o.block); return scratch;}
        build_block_pairs(cinf, cinf.size(), [&o](std::size_t row, std::size_t col){return touches_active(o.selection, row, col);}, scratch);
        return scratch;
    }
    template <typename T, typename backend>
    const std::vector<std::array<std::size_t, 2>> &update_pairs(const sttn_node_data<T, backend> &, const update_options &, std::vector<std::array<std::size_t, 2>> &)
    {
        static const std::vector<std::array<std::size_t, 2>> one{{{0, 0}}};
        return one;
    }

    // The statements of a sum of product operator at a node A (bra B), over its set pairs (row, ci) (a single set node has the one
    // pair (0, 0)), as opexpr term lists.  A node has legs 0..n-1 (its children; at a leaf the physical leg, on a bond the bond) and
    // n (its parent):
    //
    //      spf:            spf[ind] = sum_i c_i  B^H (O_i,0 x ... x O_i,n-1) A                (leg n open)
    //      mf of child f:  mf[ind]  = sum_i c_i  B^H (O_i,j != f x M_i) A                     (O, M of the parent's terms)
    //      action, bond:   res[row] += sum_i c_i  (O_i,0 x ... x O_i,n-1) A M_i^T
    //      lower:          R_r = sum_i c_i (O_i,0 x ... x O_i,n-1) (A F)                      (two site energy terms; leg n open)
    //      upper:          R_r = sum_i c_i (x_{j != f} O_i,j) A M_i^T                          (leg f open, in place)
    //      block:          out = op(B) (x_j E_j) A                                            (a block of a matrix element)
    //
    // with O_i,j the spf of child j (on a bond the node's own), the site operator at a leaf, and M_i the mean field of the node (none:
    // the identity).  A pair read as an overlap (of different sets, or when asked) has the overlaps spf_id and mf_id where a term has
    // no factor, and (an update) its own overlap output; each pair of an action with an energy shift has a term of it.  The dense
    // sections are dense terms.  The terms are made once for each binding and kept in the caller's plan; each call fills the operands.
    template <typename T, typename backend>
    class sop_terms
    {
    public:
        using op_node = sttn_node_data<T, backend>;
        using env_block = sop_env_node_data<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        using site_ops = typename sop_operator<T, backend>::container_type;
        using plan_type = linalg::opexpr::plan<T, backend, site_op>;
        using pair_list = std::vector<std::array<std::size_t, 2>>;
        using leg = linalg::opexpr::leg;
        using factor = linalg::opexpr::factor;
        using source = linalg::opexpr::source;
        using cstore = typename mat::const_storage_type;
        using store = typename mat::storage_type;
        static constexpr std::size_t npos = std::size_t(-1);

        enum class statement : std::size_t { spf, mf, action, bond, lower, upper, block };
        // Whether every pair reads as an overlap, whether only the time dependent terms are updated (no overlaps then), whether an spf
        // update has a bra (or keeps the ket's layout), and whether a block's bra is conjugated (or transposed).
        struct options
        {
            bool overlaps = false, time_dependent_only = false, bra = true, conjugate = true;
            std::size_t variant() const { return 2 * std::size_t(overlaps) + std::size_t(time_dependent_only); }
        };

        // the largest physical dimension of a leaf whose site operators the grouped gemm applies as dense copies (d^2 memory and flops per
        // term, which only pay off while launches dominate); larger ones are applied term by term
        static constexpr std::size_t dense_site_max = 128;

        // ---------------------------------------------------------------- the inputs of a call
        // Start a statement (open: the free leg of a mean field or an upper term).
        void begin(statement s, std::size_t open = npos, options opt = {})
        {
            m_kind = s; m_open = open; m_opt = opt;
            m_pairs.clear(); m_blocks.clear(); m_sets.clear(); m_legs.clear(); m_slot.clear(); m_outs.clear(); m_out_shape.clear(); m_mats.clear(); m_select.clear();
            m_nlegs = 0;
        }

        // The pairs of node A (bra B, which may be A) of the operator node cinf (cinf_p: its parent's, for a mean field or an upper
        // term) at environment node E (a mean field's: the parent's), each with the energy shift and (leaf) site operators ops(row, ci)
        // gives.  The sets are those of the nodes, or (input) of the vectors of sets an action reads.
        template <bool input = false, typename C, typename E, typename BN, typename N, typename Ops>
        void gather(const C &cinf, const typename std::common_type<C>::type *cinf_p, E &&env, const BN &B, const N &A, const pair_list &pairs, bool leaf, Ops &&ops)
        {
            constexpr bool ms = !std::is_same<std::decay_t<C>, op_node>::value;
            using block_type = std::decay_t<decltype(env())>;
            constexpr bool ms_env = std::is_same<block_type, ms_sop_env_node_data<T, backend>>::value;
            m_observable = std::is_same<block_type, observable_node_data<T, backend>>::value;
            using acc = env_access<ms>;
            using eacc = env_access<ms_env>;
            const bool same = static_cast<const void *>(&B) == static_cast<const void *>(&A);
            for (const auto &pr : pairs)
            {
                const std::size_t row = pr[0], ci = pr[1], col = acc::col(cinf, row, ci);
                const auto o = ops(row, ci);
                const std::size_t ket = set(set_of<input, acc>(A, col), col, leaf), bra = set(set_of<input, acc>(B, row), same ? row : row + npos / 2, leaf);
                m_pairs.push_back({row, ci, col, ket, bra, &acc::info(cinf, row, ci), cinf_p != nullptr ? &acc::info(*cinf_p, row, ci) : nullptr, leaf ? o.first : nullptr, T(o.second), m_blocks.size()});
                // (an action only reads them, from an environment it may hold const)
                void *own = const_cast<void *>(static_cast<const void *>(&eacc::block(env, row, ci)));
                m_blocks.push_back(own);
                if (m_kind == statement::bond){m_blocks.push_back(own);}
                else if (!leaf){for (std::size_t j = 0; j + 1 < m_nlegs; ++j){m_blocks.push_back(const_cast<void *>(static_cast<const void *>(&eacc::child(env, j, row, ci))));}}
            }
        }
        static auto no_ops() { return [](std::size_t, std::size_t){return std::pair<const site_ops *, T>{nullptr, T(0.0)};}; }
        static const site_ops &no_site_ops() { static const site_ops none; return none; }
        // the site operators and energy shift of pair (row, ci) of the operator h: a multiset or single set operator, or site operators alone
        template <typename H>
        static auto ops_of(const H &h)
        {
            return [&h](std::size_t row, std::size_t ci)
            {
                if constexpr (std::is_same<H, site_ops>::value){(void)row; (void)ci; return std::pair<const site_ops *, T>{&h, T(0.0)};}
                else if constexpr (has_pair_operators<H>::value){return std::pair<const site_ops *, T>{&h.mode_operators(row, ci), T(h.Eshift(row, ci))};}
                else{(void)row; (void)ci; return std::pair<const site_ops *, T>{&h.mode_operators(), T(h.Eshift())};}
            };
        }

        // The pair of the leaf A of the operator node cinf with no environment (its site operators applied to it, outputs given).
        template <typename N, typename Ops>
        void gather_leaf(const op_node &cinf, const N &A, Ops &&ops)
        {
            const std::size_t ket = set(A, 0, true);
            m_pairs.push_back({0, 0, 0, ket, ket, &cinf, nullptr, ops(0, 0).first, T(0.0), m_blocks.size()});
            m_blocks.push_back(nullptr);
        }

        // The terms of a block of a matrix element (see statement::block) between the sets B and A, whose child blocks are given.
        template <typename X>
        void gather_block(const X &B, const X &A)
        {
            static const op_node none;
            const std::size_t ket = set(A, 0, false), bra = set(B, &A == &B ? 0 : 1, false);
            m_pairs.push_back({0, 0, 0, ket, bra, &none, nullptr, nullptr, T(0.0), 0});
        }

        // The slot of the set x (of one leg and its columns where one_leg, or a bond's) under key k.
        template <typename X>
        std::size_t set(const X &x, std::size_t k, bool one_leg)
        {
            for (std::size_t q = 0; q < m_slot.size(); ++q){if (m_slot[q] == k){return q;}}
            const auto &m = as_matrix_of(x);
            m_slot.push_back(k);
            m_sets.push_back(m.storage());
            const std::size_t first = m_legs.size();
            if constexpr (has_nmodes<X>::value){if (!one_leg && m_kind != statement::bond){for (std::size_t j = 0; j < x.nmodes(); ++j){m_legs.push_back(x.dim(j));}}}
            if (m_legs.size() == first){m_legs.push_back(m.shape(0));}
            m_legs.push_back(m.shape(1));
            if (m_nlegs == 0){m_nlegs = m_legs.size() - first;}
            ASSERT(m_nlegs == m_legs.size() - first, "The sets of a node must have the same legs.");
            return m_slot.size() - 1;
        }

        // an output given by the caller (an action's row, a two site energy term, a block of a matrix element)
        template <typename X>
        void result(X &&x, std::size_t rows, std::size_t cols)
        {
            m_outs.push_back(x.storage());
            m_out_shape.insert(m_out_shape.end(), {rows, cols});
        }
        void result_none() { m_outs.emplace_back(); m_out_shape.insert(m_out_shape.end(), {0, 0}); }
        // a matrix given by the caller (a child block of a matrix element)
        void matrix(const mat *m) { m_mats.push_back(m); }
        // the pairs (row, ci) of the blocks cis of a selection (none: the one pair (0, 0)), in scratch
        static const pair_list &selected_pairs(std::size_t row, const linalg::vector<std::size_t> *cis, pair_list &scratch)
        {
            scratch.assign(1, {{row, 0}});
            if (cis == nullptr){return scratch;}
            scratch.clear();
            for (std::size_t r = 0; r < cis->size(); ++r){if (scratch.empty() || scratch.back()[1] != (*cis)[r]){scratch.push_back({{row, (*cis)[r]}});}}
            return scratch;
        }
        // the kets of the pairs read as their sets times kets[col] (the two site energy terms of the child: A F)
        void columns(const std::vector<mat> &kets)
        {
            for (const pair &p : m_pairs){m_sets[p.ket] = kets[p.col].storage(); m_legs[m_nlegs * (p.ket + 1) - 1] = kets[p.col].shape(1);}
        }
        // The selected terms of the two site energy terms (after gather): term hinds[r] of the pair of the block cis[r] (none: 0), into
        // res[r], resized: a matrix of the rows of the bra (leg open: of the ket) and the columns of the ket (upper: the bra's), or (upper)
        // that as a rank 3 tensor split at the open leg.
        template <typename R>
        void select(const linalg::vector<std::size_t> &hinds, const linalg::vector<std::size_t> *cis, std::vector<R> &res)
        {
            const std::size_t L = m_nlegs;
            for (std::size_t r = 0; r < hinds.size(); ++r)
            {
                const std::size_t ci = cis != nullptr ? (*cis)[r] : 0;
                std::size_t q = 0;
                while (q + 1 < m_pairs.size() && m_pairs[q].ci != ci){++q;}
                m_select.push_back({{hinds[r], q}});
                const std::size_t *ka = m_legs.data() + L * m_pairs[q].ket, *kb = m_legs.data() + L * m_pairs[q].bra;
                std::size_t rows = 1, pre = 1;
                for (std::size_t j = 0; j + 1 < L; ++j){rows *= j == m_open ? ka[j] : kb[j]; if (j < m_open){pre *= kb[j];}}
                const std::size_t cols = m_kind == statement::upper ? kb[L - 1] : ka[L - 1];
                if constexpr (linalg::traits<R>::rank == 3){CALL_AND_HANDLE(res[r].resize(pre, ka[m_open], rows * cols / (pre * ka[m_open])), "Failed to resize a two site energy term.");}
                else{CALL_AND_HANDLE(res[r].resize(rows, cols), "Failed to resize a two site energy term.");}
                result(res[r], rows, cols);
            }
        }

        // ---------------------------------------------------------------- evaluation
        // The statement through plan p (made afresh when what its terms are made of changed) on nworkers threads, with ctx's scratch.
        void evaluate(linalg::indexed::context<T, backend> &ctx, plan_type &p, std::size_t nworkers)
        {
            binding(m_key);
            if (p.rebind(m_key)){CALL_AND_RETHROW(flatten(p)); CALL_AND_RETHROW(p.make());}
            CALL_AND_RETHROW(operands(p, nworkers));
            ctx.set_nthreads(nworkers);
            CALL_AND_RETHROW(p.evaluate(ctx, m_x));
        }

        std::size_t variant() const { return m_opt.variant(); }

    private:
        template <typename X, typename = void> struct has_nmodes : std::false_type {};
        template <typename X> struct has_nmodes<X, std::void_t<decltype(std::declval<const X &>().nmodes())>> : std::true_type {};
        template <typename H, typename = void> struct has_pair_operators : std::false_type {};
        template <typename H> struct has_pair_operators<H, std::void_t<decltype(std::declval<const H &>().mode_operators(std::size_t(0), std::size_t(0)))>> : std::true_type {};

        template <bool input, typename acc, typename N>
        static decltype(auto) set_of(const N &x, std::size_t s){if constexpr (input){return acc::elem(x, s);} else{return acc::set(x, s);}}

        struct pair { std::size_t row, ci, col, ket, bra; const op_node *op, *op_p; const site_ops *site; T shift; std::size_t first; };
        enum ref_kind : std::size_t { child_spf, child_spf_id, own_mf, own_mf_id, own_spf, own_spf_id, child_mf, child_mf_id, site_general, site_diagonal, owned, core, core_p, given };
        enum coeff_kind : std::size_t { one, shift, spf_c, spf_all, mf_c, mf_identity, term_c, times_term = 16 };

        // what the terms are made of: the statement and options, the pairs with their operator nodes, energy shifts, sets and legs,
        // the outputs given and the selection
        void binding(std::vector<std::size_t> &k) const
        {
            k.assign({std::size_t(m_kind), m_open, m_opt.variant(), m_opt.bra, m_opt.conjugate, m_nlegs, m_pairs.size()});
            for (const pair &p : m_pairs)
            {
                k.insert(k.end(), {p.row, p.ci, p.col, p.ket, p.bra, p.op->uid(), p.op_p != nullptr ? p.op_p->uid() : 0, std::size_t(p.site != nullptr), std::size_t(p.shift != T(0.0))});
            }
            k.insert(k.end(), m_legs.begin(), m_legs.end());
            k.insert(k.end(), m_out_shape.begin(), m_out_shape.end());
            for (const auto &s : m_select){k.insert(k.end(), s.begin(), s.end());}
            k.push_back(m_mats.size());
            for (const mat *m : m_mats){k.push_back(m != nullptr);}
        }

        // ---------------------------------------------------------------- the terms
        void flatten(plan_type &pl)
        {
            linalg::opexpr::term_list &t = pl.terms;
            t.clear();
            pl.owned.clear();
            m_copied.clear();
            const std::size_t L = m_nlegs;
            const bool update = m_kind == statement::spf || m_kind == statement::mf;
            t.nlegs = L;
            t.open = m_kind == statement::mf || m_kind == statement::upper ? m_open : (m_kind == statement::action || m_kind == statement::bond ? npos : L - 1);
            t.bra = m_kind == statement::mf || m_kind == statement::block || (m_kind == statement::spf && m_opt.bra);
            t.conjugate = m_opt.conjugate;
            t.accumulate = m_kind == statement::action || m_kind == statement::bond;
            if (m_kind == statement::lower || m_kind == statement::upper){selected(pl); return;}
            std::size_t row = npos, row_out = npos;
            for (std::size_t q = 0; q < m_pairs.size(); ++q)
            {
                const pair &p = m_pairs[q];
                const op_node &c = *p.op;
                if (empty(p)){continue;}
                const std::size_t g = group(t, p);
                const bool cross = p.row != p.col || m_opt.overlaps;
                const std::size_t *ka = t.ket_legs(g), *kb = t.bra_legs(g);
                // an update's outputs: (bra, ket) of the open leg; an action's, given by row
                const std::size_t f = t.open == npos ? L - 1 : t.open, orows = kb[f], ocols = ka[f];
                auto update_out = [&](std::size_t k, bool id, bool sparse)
                {
                    const std::size_t kind = m_kind == statement::mf ? (id ? child_mf_id : child_mf) : (id ? own_spf_id : own_spf);
                    return t.output({{kind, q, k, 0}}, orows, ocols, sparse);
                };
                if (!update && m_kind != statement::block && p.row != row)
                {
                    row = p.row;
                    const source given_row{{given, row, 0, 0}};
                    row_out = t.output(given_row, m_out_shape[2 * row], m_out_shape[2 * row + 1], true);
                }
                if (m_kind == statement::block)
                {
                    leg *lg = t.add(g, t.output({{given, 0, 0, 0}}, m_out_shape[0], m_out_shape[1], true), {{one, q, 0, 0}});
                    for (std::size_t j = 0; j + 1 < L; ++j){if (m_mats[j] != nullptr){lg[j] = {factor::matrix, t.ref({{given, j, 0, 0}})};}}
                    continue;
                }
                if (update && cross && !m_opt.time_dependent_only){overlaps(t, t.add(g, update_out(0, true, true), {{one, q, 0, 0}}), q);}
                if ((m_kind == statement::action || m_kind == statement::bond) && p.shift != T(0.0))
                {
                    leg *lg = t.add(g, row_out, {{shift, q, 0, 0}});
                    if (cross){overlaps(t, lg, q);}
                }
                const auto sparse = c.sparse_range();
                const std::size_t first = m_kind == statement::bond ? 0 : sparse[0];
                for (std::size_t ind = first; ind < c.nterms(); ++ind)
                {
                    if (m_kind == statement::bond)
                    {
                        const bool identity = c.is_identity_spf_at(ind);
                        if (ind >= c.dense_width() && !identity && c[ind].nspf_terms() == 0){continue;}
                        leg *lg = t.add(g, row_out, {{term_c, q, ind, 0}});
                        if (!identity){lg[0] = ref(t, factor::matrix, child_spf, q, 0, ind);}
                        parent(t, lg, q, ind);
                        if (cross){overlaps(t, lg, q);}
                        continue;
                    }
                    const auto &ci = c[ind];
                    if (m_kind == statement::spf)
                    {
                        if (ci.is_identity_spf() || (m_opt.time_dependent_only && !ci.is_time_dependent())){continue;}
                        const std::size_t o = m_opt.bra ? update_out(ind, false, true) : t.output({{given, ind, 0, 0}}, m_out_shape[2 * ind], m_out_shape[2 * ind + 1], true);
                        for (std::size_t i = 0; i < ci.nspf_terms(); ++i)
                        {
                            leg *lg = t.add(g, o, {{spf_c, q, ind, i}});
                            factors(pl, lg, q, ci, i);
                            if (cross){overlaps(t, lg, q);}
                        }
                    }
                    else if (m_kind == statement::mf)
                    {
                        if (ci.is_identity_mf()){continue;}
                        const std::size_t o = update_out(ind, false, true);
                        for (std::size_t i = 0; i < ci.nmf_terms(); ++i)
                        {
                            leg *lg = t.add(g, o, {{mf_c, q, ind, i}});
                            mean_field_factors(t, lg, q, ci, i);
                            if (cross){overlaps(t, lg, q);}
                        }
                    }
                    else
                    {
                        // an identity term is one term of its summed factors
                        const std::size_t nsub = ci.is_identity_spf() ? 1 : ci.nspf_terms();
                        for (std::size_t i = 0; i < nsub; ++i)
                        {
                            leg *lg = t.add(g, row_out, {{std::size_t(ci.is_identity_spf() ? spf_all : spf_c) | times_term, q, ind, i}});
                            if (!ci.is_identity_spf()){factors(pl, lg, q, ci, i);}
                            parent(t, lg, q, ind);
                            if (cross){overlaps(t, lg, q);}
                        }
                    }
                }
                // the dense section (none when only the time dependent terms are updated)
                const op_node &core_node = m_kind == statement::mf ? *p.op_p : c;
                const std::size_t width = m_kind == statement::mf ? c.dense_mf_width() : c.dense_width();
                if (width == 0 || m_opt.time_dependent_only || m_kind == statement::bond || p.site != nullptr){continue;}
                std::vector<std::size_t> outs;
                if (update){for (std::size_t w = 0; w < width; ++w){outs.push_back(update_out(w, false, false));}}
                else{outs.push_back(row_out);}
                dense(t, q, g, core_node, m_kind == statement::mf ? core_p : core, update ? f : L, false, update ? q : p.row, outs, cross);
            }
        }

        // The two site energy terms: one output per selected term (hinds[r] of pair cis[r] of the set row, the pairs in m_pairs by the
        // pair index of each selection), a dense term of the open leg for a dense one, or the overlaps alone for a pair of another set
        // with nothing else (an energy shift, or an upper term with an identity mean field).
        void selected(plan_type &pl)
        {
            linalg::opexpr::term_list &t = pl.terms;
            const bool upper = m_kind == statement::upper;
            const std::size_t L = m_nlegs;
            std::size_t last = npos, g = npos;
            for (std::size_t r = 0; r < m_select.size(); ++r)
            {
                const std::size_t ind = m_select[r][0], q = m_select[r][1];
                const pair &p = m_pairs[q];
                const op_node &c = *p.op;
                const bool cross = p.row != p.col;
                if (q != last){g = group(t, p); last = q;}
                const bool is_dense = ind < (upper ? c.dense_mf_width() : c.dense_width());
                const std::size_t o = t.output({{given, r, 0, 0}}, m_out_shape[2 * r], m_out_shape[2 * r + 1], !is_dense);
                if (is_dense)
                {
                    // one dense term per pair, with the output of each selected index
                    if (t.dense.empty() || t.dense.back().key != q)
                    {
                        const op_node &core_node = upper ? *p.op_p : c;
                        std::vector<std::size_t> outs(upper ? core_node.dense_child_dims()[t.open] : core_node.dense_width(), npos);
                        dense(t, q, g, core_node, upper ? core_p : core, t.open, true, q, outs, cross);
                    }
                    t.data[t.dense.back().first + L + ind] = o;
                    continue;
                }
                const std::size_t before = t.nterms();
                if (ind < c.nterms())
                {
                    const auto &ci = c[ind];
                    if (upper && !ci.is_identity_mf())
                    {
                        for (std::size_t i = 0; i < ci.nmf_terms(); ++i)
                        {
                            leg *lg = t.add(g, o, {{mf_c, q, ind, i}});
                            mean_field_factors(t, lg, q, ci, i);
                            if (cross){overlaps(t, lg, q);}
                        }
                    }
                    else if (!upper)
                    {
                        const std::size_t nsub = ci.is_identity_spf() ? 1 : ci.nspf_terms();
                        for (std::size_t i = 0; i < nsub; ++i)
                        {
                            leg *lg = t.add(g, o, {{std::size_t(ci.is_identity_spf() ? spf_all : spf_c), q, ind, i}});
                            if (!ci.is_identity_spf()){factors(pl, lg, q, ci, i);}
                            if (cross){overlaps(t, lg, q);}
                        }
                    }
                }
                if (cross && t.nterms() == before)
                {
                    if (ind == c.nterms()){overlaps(t, t.add(g, o, {{one, q, 0, 0}}), q);}
                    else if (upper && c.is_identity_mf_at(ind)){overlaps(t, t.add(g, o, {{mf_identity, q, ind, 0}}), q);}
                }
            }
        }

        // a pair whose sets (or output) are empty contributes nothing
        bool empty(const pair &p) const
        {
            return m_sets[p.ket].size() == 0 || m_sets[p.bra].size() == 0 || (!m_out_shape.empty() && m_kind != statement::block && m_kind != statement::spf && m_out_shape[2 * p.row] * m_out_shape[2 * p.row + 1] == 0);
        }

        std::size_t group(linalg::opexpr::term_list &t, const pair &p) const
        {
            t.ket.push_back(p.ket);
            t.bra_set.push_back(p.bra);
            t.dims.insert(t.dims.end(), m_legs.begin() + m_nlegs * p.ket, m_legs.begin() + m_nlegs * (p.ket + 1));
            t.dims.insert(t.dims.end(), m_legs.begin() + m_nlegs * p.bra, m_legs.begin() + m_nlegs * (p.bra + 1));
            return t.ket.size() - 1;
        }

        static leg ref(linalg::opexpr::term_list &t, factor f, std::size_t kind, std::size_t q, std::size_t a, std::size_t b) { return {f, t.ref({{kind, q, a, b}})}; }

        // the single particle factors of sub-term i of term ci: children's spfs, or at a leaf its site operator
        template <typename CI>
        void factors(plan_type &pl, leg *lg, std::size_t q, const CI &ci, std::size_t i)
        {
            linalg::opexpr::term_list &t = pl.terms;
            const pair &p = m_pairs[q];
            if (p.site == nullptr){for (const auto &sp : ci.spf_indexing()[i]){if (lg[sp[0]].kind == factor::none){lg[sp[0]] = ref(t, factor::matrix, child_spf, q, sp[0], sp[1]);}} return;}
            const auto &ix = ci.spf_indexing()[i][0];
            const auto &op = (*p.site)[ix[0]][ix[1]].shared_op();
            constexpr bool grouped = linalg::indexed::lowers_to_grouped_gemm<backend>::value;
            if (grouped && op->kind() == ops::primitive_kind::diagonal){lg[0] = ref(t, factor::diagonal, site_diagonal, q, ix[0], ix[1]); return;}
            if (!grouped || op->size() > dense_site_max){lg[0] = ref(t, factor::general, site_general, q, ix[0], ix[1]); return;}
            std::size_t k = 0;
            while (k < m_copied.size() && m_copied[k] != op.get()){++k;}
            if (k == m_copied.size()){m_copied.push_back(op.get()); CALL_AND_HANDLE(pl.owned.push_back(op->todense()), "Failed to make a dense copy of a site operator.");}
            lg[0] = ref(t, factor::matrix, owned, k, 0, 0);
        }

        // the factors of sub-term i of the mean field term ci of the child f: the siblings' spfs and the parent's mean field
        template <typename CI>
        void mean_field_factors(linalg::opexpr::term_list &t, leg *lg, std::size_t q, const CI &ci, std::size_t i) const
        {
            const auto &mi = ci.mf_indexing()[i];
            for (const auto &sp : mi.sibling_indices()){if (lg[sp[0]].kind == factor::none){lg[sp[0]] = ref(t, factor::matrix, child_spf, q, sp[0], sp[1]);}}
            if (!m_pairs[q].op_p->is_identity_mf_at(mi.parent_index())){lg[m_nlegs - 1] = ref(t, factor::matrix, own_mf, q, mi.parent_index(), 0);}
        }

        // the mean field of term ind of an action, on the parent leg
        void parent(linalg::opexpr::term_list &t, leg *lg, std::size_t q, std::size_t ind) const
        {
            if (!m_pairs[q].op->is_identity_mf_at(ind)){lg[m_nlegs - 1] = ref(t, factor::matrix, own_mf, q, ind, 0);}
        }

        // the overlaps on the legs without a factor (but the open one): the children's (a bond's own) spf_id, the parent's mf_id
        void overlaps(linalg::opexpr::term_list &t, leg *lg, std::size_t q) const
        {
            const std::size_t L = m_nlegs;
            for (std::size_t j = 0; j < L; ++j)
            {
                if (j == t.open || lg[j].kind != factor::none){continue;}
                if (j + 1 == L){lg[j] = ref(t, factor::matrix, own_mf_id, q, 0, 0);}
                else if (m_pairs[q].site == nullptr){lg[j] = ref(t, factor::matrix, child_spf_id, q, j, 0);}
            }
        }

        // a dense term of pair q: the core of op, leg open (L: none), outputs outs (by index of the open leg), and the stacks: the
        // children's spf and the parent's mean field (the identity where the core has none, or its overlap across sets)
        void dense(linalg::opexpr::term_list &t, std::size_t q, std::size_t g, const op_node &op, std::size_t core_kind, std::size_t open, bool keeps, std::size_t key, const std::vector<std::size_t> &outs, bool cross) const
        {
            const std::size_t L = m_nlegs;
            t.dense.push_back({g, t.ref({{core_kind, q, 0, 0}}), open, key, t.data.size(), keeps});
            t.data.insert(t.data.end(), op.dense_child_dims().begin(), op.dense_child_dims().end());
            t.data.push_back(op.dense_width());
            t.data.insert(t.data.end(), outs.begin(), outs.end());
            for (std::size_t i = 0; i < L; ++i)
            {
                if (i == open){continue;}
                for (std::size_t j = 0; j < t.data[t.dense.back().first + i]; ++j)
                {
                    if (i + 1 < L){t.data.push_back(t.ref({{child_spf, q, i, j}}));}
                    else if (!op.is_identity_mf_at(j)){t.data.push_back(t.ref({{own_mf, q, j, 0}}));}
                    else{t.data.push_back(cross ? t.ref({{own_mf_id, q, 0, 0}}) : npos);}
                }
            }
        }

        // ---------------------------------------------------------------- the operands of a call
        // the operands, brought to the side the threads run on when they would otherwise race to move them (see prepare_inputs)
        void operands(const plan_type &pl, std::size_t nworkers)
        {
            const linalg::opexpr::term_list &t = pl.terms;
            const bool prepare = may_race<backend>(nworkers);
            const linalg::compute_side side = linalg::computeScope::active_compute_side();
            m_x.clear();
            for (const source &s : t.refs)
            {
                m_x.refs.push_back(resolve(pl, s));
                if (!prepare){continue;}
                if (s[0] == site_general){CALL_AND_RETHROW(prepare_input(*static_cast<const site_op *>(m_x.refs.back()), side));}
                else if (s[0] == site_diagonal){CALL_AND_RETHROW(prepare_input(*static_cast<const linalg::diagonal_matrix<T, backend> *>(m_x.refs.back()), side));}
                else{CALL_AND_RETHROW(prepare_input(*static_cast<const mat *>(m_x.refs.back()), side));}
            }
            m_x.sets = m_sets;
            if (prepare){for (const cstore &x : m_sets){CALL_AND_RETHROW(x.prepare_read(side));}}
            for (const source &s : t.outs)
            {
                if (s[0] == given){m_x.outs.push_back(m_outs[s[1]]); continue;}
                void *b = m_blocks[m_pairs[s[1]].first + (s[0] == own_spf || s[0] == own_spf_id ? 0 : 1 + m_open)];
                if (s[0] == own_spf || s[0] == own_spf_id){m_x.outs.push_back(spf_of(b, s[0] == own_spf ? s[2] : npos).storage());}
                else{m_x.outs.push_back(mf_of(b, s[0] == child_mf ? s[2] : npos).storage());}
            }
            for (const source &s : t.coeffs){m_x.coeffs.push_back(coefficient(s));}
        }

        const void *resolve(const plan_type &pl, const source &s) const
        {
            if (s[0] == owned){return &pl.owned[s[1]];}
            if (s[0] == given){return m_mats[s[1]];}
            const pair &p = m_pairs[s[1]];
            switch (s[0])
            {
            case child_spf: return &spf_of(m_blocks[p.first + 1 + s[2]], s[3]);
            case child_spf_id: return &spf_of(m_blocks[p.first + 1 + s[2]], npos);
            case own_mf: return &mf_of(m_blocks[p.first], s[2]);
            case own_mf_id: return &mf_of(m_blocks[p.first], npos);
            case site_general: return &(*p.site)[s[2]][s[3]];
            case site_diagonal: return &static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*(*p.site)[s[2]][s[3]].shared_op()).mat();
            case core: return &p.op->dense_tensor();
            default: return &p.op_p->dense_tensor();
            }
        }

        // spf k (npos: spf_id) and mean field k (npos: mf_id) of an environment block
        mat &spf_of(void *b, std::size_t k) const
        {
            if (m_observable){auto &o = *static_cast<observable_node_data<T, backend> *>(b); return k == npos ? o.spf_id() : o.spf(k);}
            auto &e = *static_cast<env_block *>(b);
            return k == npos ? e.spf_id() : e.spf(k);
        }
        mat &mf_of(void *b, std::size_t k) const { auto &e = *static_cast<env_block *>(b); return k == npos ? e.mf_id() : e.mf(k); }

        T coefficient(const source &s) const
        {
            if (s[0] == one){return T(1.0);}
            const pair &p = m_pairs[s[1]];
            const op_node &c = *p.op;
            const std::size_t ind = s[2], f = s[3];
            switch (s[0] & (times_term - 1))
            {
            case shift: return p.shift;
            case term_c: return T(c.coeff_at(ind));
            case mf_c: return T(c[ind].mf_coeff(f));
            case mf_identity:
            {
                T v(c[ind].nmf_terms() == 0 ? 1.0 : 0.0);
                for (std::size_t i = 0; i < c[ind].nmf_terms(); ++i){v += c[ind].mf_coeff(i);}
                return v;
            }
            default: break;
            }
            T v(0.0);
            if ((s[0] & (times_term - 1)) == spf_c){v = T(c[ind].spf_coeff(f));}
            else{for (std::size_t j = 0; j < c[ind].spf_coeff().size(); ++j){v += c[ind].spf_coeff(j);}}
            return (s[0] & times_term) ? v * T(c.coeff_at(ind)) : v;
        }

        statement m_kind = statement::spf;
        std::size_t m_open = npos, m_nlegs = 0;
        options m_opt;
        std::vector<pair> m_pairs;
        std::vector<void *> m_blocks;                   // each pair's environment block, then its children's (a bond's own again)
        bool m_observable = false;                      // whether the blocks are observable_node_data (else env_block)
        std::vector<cstore> m_sets;                     // the sets by slot, their legs m_legs[L slot ..], and the key of each slot
        std::vector<std::size_t> m_legs, m_slot;
        std::vector<store> m_outs;                      // the outputs given, and their shapes
        std::vector<std::size_t> m_out_shape;
        std::vector<const mat *> m_mats;
        std::vector<std::array<std::size_t, 2>> m_select;
        std::vector<std::size_t> m_key;
        mutable std::vector<const void *> m_copied;     // the site operators of the dense copies, while flattening
        linalg::opexpr::operands<T, backend> m_x;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_SOP_TERMS_HPP_
