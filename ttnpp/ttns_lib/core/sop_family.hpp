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

#ifndef PYTTN_TTNS_LIB_CORE_SOP_FAMILY_HPP_
#define PYTTN_TTNS_LIB_CORE_SOP_FAMILY_HPP_

#include <array>
#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <linalg/algebra/opexpr/symbols.hpp>
#include <common/work_dispatcher.hpp>
#include "../operators/sop_operator.hpp"
#include "../operators/site_operators/matrix_operators.hpp"
#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include "sop_env_node.hpp"
#include "block_pair_driver.hpp"
#include "prepare_inputs.hpp"
#include "contraction_plans.hpp"

namespace ttns
{
    template <typename T, typename B>
    class ms_sop_env_node_data;

    // x as a matrix: its as_matrix() view, or x itself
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

    template <typename X> struct is_ms_env : std::false_type {};
    template <typename T, typename B> struct is_ms_env<ms_sop_env_node_data<T, B>> : std::true_type {};

    // pair (r, k) of the operator node c (ms: of a multiset node, else c itself), and the set its ket reads
    template <bool ms, typename C> const auto &pair_info(const C &c, std::size_t r, std::size_t k) { if constexpr (ms){return c[r][k];} else{(void)r; (void)k; return c;} }
    template <bool ms, typename C> std::size_t pair_col(const C &c, std::size_t r, std::size_t k) { if constexpr (ms){return c[r][k].col();} else{(void)c; (void)r; (void)k; return 0;} }
    // set s of node data x (ms: x(s); else x or its node's data), or (input) of a vector of views
    template <bool ms, bool input, typename X>
    decltype(auto) set_at(const X &x, std::size_t s)
    {
        if constexpr (input){if constexpr (is_vector<X>::value){return (x[s]);} else{(void)s; return (x);}}
        else if constexpr (ms){return (x(s));}
        else if constexpr (has_as_matrix<X>::value){(void)s; return (x);}
        else{(void)s; return x();}
    }
    // the block of pair (r, k) of the environment node e
    template <typename E>
    decltype(auto) env_block(E &&e, std::size_t r, std::size_t k) { if constexpr (is_ms_env<std::decay_t<decltype(e())>>::value){return e()(r, k);} else{(void)r; (void)k; return e();} }
    template <typename X, typename = void> struct has_mf : std::false_type {};
    template <typename X> struct has_mf<X, std::void_t<decltype(std::declval<X &>().mf_id())>> : std::true_type {};
    // spf k or (mf) mean field k of an environment block (npos: the identity)
    template <typename X>
    auto &env_matrix(X &b, bool mf, std::size_t k)
    {
        if constexpr (has_mf<X>::value){if (mf){return k == std::size_t(-1) ? b.mf_id() : b.mf(k);}}
        return k == std::size_t(-1) ? b.spf_id() : b.spf(k);
    }

    // How an environment update runs: overlaps, threads and which set pairs it updates.
    struct update_options
    {
        bool compute_identity = false, update_all = true;
        std::size_t nthreads = 1;
        const multiset_action_selection *selection = nullptr;
        std::array<std::size_t, 2> block{{std::size_t(-1), std::size_t(-1)}};
    };

    // the set pairs an update of the operator node cinf runs over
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

    template <typename A, typename B>
    bool same_object(const A &a, const B &b) { return static_cast<const void *>(&a) == static_cast<const void *>(&b); }
    // the output res[row] of an action, and its number of rows (res a single output: res, one)
    template <typename R> decltype(auto) row_of(R &res, std::size_t row) { if constexpr (is_vector<R>::value){return (res[row]);} else{(void)row; return (res);} }
    template <typename R> std::size_t nrows(const R &res) { if constexpr (is_vector<R>::value){return res.size();} else{(void)res; return 1;} }

    // the operator of a statement with no site operators or energy shifts (a mean field or upper term)
    struct no_site_ops_t {};
    inline constexpr no_site_ops_t no_site_ops{};
    // The statements of a sum of product operator at a node over its set pairs, as opexpr term lists.
    template <typename T, typename backend>
    class sop_terms
    {
    public:
        using op_node = sttn_node_data<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        using site_ops = typename sop_operator<T, backend>::container_type;
        using plan_type = contraction_plan<T, backend>;
        using pair_list = std::vector<std::array<std::size_t, 2>>;
        using leg = linalg::opexpr::leg;
        using factor = linalg::opexpr::factor;
        using source = linalg::opexpr::source;
        using cstore = typename mat::const_storage_type;
        using store = typename mat::storage_type;
        static constexpr std::size_t npos = std::size_t(-1);

        // Whether pairs read as overlaps and only time dependent terms update.
        struct options
        {
            bool overlaps = false, time_dependent_only = false;
            std::size_t variant() const { return 2 * std::size_t(overlaps) + std::size_t(time_dependent_only); }
        };

        // the largest leaf dimension whose site operators the grouped gemm applies as dense copies
        static constexpr std::size_t dense_site_max = 128;
        // whether the site operator op is applied as a diagonal factor (where the grouped gemm lowers it)
        static bool as_diagonal(const site_op &op) { return linalg::indexed::lowers_to_grouped_gemm<backend>::value && op.shared_op()->kind() == ops::primitive_kind::diagonal; }
        // the diagonal of a diagonal site operator
        static const auto &diagonal_of(const site_op &op) { return static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*op.shared_op()).mat(); }

        // the site operators and energy shift of pair (row, ci) of the operator h (void: none)
        template <typename H>
        static std::pair<const site_ops *, T> ops_at(const H *h, std::size_t row, std::size_t ci)
        {
            if constexpr (std::is_same<H, no_site_ops_t>::value){(void)h; (void)row; (void)ci; return {nullptr, T(0.0)};}
            else if constexpr (std::is_same<H, site_ops>::value){(void)row; (void)ci; return {h, T(0.0)};}
            else if constexpr (has_pair_operators<H>::value){return {&h->mode_operators(row, ci), T(h->Eshift(row, ci))};}
            else{(void)row; (void)ci; return {&h->mode_operators(), T(h->Eshift())};}
        }
        // the pairs of the blocks cis of a selection, in scratch
        static const pair_list &selected_pairs(std::size_t row, const linalg::vector<std::size_t> *cis, pair_list &scratch)
        {
            scratch.assign(1, {{row, 0}});
            if (cis == nullptr){return scratch;}
            scratch.clear();
            for (std::size_t r = 0; r < cis->size(); ++r){if (scratch.empty() || scratch.back()[1] != (*cis)[r]){scratch.push_back({{row, (*cis)[r]}});}}
            return scratch;
        }

        // The statement of kind K (with_bra, with_dense: closed with a bra, with a dense core term) of the provider u through plan p on
        // nworkers threads, with ctx's scratch and the operand and key scratch x and k.
        template <plan_kind K, bool with_bra, bool with_dense, typename U>
        void evaluate(const U &u, linalg::indexed::context<T, backend> &ctx, plan_type &p, std::size_t nworkers, linalg::opexpr::operands<T, backend> &x, std::vector<std::size_t> &k)
        {
            CALL_AND_RETHROW((gather<K, with_bra, with_dense>(u)));
            binding(k);
            if (p.rebind(k)){CALL_AND_RETHROW(flatten(p)); CALL_AND_RETHROW(p.make());}
            CALL_AND_RETHROW((operands<K>(u, p, nworkers, x)));
            ctx.set_nthreads(nworkers);
            CALL_AND_RETHROW(p.evaluate(ctx, x));
        }

        // The terms of u flattened into pl with their operands x, for the generic lowering.
        template <plan_kind K, bool with_bra, bool with_dense, typename U>
        void expand(const U &u, plan_type &pl, linalg::opexpr::operands<T, backend> &x)
        {
            CALL_AND_RETHROW((gather<K, with_bra, with_dense>(u)));
            CALL_AND_RETHROW(flatten(pl));
            CALL_AND_RETHROW((operands<K>(u, pl, 1, x)));
        }
        // the row, block and term (npos: the identity) of the environment matrix an update's output source s names (given: row s[1])
        std::array<std::size_t, 3> output_of(const source &s) const
        {
            if (s[0] == given){return {{s[1], 0, npos}};}
            const pair &p = m_pairs[s[1]];
            return {{p.row, p.ci, s[0] == own_spf || s[0] == child_mf ? s[2] : npos}};
        }

    private:
        template <typename X, typename = void> struct has_nmodes : std::false_type {};
        template <typename X> struct has_nmodes<X, std::void_t<decltype(std::declval<const X &>().nmodes())>> : std::true_type {};
        template <typename H, typename = void> struct has_pair_operators : std::false_type {};
        template <typename H> struct has_pair_operators<H, std::void_t<decltype(std::declval<const H &>().mode_operators(std::size_t(0), std::size_t(0)))>> : std::true_type {};

        struct pair { std::size_t row, ci, col, ket, bra; const op_node *op, *op_p; const site_ops *site; T shift; };
        enum ref_kind : std::size_t { child_spf, child_spf_id, own_mf, own_mf_id, own_spf, own_spf_id, child_mf, child_mf_id, site_general, site_diagonal, owned, core, core_p, given };
        enum coeff_kind : std::size_t { one, shift, spf_c, spf_all, mf_c, mf_identity, term_c, times_term = 16 };

        // The pairs of u with their sets, energy shifts and site operators, and its outputs and selection.
        template <plan_kind K, bool with_bra, bool with_dense, typename U>
        void gather(const U &u)
        {
            constexpr bool ms = !std::is_same<typename U::cinf_type, op_node>::value, acts = K == plan_kind::action || K == plan_kind::bond;
            m_kind = K; m_bra = with_bra; m_dense = with_dense; m_open = u.m_o.open; m_opt = u.m_o.opt; m_nlegs = 0;
            m_pairs.clear(); m_sets.clear(); m_legs.clear(); m_slot.clear(); m_outs.clear(); m_out_shape.clear(); m_select.clear();
            const bool same = same_object(u.m_B, u.m_A);
            for (const auto &pr : u.m_pairs)
            {
                const std::size_t row = pr[0], ci = pr[1], col = pair_col<ms>(u.m_cinf, row, ci);
                const auto o = ops_at(u.m_h, row, ci);
                const std::size_t ket = set(set_at<ms, acts>(u.m_A, col), col, u.m_leaf), bra = set(set_at<ms, acts>(u.m_B, row), same ? row : row + npos / 2, u.m_leaf);
                m_pairs.push_back({row, ci, col, ket, bra, &pair_info<ms>(u.m_cinf, row, ci), u.m_o.parent != nullptr ? &pair_info<ms>(*u.m_o.parent, row, ci) : nullptr, u.m_leaf ? o.first : nullptr, T(o.second)});
            }
            if constexpr (acts)
            {
                // the output of each row the pairs write (a row outside them is left alone)
                for (std::size_t row = 0, q = 0; row < nrows(*u.m_res); ++row)
                {
                    while (q < u.m_pairs.size() && u.m_pairs[q][0] < row){++q;}
                    if (q == u.m_pairs.size() || u.m_pairs[q][0] != row){result_none(); continue;}
                    auto &&m = as_matrix_of(row_of(*u.m_res, row));
                    result(m, m.shape(0), m.shape(1));
                }
            }
            else if constexpr (K == plan_kind::leaf){for (auto &x : *u.m_res){result(x, x.shape(0), x.shape(1));}}
            else if constexpr (K == plan_kind::lower || K == plan_kind::upper)
            {
                // a lower node's kets are its sets times kets[col]
                if (u.m_o.kets != nullptr){for (const pair &p : m_pairs){m_sets[p.ket] = (*u.m_o.kets)[p.col].storage(); m_legs[m_nlegs * (p.ket + 1) - 1] = (*u.m_o.kets)[p.col].shape(1);}}
                select(*u.m_o.hinds, u.m_o.cis, *u.m_res);
            }
        }

        // The slot of the set x under key k.
        template <typename X>
        std::size_t set(const X &x, std::size_t k, bool one_leg)
        {
            for (std::size_t q = 0; q < m_slot.size(); ++q){if (m_slot[q] == k){return q;}}
            const auto &m = as_matrix_of(x);
            m_slot.push_back(k);
            m_sets.push_back(m.storage());
            const std::size_t first = m_legs.size();
            if constexpr (has_nmodes<X>::value){if (!one_leg && m_kind != plan_kind::bond){for (std::size_t j = 0; j < x.nmodes(); ++j){m_legs.push_back(x.dim(j));}}}
            if (m_legs.size() == first){m_legs.push_back(m.shape(0));}
            m_legs.push_back(m.shape(1));
            if (m_nlegs == 0){m_nlegs = m_legs.size() - first;}
            ASSERT(m_nlegs == m_legs.size() - first, "The sets of a node must have the same legs.");
            return m_slot.size() - 1;
        }

        template <typename X>
        void result(X &&x, std::size_t rows, std::size_t cols)
        {
            m_outs.push_back(x.storage());
            m_out_shape.insert(m_out_shape.end(), {rows, cols});
        }
        void result_none() { m_outs.emplace_back(); m_out_shape.insert(m_out_shape.end(), {0, 0}); }

        // The selected terms of the two site energy terms, into res.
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
                const std::size_t cols = m_kind == plan_kind::upper ? kb[L - 1] : ka[L - 1];
                CALL_AND_HANDLE(capacity_policy::reserve(res[r], rows * cols), "Failed to grow a two site energy term.");
                if constexpr (linalg::traits<R>::rank == 3){CALL_AND_HANDLE(res[r].resize(pre, ka[m_open], rows * cols / (pre * ka[m_open])), "Failed to resize a two site energy term.");}
                else{CALL_AND_HANDLE(res[r].resize(rows, cols), "Failed to resize a two site energy term.");}
                result(res[r], rows, cols);
            }
        }
        // what the terms are made of: the statement, options, pairs, outputs and selection
        void binding(std::vector<std::size_t> &k) const
        {
            k.assign({std::size_t(m_kind), std::size_t(m_bra), std::size_t(m_dense), m_open, m_opt.variant(), m_nlegs, m_pairs.size()});
            for (const pair &p : m_pairs)
            {
                k.insert(k.end(), {p.row, p.ci, p.col, p.ket, p.bra, p.op->uid(), p.op_p != nullptr ? p.op_p->uid() : 0, std::size_t(p.site != nullptr), std::size_t(p.shift != T(0.0))});
            }
            k.insert(k.end(), m_legs.begin(), m_legs.end());
            k.insert(k.end(), m_out_shape.begin(), m_out_shape.end());
            for (const auto &s : m_select){k.insert(k.end(), s.begin(), s.end());}
        }

        // ---------------------------------------------------------------- the terms
        void flatten(plan_type &pl)
        {
            linalg::opexpr::term_list &t = pl.terms;
            t.clear();
            pl.owned.clear();
            m_copied.clear();
            const std::size_t L = m_nlegs;
            const bool update = m_kind == plan_kind::spf || m_kind == plan_kind::mf || m_kind == plan_kind::leaf;
            t.nlegs = L;
            t.open = m_kind == plan_kind::mf || m_kind == plan_kind::upper ? m_open : (m_kind == plan_kind::action || m_kind == plan_kind::bond ? npos : L - 1);
            t.bra = m_bra;
            t.accumulate = m_kind == plan_kind::action || m_kind == plan_kind::bond;
            if (m_kind == plan_kind::lower || m_kind == plan_kind::upper){selected(pl); return;}
            std::size_t row = npos, row_out = npos;
            for (std::size_t q = 0; q < m_pairs.size(); ++q)
            {
                const pair &p = m_pairs[q];
                const op_node &c = *p.op;
                if (empty(p)){continue;}
                const std::size_t g = group(t, p);
                const bool cross = p.row != p.col || m_opt.overlaps;
                const std::size_t *ka = t.ket_legs(g), *kb = t.bra_legs(g);
                // an update's outputs, or an action's given by row
                const std::size_t f = t.open == npos ? L - 1 : t.open, orows = kb[f], ocols = ka[f];
                auto update_out = [&](std::size_t k, bool id, bool sparse)
                {
                    const std::size_t kind = m_kind == plan_kind::mf ? (id ? child_mf_id : child_mf) : (id ? own_spf_id : own_spf);
                    return t.output({{kind, q, k, 0}}, orows, ocols, sparse);
                };
                if (!update && p.row != row)
                {
                    row = p.row;
                    const source given_row{{given, row, 0, 0}};
                    row_out = t.output(given_row, m_out_shape[2 * row], m_out_shape[2 * row + 1], true);
                }
                if (update && cross && !m_opt.time_dependent_only){overlaps(t, t.add(g, update_out(0, true, true), {{one, q, 0, 0}}), q);}
                if ((m_kind == plan_kind::action || m_kind == plan_kind::bond) && p.shift != T(0.0))
                {
                    leg *lg = t.add(g, row_out, {{shift, q, 0, 0}});
                    if (cross){overlaps(t, lg, q);}
                }
                const auto sparse = c.sparse_range();
                const std::size_t first = m_kind == plan_kind::bond ? 0 : sparse[0];
                for (std::size_t ind = first; ind < c.nterms(); ++ind)
                {
                    if (m_kind == plan_kind::bond)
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
                    if (m_kind == plan_kind::spf || m_kind == plan_kind::leaf)
                    {
                        if (ci.is_identity_spf() || (m_opt.time_dependent_only && !ci.is_time_dependent())){continue;}
                        const std::size_t o = m_kind == plan_kind::spf ? update_out(ind, false, true) : t.output({{given, ind, 0, 0}}, m_out_shape[2 * ind], m_out_shape[2 * ind + 1], true);
                        spf_terms(pl, g, o, q, ind, 0, false, cross);
                    }
                    else if (m_kind == plan_kind::mf)
                    {
                        if (!ci.is_identity_mf()){mf_terms(t, g, update_out(ind, false, true), q, ind, cross);}
                    }
                    else{spf_terms(pl, g, row_out, q, ind, times_term, true, cross);}
                }
                // the dense section
                const op_node &core_node = m_kind == plan_kind::mf ? *p.op_p : c;
                const std::size_t width = m_kind == plan_kind::mf ? c.dense_mf_width() : c.dense_width();
                if (width == 0 || !m_dense || m_opt.time_dependent_only || m_kind == plan_kind::bond || p.site != nullptr){continue;}
                std::vector<std::size_t> outs;
                if (update){for (std::size_t w = 0; w < width; ++w){outs.push_back(update_out(w, false, false));}}
                else{outs.push_back(row_out);}
                dense(t, q, g, core_node, m_kind == plan_kind::mf ? core_p : core, update ? f : L, false, update ? q : p.row, outs, cross);
            }
        }

        // The two site energy terms: one output per selected term.
        void selected(plan_type &pl)
        {
            linalg::opexpr::term_list &t = pl.terms;
            const bool upper = m_kind == plan_kind::upper;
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
                    if (!m_dense){continue;}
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
                    if (upper && !c[ind].is_identity_mf()){mf_terms(t, g, o, q, ind, cross);}
                    else if (!upper){spf_terms(pl, g, o, q, ind, 0, false, cross);}
                }
                if (cross && t.nterms() == before)
                {
                    if (ind == c.nterms()){overlaps(t, t.add(g, o, {{one, q, 0, 0}}), q);}
                    else if (upper && c.is_identity_mf_at(ind)){overlaps(t, t.add(g, o, {{mf_identity, q, ind, 0}}), q);}
                }
            }
        }

        // the sub-terms of single particle term ind of pair q into output o (flags: or'd into the coefficient kind; with_parent: times
        // the term's mean field), an identity term being one sub-term of its summed coefficients
        void spf_terms(plan_type &pl, std::size_t g, std::size_t o, std::size_t q, std::size_t ind, std::size_t flags, bool with_parent, bool cross)
        {
            linalg::opexpr::term_list &t = pl.terms;
            const auto &ci = (*m_pairs[q].op)[ind];
            const bool identity = ci.is_identity_spf();
            for (std::size_t i = 0; i < (identity ? 1 : ci.nspf_terms()); ++i)
            {
                leg *lg = t.add(g, o, {{std::size_t(identity ? spf_all : spf_c) | flags, q, ind, i}});
                if (!identity){factors(pl, lg, q, ci, i);}
                if (with_parent){parent(t, lg, q, ind);}
                if (cross){overlaps(t, lg, q);}
            }
        }

        // the sub-terms of mean field term ind of pair q into output o
        void mf_terms(linalg::opexpr::term_list &t, std::size_t g, std::size_t o, std::size_t q, std::size_t ind, bool cross) const
        {
            const auto &ci = (*m_pairs[q].op)[ind];
            for (std::size_t i = 0; i < ci.nmf_terms(); ++i)
            {
                leg *lg = t.add(g, o, {{mf_c, q, ind, i}});
                mean_field_factors(t, lg, q, ci, i);
                if (cross){overlaps(t, lg, q);}
            }
        }

        // a pair whose sets or output are empty contributes nothing
        bool empty(const pair &p) const
        {
            return m_sets[p.ket].size() == 0 || m_sets[p.bra].size() == 0 || (!m_out_shape.empty() && m_kind != plan_kind::spf && m_kind != plan_kind::leaf && m_out_shape[2 * p.row] * m_out_shape[2 * p.row + 1] == 0);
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

        // the single particle factors of sub-term i of term ci
        template <typename CI>
        void factors(plan_type &pl, leg *lg, std::size_t q, const CI &ci, std::size_t i)
        {
            linalg::opexpr::term_list &t = pl.terms;
            const pair &p = m_pairs[q];
            if (p.site == nullptr){for (const auto &sp : ci.spf_indexing()[i]){if (lg[sp[0]].kind == factor::none){lg[sp[0]] = ref(t, factor::matrix, child_spf, q, sp[0], sp[1]);}} return;}
            const auto &ix = ci.spf_indexing()[i][0];
            const site_op &sop = (*p.site)[ix[0]][ix[1]];
            const auto &op = sop.shared_op();
            if (as_diagonal(sop)){lg[0] = ref(t, factor::diagonal, site_diagonal, q, ix[0], ix[1]); return;}
            if (!linalg::indexed::lowers_to_grouped_gemm<backend>::value || op->size() > dense_site_max){lg[0] = ref(t, factor::general, site_general, q, ix[0], ix[1]); return;}
            std::size_t k = 0;
            while (k < m_copied.size() && m_copied[k] != op.get()){++k;}
            if (k == m_copied.size()){m_copied.push_back(op.get()); CALL_AND_HANDLE(pl.owned.push_back(op->todense()), "Failed to make a dense copy of a site operator.");}
            lg[0] = ref(t, factor::matrix, owned, k, 0, 0);
        }

        // the factors of sub-term i of the mean field term ci of the child f
        template <typename CI>
        void mean_field_factors(linalg::opexpr::term_list &t, leg *lg, std::size_t q, const CI &ci, std::size_t i) const
        {
            const auto &mi = ci.mf_indexing()[i];
            for (const auto &sp : mi.sibling_indices()){if (lg[sp[0]].kind == factor::none){lg[sp[0]] = ref(t, factor::matrix, child_spf, q, sp[0], sp[1]);}}
            if (!m_pairs[q].op_p->is_identity_mf_at(mi.parent_index())){lg[m_nlegs - 1] = ref(t, factor::matrix, own_mf, q, mi.parent_index(), 0);}
        }

        // the mean field of term ind of an action
        void parent(linalg::opexpr::term_list &t, leg *lg, std::size_t q, std::size_t ind) const
        {
            if (!m_pairs[q].op->is_identity_mf_at(ind)){lg[m_nlegs - 1] = ref(t, factor::matrix, own_mf, q, ind, 0);}
        }

        // the overlaps on the legs without a factor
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

        // a dense term of pair q: the core of op, its outputs and stacks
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
        // the operands of u (its statement of kind K), brought to the side the threads run on
        template <plan_kind K, typename U>
        void operands(const U &u, const plan_type &pl, std::size_t nworkers, linalg::opexpr::operands<T, backend> &x)
        {
            const linalg::opexpr::term_list &t = pl.terms;
            const bool prepare = may_race<backend>(nworkers);
            const linalg::compute_side side = linalg::computeScope::active_compute_side();
            x.clear();
            for (const source &s : t.refs)
            {
                x.refs.push_back(resolve(u, pl, s));
                if (!prepare){continue;}
                if (s[0] == site_general){CALL_AND_RETHROW(prepare_input(*static_cast<const site_op *>(x.refs.back()), side));}
                else if (s[0] == site_diagonal){CALL_AND_RETHROW(prepare_input(*static_cast<const linalg::diagonal_matrix<T, backend> *>(x.refs.back()), side));}
                else{CALL_AND_RETHROW(prepare_input(*static_cast<const mat *>(x.refs.back()), side));}
            }
            x.sets = m_sets;
            if (prepare){for (const cstore &x : m_sets){CALL_AND_RETHROW(x.prepare_read(side));}}
            for (const source &s : t.outs)
            {
                if (s[0] == given){x.outs.push_back(m_outs[s[1]]); continue;}
                if constexpr (K == plan_kind::spf || K == plan_kind::mf)
                {
                    const pair &p = m_pairs[s[1]];
                    if (s[0] == own_spf || s[0] == own_spf_id){x.outs.push_back(env_matrix(u.block(p.row, p.ci), false, s[0] == own_spf ? s[2] : npos).storage());}
                    else{x.outs.push_back(env_matrix(u.child(m_open, p.row, p.ci), true, s[0] == child_mf ? s[2] : npos).storage());}
                }
            }
            for (const source &s : t.coeffs){x.coeffs.push_back(coefficient(s));}
        }

        template <typename U>
        const void *resolve(const U &u, const plan_type &pl, const source &s) const
        {
            if (s[0] == owned){return &pl.owned[s[1]];}
            const pair &p = m_pairs[s[1]];
            switch (s[0])
            {
            case site_general: return &(*p.site)[s[2]][s[3]];
            case site_diagonal: return &diagonal_of((*p.site)[s[2]][s[3]]);
            case core: return &p.op->dense_tensor();
            case core_p: return &p.op_p->dense_tensor();
            default: break;
            }
            if constexpr (U::has_env)
            {
                if (s[0] == child_spf || s[0] == child_spf_id){return &env_matrix(u.child(s[2], p.row, p.ci), false, s[0] == child_spf ? s[3] : npos);}
                return &env_matrix(u.block(p.row, p.ci), true, s[0] == own_mf ? s[2] : npos);
            }
            return nullptr;
        }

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

        plan_kind m_kind = plan_kind::spf;
        bool m_bra = false, m_dense = false;
        std::size_t m_open = npos, m_nlegs = 0;
        options m_opt;
        std::vector<pair> m_pairs;
        std::vector<cstore> m_sets;                     // the sets by slot
        std::vector<std::size_t> m_legs, m_slot;
        std::vector<store> m_outs;                      // the outputs given
        std::vector<std::size_t> m_out_shape;
        std::vector<std::array<std::size_t, 2>> m_select;
        mutable std::vector<const void *> m_copied;     // site operators of the dense copies
    };
    // The single particle matrices of an environment node, or the mean fields of a child node, as the target of their update.
    template <typename E, bool mf>
    struct env_target
    {
        E &node;
        template <bool m = mf, typename = std::enable_if_t<m>> std::size_t open() const { return node.child_id(); }   // a mean field's child leg
        template <typename S, typename = decltype(std::declval<const S &>().output(0, 0))>
        auto &operator()(const S &sp, std::size_t p, std::size_t t) const
        {
            const auto &o = sp.output(p, t);
            return env_matrix(env_block(node, o[0], o[1]), mf, o[2]);
        }
    };
    template <typename E> env_target<E, false> spfs(E &node) { return {node}; }
    template <typename E> env_target<E, true> mfs(E &node) { return {node}; }


    // The outputs of an action, one per row of its set pairs, as the target y[a] of its statement.
    template <typename R>
    struct action_rows
    {
        R &res;
        template <typename S> decltype(auto) operator()(const S &sp, std::size_t p, std::size_t t) const { return as_matrix_of(row_of(res, sp.output(p, t)[0])); }
        template <typename S> std::size_t key(const S &sp, std::size_t p) const { return sp.output(p, 0)[0]; }
    };
    template <typename R> action_rows<R> rows_of(R &res) { return {res}; }

    // The terms of an update as the generic lowering reads them: the engine's term list and operands, its outputs grouped by pair.
    template <typename T, typename backend>
    struct sop_expansion
    {
        using engine = sop_terms<T, backend>;
        static constexpr std::size_t npos = std::size_t(-1);

        engine e;
        typename engine::plan_type pl;
        linalg::opexpr::operands<T, backend> ops;
        std::vector<std::size_t> outputs{0}, terms, out_of;    // pair p: its outputs; output o: its terms; term list output: its output
        std::vector<std::array<std::size_t, 3>> names;          // output o: the row, block and term of the matrix it writes

        // The outputs of each pair: those of its terms in order, then those only its dense core writes (an action's row once per pair).
        void group()
        {
            const auto &tl = pl.terms;
            outputs.assign(1, 0); terms.clear(); names.clear(); out_of.assign(tl.outs.size(), npos);
            auto add = [&](std::size_t o, std::size_t first, std::size_t r)
            {
                const auto n = e.output_of(tl.outs[o]);
                for (std::size_t k = first; k < names.size(); ++k){if (names[k] == n){out_of[o] = k; return;}}
                out_of[o] = names.size(); names.push_back(n); terms.push_back(r);
            };
            for (std::size_t g = 0, r = 0; g < tl.ket.size(); ++g)
            {
                const std::size_t first = names.size(), L = tl.nlegs;
                for (; r < tl.nterms() && tl.group[r] == g; ++r)
                {
                    if (out_of[tl.out[r]] == npos || out_of[tl.out[r]] < first){add(tl.out[r], first, r);}
                    ASSERT(out_of[tl.out[r]] + 1 == names.size(), "The terms of an output are contiguous.");
                }
                for (const auto &d : tl.dense)
                {
                    for (std::size_t w = 0; d.group == g && w < (d.open < L ? tl.data[d.first + d.open] : 1); ++w)
                    {
                        const std::size_t o = tl.data[d.first + L + w];
                        if (o != npos && (out_of[o] == npos || out_of[o] < first)){add(o, first, r);}
                    }
                }
                outputs.push_back(names.size());
            }
            terms.push_back(tl.nterms());
        }

    };

    // What a statement has beyond its pairs, bra, ket and operator: how its pairs read and its threads, the leg left open (a mean field's
    // child, an upper term's), the parent's operator node (a mean field or upper term) and the terms it selects (hinds of the blocks cis,
    // null: block 0, and the kets of a lower node).
    template <typename T, typename backend, typename C>
    struct sop_options
    {
        typename sop_terms<T, backend>::options opt;
        std::size_t nthreads = 1, open = std::size_t(-1);
        const C *parent = nullptr;
        const linalg::vector<std::size_t> *hinds = nullptr, *cis = nullptr;
        const std::vector<linalg::matrix<T, backend>> *kets = nullptr;
    };

    // The shape of a statement over the SOP families: the legs its kron or tucker applies, what its target writes (the spfs (0) or mean
    // fields (1) of an environment node, the rows of an action (2), or else a provider's selected terms (3)), and its dense core's parts.
    template <typename O> struct kron_arity : std::integral_constant<std::size_t, 0> {};
    template <typename... F> struct kron_arity<linalg::opexpr::kron_t<F...>> : std::integral_constant<std::size_t, sizeof...(F)> {};
    template <typename W, typename... F> struct kron_arity<linalg::opexpr::tucker_t<W, F...>> : std::integral_constant<std::size_t, sizeof...(F)> {};
    template <typename X> struct writes : std::integral_constant<int, 3> {};
    template <typename E> struct writes<env_target<E, false>> : std::integral_constant<int, 0> {};
    template <typename E> struct writes<env_target<E, true>> : std::integral_constant<int, 1> {};
    template <typename R> struct writes<action_rows<R>> : std::integral_constant<int, 2> {};
    template <typename D> struct dense_shape { using bra = linalg::opexpr::none; static constexpr std::size_t arity = 0; };
    template <typename C, typename B, typename O, typename K> struct dense_shape<linalg::opexpr::term<C, B, O, K>> { using bra = B; static constexpr std::size_t arity = kron_arity<O>::value; };
    struct statement_shape { plan_kind kind; bool bra, dense; };

    // The provider of a statement over the set pairs of the operator node cinf at environment node env (E: a reference, env itself where it
    // is a view, or nullptr_t at a leaf with no environment), of bra B and ket A by the operator h (no_site_ops: none), into the outputs
    // res where it has them: the index and the coefficient, leg, set and core families of its statement.  Which statement (an spf or mean
    // field update, the action at env or (bond) on the bond above it, a lower or upper two site energy term or a leaf's site operators) is
    // read off the statement itself.
    template <typename T, typename backend, bool bond, typename C, typename E, typename BN, typename N, typename Op, typename R = int>
    class sop_update
    {
    public:
        using engine = sop_terms<T, backend>;
        using expansion_type = sop_expansion<T, backend>;
        using options_type = sop_options<T, backend, C>;
        using cinf_type = C;
        using mat = linalg::matrix<T, backend>;
        static constexpr std::size_t npos = std::size_t(-1);
        static constexpr bool has_env = !std::is_same<std::decay_t<E>, std::nullptr_t>::value;

        sop_update(const C &cinf, E env, const BN &B, const N &A, const typename engine::pair_list &pairs, const Op *h, const options_type &o, R *res)
            : m_cinf(cinf), m_env{std::forward<E>(env)}, m_B(B), m_A(A), m_pairs(pairs), m_h(h), m_leaf(!std::is_same<Op, no_site_ops_t>::value && at_leaf(m_env.x)), m_o(o), m_res(res) {}
        sop_update(const sop_update &) = delete;
        // the pairs p (a: their bras, b: their kets), the outputs t of a pair and the terms r of an output
        struct space
        {
            const sop_update *H;
            std::size_t npairs() const { return H->expansion().outputs.size() - 1; }
            std::size_t bra(std::size_t p) const { return p; }
            std::size_t ket(std::size_t p) const { return p; }
            std::array<std::size_t, 2> outputs_of(std::size_t p) const { const auto &x = H->expansion(); return {{x.outputs[p], x.outputs[p + 1]}}; }
            std::array<std::size_t, 2> terms_of(std::size_t o) const { const auto &x = H->expansion(); return {{x.terms[o], x.terms[o + 1]}}; }
            const std::array<std::size_t, 3> &output(std::size_t p, std::size_t t) const { const auto &x = H->expansion(); return x.names[x.outputs[p] + t]; }
            auto index() const { using namespace linalg::opexpr; return std::make_tuple(side<space, 0>{this}, side<space, 1>{this}, output_index<space>{this}, term_index<space>{this}); }
        };
        struct coeffs : linalg::opexpr::family<coeffs>
        {
            const sop_update *H;
            T coeff(std::size_t r) const { const auto &x = H->expansion(); return x.ops.coeffs[x.pl.terms.coeff[r]]; }
        };
        // the child legs, or the own mean field leg
        struct legs : linalg::opexpr::family<legs>
        {
            const sop_update *H;
            bool parent;
            std::size_t first() const { return parent ? H->expansion().pl.terms.nlegs - 1 : 0; }
            std::size_t nlegs() const { return parent ? 1 : H->expansion().pl.terms.nlegs - 1; }
            linalg::opexpr::leg_factor<T, backend, site_operator<T, backend>> factor(std::size_t r, std::size_t j) const
            {
                const auto &x = H->expansion();
                const linalg::opexpr::leg l = x.pl.terms.legs[x.pl.terms.nlegs * r + first() + j];
                const void *p = l.ref == npos ? nullptr : x.ops.refs[l.ref];
                using linalg::opexpr::factor;
                return {l.kind == factor::matrix ? static_cast<const mat *>(p) : nullptr, l.kind == factor::diagonal ? static_cast<const linalg::diagonal_matrix<T, backend> *>(p) : nullptr,
                        l.kind == factor::general ? static_cast<const site_operator<T, backend> *>(p) : nullptr};
            }
            // matrix k of the stack of leg j of dense term d (null: the identity)
            const mat *stack(std::size_t d, std::size_t j, std::size_t k) const
            {
                const auto &x = H->expansion();
                const auto &t = x.pl.terms;
                const std::size_t L = t.nlegs, o = t.dense[d].open, i = first() + j, *rd = t.data.data() + t.dense[d].first;
                std::size_t q = L + (o < L ? rd[o] : 1);
                for (std::size_t l = 0; l < i; ++l){if (l != o){q += rd[l];}}
                return rd[q + k] == npos ? nullptr : static_cast<const mat *>(x.ops.refs[rd[q + k]]);
            }
        };
        template <bool bra>
        struct sets : linalg::opexpr::family<sets<bra>>
        {
            struct block_ref { typename mat::const_storage_type s; const auto &storage() const { return s; } };
            const sop_update *H;
            block_ref block(std::size_t p) const { const auto &x = H->expansion(); return {x.ops.sets[bra ? x.pl.terms.bra_set[p] : x.pl.terms.ket[p]]}; }
            std::vector<std::size_t> legs(std::size_t p) const { const auto &t = H->expansion().pl.terms; const std::size_t *k = bra ? t.bra_legs(p) : t.ket_legs(p); return std::vector<std::size_t>(k, k + t.nlegs); }
            const sop_update &provider() const { return *H; }
            template <typename S> void bind(const S &s) const { H->bind(s); }
        };
        struct cores
        {
            const sop_update *H;
            const linalg::opexpr::term_list &t() const { return H->expansion().pl.terms; }
            std::size_t size() const { return t().dense.size(); }
            std::size_t pair(std::size_t d) const { return t().dense[d].group; }
            const mat &core(std::size_t d) const { return *static_cast<const mat *>(H->expansion().ops.refs[t().dense[d].core]); }
            std::vector<std::size_t> dims(std::size_t d) const { const std::size_t *k = t().data.data() + t().dense[d].first; return std::vector<std::size_t>(k, k + t().nlegs); }
            std::size_t output(std::size_t d, std::size_t w) const { const std::size_t o = t().data[t().dense[d].first + t().nlegs + w]; return o == npos ? npos : H->expansion().out_of[o] - H->expansion().outputs[t().dense[d].group]; }
        };

        // the selected two site energy terms as the target of their statement, one per output, and the leg they leave open
        struct selected
        {
            const sop_update *H;
            std::size_t open() const { return H->expansion().pl.terms.open; }
            template <typename S> auto &operator()(const S &sp, std::size_t p, std::size_t t) const { return (*H->m_res)[sp.output(p, t)[0]]; }
        };

        auto index() const { return m_space.index(); }
        selected terms() const { return {this}; }
        auto families() const { return std::make_tuple(coeffs{{}, this}, legs{{}, this, false}, legs{{}, this, true}, cores{this}); }
        auto blocks() const { return std::make_tuple(sets<true>{{}, this}, sets<false>{{}, this}); }

        // The kind of the statement S over these families, from its target, bra, kron arity and assignment, and whether it has a bra and
        // a dense core; a pattern the families do not describe is a compile error.
        template <typename S>
        static constexpr statement_shape shape_of()
        {
            using namespace linalg::opexpr;
            using X = std::decay_t<decltype(std::declval<S &>().target.x)>;
            using Rhs = std::decay_t<decltype(std::declval<S &>().rhs)>;
            static_assert(!std::is_same<decltype(Rhs::sum), none>::value, "A statement over the SOP families sums the terms of its pairs.");
            using term = decltype(decltype(Rhs::sum)::x);
            using D = dense_shape<decltype(Rhs::dense)>;
            constexpr bool bra = !std::is_same<decltype(term::bra), none>::value, dense = !std::is_same<decltype(Rhs::dense), none>::value;
            constexpr std::size_t n = kron_arity<decltype(term::op)>::value;
            constexpr int w = writes<X>::value;
            static_assert(w != 3 || std::is_same<X, selected>::value, "A statement over the SOP families writes spfs(env), mfs(env), rows_of(res) or S.terms().");
            static_assert(!bra || is_dag_type<decltype(term::bra)>::value, "The bra of a statement over the SOP families is dag(B[a]).");
            static_assert(bra == (w < 2), "An environment update closes with dag(B[a]); an action or two site energy term has no bra.");
            static_assert(S::op == (w == 2 ? assign::add : assign::set), "An environment update or two site energy term assigns (=); an action adds (+=).");
            static_assert(!dense || (D::arity == n && std::is_same<typename D::bra, decltype(term::bra)>::value), "The dense core term of a statement has the legs and bra of its sum.");
            static_assert(w == 3 ? (n == 1 || n == 2) : n == (w == 0 ? 1 : 2), "An spf update or lower term applies kron(hs[r]); a mean field update, action or upper term kron(hs[r], M[r]).");
            static_assert(has_env || (w == 3 && n == 1 && !dense), "A leaf's statement selects its kron(hs[r]) terms, with no dense core.");
            constexpr plan_kind k = w == 0 ? plan_kind::spf : w == 1 ? plan_kind::mf : w == 2 ? (bond ? plan_kind::bond : plan_kind::action) : !has_env ? plan_kind::leaf : n == 2 ? plan_kind::upper : plan_kind::lower;
            return {k, bra, dense};
        }

        // The statement s through today's term lists and the opexpr plan among the node plans s.plan (null: a transient plan), with the
        // scratch of the buffer s.ctx.
        template <typename S>
        void run(S &s) const
        {
            constexpr statement_shape sh = shape_of<S>();
            constexpr bool acts = sh.kind == plan_kind::action || sh.kind == plan_kind::bond, update = sh.kind == plan_kind::spf || sh.kind == plan_kind::mf;
            static_assert(!std::is_same<std::remove_pointer_t<decltype(s.plan)>, linalg::opexpr::no_plan>::value, "A statement over the SOP families names its node plans (null: none kept).");
            const std::size_t v = acts ? std::size_t(m_o.opt.overlaps) : update ? m_o.opt.variant() : 0;
            CALL_AND_RETHROW((s.ctx.terms.template evaluate<sh.kind, sh.bra, sh.dense>(*this, s.ctx.action_context, plan_of<sh.kind>(s.plan, v, s.ctx.transient_plan), total_worker_count(s.ctx.buf, m_o.nthreads), s.ctx.operands, s.ctx.key)));
        }

        // The terms of the statement s as the generic lowering reads them, made before it reads the families.
        template <typename S>
        void bind(const S &) const
        {
            constexpr statement_shape sh = shape_of<S>();
            m_x = std::make_unique<expansion_type>();
            CALL_AND_RETHROW((m_x->e.template expand<sh.kind, sh.bra, sh.dense>(*this, m_x->pl, m_x->ops)));
            m_x->group();
        }
        const expansion_type &expansion() const { ASSERT(m_x != nullptr, "A statement over the SOP families binds its provider before reading its families."); return *m_x; }

        // the environment block of pair (r, k), and that of child j (on a bond: the block itself)
        decltype(auto) block(std::size_t r, std::size_t k) const { return env_block(m_env.x, r, k); }
        decltype(auto) child(std::size_t j, std::size_t r, std::size_t k) const { if constexpr (bond){(void)j; return block(r, k);} else{return env_block(m_env.x[j], r, k);} }

    private:
        friend engine;
        // whether the site operators apply at env: a leaf below the statement (no environment: a leaf's own)
        template <typename X> static bool at_leaf(const X &e) { if constexpr (has_env){return !bond && e.is_leaf();} else{(void)e; return true;} }
        const C &m_cinf;
        template <typename X> struct held { X x; };
        mutable held<E> m_env;
        const BN &m_B;
        const N &m_A;
        const typename engine::pair_list &m_pairs;
        const Op *m_h;
        bool m_leaf;
        options_type m_o;
        R *m_res;
        space m_space{this};
        mutable std::unique_ptr<expansion_type> m_x;
    };

    // The provider of the statement over the set pairs of the operator node cinf at environment node env (nullptr: none, a leaf's site
    // operators), of bra B and ket A by the operator h (no_site_ops: none) with the options o, into res where the statement has outputs;
    // bond: the action on the bond above env.
    template <typename T, typename backend, bool bond = false, typename C, typename E, typename BN, typename N, typename H, typename R = int>
    auto sop(const C &cinf, E &&env, const BN &B, const N &A, const std::vector<std::array<std::size_t, 2>> &pairs, const H &h, const sop_options<T, backend, C> &o, R *res = nullptr)
    {
        return sop_update<T, backend, bond, C, E, BN, N, H, R>(cinf, std::forward<E>(env), B, A, pairs, &h, o, res);
    }

    template <typename Stmt, typename = void> struct has_provider : std::false_type {};
    template <typename Stmt> struct has_provider<Stmt, std::void_t<decltype(std::declval<const Stmt &>().rhs.sum.x.ket.f.provider())>> : std::true_type {};
} // namespace ttns

namespace linalg
{
    namespace opexpr
    {
        // A statement over the families of a provider (an SOP update or action, a matrix element block): the provider's fast path.
        template <typename Stmt>
        struct lowering<Stmt, std::enable_if_t<ttns::has_provider<Stmt>::value>>
        {
            template <typename S> static void run(S &s) { CALL_AND_RETHROW(s.rhs.sum.x.ket.f.provider().run(s)); }
        };
    } // namespace opexpr
} // namespace linalg

#endif // PYTTN_TTNS_LIB_CORE_SOP_FAMILY_HPP_
