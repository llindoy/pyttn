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

#ifndef PYTTN_TTNS_LIB_CORE_ENV_UPDATE_PROGRAM_HPP_
#define PYTTN_TTNS_LIB_CORE_ENV_UPDATE_PROGRAM_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <vector>

#include "multiset_action_program.hpp"

namespace ttns
{
    // The term lists of one environment update of one node, with its recorded programs: owned by whoever owns the node's
    // environment (see node_plans).  The lists are rebuilt when what they point at changes (the operator blocks, by uid, the set
    // pairs, the shapes or the options, or the owner's storage, by unbind), and a program is recorded for each structure of the
    // lists, so that operators of the same structure share one.
    template <typename T, typename backend>
    struct env_plan
    {
        // where a term's coefficient comes from (ind npos: an overlap, coefficient one)
        struct coefficient_source { std::size_t row, ci, ind, sub; };
        using mat = linalg::matrix<T, backend>;

        std::vector<std::size_t> key, structure;
        linalg::indexed::mode_chains<mat, site_operator<T, backend>, linalg::diagonal_matrix<T, backend>> chains;
        std::vector<T> coeffs;
        std::vector<coefficient_source> source;
        std::vector<std::size_t> cols, rows;      // the ket and bra set of each term
        std::vector<mat *> outputs;
        std::vector<std::size_t> offset, keys;    // the terms of output k are [offset[k], offset[k + 1])
        std::vector<std::size_t> shifted;         // the sets read with their legs cycled (conjugated, in place)
        std::vector<std::array<std::size_t, 3>> bra3, ket3;   // a mean field read in place: each term's bra and chain as (pre, f, post)
        site_operator_cache<T, backend> sites;    // the dense copies its leaf chains point at
        linalg::indexed::plan<T, backend> recorded;

        void clear(){key.clear(); recorded.clear();}
        // the storage the lists point at has moved: rebuild them, keeping the recorded programs
        void unbind(){key.clear();}
    };

    // The sparse terms of an environment update, every set pair and every sub-term, as one indexed statement.  A node has legs
    // 0..n-1 (its children) and n (its parent); an update leaves one leg f free:
    //
    //      single particle (f = n):   spf = sum_i c_i  B^H (O_{i,0} x ... x O_{i,n-1}) A
    //      mean field of child f:     mf  = sum_i c_i  B^H (O_{i,j != f} x M_i) A
    //
    // with B the bra set and A the ket set, O the spf of each child (the site operator at a leaf) and M the parent mean field.  Where
    // the grouped gemm lowers the statement the sets are read with their legs cycled to begin at f + 1 (so that f is last, as the
    // parent leg is), the chain taking the legs in the cycled order; elsewhere a mean field reads them as they are, the chain taking
    // the other legs in order, and contracts B with the chain over the legs before and after f (see in_place).  A pair read as an
    // overlap (one of different sets, or every pair when the bra is not the ket or the identity is asked for) has the overlaps spf_id
    // and mf_id where a sub-term has no operator, and gets its overlap output, every operator the overlap and coefficient one;
    // otherwise a leg with no operator takes no step.
    //
    // The term lists live in an env_plan the caller passes (one per node and kind of update, owned with the node's environment; none
    // gives a transient plan) and are rebuilt when its key changes.  The coefficients are read on every update, since the environment
    // of a time dependent operator holds them; a change records the program afresh.
    template <typename T, typename backend>
    class env_update_program
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        static constexpr size_type npos = size_type(-1);

        // Whether every pair reads as an overlap, and whether only the time dependent terms are updated (no overlaps then).
        struct options
        {
            bool overlaps = false;
            bool time_dependent_only = false;
            size_type variant() const { return 2 * size_type(overlaps) + size_type(time_dependent_only); }
        };

        using plan_type = env_plan<T, backend>;
        using coefficient_source = typename plan_type::coefficient_source;

        // the plan of a node used by a mean field (kind 0) or single particle (kind 1) update of these options
        static constexpr size_type nplans = 8;
        static size_type plan_index(size_type kind, options opt){return 4 * kind + opt.variant();}

        // The sparse single particle matrices of every pair of the branch node A (bra B), and the overlap matrices of the pairs read
        // as overlaps.  hspf is the environment node of A.
        template <bool ms, typename cinf_type, typename hnode, typename anode>
        void apply_spo(linalg::indexed::context<T, backend> &ctx, plan_type *plan, const cinf_type &cinf, hnode &hspf, const anode &B, const anode &A, const std::vector<std::array<size_t, 2>> &pairs, options opt = {})
        {
            using acc = env_access<ms>;
            try
            {
                if (pairs.empty()){return;}
                const size_type n = acc::set(A, pairs[0][0]).nmodes();
                CALL_AND_RETHROW((apply<ms>(ctx, plan, hspf, B, A, [&](size_type row, size_type ci, std::vector<size_type> &key){key.push_back(acc::info(cinf, row, ci).uid());}, n, pairs, opt, [&](size_type row, size_type ci){return acc::col(cinf, row, ci);},
                    [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain, auto &&)
                    {
                        const auto &c = acc::info(cinf, row, ci);
                        auto &&e = acc::block(hspf, row, ci);
                        if (cross && !opt.time_dependent_only){add_output(e.spf_id()); add_chain(npos, 0, [&](size_type j){return &acc::child(hspf, j, row, ci).spf_id();});}
                        const auto sparse = c.sparse_range();
                        for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                        {
                            if (c[ind].is_identity_spf() || c[ind].nspf_terms() == 0 || (opt.time_dependent_only && !c[ind].is_time_dependent())){continue;}
                            add_output(e.spf(ind));
                            for (size_type i = 0; i < c[ind].nspf_terms(); ++i)
                            {
                                add_chain(ind, i, [&](size_type j) -> const mat *
                                {
                                    for (const auto &sp : c[ind].spf_indexing()[i]){if (size_type(sp[0]) == j){return &acc::child(hspf, j, row, ci).spf(sp[1]);}}
                                    return cross ? &acc::child(hspf, j, row, ci).spf_id() : nullptr;
                                });
                            }
                        }
                    },
                    [&](size_type row, size_type ci, size_type ind, size_type sub){return T(acc::info(cinf, row, ci)[ind].spf_coeff(sub));})));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the sparse terms of a single particle operator update.");
            }
        }

        // The single particle matrices of every pair of the leaf node A (bra B), whose site operators are ops, and the overlap
        // matrices of the pairs read as overlaps.
        template <bool ms, typename op_type, typename cinf_type, typename hnode, typename anode>
        void apply_spo_leaf(linalg::indexed::context<T, backend> &ctx, plan_type *plan, const op_type &ops, const cinf_type &cinf, hnode &hspf, const anode &B, const anode &A, const std::vector<std::array<size_t, 2>> &pairs, options opt = {})
        {
            using acc = env_access<ms>;
            try
            {
                if (pairs.empty()){return;}
                CALL_AND_RETHROW((apply<ms>(ctx, plan, hspf, B, A, [&](size_type row, size_type ci, std::vector<size_type> &key){key.push_back(acc::info(cinf, row, ci).uid());}, 1, pairs, opt, [&](size_type row, size_type ci){return acc::col(cinf, row, ci);},
                    [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain, auto &&add_site_chain)
                    {
                        const auto &c = acc::info(cinf, row, ci);
                        auto &&e = acc::block(hspf, row, ci);
                        // the physical basis is shared by the sets, so the overlap is B^H A
                        if (cross && !opt.time_dependent_only){add_output(e.spf_id()); add_chain(npos, 0, [](size_type) -> const mat * {return nullptr;});}
                        for (size_type ind = 0; ind < c.nterms(); ++ind)
                        {
                            if (c[ind].is_identity_spf() || c[ind].nspf_terms() == 0 || (opt.time_dependent_only && !c[ind].is_time_dependent())){continue;}
                            add_output(e.spf(ind));
                            for (size_type i = 0; i < c[ind].nspf_terms(); ++i)
                            {
                                const auto &ix = c[ind].spf_indexing()[i][0];
                                add_site_chain(ind, i, acc::site_ops(ops, row, ci)[ix[0]][ix[1]], static_cast<const void *>(&ops));
                            }
                        }
                    },
                    [&](size_type row, size_type ci, size_type ind, size_type sub){return T(acc::info(cinf, row, ci)[ind].spf_coeff(sub));})));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the sparse terms of a leaf single particle operator update.");
            }
        }

        // The sparse mean field matrices of child mode of A (bra B), whose environment node is h, and the overlap matrices of the
        // pairs read as overlaps.  hinf and hinf_p are the contraction information of h and of its parent.
        template <bool ms, typename cinf_type, typename hnode, typename anode>
        void apply_mfo(linalg::indexed::context<T, backend> &ctx, plan_type *plan, const cinf_type &hinf, const cinf_type &hinf_p, hnode &h, const anode &B, const anode &A, size_type mode, const std::vector<std::array<size_t, 2>> &pairs, options opt = {})
        {
            using acc = env_access<ms>;
            try
            {
                if (pairs.empty()){return;}
                const size_type n = acc::set(A, pairs[0][0]).nmodes();
                auto &&E = h.parent();
                CALL_AND_RETHROW((apply<ms>(ctx, plan, E, B, A, [&](size_type row, size_type ci, std::vector<size_type> &key){key.insert(key.end(), {acc::info(hinf, row, ci).uid(), acc::info(hinf_p, row, ci).uid()});}, mode, pairs, opt, [&](size_type row, size_type ci){return acc::col(hinf, row, ci);},
                    [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain, auto &&)
                    {
                        const auto &c = acc::info(hinf, row, ci);
                        const auto &cp = acc::info(hinf_p, row, ci);
                        auto &&e = acc::block(h, row, ci);
                        if (cross && !opt.time_dependent_only)
                        {
                            add_output(e.mf_id());
                            add_chain(npos, 0, [&](size_type j) -> const mat * {return j == n ? &acc::block(E, row, ci).mf_id() : &acc::child(E, j, row, ci).spf_id();});
                        }
                        const auto sparse = c.sparse_range();
                        for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                        {
                            if (c[ind].is_identity_mf() || c[ind].nmf_terms() == 0 || (opt.time_dependent_only && !c[ind].is_time_dependent())){continue;}
                            add_output(e.mf(ind));
                            for (size_type it = 0; it < c[ind].nmf_terms(); ++it)
                            {
                                const auto &mi = c[ind].mf_indexing()[it];
                                const size_type pi = mi.parent_index();
                                add_chain(ind, it, [&](size_type j) -> const mat *
                                {
                                    if (j == n){return !cp.is_identity_mf_at(pi) ? &acc::block(E, row, ci).mf(pi) : (cross ? &acc::block(E, row, ci).mf_id() : nullptr);}
                                    for (const auto &sp : mi.sibling_indices()){if (size_type(sp[0]) == j){return &acc::child(E, j, row, ci).spf(sp[1]);}}
                                    return cross ? &acc::child(E, j, row, ci).spf_id() : nullptr;
                                });
                            }
                        }
                    },
                    [&](size_type row, size_type ci, size_type ind, size_type sub){return T(acc::info(hinf, row, ci)[ind].mf_coeff(sub));})));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the sparse terms of a mean field operator update.");
            }
        }

    private:

        // leg j of a set: its children, then its parent
        template <typename sdata>
        static size_type leg(const sdata &a, size_type j){return j < a.nmodes() ? a.dim(j) : a.size(1);}

        // Whether an update with leg free left open reads the sets as they are.  The grouped gemm applies a step as one product
        // whatever the legs around it, so there they are cycled (one transpose of each set) to leave free last.  The cpu applies a step
        // as one product per leading slice, so there a mean field keeps free in place: a step on the first leg or on the parent leg
        // (the last) is then one product, and the contraction with the bra one per slice of the legs before free.  Cycled, every step
        // past the first would be split into thin products with free, often a small physical leg, as their trailing dimension.
        static constexpr bool cycled_layout = linalg::indexed::lowers_to_grouped_gemm<backend>::value;
        static bool in_place(size_type free, size_type n){return !cycled_layout && free != n;}

        // the sets of node A with their legs cycled to begin at free + 1, into cycled
        template <bool ms, typename anode>
        static void cycle(const anode &A, const std::vector<size_type> &which, size_type free, std::deque<mat> &cycled)
        {
            if (cycled.size() < which.size()){cycled.resize(which.size());}
            for (size_type k = 0; k < which.size(); ++k)
            {
                const auto &a = env_access<ms>::set(A, which[k]);
                const auto am = a.as_matrix();
                size_type pre = 1;
                for (size_type j = 0; j <= free; ++j){pre *= a.dim(j);}
                const size_type post = am.size() / pre, af = a.dim(free);
                CALL_AND_HANDLE(cycled[k].resize(am.size() / af, af), "Failed to resize a cycled set.");
                auto c = cycled[k].reinterpret_shape(post, pre);
                CALL_AND_HANDLE(c = linalg::trans(am.reinterpret_shape(pre, post)), "Failed to cycle the legs of a set.");
            }
        }

        // the conjugates of the sets of node B, into conj
        template <bool ms, typename anode>
        static void conjugate(const anode &B, const std::vector<size_type> &which, std::deque<mat> &conj)
        {
            if (conj.size() < which.size()){conj.resize(which.size());}
            for (size_type k = 0; k < which.size(); ++k)
            {
                const auto bm = env_access<ms>::set(B, which[k]).as_matrix();
                CALL_AND_HANDLE(conj[k].resize(bm.shape(0), bm.shape(1)), "Failed to resize a conjugated set.");
                CALL_AND_HANDLE(conj[k] = linalg::conj(bm), "Failed to conjugate a set.");
            }
        }

        // plan null: a transient plan, built for this call alone
        template <bool ms, typename enode, typename anode, typename Uid, typename Col, typename Enumerate, typename Coeff>
        void apply(linalg::indexed::context<T, backend> &ctx, plan_type *plan, enode &E, const anode &B, const anode &A, Uid &&uid_of, size_type free,
                   const std::vector<std::array<size_t, 2>> &pairs, options opt, Col &&col_of, Enumerate &&enumerate, Coeff &&coeff)
        {
            using namespace linalg::indexed;
            using acc = env_access<ms>;
            if (plan == nullptr){m_transient.clear(); plan = &m_transient;}
            plan_type &l = *plan;
            const size_type n = acc::set(A, pairs[0][0]).nmodes();
            const bool bra = acc::node(B) != acc::node(A);
            (void)E;

            // what the lists were built for: the options, the shapes, the set pairs and their operator blocks (by uid)
            m_key.assign({free, opt.variant(), pairs.size()});
            acc::shape(A, m_key);
            acc::shape(B, m_key);
            for (const auto &pr : pairs){m_key.insert(m_key.end(), {size_type(pr[0]), size_type(pr[1])});}
            const size_type nshape = m_key.size();
            for (const auto &pr : pairs){uid_of(pr[0], pr[1], m_key);}
            bool changed = false;
            if (m_key != l.key)
            {
                CALL_AND_RETHROW((build<ms>(l, B, A, free, pairs, opt, col_of, enumerate)));
                l.key.swap(m_key);
                l.coeffs.assign(l.source.size(), T(0.0));
                changed = true;
            }
            if (l.source.empty()){return;}

            // the coefficients (read on every update, as a time dependent operator changes them), and the structure of the lists
            for (size_type t = 0; t < l.source.size(); ++t)
            {
                const coefficient_source &s = l.source[t];
                const T v = s.ind == npos ? T(1.0) : coeff(s.row, s.ci, s.ind, s.sub);
                if (v != l.coeffs[t]){l.coeffs[t] = v; changed = true;}
            }
            if (changed)
            {
                l.structure.assign(l.key.begin(), l.key.begin() + nshape);
                l.chains.structure(l.structure);
                for (const auto *v : {&l.offset, &l.keys, &l.cols, &l.rows, &l.shifted}){l.structure.push_back(v->size()); l.structure.insert(l.structure.end(), v->begin(), v->end());}
                for (const T &c : l.coeffs){linalg::indexed::append_bits(l.structure, c);}
                l.recorded.select(l.structure);
            }

            // when the free leg is not the last: the sets with their legs cycled to begin at free + 1 (the bra's too when it is not the
            // ket), or in place the conjugated bra sets, once for every term
            const bool shifted = free != n && !in_place(free, n);
            if (free != n)
            {
                if (!shifted){CALL_AND_RETHROW(conjugate<ms>(B, l.shifted, m_cycled_bra));}
                else
                {
                    CALL_AND_RETHROW(cycle<ms>(A, l.shifted, free, m_cycled));
                    if (bra){CALL_AND_RETHROW(cycle<ms>(B, l.shifted, free, m_cycled_bra));}
                }
                m_index.assign(*std::max_element(l.shifted.begin(), l.shifted.end()) + 1, npos);
                for (size_type k = 0; k < l.shifted.size(); ++k){m_index[l.shifted[k]] = k;}
            }

            // set s as it is read: the set itself, or its cycled copy
            struct sets
            {
                using value_type = mat;
                const anode &A;
                const std::vector<size_type> &which, &index;
                const std::deque<mat> &cycled;
                bool shifted;
                linalg::reinterpreted_tensor<const T, 2, backend> operator[](size_type t) const
                {
                    if (!shifted){const auto &m = acc::set(A, which[t]).as_matrix(); return m.reinterpret_shape(m.shape(0), m.shape(1));}
                    const mat &m = cycled[index[which[t]]];
                    return m.reinterpret_shape(m.shape(0), m.shape(1));
                }
            };
            const sets X{A, l.cols, m_index, m_cycled, shifted}, Y{B, l.rows, m_index, bra ? m_cycled_bra : m_cycled, shifted};
            struct outputs
            {
                using value_type = mat;
                const std::vector<mat *> &o;
                mat &operator[](size_type k) const { return *o[k]; }
            } R{l.outputs};

            const index_set t{l.coeffs.size()};
            const segments seg{t, l.offset, l.keys};
            const auto c = coefficients(t, l.coeffs);
            if constexpr (!cycled_layout)
            {
                // in place: each ket set as a column, the chain over every leg but free, contracted with the conjugated bra over the
                // legs before and after free
                if (in_place(free, n))
                {
                    struct columns
                    {
                        using value_type = mat;
                        const anode &A;
                        const std::vector<size_type> &which;
                        linalg::reinterpreted_tensor<const T, 2, backend> operator[](size_type t) const { const auto &m = acc::set(A, which[t]).as_matrix(); return m.reinterpret_shape(m.size(), 1); }
                    } Xc{A, l.cols};
                    struct slices
                    {
                        using value_type = linalg::tensor<T, 3, backend>;
                        const std::vector<size_type> &which, &index;
                        const std::deque<mat> &conj;
                        const std::vector<std::array<size_type, 3>> &shape;
                        linalg::reinterpreted_tensor<const T, 3, backend> operator[](size_type t) const { const auto &d = shape[t]; return conj[index[which[t]]].reinterpret_shape(d[0], d[1], d[2]); }
                    } Y3{l.rows, m_index, m_cycled_bra, l.bra3};
                    CALL_AND_RETHROW(evaluate(ctx, l.recorded, into(R)[seg] = sum(t, c[t] * tensordot(family(t, Y3)[t], reshape(mode_chain(family(t, Xc)[t], l.chains), l.ket3), axes(0, 2), axes(0, 2)))));
                    return;
                }
            }
            CALL_AND_RETHROW(evaluate(ctx, l.recorded, into(R)[seg] = sum(t, c[t] * (adjoint(family(t, Y)[t]) * mode_chain(family(t, X)[t], l.chains)))));

        }

        template <bool ms, typename anode, typename Col, typename Enumerate>
        void build(plan_type &l, const anode &B, const anode &A, size_type free, const std::vector<std::array<size_t, 2>> &pairs, options opt, Col &&col_of, Enumerate &&enumerate)
        {
            using acc = env_access<ms>;
            const size_type n = acc::set(A, pairs[0][0]).nmodes(), L = n + 1;
            l.chains.clear(); l.coeffs.clear(); l.source.clear(); l.cols.clear(); l.rows.clear(); l.outputs.clear(); l.keys.clear(); l.shifted.clear();
            l.bra3.clear(); l.ket3.clear();
            // where free sits among the legs the chains read (last, unless in place), and leg s of the others in that order
            const bool inplace = in_place(free, n);
            const size_type pf = inplace ? free : n;
            auto layout_leg = [&](size_type s){return inplace ? (s < free ? s : s + 1) : (free + 1 + s) % L;};
            l.offset.assign(1, 0);
            std::vector<char> used;
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1], col = col_of(row, ci);
                const auto &a = acc::set(A, col);
                const auto &b = acc::set(B, row);
                // an empty block (a set with no active storage) contributes nothing
                if (a.size(0) * a.size(1) == 0 || b.size(0) * b.size(1) == 0){continue;}
                ASSERT(a.nmodes() == n && b.nmodes() == n, "The sets of a node must have the same children.");
                if (used.size() <= std::max(row, col)){used.resize(std::max(row, col) + 1, 0);}
                used[row] = used[col] = 1;

                auto add_output = [&](mat &out)
                {
                    l.keys.push_back(l.outputs.size());
                    l.outputs.push_back(&out);
                    l.offset.push_back(l.source.size());
                };
                auto close = [&](size_type ind, size_type sub)
                {
                    l.chains.close();
                    l.source.push_back({row, ci, ind, sub});
                    l.cols.push_back(col);
                    l.rows.push_back(row);
                    l.offset.back() = l.source.size();
                    if (inplace)
                    {
                        // the chain leaves every leg but free in the bra's dimension
                        size_type pre = 1, post = 1;
                        for (size_type j = 0; j < L; ++j){if (j < free){pre *= leg(b, j);} else if (j > free){post *= leg(b, j);}}
                        l.bra3.push_back({{pre, leg(b, free), post}});
                        l.ket3.push_back({{pre, leg(a, free), post}});
                    }
                };
                // a sub-term (ind npos: the overlap) whose operator on leg j is op(j), null for the identity
                auto add_chain = [&](size_type ind, size_type sub, auto &&op)
                {
                    m_ops.assign(L, nullptr);
                    bool later = false;
                    for (size_type s = 0; s + 1 < L; ++s)
                    {
                        const size_type j = layout_leg(s);
                        m_ops[j] = op(j);
                        later = later || (m_ops[j] != nullptr && s != 0);
                    }
                    // the grouped gemm applies a chain over every leg as one product a step, so there the legs a sub-term acting past
                    // its first does not act on get identity steps
                    const bool every = linalg::indexed::lowers_to_grouped_gemm<backend>::value && later;
                    size_type npre = 1;
                    for (size_type s = 0; s + 1 < L; ++s)
                    {
                        if (s == pf){npre *= leg(a, free);}
                        const size_type j = layout_leg(s), da = leg(a, j), db = leg(b, j);
                        size_type npost = s < pf ? leg(a, free) : 1;
                        for (size_type u = s + 1; u + 1 < L; ++u){npost *= leg(a, layout_leg(u));}
                        if (m_ops[j] != nullptr){l.chains.add(*m_ops[j], npre, da, db, npost);}
                        else if (every){l.chains.add(m_identities(da), npre, da, npost);}
                        npre *= db;
                    }
                    close(ind, sub);
                };
                // a leaf sub-term: its site operator on the physical leg (a diagonal step or a dense copy where the grouped gemm
                // applies it, otherwise the operator itself)
                auto add_site_chain = [&](size_type ind, size_type sub, const site_op &op, const void *owner)
                {
                    const size_type d = a.dim(0), npost = a.size(1);
                    bool added = false;
                    if constexpr (linalg::indexed::lowers_to_grouped_gemm<backend>::value)
                    {
                        const auto &p = op.shared_op();
                        if (p->kind() == ops::primitive_kind::diagonal){l.chains.add_diagonal(static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*p).mat(), 1, d, npost); added = true;}
                        else if (d <= multiset_leaf_batch_max_dimension){l.chains.add(l.sites(owner, op), 1, d, npost); added = true;}
                    }
                    if (!added){l.chains.add_general(op, d, d, npost);}
                    close(ind, sub);
                };
                enumerate(row, ci, row != col || opt.overlaps, add_output, add_chain, add_site_chain);
            }
            if (free != n){for (size_type s = 0; s < used.size(); ++s){if (used[s]){l.shifted.push_back(s);}}}
        }

        plan_type m_transient;
        std::deque<mat> m_cycled, m_cycled_bra;
        std::vector<size_type> m_key, m_index;
        std::vector<const mat *> m_ops;
        identity_cache<T, backend> m_identities;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_ENV_UPDATE_PROGRAM_HPP_
