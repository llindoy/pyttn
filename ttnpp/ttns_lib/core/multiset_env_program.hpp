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

#ifndef PYTTN_TTNS_LIB_CORE_MULTISET_ENV_PROGRAM_HPP_
#define PYTTN_TTNS_LIB_CORE_MULTISET_ENV_PROGRAM_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <vector>

#include "multiset_action_program.hpp"

namespace ttns
{
    // The sparse terms of a multiset environment update, every set pair and every sub-term, as one indexed statement.  A node has
    // legs 0..n-1 (its children) and n (its parent); an update leaves one leg f free:
    //
    //      single particle (f = n):   spf = sum_i c_i  B^H (O_{i,0} x ... x O_{i,n-1}) A
    //      mean field of child f:     mf  = sum_i c_i  B^H (O_{i,j != f} x M_i) A
    //
    // with B the bra set and A the ket set, each read with its legs cycled to begin at f + 1 (so that f is last, as the parent leg
    // is), O the spf of each child and M the parent mean field (the overlaps spf_id and mf_id on a pair of different sets, no step
    // for the identity), the chain taking the legs in the cycled order.  A pair of different sets also gets its overlap, every
    // operator the overlap and coefficient one.
    //
    // The lists are kept per environment node until the node, its layout, the operator or the set pairs change, and each node's
    // statement replays its own recorded program (a slot of the context).  The coefficients are read on every update, since the
    // environment of a time dependent operator holds them; a change takes a new structure key.
    template <typename T, typename backend>
    class multiset_env_program
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        static constexpr size_type npos = size_type(-1);

        // Which pairs read as overlaps (every pair when the bra is not the ket or the identity is asked for, otherwise those of
        // different sets), and whether only the time dependent terms are updated (no overlaps then).
        struct options
        {
            bool overlaps = false;
            bool time_dependent_only = false;
            size_type variant() const { return 1 + 2 * size_type(overlaps) + 4 * size_type(time_dependent_only); }
        };

        void clear(){m_lists.clear();}

        // The sparse single particle matrices of every pair of the branch node A (bra B), and the overlap matrices of the pairs that
        // read as overlaps.  hspf is the environment node of A.
        template <typename cinf_type, typename hnode, typename anode>
        void apply_spo(linalg::indexed::context<T, backend> &ctx, const cinf_type &cinf, hnode &hspf, const anode &B, const anode &A, const std::vector<std::array<size_t, 2>> &pairs, options opt = {})
        {
            try
            {
                if (pairs.empty()){return;}
                const size_type n = A(pairs[0][0]).nmodes();
                CALL_AND_RETHROW(apply(ctx, 8 * hspf.id() + opt.variant(), hspf, hspf, B, A, &cinf, n, pairs, opt, [&](size_type row, size_type ci){return size_type(cinf[row][ci].col());},
                    [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain, auto &&)
                    {
                        const auto &c = cinf[row][ci];
                        auto &&e = hspf()(row, ci);
                        if (cross && !opt.time_dependent_only){add_output(e.spf_id()); add_chain(npos, 0, [&](size_type j){return &hspf[j]()(row, ci).spf_id();});}
                        const auto sparse = c.sparse_range();
                        for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                        {
                            if (c[ind].is_identity_spf() || c[ind].nspf_terms() == 0 || (opt.time_dependent_only && !c[ind].is_time_dependent())){continue;}
                            add_output(e.spf(ind));
                            for (size_type i = 0; i < c[ind].nspf_terms(); ++i)
                            {
                                add_chain(ind, i, [&](size_type j) -> const mat *
                                {
                                    for (const auto &sp : c[ind].spf_indexing()[i]){if (size_type(sp[0]) == j){return &hspf[j]()(row, ci).spf(sp[1]);}}
                                    return cross ? &hspf[j]()(row, ci).spf_id() : nullptr;
                                });
                            }
                        }
                    },
                    [&](size_type row, size_type ci, size_type ind, size_type sub){return T(cinf[row][ci][ind].spf_coeff(sub));}));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the sparse terms of a multiset single particle operator update.");
            }
        }

        // The single particle matrices of every pair of the leaf node A (bra B), whose site operators are ops, and the overlap
        // matrices of the pairs that read as overlaps.
        template <typename op_type, typename cinf_type, typename hnode, typename anode>
        void apply_spo_leaf(linalg::indexed::context<T, backend> &ctx, const op_type &ops, const cinf_type &cinf, hnode &hspf, const anode &B, const anode &A, const std::vector<std::array<size_t, 2>> &pairs, options opt = {})
        {
            try
            {
                if (pairs.empty()){return;}
                CALL_AND_RETHROW(apply(ctx, 8 * hspf.id() + opt.variant(), hspf, hspf, B, A, &cinf, 1, pairs, opt, [&](size_type row, size_type ci){return size_type(cinf[row][ci].col());},
                    [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain, auto &&add_site_chain)
                    {
                        const auto &c = cinf[row][ci];
                        auto &&e = hspf()(row, ci);
                        // the physical basis is shared by the sets, so the overlap is B^H A
                        if (cross && !opt.time_dependent_only){add_output(e.spf_id()); add_chain(npos, 0, [](size_type) -> const mat * {return nullptr;});}
                        for (size_type ind = 0; ind < c.nterms(); ++ind)
                        {
                            if (c[ind].is_identity_spf() || c[ind].nspf_terms() == 0 || (opt.time_dependent_only && !c[ind].is_time_dependent())){continue;}
                            add_output(e.spf(ind));
                            for (size_type i = 0; i < c[ind].nspf_terms(); ++i)
                            {
                                const auto &ix = c[ind].spf_indexing()[i][0];
                                add_site_chain(ind, i, ops.mode_operators()[row][ci][ix[0]][ix[1]], &ops);
                            }
                        }
                    },
                    [&](size_type row, size_type ci, size_type ind, size_type sub){return T(cinf[row][ci][ind].spf_coeff(sub));}));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the sparse terms of a multiset leaf single particle operator update.");
            }
        }

        // The sparse mean field matrices of child mode of A, whose environment node is h, and the overlap matrices of the pairs of
        // different sets.  hinf and hinf_p are the contraction information of h and of its parent.
        template <typename cinf_type, typename hnode, typename anode>
        void apply_mfo(linalg::indexed::context<T, backend> &ctx, const cinf_type &hinf, const cinf_type &hinf_p, hnode &h, const anode &A, size_type mode, const std::vector<std::array<size_t, 2>> &pairs)
        {
            try
            {
                if (pairs.empty()){return;}
                const size_type n = A(pairs[0][0]).nmodes();
                auto &E = h.parent();
                CALL_AND_RETHROW(apply(ctx, 8 * h.id(), E, h, A, A, &hinf, mode, pairs, options{}, [&](size_type row, size_type ci){return size_type(hinf[row][ci].col());},
                    [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain, auto &&)
                    {
                        const auto &c = hinf[row][ci];
                        const auto &cp = hinf_p[row][ci];
                        auto &&e = h()(row, ci);
                        if (cross)
                        {
                            add_output(e.mf_id());
                            add_chain(npos, 0, [&](size_type j) -> const mat * {return j == n ? &E()(row, ci).mf_id() : &E[j]()(row, ci).spf_id();});
                        }
                        const auto sparse = c.sparse_range();
                        for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                        {
                            if (c[ind].is_identity_mf() || c[ind].nmf_terms() == 0){continue;}
                            add_output(e.mf(ind));
                            for (size_type it = 0; it < c[ind].nmf_terms(); ++it)
                            {
                                const auto &mi = c[ind].mf_indexing()[it];
                                const size_type pi = mi.parent_index();
                                add_chain(ind, it, [&](size_type j) -> const mat *
                                {
                                    if (j == n){return !cp.is_identity_mf_at(pi) ? &E()(row, ci).mf(pi) : (cross ? &E()(row, ci).mf_id() : nullptr);}
                                    for (const auto &sp : mi.sibling_indices()){if (size_type(sp[0]) == j){return &E[j]()(row, ci).spf(sp[1]);}}
                                    return cross ? &E[j]()(row, ci).spf_id() : nullptr;
                                });
                            }
                        }
                    },
                    [&](size_type row, size_type ci, size_type ind, size_type sub){return T(hinf[row][ci][ind].mf_coeff(sub));}));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the sparse terms of a multiset mean field operator update.");
            }
        }

    private:
        // where a term's coefficient comes from (ind npos: an overlap, coefficient one)
        struct coefficient_source { size_type row, ci, ind, sub; };

        struct lists
        {
            std::vector<size_type> key;
            linalg::indexed::mode_chains<mat, site_op, linalg::diagonal_matrix<T, backend>> chains;
            std::vector<T> coeffs;
            std::vector<coefficient_source> source;
            std::vector<size_type> cols, rows;        // the ket and bra set of each term
            std::vector<mat *> outputs;
            std::vector<size_type> offset, keys;      // the terms of output k are [offset[k], offset[k + 1])
            std::vector<size_type> shifted;           // the sets read with their legs cycled
            site_operator_cache<T, backend> sites;    // the dense copies its leaf chains point at
            linalg::indexed::structure_key structure{0};
        };

        // leg j of a set: its children, then its parent
        template <typename sdata>
        static size_type leg(const sdata &a, size_type j){return j < a.nmodes() ? a.dim(j) : a.size(1);}

        template <typename P>
        static size_type key_of(const P *p) { return reinterpret_cast<size_type>(static_cast<const void *>(p)); }

        template <typename enode, typename onode, typename anode, typename Col, typename Enumerate, typename Coeff>
        void apply(linalg::indexed::context<T, backend> &ctx, size_type slot, enode &E, onode &O, const anode &B, const anode &A, const void *cinf, size_type free,
                   const std::vector<std::array<size_t, 2>> &pairs, options opt, Col &&col_of, Enumerate &&enumerate, Coeff &&coeff)
        {
            using namespace linalg::indexed;
            if (m_lists.size() <= slot){m_lists.resize(slot + 1);}
            lists &l = m_lists[slot];
            const size_type n = A(pairs[0][0]).nmodes();

            // what the lists were built for: the objects, and per pair its environment blocks
            m_key.assign({key_of(&A()), A().layout().generation, key_of(&B()), B().layout().generation, key_of(&E), key_of(cinf), free, opt.variant(), pairs.size()});
            for (const auto &pr : pairs)
            {
                m_key.insert(m_key.end(), {size_type(pr[0]), size_type(pr[1]), key_of(&E()(pr[0], pr[1])), key_of(&O()(pr[0], pr[1]))});
                for (size_type j = 0; j < E.size(); ++j){m_key.push_back(key_of(&E[j]()(pr[0], pr[1])));}
            }
            if (m_key != l.key)
            {
                CALL_AND_RETHROW(build(l, B, A, free, pairs, opt, col_of, enumerate));
                l.key.swap(m_key);
                l.coeffs.assign(l.source.size(), T(0.0));
            }
            if (l.source.empty()){return;}

            // the coefficients, a new structure when they change
            bool changed = l.structure.value == 0;
            for (size_type t = 0; t < l.source.size(); ++t)
            {
                const coefficient_source &s = l.source[t];
                const T v = s.ind == npos ? T(1.0) : coeff(s.row, s.ci, s.ind, s.sub);
                if (v != l.coeffs[t]){l.coeffs[t] = v; changed = true;}
            }
            if (changed){l.structure = structure_key::next(slot);}

            // the sets with their legs cycled to begin at free + 1, when the free leg is not the last
            if (m_cycled.size() < l.shifted.size()){m_cycled.resize(l.shifted.size());}
            for (size_type k = 0; k < l.shifted.size(); ++k)
            {
                const size_type s = l.shifted[k];
                const auto am = A(s).as_matrix();
                size_type pre = 1;
                for (size_type j = 0; j <= free; ++j){pre *= A(s).dim(j);}
                const size_type post = am.size() / pre, af = A(s).dim(free);
                CALL_AND_HANDLE(m_cycled[k].resize(am.size() / af, af), "Failed to resize a cycled set.");
                auto c = m_cycled[k].reinterpret_shape(post, pre);
                CALL_AND_HANDLE(c = linalg::trans(am.reinterpret_shape(pre, post)), "Failed to cycle the legs of a set.");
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
                    if (!shifted){const auto &m = A(which[t]).as_matrix(); return m.reinterpret_shape(m.shape(0), m.shape(1));}
                    const mat &m = cycled[index[which[t]]];
                    return m.reinterpret_shape(m.shape(0), m.shape(1));
                }
            };
            m_index.assign(l.shifted.empty() ? 0 : *std::max_element(l.shifted.begin(), l.shifted.end()) + 1, npos);
            for (size_type k = 0; k < l.shifted.size(); ++k){m_index[l.shifted[k]] = k;}
            const bool shifted = free != n;
            const sets X{A, l.cols, m_index, m_cycled, shifted}, Y{B, l.rows, m_index, m_cycled, shifted};
            struct outputs
            {
                using value_type = mat;
                const std::vector<mat *> &o;
                mat &operator[](size_type k) const { return *o[k]; }
            } R{l.outputs};

            const index_set t{l.coeffs.size()};
            const segments seg{t, l.offset, l.keys};
            const auto c = coefficients(t, l.coeffs);
            CALL_AND_RETHROW(evaluate(ctx, l.structure, into(R)[seg] = sum(t, c[t] * (adjoint(family(t, Y)[t]) * mode_chain(family(t, X)[t], l.chains)))));
        }

        template <typename anode, typename Col, typename Enumerate>
        void build(lists &l, const anode &B, const anode &A, size_type free, const std::vector<std::array<size_t, 2>> &pairs, options opt, Col &&col_of, Enumerate &&enumerate)
        {
            const size_type n = A(pairs[0][0]).nmodes(), L = n + 1;
            l.chains.clear(); l.coeffs.clear(); l.source.clear(); l.cols.clear(); l.rows.clear(); l.outputs.clear(); l.keys.clear(); l.shifted.clear();
            l.offset.assign(1, 0);
            l.structure = linalg::indexed::structure_key{0};
            std::vector<char> used;
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1], col = col_of(row, ci);
                const auto &a = A(col);
                const auto &b = B(row);
                // an empty block (a set with no active storage) contributes nothing
                if (a.size(0) * a.size(1) == 0 || b.size(0) * b.size(1) == 0){continue;}
                ASSERT(a.nmodes() == n && b.nmodes() == n, "The sets of a multiset node must have the same children.");
                if (used.size() <= std::max(row, col)){used.resize(std::max(row, col) + 1, 0);}
                used[row] = used[col] = 1;

                auto add_output = [&](mat &out)
                {
                    l.keys.push_back(l.outputs.size());
                    l.outputs.push_back(&out);
                    l.offset.push_back(l.source.size());
                };
                // a sub-term (ind npos: the overlap) whose operator on leg j is op(j), null for the identity
                auto add_chain = [&](size_type ind, size_type sub, auto &&op)
                {
                    m_ops.assign(L, nullptr);
                    bool later = false;
                    for (size_type s = 0; s + 1 < L; ++s)
                    {
                        const size_type j = (free + 1 + s) % L;
                        m_ops[j] = op(j);
                        later = later || (m_ops[j] != nullptr && s != 0);
                    }
                    // the grouped gemm applies a chain over every leg as one product a step, so there the legs a sub-term acting past
                    // its first does not act on get identity steps
                    const bool every = linalg::indexed::lowers_to_grouped_gemm<backend>::value && later;
                    size_type npre = 1;
                    for (size_type s = 0; s + 1 < L; ++s)
                    {
                        const size_type j = (free + 1 + s) % L, da = leg(a, j), db = leg(b, j);
                        size_type npost = leg(a, free);
                        for (size_type u = s + 1; u + 1 < L; ++u){npost *= leg(a, (free + 1 + u) % L);}
                        if (m_ops[j] != nullptr){l.chains.add(*m_ops[j], npre, da, db, npost);}
                        else if (every){l.chains.add(m_identities(da), npre, da, npost);}
                        npre *= db;
                    }
                    l.chains.close();
                    l.source.push_back({row, ci, ind, sub});
                    l.cols.push_back(col);
                    l.rows.push_back(row);
                    l.offset.back() = l.source.size();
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
                    l.chains.close();
                    l.source.push_back({row, ci, ind, sub});
                    l.cols.push_back(col);
                    l.rows.push_back(row);
                    l.offset.back() = l.source.size();
                };
                enumerate(row, ci, row != col || opt.overlaps, add_output, add_chain, add_site_chain);
            }
            if (free != n){for (size_type s = 0; s < used.size(); ++s){if (used[s]){l.shifted.push_back(s);}}}
        }

        std::deque<lists> m_lists;   // by slot (environment node)
        std::deque<mat> m_cycled;
        std::vector<size_type> m_key, m_index;
        std::vector<const mat *> m_ops;
        identity_cache<T, backend> m_identities;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MULTISET_ENV_PROGRAM_HPP_
