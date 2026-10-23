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

#ifndef PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_PROGRAM_HPP_
#define PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_PROGRAM_HPP_

#include <array>
#include <cstddef>
#include <memory>
#include <unordered_map>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <linalg/algebra/indexed/indexed.hpp>
#include "../operators/site_operators/site_operator.hpp"
#include "../operators/site_operators/matrix_operators.hpp"

namespace ttns
{
    // The terms of the multiset branch site action past its dense section: one per single particle sub-term, with an operator on
    // each child taken from the environment node of that child.
    struct branch_action_terms
    {
        static constexpr bool site_operators = false; // whether the child operators are site operators rather than spfs
        template <typename A> static std::size_t nmodes(const A &a){return a.nmodes();}
        template <typename A> static std::size_t dim(const A &a, std::size_t s){return a.dim(s);}
        template <typename H> static auto &spf_node(H &h, std::size_t s){return h[s]();}

        // add(identity, ind, sub) for every term of a pair
        template <typename C, typename Add>
        static void enumerate(const C &c, Add &&add){enumerate_from(c, c.dense_width(), add);}

        template <typename C, typename Add>
        static void enumerate_from(const C &c, std::size_t begin, Add &&add)
        {
            for (std::size_t ind = begin; ind < c.nterms(); ++ind)
            {
                if (c.is_identity_spf_at(ind)){add(true, ind, 0);}
                else{for (std::size_t i = 0; i < c[ind].nspf_terms(); ++i){add(false, ind, i);}}
            }
        }

        // the spf of child s in sub-term (ind, sub), or false when the child has the identity
        template <typename C>
        static bool child_op(const C &c, std::size_t ind, std::size_t sub, std::size_t s, std::size_t &index)
        {
            bool found = false;
            for (const auto &sp : c[ind].spf_indexing()[sub]){if (std::size_t(sp[0]) == s){index = sp[1]; found = true;}}
            return found;
        }

        template <typename T, typename C>
        static T coefficient(const C &c, bool identity, std::size_t ind, std::size_t sub)
        {
            if (!identity){return c[ind].spf_coeff(sub) * c.coeff_at(ind);}
            T coeff(0.0);
            for (std::size_t j = 0; j < c[ind].spf_coeff().size(); ++j){coeff += c[ind].spf_coeff(j);}
            return coeff * c.coeff_at(ind);
        }
    };

    // The terms of the multiset bond action: each has the one "child" the row leg of the bond matrix, whose operator is the single
    // particle matrix of the bond.
    struct bond_action_terms
    {
        static constexpr bool site_operators = false;
        template <typename A> static std::size_t nmodes(const A &){return 1;}
        template <typename A> static std::size_t dim(const A &a, std::size_t){return a.as_matrix().shape(0);}
        template <typename H> static auto &spf_node(H &h, std::size_t){return h();}

        template <typename C, typename Add>
        static void enumerate(const C &c, Add &&add)
        {
            for (std::size_t ind = 0; ind < c.nterms(); ++ind)
            {
                const bool identity = c.is_identity_spf_at(ind);
                // a sparse term left with no single particle factors by ttn_to_sop's tolerance contributes nothing
                if (ind >= c.dense_width() && !identity && c[ind].nspf_terms() == 0){continue;}
                add(identity, ind, 0);
            }
        }

        template <typename C>
        static bool child_op(const C &, std::size_t ind, std::size_t, std::size_t, std::size_t &index){index = ind; return true;}

        template <typename T, typename C>
        static T coefficient(const C &c, bool, std::size_t ind, std::size_t){return c.coeff_at(ind);}
    };

    // The terms of the multiset leaf site action: one per sub-term, with the one "child" the physical leg of the leaf matrix, whose
    // operator is the site operator of the sub-term.  The physical basis is shared by the sets, so the identity is the identity on
    // cross pairs too.
    struct leaf_action_terms : branch_action_terms
    {
        static constexpr bool site_operators = true;
        template <typename A> static std::size_t nmodes(const A &){return 1;}
        template <typename A> static std::size_t dim(const A &a, std::size_t){return a.as_matrix().shape(0);}

        template <typename C, typename Add>
        static void enumerate(const C &c, Add &&add){enumerate_from(c, 0, add);}

        // the site operator is looked up from the sub-term when the chain is built
        template <typename C>
        static bool child_op(const C &, std::size_t, std::size_t sub, std::size_t, std::size_t &index){index = sub; return true;}
    };

    // The largest physical dimension of a leaf whose site operators the grouped gemm applies as dense copies (d^2 memory and flops
    // per term, which only pay off while launches dominate); larger ones are applied term by term.
    inline constexpr std::size_t multiset_leaf_batch_max_dimension = 128;

    // Dense copies, on the backend, of site operators, keyed by the operator object each was made from.  The copy holds that object,
    // so its address is not reused, and is remade if it is resized; no primitive operator changes otherwise once built, so a copy
    // cannot go stale.  Cleared when the owning operator changes.
    template <typename T, typename backend>
    class site_operator_cache
    {
    public:
        template <typename op_type>
        const linalg::matrix<T, backend> &operator()(const void *owner, const op_type &op)
        {
            if (owner != m_owner){m_entries.clear(); m_owner = owner;}
            const auto &p = op.shared_op();
            ASSERT(p != nullptr, "Cannot densify an empty site operator.");
            entry &e = m_entries[static_cast<const void *>(p.get())];
            if (e.op == nullptr || e.dense.shape(0) != p->size())
            {
                e.op = p;
                CALL_AND_HANDLE(e.dense = p->todense(), "Failed to make a dense copy of a site operator.");
            }
            return e.dense;
        }

    private:
        struct entry { std::shared_ptr<const void> op; linalg::matrix<T, backend> dense; };
        const void *m_owner = nullptr;
        std::unordered_map<const void *, entry> m_entries;
    };

    // n x n identities on the backend, kept for the life of the owner (whose chains point at them) and shared by its copies
    template <typename T, typename backend>
    class identity_cache
    {
    public:
        const linalg::matrix<T, backend> &operator()(std::size_t n)
        {
            for (const auto &m : m_identities){if (m->shape(0) == n){return *m;}}
            linalg::matrix<T, linalg::blas_backend> id(n, n, T(0.0));
            for (std::size_t i = 0; i < n; ++i){id(i, i) = T(1.0);}
            m_identities.push_back(std::make_shared<linalg::matrix<T, backend>>(id));
            return *m_identities.back();
        }

    private:
        std::vector<std::shared_ptr<linalg::matrix<T, backend>>> m_identities;
    };

    // The terms of a multiset action (terms: branch_action_terms, bond_action_terms or leaf_action_terms) over its set pairs, as one
    // indexed statement:
    //
    //      res_row += sum_t c_t (O_t,0 x ... x O_t,n-1) A_col(t) M_t^T
    //
    // with O the spf of each child (the overlap spf_id on a cross pair when the term has none, or no step for the identity), or the
    // site operator of a leaf, and M the mean field (the overlap mf_id on a cross pair, or none for the identity).  The outputs must
    // already hold whatever the terms are added to (zeros, or the dense section of a branch).
    //
    // The term lists are kept until the environment, the operator, the set pairs or their shapes change; the coefficients are only
    // read again when the operator is time dependent.
    template <typename T, typename backend, typename terms>
    class multiset_action_program
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;

        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void apply(linalg::indexed::context<T, backend> &ctx, const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            using namespace linalg::indexed;
            try
            {
                if (!matches(v, h, cinf, hprim, res, pairs)){build(v, h, cinf, hprim, res, pairs);}
                else if (hprim.is_time_dependent()){refresh(cinf, hprim);}
                if (m_coeffs.empty()){return;}
                // the input of each term, and the output of each row, as matrices
                struct inputs
                {
                    using value_type = mat;
                    const vtype &v;
                    const std::vector<size_type> &col;
                    decltype(auto) operator[](size_type t) const { return v[col[t]].as_matrix(); }
                } X{v, m_cols};
                struct rows
                {
                    rtype &res;
                    decltype(auto) operator[](size_type r) const { return res[r].as_matrix(); }
                } R{res};
                const index_set t{m_coeffs.size()};
                const segments seg{t, m_offset, m_rows};
                const auto c = coefficients(t, m_coeffs);
                const auto Mt = optional_family(t, m_mf, true);
                CALL_AND_RETHROW(evaluate(ctx, m_structure, into(R)[seg] += sum(t, c[t] * mode_chain(family(t, X)[t], m_chains) * Mt[t])));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply the terms of a multiset action.");
            }
        }

    private:
        // what the lists were built for: the objects, and per pair its block, the shapes of its sets and its energy shift
        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        bool matches(const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            m_key_now.assign({key_of(&h), key_of(&cinf), key_of(&hprim), pairs.size()});
            m_shift_now.clear();
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1], col = cinf[row][ci].col();
                const auto am = v[col].as_matrix();
                const auto bm = v[row].as_matrix();
                const auto rm = res[row].as_matrix();
                m_key_now.insert(m_key_now.end(), {row, ci, key_of(&h()(row, ci)), am.shape(0), am.shape(1), bm.shape(0), rm.shape(0), rm.shape(1)});
                for (size_type s = 0; s < terms::nmodes(v[col]); ++s)
                {
                    m_key_now.insert(m_key_now.end(), {terms::dim(v[col], s), terms::dim(v[row], s)});
                    if constexpr (!terms::site_operators){m_key_now.push_back(key_of(&terms::spf_node(h, s)(row, ci)));}
                }
                m_shift_now.push_back(hprim.Eshift(row, ci));
            }
            return m_key_now == m_key && m_shift_now == m_shift;
        }

        template <typename P>
        static size_type key_of(const P *p) { return reinterpret_cast<size_type>(static_cast<const void *>(p)); }

        template <typename cinf_type, typename env_type>
        void refresh(const cinf_type &cinf, const env_type &hprim)
        {
            for (size_type t = 0; t < m_coeffs.size(); ++t){m_coeffs[t] = coefficient(cinf, hprim, m_source[t]);}
            m_structure = linalg::indexed::structure_key::next();
        }

        // where a term's coefficient comes from: the energy shift of its pair, or its sub-term
        struct coefficient_source { size_type row, ci, ind, term; bool shift, identity; };

        template <typename cinf_type, typename env_type>
        static T coefficient(const cinf_type &cinf, const env_type &hprim, const coefficient_source &s)
        {
            if (s.shift){return T(hprim.Eshift(s.row, s.ci));}
            return terms::template coefficient<T>(cinf[s.row][s.ci], s.identity, s.ind, s.term);
        }

        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void build(const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            m_chains.clear(); m_coeffs.clear(); m_source.clear(); m_mf.clear(); m_cols.clear(); m_rows.clear(); m_offset.assign(1, 0);
            m_key.swap(m_key_now);
            m_shift.swap(m_shift_now);
            m_structure = linalg::indexed::structure_key::next();
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1];
                const auto &c = cinf[row][ci];
                const size_type col = c.col();
                const bool cross = row != col;
                const auto &a = v[col];
                const auto &b = v[row];
                const auto am = a.as_matrix();
                // an empty block (a set with no active storage) contributes nothing
                if (am.size() == 0 || b.as_matrix().size() == 0 || res[row].as_matrix().size() == 0){continue;}
                const size_type n = terms::nmodes(a), K = am.shape(1);
                auto &hb = h()(row, ci);

                auto add = [&](bool shift, bool identity, size_type ind, size_type term)
                {
                    m_source.push_back({row, ci, ind, term, shift, identity});
                    m_coeffs.push_back(coefficient(cinf, hprim, m_source.back()));
                    m_cols.push_back(col);
                    const bool mf_identity = shift || c.is_identity_mf_at(ind);
                    m_mf.push_back(mf_identity ? (cross ? &hb.mf_id() : nullptr) : &hb.mf(ind));
                    // the operator of each child, if any
                    m_index.assign(n, npos);
                    bool later = false;
                    for (size_type s = 0; s < n; ++s)
                    {
                        if (!shift && !identity && terms::child_op(c, ind, term, s, m_index[s])){later = later || s != 0;}
                        else{m_index[s] = npos;}
                    }
                    // the grouped gemm applies a chain over every child as one product a step, so there the children a term
                    // acting past its first does not act on get identity steps
                    const bool every = !terms::site_operators && linalg::indexed::lowers_to_grouped_gemm<backend>::value && later;
                    // after step s the chain holds [b_0 .. b_s, a_{s+1} .. a_{n-1}, K]
                    size_type npre = 1;
                    for (size_type s = 0; s < n; ++s)
                    {
                        const size_type da = terms::dim(a, s), db = terms::dim(b, s);
                        size_type npost = K;
                        for (size_type j = s + 1; j < n; ++j){npost *= terms::dim(a, j);}
                        if (m_index[s] != npos){add_step(h, hprim, c, row, ci, ind, m_index[s], s, npre, da, db, npost);}
                        else if (cross && !terms::site_operators){m_chains.add(terms::spf_node(h, s)(row, ci).spf_id(), npre, da, db, npost);}
                        else if (every){m_chains.add(m_identities(da), npre, da, npost);}
                        npre *= db;
                    }
                    m_chains.close();
                };

                if (hprim.Eshift(row, ci) != T(0.0)){add(true, false, 0, 0);}
                terms::enumerate(c, [&](bool identity, size_type ind, size_type term){add(false, identity, ind, term);});
                if (m_rows.empty() || m_rows.back() != row){m_rows.push_back(row); m_offset.push_back(m_coeffs.size());}
                else{m_offset.back() = m_coeffs.size();}
            }
        }

        // the operator of child s of sub-term (ind, term): its spf, or the site operator of a leaf (a dense copy where the grouped gemm
        // applies it)
        template <typename hnode, typename env_type, typename C>
        void add_step(hnode &h, const env_type &hprim, const C &c, size_type row, size_type ci, size_type ind, size_type index, size_type s,
                      size_type npre, size_type da, size_type db, size_type npost)
        {
            if constexpr (terms::site_operators)
            {
                const auto &ix = c[ind].spf_indexing()[index][0];
                const site_op &op = hprim.mode_operators(row, ci)[ix[0]][ix[1]];
                // the grouped gemm applies a diagonal operator as a diagonal step and a small one as a dense copy
                if constexpr (linalg::indexed::lowers_to_grouped_gemm<backend>::value)
                {
                    const auto &p = op.shared_op();
                    if (p->kind() == ops::primitive_kind::diagonal && da == db){m_chains.add_diagonal(static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*p).mat(), npre, da, npost); return;}
                    if (da <= multiset_leaf_batch_max_dimension){m_chains.add(m_sites(&hprim, op), npre, da, db, npost); return;}
                }
                m_chains.add_general(op, da, db, npost);
            }
            else{m_chains.add(terms::spf_node(h, s)(row, ci).spf(index), npre, da, db, npost);}
        }

        static constexpr size_type npos = size_type(-1);
        linalg::indexed::mode_chains<mat, site_op, linalg::diagonal_matrix<T, backend>> m_chains;
        std::vector<size_type> m_index;
        identity_cache<T, backend> m_identities;
        std::vector<T> m_coeffs;
        std::vector<coefficient_source> m_source;
        std::vector<const mat *> m_mf;
        std::vector<size_type> m_cols, m_rows, m_offset;
        std::vector<size_type> m_key, m_key_now;
        std::vector<T> m_shift, m_shift_now;
        site_operator_cache<T, backend> m_sites;
        linalg::indexed::structure_key m_structure{0};   // the key of the current lists (see linalg::indexed::evaluate)
    };

    template <typename T, typename backend>
    using multiset_branch_action_program = multiset_action_program<T, backend, branch_action_terms>;
    template <typename T, typename backend>
    using multiset_bond_action_program = multiset_action_program<T, backend, bond_action_terms>;
    template <typename T, typename backend>
    using multiset_leaf_action_program = multiset_action_program<T, backend, leaf_action_terms>;
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_PROGRAM_HPP_
