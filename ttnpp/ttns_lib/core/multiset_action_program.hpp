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
#include <type_traits>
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
    // How the environment updates and the actions reach the blocks of a node: a multiset node has a block per set pair (row, ci),
    // whose ket set is the pair's column; a single set node is the one pair (0, 0) of its one set.  The actions' inputs and outputs
    // are a vector of the sets' views (elem, out) of a multiset node, the node's own matrix of a single set one.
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
        template <typename N> static const void *node(const N &A){return static_cast<const void *>(&A());}
        template <typename N> static void shape(const N &A, std::vector<std::size_t> &key){key.push_back(A().layout().generation);}
        template <typename H> static const auto &site_ops(const H &h, std::size_t r, std::size_t k){return h.mode_operators()[r][k];}
        template <typename V> static decltype(auto) elem(const V &v, std::size_t s){return v[s];}
        template <typename R> static decltype(auto) out(R &res, std::size_t r){return res[r];}
        template <typename H> static auto shift(const H &h, std::size_t r, std::size_t k){return h.Eshift(r, k);}
        template <typename H> static decltype(auto) operators(const H &h, std::size_t r, std::size_t k){return h.mode_operators(r, k);}
    };

    template <>
    struct env_access<false>
    {
        template <typename C> static const auto &info(const C &c, std::size_t, std::size_t){return c;}
        template <typename C> static std::size_t col(const C &, std::size_t, std::size_t){return 0;}
        template <typename N> static decltype(auto) block(N &E, std::size_t, std::size_t){return E();}
        template <typename N> static decltype(auto) child(N &E, std::size_t j, std::size_t, std::size_t){return E[j]();}
        template <typename D> static const D &set(const D &A, std::size_t){return A;}
        template <typename D> static const void *node(const D &A){return static_cast<const void *>(&A);}
        template <typename D> static void shape(const D &A, std::vector<std::size_t> &key)
        {
            key.push_back(A.size(1));
            for (std::size_t j = 0; j < A.nmodes(); ++j){key.push_back(A.dim(j));}
        }
        template <typename H> static const H &site_ops(const H &h, std::size_t, std::size_t){return h;}
        template <typename V> static const V &elem(const V &v, std::size_t){return v;}
        template <typename R> static R &out(R &res, std::size_t){return res;}
        template <typename H> static auto shift(const H &h, std::size_t, std::size_t){return h.Eshift();}
        template <typename H> static decltype(auto) operators(const H &h, std::size_t, std::size_t){return h.mode_operators();}
    };

    // x as a matrix: its as_matrix() view (node data), or x itself (a matrix or matrix view)
    template <typename X, typename = void> struct has_as_matrix : std::false_type {};
    template <typename X> struct has_as_matrix<X, std::void_t<decltype(std::declval<X &>().as_matrix())>> : std::true_type {};
    template <typename X>
    decltype(auto) as_matrix_of(X &x)
    {
        if constexpr (has_as_matrix<X>::value){return x.as_matrix();}
        else{return (x);}
    }

    // The terms of the multiset branch site action past its dense section: one per single particle sub-term, with an operator on
    // each child taken from the environment node of that child.
    struct branch_action_terms
    {
        static constexpr bool site_operators = false; // whether the child operators are site operators rather than spfs
        template <typename A> static std::size_t nmodes(const A &a){return a.nmodes();}
        template <typename A> static std::size_t dim(const A &a, std::size_t s){return a.dim(s);}
        // the environment block of child s for pair (r, k)
        template <typename acc, typename H> static decltype(auto) spf_block(H &h, std::size_t s, std::size_t r, std::size_t k){return acc::child(h, s, r, k);}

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
        template <typename A> static std::size_t dim(const A &a, std::size_t){return as_matrix_of(a).shape(0);}
        template <typename acc, typename H> static decltype(auto) spf_block(H &h, std::size_t, std::size_t r, std::size_t k){return acc::block(h, r, k);}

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
        template <typename A> static std::size_t dim(const A &a, std::size_t){return as_matrix_of(a).shape(0);}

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

    // The term lists of one multiset action of one node, with its recorded programs: owned with the node's environment (see
    // node_plans).  The lists are rebuilt when what they point at changes (the operator blocks, by uid, the set pairs, their
    // shapes or the energy shifts, or the owner's storage, by unbind), and a program is recorded for each structure of the lists.
    template <typename T, typename backend>
    struct action_plan
    {
        // where a term's coefficient comes from: the energy shift of its pair, or its sub-term
        struct coefficient_source { std::size_t row, ci, ind, term; bool shift, identity; };
        using mat = linalg::matrix<T, backend>;

        linalg::indexed::mode_chains<mat, site_operator<T, backend>, linalg::diagonal_matrix<T, backend>> chains;
        std::vector<T> coeffs;
        std::vector<coefficient_source> source;
        std::vector<const mat *> mf;
        std::vector<std::size_t> cols, rows, offset;
        std::vector<std::size_t> key, structure;
        std::vector<T> shift;
        site_operator_cache<T, backend> sites;    // the dense copies its leaf chains point at
        linalg::indexed::plan<T, backend> recorded;

        void clear(){key.clear(); shift.clear(); recorded.clear();}
        // the storage the lists point at has moved: rebuild them, keeping the recorded programs
        void unbind(){key.clear();}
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
    //
    // With a bra b the input is read from the ket v and the outputs have the shapes of b (another state: the trial node of an ALS
    // fit), and every pair is read as an overlap.
    template <typename T, typename backend, typename terms>
    class multiset_action_program
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;
        using plan_type = action_plan<T, backend>;
        using coefficient_source = typename plan_type::coefficient_source;

        // plan: the plan of the node (owned with its environment), or null for a transient one built for this call alone.  ms: a
        // multiset node (v and res the vectors of its sets' views) or a single set one (v and res its own matrices, pairs {(0, 0)}).
        template <bool ms = true, typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void apply(linalg::indexed::context<T, backend> &ctx, plan_type *plan, const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            CALL_AND_RETHROW((run<ms>(ctx, plan, v, v, false, h, cinf, hprim, res, pairs)));
        }

        template <bool ms = true, typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void apply(linalg::indexed::context<T, backend> &ctx, plan_type *plan, const vtype &v, const vtype &b, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            CALL_AND_RETHROW((run<ms>(ctx, plan, v, b, true, h, cinf, hprim, res, pairs)));
        }

    private:
        template <bool ms, typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void run(linalg::indexed::context<T, backend> &ctx, plan_type *plan, const vtype &v, const vtype &vb, bool bra, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            using namespace linalg::indexed;
            using acc = env_access<ms>;
            try
            {
                if (plan == nullptr){m_transient.clear(); plan = &m_transient;}
                m_p = plan;
                if (!matches<ms>(v, vb, bra, cinf, hprim, res, pairs)){build<ms>(v, vb, bra, h, cinf, hprim, res, pairs); select();}
                else if (hprim.is_time_dependent()){refresh<ms>(cinf, hprim);}
                if (m_p->coeffs.empty()){return;}
                // the input of each term, and the output of each row, as matrices
                struct inputs
                {
                    using value_type = mat;
                    const vtype &v;
                    const std::vector<size_type> &col;
                    linalg::reinterpreted_tensor<const T, 2, backend> operator[](size_type t) const
                    {
                        const auto &m = as_matrix_of(acc::elem(v, col[t]));
                        return m.reinterpret_shape(m.shape(0), m.shape(1));
                    }
                } X{v, m_p->cols};
                struct rows
                {
                    rtype &res;
                    linalg::reinterpreted_tensor<T, 2, backend> operator[](size_type r) const
                    {
                        auto &&m = as_matrix_of(acc::out(res, r));
                        return m.reinterpret_shape(m.shape(0), m.shape(1));
                    }
                } R{res};
                const index_set t{m_p->coeffs.size()};
                const segments seg{t, m_p->offset, m_p->rows};
                const auto c = coefficients(t, m_p->coeffs);
                const auto Mt = optional_family(t, m_p->mf, true);
                CALL_AND_RETHROW(evaluate(ctx, m_p->recorded, into(R)[seg] += sum(t, c[t] * mode_chain(family(t, X)[t], m_p->chains) * Mt[t])));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply the terms of a multiset action.");
            }
        }

        // what the lists were built for: the objects, and per pair its block, the shapes of its sets and its energy shift
        template <bool ms, typename vtype, typename cinf_type, typename env_type, typename rtype>
        bool matches(const vtype &v, const vtype &vb, bool bra, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            using acc = env_access<ms>;
            m_key_now.assign({pairs.size(), size_type(bra)});
            m_shift_now.clear();
            m_uids.clear();
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1], col = acc::col(cinf, row, ci);
                const auto &a = acc::elem(v, col);
                const auto &b = acc::elem(vb, row);
                const auto &am = as_matrix_of(a);
                const auto &bm = as_matrix_of(b);
                const auto &rm = as_matrix_of(acc::out(res, row));
                m_key_now.insert(m_key_now.end(), {row, ci, am.shape(0), am.shape(1), bm.shape(0), rm.shape(0), rm.shape(1)});
                m_uids.push_back(acc::info(cinf, row, ci).uid());
                for (size_type s = 0; s < terms::nmodes(a); ++s){m_key_now.insert(m_key_now.end(), {terms::dim(a, s), terms::dim(b, s)});}
                m_shift_now.push_back(acc::shift(hprim, row, ci));
            }
            m_nshape = m_key_now.size();
            m_key_now.insert(m_key_now.end(), m_uids.begin(), m_uids.end());
            return m_key_now == m_p->key && m_shift_now == m_p->shift;
        }

        // the program recorded for the structure of the lists: the shapes they were built for, their steps, segments and
        // coefficients, and which terms have a mean field
        void select()
        {
            auto &st = m_p->structure;
            st.assign(m_p->key.begin(), m_p->key.begin() + m_nshape);
            m_p->chains.structure(st);
            for (const auto *v : {&m_p->offset, &m_p->rows, &m_p->cols}){st.push_back(v->size()); st.insert(st.end(), v->begin(), v->end());}
            for (const auto *m : m_p->mf){st.push_back(m != nullptr);}
            for (const T &c : m_p->coeffs){linalg::indexed::append_bits(st, c);}
            m_p->recorded.select(st);
        }

        template <bool ms, typename cinf_type, typename env_type>
        void refresh(const cinf_type &cinf, const env_type &hprim)
        {
            bool changed = false;
            for (size_type t = 0; t < m_p->coeffs.size(); ++t)
            {
                const T v = coefficient<ms>(cinf, hprim, m_p->source[t]);
                if (v != m_p->coeffs[t]){m_p->coeffs[t] = v; changed = true;}
            }
            if (changed){select();}
        }

        template <bool ms, typename cinf_type, typename env_type>
        static T coefficient(const cinf_type &cinf, const env_type &hprim, const coefficient_source &s)
        {
            using acc = env_access<ms>;
            if (s.shift){return T(acc::shift(hprim, s.row, s.ci));}
            return terms::template coefficient<T>(acc::info(cinf, s.row, s.ci), s.identity, s.ind, s.term);
        }

        template <bool ms, typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void build(const vtype &v, const vtype &vb, bool bra, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs)
        {
            using acc = env_access<ms>;
            m_p->chains.clear(); m_p->coeffs.clear(); m_p->source.clear(); m_p->mf.clear(); m_p->cols.clear(); m_p->rows.clear(); m_p->offset.assign(1, 0);
            m_p->key.swap(m_key_now);
            m_p->shift.swap(m_shift_now);
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1];
                const auto &c = acc::info(cinf, row, ci);
                const size_type col = acc::col(cinf, row, ci);
                const bool cross = row != col || bra;
                const auto &a = acc::elem(v, col);
                const auto &b = acc::elem(vb, row);
                const auto &am = as_matrix_of(a);
                // an empty block (a set with no active storage) contributes nothing
                if (am.size() == 0 || as_matrix_of(b).size() == 0 || as_matrix_of(acc::out(res, row)).size() == 0){continue;}
                const size_type n = terms::nmodes(a), K = am.shape(1);
                auto &&hb = acc::block(h, row, ci);

                auto add = [&](bool shift, bool identity, size_type ind, size_type term)
                {
                    m_p->source.push_back({row, ci, ind, term, shift, identity});
                    m_p->coeffs.push_back(coefficient<ms>(cinf, hprim, m_p->source.back()));
                    m_p->cols.push_back(col);
                    const bool mf_identity = shift || c.is_identity_mf_at(ind);
                    m_p->mf.push_back(mf_identity ? (cross ? &hb.mf_id() : nullptr) : &hb.mf(ind));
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
                        if (m_index[s] != npos){add_step<ms>(h, hprim, c, row, ci, ind, m_index[s], s, npre, da, db, npost);}
                        else if (cross && !terms::site_operators){m_p->chains.add(terms::template spf_block<acc>(h, s, row, ci).spf_id(), npre, da, db, npost);}
                        else if (every){m_p->chains.add(m_identities(da), npre, da, npost);}
                        npre *= db;
                    }
                    m_p->chains.close();
                };

                if (acc::shift(hprim, row, ci) != T(0.0)){add(true, false, 0, 0);}
                terms::enumerate(c, [&](bool identity, size_type ind, size_type term){add(false, identity, ind, term);});
                if (m_p->rows.empty() || m_p->rows.back() != row){m_p->rows.push_back(row); m_p->offset.push_back(m_p->coeffs.size());}
                else{m_p->offset.back() = m_p->coeffs.size();}
            }
        }

        // the operator of child s of sub-term (ind, term): its spf, or the site operator of a leaf (a dense copy where the grouped gemm
        // applies it)
        template <bool ms, typename hnode, typename env_type, typename C>
        void add_step(hnode &h, const env_type &hprim, const C &c, size_type row, size_type ci, size_type ind, size_type index, size_type s,
                      size_type npre, size_type da, size_type db, size_type npost)
        {
            using acc = env_access<ms>;
            if constexpr (terms::site_operators)
            {
                const auto &ix = c[ind].spf_indexing()[index][0];
                const site_op &op = acc::operators(hprim, row, ci)[ix[0]][ix[1]];
                // the grouped gemm applies a diagonal operator as a diagonal step and a small one as a dense copy
                if constexpr (linalg::indexed::lowers_to_grouped_gemm<backend>::value)
                {
                    const auto &p = op.shared_op();
                    if (p->kind() == ops::primitive_kind::diagonal && da == db){m_p->chains.add_diagonal(static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*p).mat(), npre, da, npost); return;}
                    if (da <= multiset_leaf_batch_max_dimension){m_p->chains.add(m_p->sites(&hprim, op), npre, da, db, npost); return;}
                }
                m_p->chains.add_general(op, da, db, npost);
            }
            else{m_p->chains.add(terms::template spf_block<acc>(h, s, row, ci).spf(index), npre, da, db, npost);}
        }

        static constexpr size_type npos = size_type(-1);
        std::vector<size_type> m_index;
        identity_cache<T, backend> m_identities;
        std::vector<size_type> m_key_now, m_uids;
        size_type m_nshape = 0;
        std::vector<T> m_shift_now;
        plan_type m_transient;
        plan_type *m_p = nullptr;   // the plan of the current apply
    };

    template <typename T, typename backend>
    using multiset_branch_action_program = multiset_action_program<T, backend, branch_action_terms>;
    template <typename T, typename backend>
    using multiset_bond_action_program = multiset_action_program<T, backend, bond_action_terms>;
    template <typename T, typename backend>
    using multiset_leaf_action_program = multiset_action_program<T, backend, leaf_action_terms>;
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_PROGRAM_HPP_
