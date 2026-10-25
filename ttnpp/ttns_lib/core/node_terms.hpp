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

#ifndef PYTTN_TTNS_LIB_CORE_NODE_TERMS_HPP_
#define PYTTN_TTNS_LIB_CORE_NODE_TERMS_HPP_

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "../operators/sop_operator.hpp"
#include "env_access.hpp"

namespace ttns
{
    // Whether every pair reads as an overlap, and whether only the time dependent terms are updated (no overlaps then).
    struct env_options
    {
        bool overlaps = false;
        bool time_dependent_only = false;
        std::size_t variant() const { return 2 * std::size_t(overlaps) + std::size_t(time_dependent_only); }
    };

    // The copies of the sets a mean field update reads: their legs cycled (ket, and bra when it is another node), or the conjugated
    // bra; index[s] is the copy of set s.  Kept by the caller between updates so that they are not allocated every time.
    template <typename T, typename backend>
    struct set_copies
    {
        std::vector<linalg::matrix<T, backend>> ket, bra;
        std::vector<std::size_t> index;
    };

    // The terms of a statement of node A (bra B) over its set pairs (row, ci) (a single set node has the one pair (0, 0)), as the
    // families of one indexed statement.  A node has legs 0..n-1 (its children) and n (its parent); an environment update leaves leg
    // f free, an action the parent leg:
    //
    //      single particle (f = n):   spf[ind] = sum_i c_i  B^H (O_i,0 x ... x O_i,n-1) A
    //      mean field of child f:     mf[ind]  = sum_i c_i  B^H (O_i,j != f x M_i) A
    //      action:                    res[row] += sum_i c_i  (O_i,0 x ... x O_i,n-1) A M_i^T     (a bond: its one leg, O_i its spf)
    //
    // with O_i,j the spf of child j (none: no step), the site operator at a leaf, and M_i the mean field of the parent (an action: of
    // the node; none for the identity).  A pair read as an overlap (one of different sets, or every pair when the bra is not the ket,
    // or the identity is asked for) has the overlaps spf_id and mf_id where a sub-term has none, and (an update, unless only the time
    // dependent terms are updated) its own overlap output; each pair of an action with an energy shift has a term of it.
    //
    // The chain takes the legs but f in order, from leg 0 (a mean field on the cpu keeps f in place and contracts B with the chain over
    // the legs before and after f), or, a mean field where the grouped gemm lowers the statement, from leg f + 1 round to f - 1 on copies
    // of the sets with their legs cycled so.  There a sub-term acting past its first leg has the identity on the legs it skips, so that
    // its chain is applied leg by leg.
    //
    // Everything is read on access, from the operator's term tables (sttn_node_data::terms), the sets (or their copies) and the
    // environment, so nothing is kept between evaluations; only the pairs (with their sets and environment blocks) and the pair of each
    // instance and segment are found here.
    template <bool ms, term_kind kind, bool leaf, typename cinf_type, typename hnode, typename anode, typename ops_type, typename rtype = std::nullptr_t>
    class node_term_view
    {
        using acc = env_access<ms>;
        using info_type = std::decay_t<decltype(acc::info(std::declval<const cinf_type &>(), 0, 0))>;
        using T = typename info_type::value_type;
        using backend = typename info_type::backend_type;
        using mat = linalg::matrix<T, backend>;
        using table_type = node_term_table<T, backend>;
        using site_op = site_operator<T, backend>;
        using pairs_type = std::vector<std::array<std::size_t, 2>>;
        static constexpr bool mean_field = kind == term_kind::mf, action = kind == term_kind::action || kind == term_kind::bond;
        static constexpr bool one_leg = leaf || kind == term_kind::bond;
        static constexpr bool grouped = linalg::indexed::lowers_to_grouped_gemm<backend>::value;
        static constexpr bool cycled = grouped && mean_field, in_place = !grouped && mean_field;
        static constexpr std::size_t npos = std::size_t(-1);

        // set s of a node, or (an action) of the vector of sets it acts on; the site operators of a pair of a leaf
        static decltype(auto) set_of(const anode &x, std::size_t s){if constexpr (action){return acc::elem(x, s);} else{return acc::set(x, s);}}
        using set_type = std::decay_t<decltype(set_of(std::declval<const anode &>(), 0))>;
        // the site operators of a pair of a leaf: of the site operators of the leaf, or (an action) of the operator
        template <typename O>
        static decltype(auto) ops_of(const O &o, std::size_t r, std::size_t k){if constexpr (action){return acc::operators(o, r, k);} else{return acc::site_ops(o, r, k);}}
        using block_type = std::remove_reference_t<decltype(acc::block(std::declval<hnode &>(), 0, 0))>;

        // the legs of a set but its parent: its children (one leg at a leaf or of a bond)
        static std::size_t nlegs(const set_type &a){if constexpr (one_leg){return 1;} else{return a.nmodes();}}

        // a pair with terms: its sets, operator block and table, its environment block and its children's (m_children from children
        // on), whether it reads as an overlap, whether it has an extra term (the overlap or the energy shift) and its coefficient, its
        // first instance and first segment, and (a mean field with f in place) the bra's legs before and after f
        struct pair_terms
        {
            std::size_t row, col;
            const set_type *a, *b;
            const info_type *info;
            const table_type *table;
            const typename table_type::outputs *out;
            const void *ops;
            block_type *block;
            std::size_t children, dims, size;   // its children's blocks in m_children, its legs in m_dims, the size of a
            bool cross, overlap;
            T extra;
            std::size_t first, segment, pre, post;
        };

        // instance r: sub-term sub of a pair (npos: its extra term)
        struct instance { const pair_terms *p; std::size_t sub; };

    public:
        using step_type = linalg::indexed::mode_step<mat, site_op, linalg::diagonal_matrix<T, backend>>;

        // ---------------------------------------------------------------- the families
        // the sets as they are read: as they are, their cycled copies, or (f in place) the ket as a column
        struct set_view
        {
            using value_type = mat;
            const node_term_view *t;
            bool bra;
            linalg::reinterpreted_tensor<const T, 2, backend> operator[](std::size_t r) const
            {
                const pair_terms &p = *t->at(r).p;
                if constexpr (cycled)
                {
                    const set_copies<T, backend> &c = *t->m_copies;
                    const mat &m = (bra && !c.bra.empty() ? c.bra : c.ket)[c.index[bra ? p.row : p.col]];
                    return m.reinterpret_shape(m.shape(0), m.shape(1));
                }
                const auto &m = as_matrix_of(*(bra ? p.b : p.a));
                if constexpr (in_place){return m.reinterpret_shape(m.size(), 1);}
                else{return m.reinterpret_shape(m.shape(0), m.shape(1));}
            }
        };
        // f in place: the conjugated bra read as (legs before f, f, legs after f), and the shape the chain of the ket is read in
        struct slice_view
        {
            using value_type = linalg::tensor<T, 3, backend>;
            const node_term_view *t;
            linalg::reinterpreted_tensor<const T, 3, backend> operator[](std::size_t r) const
            {
                const pair_terms &p = *t->at(r).p;
                const set_copies<T, backend> &c = *t->m_copies;
                return c.bra[c.index[p.row]].reinterpret_shape(p.pre, t->bra_leg(p, t->m_free), p.post);
            }
        };
        struct shape_view
        {
            const node_term_view *t;
            std::array<std::size_t, 3> operator[](std::size_t r) const { const pair_terms &p = *t->at(r).p; return {{p.pre, t->m_dims[p.dims + 1 + t->m_free], p.post}}; }
        };
        struct coeff_view
        {
            const node_term_view *t;
            T operator[](std::size_t r) const { const instance in = t->at(r); return in.sub == npos ? in.p->extra : in.p->table->coeff(*in.p->info, in.sub); }
        };
        // an action's mean field of each instance (null: the identity)
        struct mf_view
        {
            const node_term_view *t;
            const mat *operator[](std::size_t r) const
            {
                const instance in = t->at(r);
                const std::size_t k = in.sub == npos ? npos : in.p->table->mf[in.sub];
                if (k != npos){return &in.p->block->mf(k);}
                return in.p->cross ? &in.p->block->mf_id() : nullptr;
            }
        };
        // the outputs, segments and their first instances: pair by pair, the overlap then each term's spf (or mean field of child f), or
        // (an action) a row for the pairs of each row
        struct output_view
        {
            using value_type = mat;
            const node_term_view *t;
            decltype(auto) operator[](std::size_t g) const
            {
                const pair_terms &p = t->m_pairs[t->m_segment_pair[g]];
                const std::size_t h = g - p.segment;
                if constexpr (action){auto &&m = as_matrix_of(acc::out(*t->m_res, p.row)); return m.reinterpret_shape(m.shape(0), m.shape(1));}
                else if constexpr (!mean_field){return p.overlap && h == 0 ? p.block->spf_id() : p.block->spf(p.out->ind[h - p.overlap]);}
                else
                {
                    block_type &e = *t->m_children[p.children + t->m_free];
                    return p.overlap && h == 0 ? e.mf_id() : e.mf(p.out->ind[h - p.overlap]);
                }
            }
        };
        struct offset_view
        {
            const node_term_view *t;
            std::size_t operator[](std::size_t g) const
            {
                if (g == t->m_keys.n){return t->m_index.n;}
                const pair_terms &p = t->m_pairs[t->m_segment_pair[g]];
                const std::size_t h = g - p.segment;
                if (action || (p.overlap && h == 0)){return p.first;}
                return p.first + p.overlap + p.out->first[h - p.overlap];
            }
        };

        // The steps of the chain of an instance, made on access: position s of the chain is leg (start + s) mod (n + 1), and its step
        // depends on the steps before it only through npre (the bra's dimensions of the legs before it, the ket's of f in place) and
        // rest (the ket's dimensions of the legs from it on).
        class chain_range
        {
        public:
            chain_range(const node_term_view &v, instance in) : m_v(&v), m_in(in)
            {
                m_da = v.m_dims.data() + in.p->dims + 1;
                m_db = m_da + v.m_dims[in.p->dims];
                if constexpr (leaf){m_npos = in.sub == npos || in.p->table->factor[in.sub] == npos ? 0 : 1;}
                else
                {
                    const std::size_t n = v.m_dims[in.p->dims] - 1;
                    m_npos = in_place ? n + 1 : n;
                    m_start = cycled ? v.m_free + 1 : 0;
                    m_children = v.m_children.data() + in.p->children;
                    m_ops = in.sub == npos ? nullptr : in.p->table->op.data() + in.sub * in.p->table->nlegs;
                    m_all = in.p->cross;
                    // an energy shift off the overlaps has no step
                    if (m_ops == nullptr && !m_all){m_npos = 0;}
                    if (grouped && m_ops != nullptr){for (std::size_t s = 1; s < m_npos && !m_all; ++s){m_all = m_ops[leg_at(s)] != npos;}}
                }
            }

            class iterator
            {
            public:
                iterator(const chain_range *c, std::size_t s) : m_c(c), m_s(s), m_rest(c->m_in.p->size) {skip();}
                step_type operator*() const { return m_c->step(m_c->leg_at(m_s), m_npre, m_rest); }
                iterator &operator++() { next(); skip(); return *this; }
                bool operator!=(const iterator &o) const { return m_s != o.m_s; }

            private:
                void next()
                {
                    const std::size_t j = m_c->leg_at(m_s);
                    m_npre *= j == m_c->m_v->m_free ? m_c->m_da[j] : m_c->m_db[j];
                    m_rest /= m_c->m_da[j];
                    ++m_s;
                }
                void skip(){while (m_s < m_c->m_npos && !m_c->has_step(m_c->leg_at(m_s))){next();}}
                const chain_range *m_c;
                std::size_t m_s, m_npre = 1, m_rest;
            };
            iterator begin() const { return iterator(this, 0); }
            iterator end() const { return iterator(this, m_npos); }

        private:
            std::size_t leg_at(std::size_t s) const { const std::size_t j = m_start + s, L = m_db - m_da; return j < L ? j : j - L; }
            bool has_step(std::size_t j) const { return leaf || (j != m_v->m_free && (m_all || m_ops[j] != npos)); }

            step_type step(std::size_t j, std::size_t npre, std::size_t rest) const
            {
                const pair_terms &p = *m_in.p;
                const std::size_t da = m_da[j], db = m_db[j], npost = rest / da;
                if constexpr (leaf)
                {
                    const auto &st = p.table->site[m_in.sub];
                    using sk = typename table_type::site_kind;
                    if (st.kind == sk::dense){return {&p.table->dense[st.copy], nullptr, npre, da, db, npost};}
                    using site_ops = std::decay_t<decltype(ops_of(std::declval<const ops_type &>(), 0, 0))>;
                    const site_op &op = (*static_cast<const site_ops *>(p.ops))[st.mode][st.index];
                    if (st.kind == sk::diagonal){return {nullptr, nullptr, npre, da, da, npost, &static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*op.shared_op()).mat()};}
                    return {nullptr, &op, npre, da, db, npost};
                }
                else
                {
                    // a child's spf (or overlap), on the parent leg the parent's mean field (or overlap), or on a bond its own spf
                    const std::size_t k = m_ops == nullptr ? npos : m_ops[j];
                    if (k == npos && !p.cross){return {nullptr, nullptr, npre, da, da, npost};}
                    const bool child = j + 1 < std::size_t(m_db - m_da);
                    const mat *op = nullptr;
                    if constexpr (mean_field){if (!child){op = k != npos ? &p.block->mf(k) : &p.block->mf_id();}}
                    if (child){op = k != npos ? &m_children[j]->spf(k) : &m_children[j]->spf_id();}
                    return {op, nullptr, npre, da, db, npost};
                }
            }

            const node_term_view *m_v;
            instance m_in;
            const std::size_t *m_da, *m_db;   // the legs of the ket and bra
            std::size_t m_npos = 0, m_start = 0;
            block_type *const *m_children = nullptr;
            const std::size_t *m_ops = nullptr;
            bool m_all = true;
        };

        // The terms of the statement of node A (bra B) whose environment node is E: free is the free leg of a mean field (npos
        // otherwise, cinf_p its parent's operator node and copies where it copies the sets it reads); ops the site operators of a leaf
        // or (an action) the operator; res the outputs of an action; table the terms of a statement with no operator, in place of those
        // of cinf.
        node_term_view(const ops_type *ops, const cinf_type &cinf, const cinf_type *cinf_p, hnode &E, const anode &B, const anode &A, const pairs_type &pairs,
                       env_options opt, std::size_t free, set_copies<T, backend> *copies, rtype *res = nullptr, const table_type *table = nullptr)
            : m_cinf(cinf), m_cinf_p(cinf_p), m_B(B), m_A(A), m_pairs_in(pairs), m_opt(opt), m_free(free), m_copies(copies), m_res(res), m_table(table)
        {
            std::size_t first = 0, segment = 0;
            std::vector<char> used;
            if (!pairs.empty())
            {
                const std::size_t L = nlegs(set_of(A, acc::col(cinf, pairs[0][0], pairs[0][1]))) + 1;
                m_pairs.reserve(pairs.size()); m_children.reserve(pairs.size() * L); m_dims.reserve(pairs.size() * (2 * L + 3)); m_segment_pair.reserve(pairs.size());
            }
            for (const auto &pr : pairs)
            {
                const std::size_t row = pr[0], ci = pr[1], col = acc::col(cinf, row, ci);
                const set_type &a = set_of(A, col), &b = set_of(B, row);
                ASSERT(nlegs(a) == nlegs(b), "The sets of a node must have the same children.");
                // the legs of the sets (and the shape of the output), as read by the chains and the plans
                const std::size_t dims = m_dims.size(), L = nlegs(a) + 1;
                m_dims.push_back(L);
                std::size_t size[3] = {0, 0, 1};
                for (std::size_t x = 0; x < 2; ++x)
                {
                    const set_type &s = x == 0 ? a : b;
                    const auto &m = as_matrix_of(s);
                    for (std::size_t j = 0; j + 1 < L; ++j){if constexpr (one_leg){m_dims.push_back(m.shape(0));} else{m_dims.push_back(s.dim(j));}}
                    m_dims.push_back(m.shape(1));
                    size[x] = m.size();
                }
                if constexpr (action){const auto &m = as_matrix_of(acc::out(*res, row)); m_dims.insert(m_dims.end(), {m.shape(0), m.shape(1)}); size[2] = m.size();}
                // an empty block (a set with no active storage) contributes nothing
                const std::size_t asize = size[0];
                if (size[0] == 0 || size[1] == 0 || size[2] == 0){continue;}
                const info_type &info = acc::info(cinf, row, ci);
                const bool cross = row != col || opt.overlaps;
                pair_terms p{row, col, &a, &b, &info, nullptr, nullptr, nullptr, &acc::block(E, row, ci), m_children.size(), dims, asize, cross, false, T(1.0), first, segment, 1, 1};
                if constexpr (leaf){const auto &o = ops_of(*ops, row, ci); p.ops = &o; p.table = &info.terms(kind, 1, nullptr, &o, {grouped, grouped ? multiset_leaf_batch_max_dimension : 0});}
                else if constexpr (mean_field){p.table = &info.terms(kind, nlegs(a) + 1, &acc::info(*cinf_p, row, ci));}
                else{p.table = table != nullptr ? table : &info.terms(kind, nlegs(a));}
                std::size_t ninst;
                if constexpr (action)
                {
                    p.extra = T(acc::shift(*ops, row, ci));
                    p.overlap = p.extra != T(0.0);
                    ninst = p.overlap + p.table->term.size();
                    if (m_pairs.empty() || m_pairs.back().row != row){m_segment_pair.push_back(m_pairs.size()); ++segment;}
                }
                else
                {
                    p.out = opt.time_dependent_only ? &p.table->time_dependent : &p.table->all;
                    p.overlap = cross && !opt.time_dependent_only;
                    ninst = p.overlap + p.out->subterm.size();
                    if (ninst == 0){continue;}
                    segment += p.overlap + p.out->ind.size();
                }
                if constexpr (kind == term_kind::bond){m_children.push_back(p.block);}
                else if constexpr (!leaf){for (std::size_t j = 0; j < nlegs(a); ++j){m_children.push_back(&acc::child(E, j, row, ci));}}
                if constexpr (in_place){for (std::size_t j = 0; j < L; ++j){(j < free ? p.pre : p.post) *= j == free ? 1 : m_dims[dims + 1 + L + j];}}
                if constexpr (mean_field){used.resize(std::max(used.size(), std::max(row, col) + 1), 0); used[row] = used[col] = 1;}
                first += ninst;
                m_pairs.push_back(p);
            }
            m_index.n = first;
            m_keys.n = segment;
            // the pair of each instance (and segment)
            m_instance_pair.reserve(first);
            if constexpr (!action){m_segment_pair.reserve(segment);}
            for (std::size_t q = 0; q < m_pairs.size(); ++q)
            {
                m_instance_pair.resize(q + 1 < m_pairs.size() ? m_pairs[q + 1].first : first, q);
                if constexpr (!action){m_segment_pair.resize(q + 1 < m_pairs.size() ? m_pairs[q + 1].segment : segment, q);}
            }
            if constexpr (mean_field){CALL_AND_RETHROW(copy_sets(used));}
        }
        node_term_view(const node_term_view &) = delete;
        node_term_view &operator=(const node_term_view &) = delete;

        const linalg::indexed::index_set &index() const { return m_index; }
        linalg::indexed::segments<offset_view, linalg::indexed::identity_keys> segments() const { return {m_index, m_offsets, m_keys}; }
        output_view &outputs() const { return m_outputs; }
        linalg::indexed::family_of<set_view> bra() const { return {m_bra}; }
        linalg::indexed::family_of<set_view> ket() const { return {m_ket}; }
        linalg::indexed::family_of<slice_view> bra_slices() const { return {m_slices}; }
        const shape_view &ket_shapes() const { return m_shapes; }
        linalg::indexed::coefficients_of<coeff_view> coeff() const { return {m_coeff}; }
        linalg::indexed::optional_family_of<mf_view> mean_fields() const { return {m_mf, true}; }
        const node_term_view &chains() const { return *this; }
        chain_range chain(std::size_t r) const { return chain_range(*this, at(r)); }

        // ---------------------------------------------------------------- what a plan selects its recorded program by
        // (see linalg::indexed::plan::bind): the options and free leg, the pairs, their operator blocks and the shapes of their sets
        std::size_t variant() const { return m_opt.variant(); }
        void binding(std::vector<std::size_t> &key) const
        {
            shapes(key);
            if (m_table != nullptr){key.push_back(m_table->uid);}
            for (const auto &pr : m_pairs_in)
            {
                key.push_back(acc::info(m_cinf, pr[0], pr[1]).uid());
                if (m_cinf_p != nullptr){key.push_back(acc::info(*m_cinf_p, pr[0], pr[1]).uid());}
            }
        }
        // the coefficients that can change with time (and the energy shifts)
        void varying(std::vector<T> &c) const
        {
            for (const pair_terms &p : m_pairs)
            {
                if constexpr (action){c.push_back(p.extra);}
                for (std::size_t i : p.table->varying){c.push_back(p.table->coefficient(*p.info, i));}
            }
        }
        // the binding but for the operators, the segments, the kind and shape of every step, the coefficients and the mean fields
        void structure(std::vector<std::size_t> &s) const
        {
            shapes(s);
            s.push_back(m_keys.n);
            for (std::size_t g = 0; g <= m_keys.n; ++g){s.push_back(m_offsets[g]);}
            for (std::size_t r = 0; r < m_index.n; ++r)
            {
                for (const step_type &st : chain(r)){s.insert(s.end(), {st.kind(), st.npre, st.d_in, st.d_out, st.npost});}
                s.push_back(npos);
                linalg::indexed::append_bits(s, m_coeff[r]);
                if constexpr (action){s.push_back(m_mf[r] != nullptr);}
            }
        }

    private:
        // the options and free leg, and each pair with the legs of its sets (and output)
        void shapes(std::vector<std::size_t> &s) const
        {
            s.insert(s.end(), {std::size_t(kind), variant(), m_free, m_pairs_in.size()});
            for (const auto &pr : m_pairs_in){s.insert(s.end(), {pr[0], pr[1]});}
            s.insert(s.end(), m_dims.begin(), m_dims.end());
        }

        std::size_t bra_leg(const pair_terms &p, std::size_t j) const { return m_dims[p.dims + 1 + m_dims[p.dims] + j]; }

        instance at(std::size_t r) const
        {
            const pair_terms &p = m_pairs[m_instance_pair[r]];
            const std::size_t u = r - p.first;
            if (p.overlap && u == 0){return {&p, npos};}
            if constexpr (action){return {&p, u - p.overlap};}
            else{return {&p, p.out->subterm[u - p.overlap]};}
        }

        // the copies a mean field reads of the sets used: the ket and bra with their legs cycled to begin at f + 1 (the bra's only
        // when it is not the ket), or with f in place the conjugated bra
        void copy_sets(const std::vector<char> &used)
        {
            set_copies<T, backend> &c = *m_copies;
            const bool bra = cycled && acc::node(m_B) != acc::node(m_A);
            c.index.assign(used.size(), npos);
            std::size_t k = 0;
            for (std::size_t s = 0; s < used.size(); ++s){if (used[s]){c.index[s] = k++;}}
            c.ket.resize(cycled ? k : 0);
            c.bra.resize(bra || in_place ? k : 0);
            for (std::size_t s = 0; s < used.size(); ++s)
            {
                if (!used[s]){continue;}
                if constexpr (in_place)
                {
                    const auto bm = acc::set(m_B, s).as_matrix();
                    CALL_AND_HANDLE(c.bra[c.index[s]].resize(bm.shape(0), bm.shape(1)), "Failed to resize a conjugated set.");
                    CALL_AND_HANDLE(c.bra[c.index[s]] = linalg::conj(bm), "Failed to conjugate a set.");
                }
                else
                {
                    cycle(acc::set(m_A, s), c.ket[c.index[s]]);
                    if (bra){cycle(acc::set(m_B, s), c.bra[c.index[s]]);}
                }
            }
        }

        void cycle(const set_type &a, mat &out) const
        {
            const auto am = a.as_matrix();
            std::size_t pre = 1;
            for (std::size_t j = 0; j <= m_free; ++j){pre *= a.dim(j);}
            const std::size_t post = am.size() / pre, af = a.dim(m_free);
            CALL_AND_HANDLE(out.resize(am.size() / af, af), "Failed to resize a cycled set.");
            auto c = out.reinterpret_shape(post, pre);
            CALL_AND_HANDLE(c = linalg::trans(am.reinterpret_shape(pre, post)), "Failed to cycle the legs of a set.");
        }

        const cinf_type &m_cinf;
        const cinf_type *m_cinf_p;
        const anode &m_B, &m_A;
        const pairs_type &m_pairs_in;
        env_options m_opt;
        std::size_t m_free;
        set_copies<T, backend> *m_copies;
        rtype *m_res;
        const table_type *m_table;
        std::vector<pair_terms> m_pairs;
        std::vector<block_type *> m_children;
        std::vector<std::size_t> m_dims;   // each pair's number of legs, the legs of its ket and bra (and its output's shape)
        std::vector<std::size_t> m_instance_pair, m_segment_pair;   // the pair of each instance and segment
        linalg::indexed::index_set m_index{0};
        linalg::indexed::identity_keys m_keys{0};
        offset_view m_offsets{this};
        mutable output_view m_outputs{this};
        set_view m_bra{this, true}, m_ket{this, false};
        slice_view m_slices{this};
        shape_view m_shapes{this};
        coeff_view m_coeff{this};
        mf_view m_mf{this};
    };

    using pair_list = std::vector<std::array<std::size_t, 2>>;
    inline constexpr std::size_t free_parent = std::size_t(-1);

    // The dense sections of a statement of node A (bra B) over its set pairs, as the instances of a dense contraction (see
    // linalg::indexed::dense_contract): A with the dense core W of the pair's operator node and the stacks of its legs, the children's
    // spf S_j and on the parent leg the mean field M (the identity where the core has none, or the overlap when the bra is another set):
    //
    //      single particle:        spf[w]    = B^H (W x S_0 x ... x S_{n-1}) A        (leg n open)
    //      mean field of child f:  mf[w]     = B^H (W_p x S_j != f x M) A             (leg f open, W_p and M of the parent)
    //      action:                 res[row] += (W x S_0 x ... x S_{n-1} x M) A
    template <bool ms, term_kind kind, typename cinf_type, typename hnode, typename anode, typename rtype = std::nullptr_t>
    class dense_term_view
    {
        using acc = env_access<ms>;
        using info_type = std::decay_t<decltype(acc::info(std::declval<const cinf_type &>(), 0, 0))>;
        using mat = linalg::matrix<typename info_type::value_type, typename info_type::backend_type>;
        static constexpr bool mean_field = kind == term_kind::mf, action = kind == term_kind::action;
        static decltype(auto) set_of(const anode &x, std::size_t s){if constexpr (action){return acc::elem(x, s);} else{return acc::set(x, s);}}
        template <typename S, typename V>
        static void legs(const S &a, V &d){d.assign(a.dims().begin(), a.dims().end()); d.push_back(a.hrank());}

        struct pair_info { std::size_t row, ci, col; bool square; };

    public:
        struct output_view
        {
            const dense_term_view *t;
            struct stack
            {
                const dense_term_view *t;
                std::size_t r;
                decltype(auto) operator[](std::size_t w) const { return t->output(r, w); }
                // the output of index w of the open leg (an action has none)
                auto at(std::size_t w) const
                {
                    if constexpr (action){(void)w; return static_cast<std::decay_t<decltype(t->output(r, 0))> *>(nullptr);}
                    else{return &t->output(r, w);}
                }
            };
            stack operator[](std::size_t r) const { return {t, r}; }
        };

        // the dense terms of cinf at the environment node h (none when only the time dependent terms are updated); a mean field's of
        // child free = h.child_id() with the core of cinf_p and the stacks of h's parent; res the outputs of an action
        dense_term_view(const cinf_type &cinf, const cinf_type *cinf_p, hnode &h, const anode &B, const anode &A, const pair_list &pairs, env_options opt, std::size_t free, rtype *res = nullptr)
            : m_core(mean_field ? *cinf_p : cinf), m_h(h), m_B(B), m_A(A), m_free(free), m_res(res)
        {
            if (opt.time_dependent_only){return;}
            for (const auto &pr : pairs)
            {
                const std::size_t row = pr[0], ci = pr[1], col = acc::col(cinf, row, ci);
                const info_type &c = acc::info(cinf, row, ci);
                const auto &a = set_of(A, col);
                const auto &b = set_of(B, row);
                if ((mean_field ? c.dense_mf_width() : c.dense_width()) == 0 || as_matrix_of(a).size() == 0 || as_matrix_of(b).size() == 0){continue;}
                m_pairs.push_back({row, ci, col, &a == &b});
            }
            m_index.n = m_pairs.size();
        }
        dense_term_view(const dense_term_view &) = delete;
        dense_term_view &operator=(const dense_term_view &) = delete;

        const linalg::indexed::index_set &index() const { return m_index; }
        output_view &outputs() const { return m_outputs; }
        std::size_t key(std::size_t r) const { return action ? m_pairs[r].row : r; }
        static constexpr bool keeps_open = false;
        std::size_t open(std::size_t r) const { const std::size_t n = set_of(m_A, m_pairs[r].col).nmodes(); return mean_field ? m_free : (action ? n + 1 : n); }
        const mat &core(std::size_t r) const { return info(r).dense_tensor(); }
        decltype(auto) ket(std::size_t r) const { return as_matrix_of(set_of(m_A, m_pairs[r].col)); }
        decltype(auto) bra(std::size_t r) const { return as_matrix_of(set_of(m_B, m_pairs[r].row)); }

        template <typename V>
        void dims(std::size_t r, V &rd, V &kd, V &bd) const
        {
            const info_type &c = info(r);
            rd.assign(c.dense_child_dims().begin(), c.dense_child_dims().end());
            rd.push_back(c.dense_width());
            legs(set_of(m_A, m_pairs[r].col), kd);
            legs(set_of(m_B, m_pairs[r].row), bd);
        }

        // matrix j of the stack of leg i: a child's spf, or the parent's mean field (null: the identity)
        const mat *stack(std::size_t r, std::size_t i, std::size_t j) const
        {
            const pair_info &p = m_pairs[r];
            auto &&E = env();
            if constexpr (kind == term_kind::spf){return &acc::child(E, i, p.row, p.ci).spf(j);}
            else
            {
                if (i < set_of(m_A, p.col).nmodes()){return &acc::child(E, i, p.row, p.ci).spf(j);}
                const auto &e = acc::block(E, p.row, p.ci);
                if (!info(r).is_identity_mf_at(j)){return &e.mf(j);}
                return p.square ? nullptr : &e.mf_id();
            }
        }

        decltype(auto) output(std::size_t r, std::size_t w) const
        {
            const pair_info &p = m_pairs[r];
            if constexpr (action){auto &&m = as_matrix_of(acc::out(*m_res, p.row)); return m.reinterpret_shape(m.shape(0), m.shape(1));}
            else if constexpr (mean_field){return acc::block(m_h, p.row, p.ci).mf(w);}
            else{return acc::block(m_h, p.row, p.ci).spf(w);}
        }

    private:
        const info_type &info(std::size_t r) const { return acc::info(m_core, m_pairs[r].row, m_pairs[r].ci); }
        // the environment node whose blocks hold the stacks: a mean field's parent (a view of it, for a slice of an environment)
        decltype(auto) env() const {if constexpr (mean_field){return m_h.parent();} else{return (m_h);}}

        const cinf_type &m_core;
        hnode &m_h;
        const anode &m_B, &m_A;
        std::size_t m_free;
        rtype *m_res;
        std::vector<pair_info> m_pairs;
        linalg::indexed::index_set m_index{0};
        mutable output_view m_outputs{this};
    };

    template <bool ms, typename cinf_type, typename hnode, typename anode>
    dense_term_view<ms, term_kind::spf, cinf_type, hnode, anode> dense_spf_terms(const cinf_type &cinf, hnode &h, const anode &B, const anode &A, const pair_list &pairs, env_options opt)
    {
        return {cinf, nullptr, h, B, A, pairs, opt, free_parent};
    }

    template <bool ms, typename cinf_type, typename hnode, typename anode>
    dense_term_view<ms, term_kind::mf, cinf_type, hnode, anode> dense_mf_terms(const cinf_type &hinf, const cinf_type &hinf_p, hnode &h, const anode &B, const anode &A, const pair_list &pairs)
    {
        return {hinf, &hinf_p, h, B, A, pairs, {}, std::size_t(h.child_id())};
    }

    template <bool ms, typename vtype, typename hnode, typename cinf_type, typename rtype>
    dense_term_view<ms, term_kind::action, cinf_type, hnode, vtype, rtype> dense_action_terms(const vtype &v, hnode &h, const cinf_type &cinf, rtype &res, const pair_list &pairs, const vtype *b = nullptr)
    {
        return {cinf, nullptr, h, b != nullptr ? *b : v, v, pairs, {}, free_parent, &res};
    }

    // the single particle terms of the branch node A (bra B), whose environment node is h, over the set pairs
    template <bool ms, typename cinf_type, typename hnode, typename anode>
    node_term_view<ms, term_kind::spf, false, cinf_type, hnode, anode, std::nullptr_t> spf_terms(const cinf_type &cinf, hnode &h, const anode &B, const anode &A, const pair_list &pairs, env_options opt)
    {
        return {nullptr, cinf, nullptr, h, B, A, pairs, opt, free_parent, nullptr};
    }

    // the single particle terms of the leaf node A (bra B), whose site operators are ops
    template <bool ms, typename ops_type, typename cinf_type, typename hnode, typename anode>
    node_term_view<ms, term_kind::spf, true, cinf_type, hnode, anode, ops_type> leaf_spf_terms(const ops_type &ops, const cinf_type &cinf, hnode &h, const anode &B, const anode &A, const pair_list &pairs, env_options opt)
    {
        return {&ops, cinf, nullptr, h, B, A, pairs, opt, free_parent, nullptr};
    }

    // the mean field terms of the child of node A (bra B) whose environment node is h, and whose operator node is hinf (hinf_p: that
    // of A), reading the copies of the sets it needs into copies
    template <bool ms, typename cinf_type, typename hnode, typename anode, typename copies_type>
    node_term_view<ms, term_kind::mf, false, cinf_type, std::decay_t<decltype(std::declval<hnode &>().parent())>, anode, std::nullptr_t>
    mf_terms(const cinf_type &hinf, const cinf_type &hinf_p, hnode &h, const anode &B, const anode &A, const pair_list &pairs, env_options opt, copies_type &copies)
    {
        auto &&E = h.parent();
        return {nullptr, hinf, &hinf_p, E, B, A, pairs, opt, std::size_t(h.child_id()), &copies};
    }

    // The terms of a block of a matrix element, an overlap or a trace, out = op(B) (x_j E_j) K (op applied by the statement): table gives
    // its row r and E_j the block r of child j of the observable node h, or none for an identity child.
    template <typename hnode, typename anode, typename T, typename backend>
    node_term_view<false, term_kind::spf, false, sttn_node_data<T, backend>, hnode, anode, std::nullptr_t> block_terms(const node_term_table<T, backend> &table, hnode &h, const anode &B, const anode &K)
    {
        static const sttn_node_data<T, backend> none;
        static const pair_list one{{{0, 0}}};
        return {nullptr, none, nullptr, h, B, K, one, {}, free_parent, nullptr, nullptr, &table};
    }

    // The outputs of a statement with no environment, read as the blocks it writes: block k the slice k of a stack of n equal blocks of
    // rows x cols (the stack's storage of at least n rows x cols elements).
    template <typename T, typename backend>
    struct output_stack
    {
        typename linalg::matrix<T, backend>::storage_type storage;
        std::size_t rows, cols;
        output_stack &operator()() { return *this; }
        linalg::reinterpreted_tensor<T, 2, backend> spf(std::size_t k) const { return {linalg::subview(storage, k * rows * cols, rows * cols), true, rows, cols}; }
        linalg::reinterpreted_tensor<T, 2, backend> spf_id() const { return spf(0); }
    };

    // The terms of the action of the site operators ops on the leaf A, out[ind] = sum_i c_i O_i A, over the sparse terms with single
    // particle factors (an identity term has none; see node_term_table), written to the blocks of out.
    template <typename ops_type, typename cinf_type, typename anode, typename T, typename backend>
    node_term_view<false, term_kind::spf, true, cinf_type, output_stack<T, backend>, anode, ops_type> leaf_contraction_terms(const ops_type &ops, const cinf_type &cinf, output_stack<T, backend> &out, const anode &A)
    {
        static const pair_list one{{{0, 0}}};
        return {&ops, cinf, nullptr, out, A, A, one, {}, free_parent, nullptr};
    }

    // The terms of the action of the operator hprim on v (a node, or a vector of the sets of a multiset node), whose environment node is
    // h, added to res: at a branch (the sparse terms; its dense section is a dense_term_view), at a leaf, or on the bond above h.  With a bra b
    // (the trial node of an ALS fit) every pair is read as an overlap and the outputs have the shapes of b.
    template <bool ms, term_kind kind, bool leaf, typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
    node_term_view<ms, kind, leaf, cinf_type, hnode, vtype, env_type, rtype> action_terms(const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const pair_list &pairs, const vtype *b = nullptr)
    {
        return {&hprim, cinf, nullptr, h, b != nullptr ? *b : v, v, pairs, {b != nullptr, false}, free_parent, nullptr, &res};
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_NODE_TERMS_HPP_
