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

#ifndef PYTTN_TTNS_LIB_CORE_EXPANSION_TERMS_HPP_
#define PYTTN_TTNS_LIB_CORE_EXPANSION_TERMS_HPP_

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "node_terms.hpp"

namespace ttns
{
    // The terms of the two site energy variations of a bond (the subspace expansion) for set row, one output R_r per selected term
    // (term hinds[r] of the block cis[r] of row), read from the operator's term tables (sttn_node_data::terms):
    //
    //      lower (A the child, its parent bond open):      R_r = sum_i c_i (O_i,0 x ... x O_i,n-1) (A F)
    //      upper (A the parent, its leg f to the child):   R_r = sum_i c_i (x_{j != f} O_i,j) A M_i^T
    //
    // with O the children's spf (their overlaps where a term of another set has none), the site operators at a leaf, F the bond matrix of
    // the source set (or its amplitude; kets holds the products A F by set), M_i the parent's mean field (none for the identity, its
    // overlap across sets).  A term of another set with no factor of the kind (an energy shift, an identity mean field) is the overlaps
    // alone.  The dense terms are the dense contraction dense(), the open leg kept in place.  The outputs are resized here.
    template <bool ms, bool upper, bool leaf, typename cinf_type, typename hnode, typename anode, typename ops_type, typename out_type>
    class expansion_term_view
    {
        using acc = env_access<ms>;
        using info_type = std::decay_t<decltype(acc::info(std::declval<const cinf_type &>(), 0, 0))>;
        using T = typename info_type::value_type;
        using backend = typename info_type::backend_type;
        using mat = linalg::matrix<T, backend>;
        using table_type = node_term_table<T, backend>;
        using site_op = site_operator<T, backend>;
        using hinds_type = linalg::vector<std::size_t>;
        static constexpr bool grouped = linalg::indexed::lowers_to_grouped_gemm<backend>::value;
        static constexpr std::size_t npos = std::size_t(-1);

        // a block of row with selected terms: its column, operator nodes and table, and whether it reads another set
        struct block_terms { std::size_t ci, col; const info_type *info, *info_p; const table_type *table; const void *ops; bool cross; };
        // instance: sub-term sub of the table of a block (npos: the overlaps alone, coefficient c)
        struct instance { std::size_t block, sub, ind; T c; };

    public:
        using step_type = linalg::indexed::mode_step<mat, site_op, linalg::diagonal_matrix<T, backend>>;

        expansion_term_view(const cinf_type &cinf, const cinf_type *cinf_p, hnode &E, const anode &A, const ops_type *ops, const std::vector<mat> *kets, std::size_t row,
                            const hinds_type &hinds, const hinds_type *cis, std::size_t free, std::vector<out_type> &res)
            : m_E(E), m_A(A), m_kets(kets), m_row(row), m_free(free), m_res(res), m_dense(*this)
        {
            const auto &a_row = acc::set(A, row);
            const std::size_t n = a_row.nmodes();
            m_offset.assign(1, 0);
            m_rows.assign(hinds.size(), 0);
            m_cols.assign(hinds.size(), 0);
            for (std::size_t r = 0; r < hinds.size(); ++r)
            {
                const std::size_t ci = cis != nullptr ? (*cis)[r] : 0, ind = hinds[r];
                if (m_blocks.empty() || m_blocks.back().ci != ci)
                {
                    const info_type &info = acc::info(cinf, row, ci);
                    const std::size_t col = acc::col(cinf, row, ci);
                    block_terms b{ci, col, &info, upper ? &acc::info(*cinf_p, row, ci) : nullptr, nullptr, nullptr, col != row};
                    if constexpr (leaf){const auto &o = acc::operators(*ops, row, ci); b.ops = &o; b.table = &info.terms(term_kind::action, 1, nullptr, &o, {grouped, grouped ? multiset_leaf_batch_max_dimension : 0});}
                    else if constexpr (upper){b.table = &info.terms(term_kind::mf, n + 1, b.info_p);}
                    else{b.table = &info.terms(term_kind::action, n);}
                    m_blocks.push_back(b);
                }
                const block_terms &b = m_blocks.back();
                const info_type &info = *b.info;
                const auto &a = acc::set(A, b.col);
                // the output: the rows of the ket in the bra's (row's) dimensions but on leg f, its columns those of A F or of row's bond
                std::size_t rows = 1;
                for (std::size_t j = 0; j < n; ++j){rows *= (upper && j == free) ? a.dim(j) : a_row.dim(j);}
                if constexpr (leaf){rows = as_matrix_of(a_row).shape(0);}
                m_rows[r] = rows;
                m_cols[r] = upper ? as_matrix_of(a_row).shape(1) : (*kets)[b.col].shape(1);
                if constexpr (upper)
                {
                    std::size_t pre = 1;
                    for (std::size_t j = 0; j < free; ++j){pre *= a_row.dim(j);}
                    CALL_AND_HANDLE(res[r].resize(pre, a.dim(free), rows * m_cols[r] / (pre * a.dim(free))), "Failed to resize a two site energy term.");
                }
                else{CALL_AND_HANDLE(res[r].resize(rows, m_cols[r]), "Failed to resize a two site energy term.");}

                if (ind < (upper ? info.dense_mf_width() : info.dense_width())){m_dense.select(m_blocks.size() - 1, ind, r); continue;}
                const table_type &t = *b.table;
                const std::size_t before = m_inst.size();
                for (std::size_t i = 0; i < t.term.size(); ++i){if (t.term[i] == ind){m_inst.push_back({m_blocks.size() - 1, i, ind, coefficient(info, t, i)});}}
                if (b.cross && m_inst.size() == before)
                {
                    // an energy shift, or (upper) a term with an identity mean field: the overlaps alone
                    if (ind == info.nterms()){m_inst.push_back({m_blocks.size() - 1, npos, ind, T(1.0)});}
                    else if (upper && info.is_identity_mf_at(ind))
                    {
                        T c(info[ind].nmf_terms() == 0 ? 1.0 : 0.0);
                        for (std::size_t i = 0; i < info[ind].nmf_terms(); ++i){c += info[ind].mf_coeff(i);}
                        m_inst.push_back({m_blocks.size() - 1, npos, ind, c});
                    }
                }
                m_keys.push_back(r);
                m_offset.push_back(m_inst.size());
            }
            m_index.n = m_inst.size();
            for (std::size_t q = 0; q < m_inst.size(); ++q){add_chain(m_inst[q]);}
        }
        expansion_term_view(const expansion_term_view &) = delete;
        expansion_term_view &operator=(const expansion_term_view &) = delete;

        // ---------------------------------------------------------------- the families of the sparse statement
        struct ket_view
        {
            using value_type = mat;
            const expansion_term_view *t;
            auto operator[](std::size_t q) const { return t->ket_of(t->m_blocks[t->m_inst[q].block].col); }
        };
        struct coeff_view
        {
            const expansion_term_view *t;
            T operator[](std::size_t q) const { return t->m_inst[q].c; }
        };
        // the parent's mean field of each instance (upper; null: the identity)
        struct mf_view
        {
            const expansion_term_view *t;
            const mat *operator[](std::size_t q) const
            {
                const instance &in = t->m_inst[q];
                const block_terms &b = t->m_blocks[in.block];
                const auto &e = acc::block(t->m_E, t->m_row, b.ci);
                const std::size_t k = in.sub == npos ? npos : b.table->op[in.sub * b.table->nlegs + b.table->nlegs - 1];
                if (k != npos){return &e.mf(k);}
                return b.cross ? &e.mf_id() : nullptr;
            }
        };
        // output r as a matrix
        struct output_view
        {
            using value_type = mat;
            const expansion_term_view *t;
            auto operator[](std::size_t r) const { return t->m_res[r].reinterpret_shape(t->m_rows[r], t->m_cols[r]); }
        };

        const linalg::indexed::index_set &index() const { return m_index; }
        linalg::indexed::segments<> segments() const { return {m_index, m_offset, m_keys}; }
        output_view &outputs() const { return m_outputs; }
        linalg::indexed::family_of<ket_view> ket() const { return {m_ket}; }
        linalg::indexed::coefficients_of<coeff_view> coeff() const { return {m_coeff}; }
        linalg::indexed::optional_family_of<mf_view> mean_fields() const { return {m_mf, true}; }
        const linalg::indexed::mode_chains<mat, site_op, linalg::diagonal_matrix<T, backend>> &chains() const { return m_chains; }

        // ---------------------------------------------------------------- the dense terms (see linalg::indexed::dense_contract)
        class dense_view
        {
        public:
            explicit dense_view(const expansion_term_view &t) : m_t(t) {}
            struct outs
            {
                const dense_view *d;
                std::size_t q;
                out_type *at(std::size_t w) const
                {
                    const std::size_t r = d->m_out[d->m_first[q] + w];
                    return r == npos ? nullptr : &d->m_t.m_res[r];
                }
            };
            struct output_view
            {
                const dense_view *d;
                outs operator[](std::size_t q) const { return {d, q}; }
            };

            const linalg::indexed::index_set &index() const { return m_index; }
            output_view &outputs() const { return m_outputs; }
            std::size_t key(std::size_t q) const { return q; }
            std::size_t open(std::size_t q) const { return upper ? m_t.m_free : set(q).nmodes(); }
            static constexpr bool keeps_open = true;
            const mat &core(std::size_t q) const { return (upper ? *block(q).info_p : *block(q).info).dense_tensor(); }
            auto ket(std::size_t q) const { return m_t.ket_of(block(q).col); }

            template <typename V>
            void dims(std::size_t q, V &rd, V &kd, V &bd) const
            {
                const info_type &c = upper ? *block(q).info_p : *block(q).info;
                rd.assign(c.dense_child_dims().begin(), c.dense_child_dims().end());
                rd.push_back(c.dense_width());
                const auto &a = set(q);
                kd.assign(a.dims().begin(), a.dims().end());
                kd.push_back(ket(q).shape(1));
                bd = kd;
            }

            // matrix j of the stack of leg i: a child's spf, or the parent's mean field (null: the identity)
            const mat *stack(std::size_t q, std::size_t i, std::size_t j) const
            {
                const block_terms &b = block(q);
                if (i < set(q).nmodes()){return &acc::child(m_t.m_E, i, m_t.m_row, b.ci).spf(j);}
                const auto &e = acc::block(m_t.m_E, m_t.m_row, b.ci);
                if (!b.info_p->is_identity_mf_at(j)){return &e.mf(j);}
                return b.cross ? &e.mf_id() : nullptr;
            }
            // term w of block k (selected r) has a dense output
            void select(std::size_t k, std::size_t w, std::size_t r)
            {
                if (m_block.empty() || m_block.back() != k)
                {
                    const info_type &c = *m_t.m_blocks[k].info;
                    m_block.push_back(k);
                    m_first.push_back(m_out.size());
                    m_out.resize(m_out.size() + (upper ? c.dense_mf_width() : c.dense_width()), npos);
                    m_index.n = m_block.size();
                }
                m_out[m_first.back() + w] = r;
            }

        private:
            const block_terms &block(std::size_t q) const { return m_t.m_blocks[m_block[q]]; }
            decltype(auto) set(std::size_t q) const { return acc::set(m_t.m_A, block(q).col); }

            const expansion_term_view &m_t;
            std::vector<std::size_t> m_block, m_first, m_out;   // the block of each instance, its first output, the output of each w
            linalg::indexed::index_set m_index{0};
            mutable output_view m_outputs{this};
        };
        const dense_view &dense() const { return m_dense; }

    private:
        // the ket of set col: A (upper) or A F (lower)
        auto ket_of(std::size_t col) const
        {
            if constexpr (upper){const auto &m = as_matrix_of(acc::set(m_A, col)); return m.reinterpret_shape(m.shape(0), m.shape(1));}
            else{const mat &m = (*m_kets)[col]; return m.reinterpret_shape(m.shape(0), m.shape(1));}
        }

        // the coefficient of sub-term i of term ind: its single particle (lower) or mean field (upper) factor, an identity the sum of them
        static T coefficient(const info_type &info, const table_type &t, std::size_t i)
        {
            const std::size_t ind = t.term[i], f = t.factor[i];
            if (upper){return T(info[ind].mf_coeff(f));}
            if (f != npos){return T(info[ind].spf_coeff(f));}
            T s(0.0);
            for (std::size_t j = 0; j < info[ind].spf_coeff().size(); ++j){s += info[ind].spf_coeff(j);}
            return s;
        }

        // The steps of an instance: at a leaf its site operator, otherwise leg by leg the child's spf (the overlap across sets, none
        // on leg f of the upper node), and where the grouped gemm lowers the chain the identity on the legs without one so that it is
        // applied leg by leg.
        void add_chain(const instance &in)
        {
            const block_terms &b = m_blocks[in.block];
            const auto &a = acc::set(m_A, b.col), &a_row = acc::set(m_A, m_row);
            const std::size_t cols = upper ? as_matrix_of(a).shape(1) : (*m_kets)[b.col].shape(1);
            if constexpr (leaf)
            {
                if (in.sub != npos && b.table->factor[in.sub] != npos)
                {
                    const auto &st = b.table->site[in.sub];
                    using sk = typename table_type::site_kind;
                    const std::size_t da = as_matrix_of(a).shape(0), db = as_matrix_of(a_row).shape(0);
                    if (st.kind == sk::dense){m_chains.add(b.table->dense[st.copy], 1, da, db, cols);}
                    else
                    {
                        using site_ops = std::decay_t<decltype(acc::operators(std::declval<const ops_type &>(), 0, 0))>;
                        const site_op &op = (*static_cast<const site_ops *>(b.ops))[st.mode][st.index];
                        if (st.kind == sk::diagonal){m_chains.add_diagonal(static_cast<const ops::diagonal_matrix_operator<T, backend> &>(*op.shared_op()).mat(), 1, da, cols);}
                        else{m_chains.add_general(op, da, db, cols);}
                    }
                }
            }
            else
            {
                const std::size_t n = a.nmodes();
                const std::size_t *ops = in.sub == npos ? nullptr : b.table->op.data() + in.sub * b.table->nlegs;
                bool any = false;
                for (std::size_t j = 0; j < n; ++j){any = any || ((j != m_free || !upper) && (b.cross || (ops != nullptr && ops[j] != npos)));}
                std::size_t npre = 1, rest = as_matrix_of(a).shape(0) * cols;
                for (std::size_t j = 0; j < n; ++j)
                {
                    const std::size_t da = a.dim(j), npost = rest / da;
                    const std::size_t k = ops == nullptr ? npos : ops[j];
                    const bool open = upper && j == m_free;
                    if (!open && k != npos){m_chains.add(acc::child(m_E, j, m_row, b.ci).spf(k), npre, da, a_row.dim(j), npost); npre *= a_row.dim(j);}
                    else if (!open && b.cross){m_chains.add(acc::child(m_E, j, m_row, b.ci).spf_id(), npre, da, a_row.dim(j), npost); npre *= a_row.dim(j);}
                    else
                    {
                        if (grouped && any){m_chains.steps.push_back(step_type{nullptr, nullptr, npre, da, da, npost});}
                        npre *= da;
                    }
                    rest = npost;
                }
            }
            m_chains.close();
        }

        hnode &m_E;
        const anode &m_A;
        const std::vector<mat> *m_kets;
        std::size_t m_row, m_free;
        std::vector<out_type> &m_res;
        std::vector<block_terms> m_blocks;
        std::vector<instance> m_inst;
        std::vector<std::size_t> m_offset, m_keys, m_rows, m_cols;
        linalg::indexed::index_set m_index{0};
        linalg::indexed::mode_chains<mat, site_op, linalg::diagonal_matrix<T, backend>> m_chains;
        mutable output_view m_outputs{this};
        ket_view m_ket{this};
        coeff_view m_coeff{this};
        mf_view m_mf{this};
        dense_view m_dense;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_EXPANSION_TERMS_HPP_
