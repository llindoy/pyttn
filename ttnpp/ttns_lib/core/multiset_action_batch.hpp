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

#ifndef PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_BATCH_HPP_
#define PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_BATCH_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <linalg/backends/dispatch.hpp>

namespace ttns
{
    // Whether a backend evaluates the sparse terms of a multiset action as batched launches (multiset_action_batch)
    // rather than term by term.
    template <typename backend>
    struct batch_multiset_actions : std::false_type {};
#ifdef PYTTN_BUILD_CUDA
    template <>
    struct batch_multiset_actions<linalg::cuda_backend> : std::true_type {};
#endif

    // The scratch, in bytes, one batch of multiset_action_batch may use.  Larger actions are split into several batches.
    inline std::size_t &multiset_action_batch_bytes()
    {
        static std::size_t bytes = std::size_t(64) << 20;
        return bytes;
    }

    // Identity matrices of the sizes batched chains need, kept for the life of their owner.
    template <typename T, typename backend>
    class batch_identities
    {
    public:
        std::size_t index(std::size_t d)
        {
            for (std::size_t i = 0; i < m_dims.size(); ++i){if (m_dims[i] == d){return i;}}
            linalg::matrix<T, linalg::blas_backend> id(d, d, T(0.0));
            for (std::size_t i = 0; i < d; ++i){id(i, i) = T(1.0);}
            m_ident.emplace_back(id);
            m_dims.push_back(d);
            return m_dims.size() - 1;
        }
        const linalg::matrix<T, backend> &operator[](std::size_t i) const { return m_ident[i]; }

    private:
        std::vector<std::size_t> m_dims;
        std::vector<linalg::matrix<T, backend>> m_ident;
    };

    // An ordered list of pointer-array gemms whose pointer arrays share one table, staged in one copy, and run as a grouped gemm:
    // the gemms recorded between two end_group() calls are independent of each other and are issued together (on the cuda backend
    // the small ones in one kernel launch, see linalg::grouped_gemm_plan), group after group.  begin(n, plan) gives room for n
    // pointers; the A, B and C arrays of each call are written at offset() before the call is recorded.  An output that sums
    // several products (record_output, then record_product for each product) takes its C pointer, then the A and B pointers of
    // each product, the same way.
    //
    // The plan is the caller's, kept with the caller's own plan.  The first call through an empty plan records it; later calls
    // must record the same gemms (the shapes and offsets of a plan are fixed, only the pointers change) and only refill and
    // restage the pointers.
    template <typename T, typename backend>
    class batch_launches
    {
    public:
        using dvt = typename linalg::traits<linalg::matrix<T, backend>>::device_value_type;
        using transform_type = typename backend::transform_type;
        using int_type = typename linalg::traits<backend>::int_type;
        using plan_type = linalg::grouped_gemm_plan<dvt, backend>;

        void **begin(std::size_t n, plan_type &plan)
        {
            m_plan = &plan;
            m_offset = 0;
            m_size = n;
            m_count = 0;
            m_noutputs = 0;
            m_nproducts = 0;
            m_recording = !plan.built();
            if (m_recording)
            {
                // the size of the kernel records is only known once the plan is finalised, so the pointers of the recording call
                // are written here and copied into the staging table in stage()
                plan.clear();
                if (m_record.size() < n){m_record.resize(n);}
                return m_record.data();
            }
            if (plan.nptr() != n){RAISE_EXCEPTION("A batched launch plan does not match the size of its pointer table.");}
            plan.ensure(linalg::grouped_gemm_small_limits());
            return m_table.host(plan.table_words());
        }
        std::size_t offset() const { return m_offset; }

        PYTTN_FORCE_INLINE void record(transform_type opA, transform_type opB, std::size_t m, std::size_t n, std::size_t k, std::size_t lda, std::size_t ldb, std::size_t ldc, bool accumulate, std::size_t count, const dvt &alpha = dvt(1.0))
        {
            const dvt one(1.0), zero(0.0);
            if (m_recording)
            {
                m_plan->add_batch(opA, opB, int_type(m), int_type(n), int_type(k), int_type(lda), int_type(ldb), int_type(ldc), alpha, accumulate ? one : zero, m_offset, count);
            }
            else
            {
                const bool same = m_plan->same_batch(m_count, opA, opB, int_type(m), int_type(n), int_type(k), int_type(lda), int_type(ldb), int_type(ldc), alpha, accumulate ? one : zero, m_offset, count);
                ASSERT(same, "A batched launch differs from the one its plan recorded.");
                (void)same;
            }
            ++m_count;
            m_offset += 3 * count;
        }

        // C = alpha sum_p op(A_p) op(B_p) + beta C over the products recorded after it, with the C pointer at offset()
        PYTTN_FORCE_INLINE void record_output(std::size_t m, std::size_t n, std::size_t ldc, const dvt &alpha, const dvt &beta)
        {
            if (m_recording)
            {
                m_plan->add_output(m_offset, int_type(m), int_type(n), int_type(ldc), alpha, beta);
            }
            else
            {
                const bool same = m_plan->same_output(m_noutputs, m_offset, int_type(m), int_type(n), int_type(ldc), alpha, beta);
                ASSERT(same, "A batched output differs from the one its plan recorded.");
                (void)same;
            }
            ++m_noutputs;
            m_offset += 1;
        }

        // a product of the last output recorded, with the A pointer at offset() and the B pointer after it
        PYTTN_FORCE_INLINE void record_product(transform_type opA, transform_type opB, std::size_t k, std::size_t lda, std::size_t ldb)
        {
            if (m_recording)
            {
                m_plan->add_product(m_offset, m_offset + 1, int_type(k), int_type(lda), int_type(ldb), opA, opB);
            }
            else
            {
                const bool same = m_plan->same_product(m_nproducts, m_offset, m_offset + 1, int_type(k), int_type(lda), int_type(ldb), opA, opB);
                ASSERT(same, "A batched product differs from the one its plan recorded.");
                (void)same;
            }
            ++m_nproducts;
            m_offset += 2;
        }

        // the launches recorded since the last end_group() run before any recorded after it
        void end_group()
        {
            if (m_recording){m_plan->end_group();}
        }

        void stage()
        {
            if (m_offset > m_size){RAISE_EXCEPTION("A batched launch list wrote past its pointer table.");}
            if (m_recording)
            {
                m_plan->finalise(m_offset, linalg::grouped_gemm_small_limits());
                void **p = m_table.host(m_plan->table_words());
                if (m_offset != 0){std::copy_n(m_record.data(), m_offset, p);}
                m_recording = false;
            }
            if (m_count != m_plan->nbatches() || m_noutputs != m_plan->noutputs() || m_nproducts != m_plan->nproducts() || m_offset != m_plan->nptr()){RAISE_EXCEPTION("A batched launch list does not match its plan.");}
            CALL_AND_RETHROW(m_table.stage(m_offset, *m_plan));
        }

        std::size_t ngroups() const { return m_plan->ngroups(); }

        void issue(std::size_t g)
        {
            CALL_AND_HANDLE(m_table.grouped(*m_plan, g), "Failed to evaluate a group of batched launches.");
        }

        // after the last group: the staging slot is not reused before the launches that read it are done
        void finish()
        {
            CALL_AND_HANDLE(m_table.finish(), "Failed to release a batched launch table.");
        }

    private:
        plan_type *m_plan = nullptr;
        bool m_recording = false;
        std::size_t m_offset = 0, m_size = 0, m_count = 0, m_noutputs = 0, m_nproducts = 0;
        std::vector<void *> m_record;
        linalg::ptr_batch_table<backend> m_table;
    };

    // The terms of the multiset branch site action that multiset_action_batch evaluates: every term past the dense section, one
    // chain per single particle sub-term, with an operator on each child taken from the environment node of that child.
    struct branch_action_terms
    {
        static constexpr bool site_operators = false; // whether the child operators are site operators rather than spfs
        template <typename A> static std::size_t nmodes(const A &a){return a.nmodes();}
        template <typename A> static std::size_t dim(const A &a, std::size_t s){return a.dim(s);}
        template <typename H> static auto &spf_node(H &h, std::size_t s){return h[s]();}

        // add(identity, ind, sub) for every chain of a pair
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

    // The terms of the multiset bond action: every term is a chain with the one "child" the row leg of the bond matrix, whose
    // operator is the single particle matrix of the bond.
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

    // The terms of the multiset leaf site action: every term, one chain per sub-term, with the one "child" the physical leg of
    // the leaf matrix, whose operator is the site operator of the sub-term.  The physical basis is shared by the sets, so the
    // identity is the identity on cross pairs too.
    struct leaf_action_terms : branch_action_terms
    {
        static constexpr bool site_operators = true;
        template <typename A> static std::size_t nmodes(const A &){return 1;}
        template <typename A> static std::size_t dim(const A &a, std::size_t){return a.as_matrix().shape(0);}

        template <typename C, typename Add>
        static void enumerate(const C &c, Add &&add){enumerate_from(c, 0, add);}

        // the site operator is looked up from the sub-term when the chain is evaluated
        template <typename C>
        static bool child_op(const C &, std::size_t, std::size_t sub, std::size_t, std::size_t &index){index = sub; return true;}
    };

    // The largest physical dimension of a leaf whose action is batched.  Its site operators are batched as dense copies, which
    // cost d^2 memory and flops per term and so only pay off while the launches dominate; larger leaves are applied term by term.
    inline constexpr std::size_t multiset_leaf_batch_max_dimension = 128;

    // Dense copies, on the backend, of the site operators of batched leaf chains, keyed by the operator object each was made from.
    // The copy holds that object, so its address is not reused, and is remade if it is resized; no primitive operator changes
    // otherwise once built (update is a no-op for each), so a copy cannot go stale.  Cleared when the owning operator changes.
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

    // The terms of a multiset action that terms selects (branch_action_terms, bond_action_terms, leaf_action_terms), every set
    // pair and every term at once.  Each term is a chain
    //
    //      X_t = (O_{t,0} x ... x O_{t,n-1}) A_col        rb_row += c_t X_t M_t^T
    //
    // with O the spf (or identity) operator of each child and M the mean field (or identity).  The mode products are taken one
    // child at a time as  Y[rest, b] = sum_a Y[a, rest] O[b, a],  which moves the contracted leg to the back, so every step is a
    // single gemm and after the last child the chain holds X_t^T[K, R].  Chains with the same shapes form a run.  The X_t^T of one
    // row are stacked into XT_row[W, R] and the c_t M_t^T into MT_row[W, P], so the sum over the terms of a row is the single gemm
    // rb += XT^T MT.  Each batch is issued as a grouped gemm: one group per child step across all runs (the first also transposing
    // the mean fields into MT), then, after the coefficient mask, one group of the closing gemms across all row shapes.
    //
    // The plan (chains, runs, offsets, and the grouped gemm of each batch) is kept until the node, its layout generation, the set
    // pairs or their shapes change.  Coefficients are read on every call.
    template <typename T, typename backend, typename terms>
    class multiset_action_batch
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using dvt = typename linalg::traits<mat>::device_value_type;
        using transform_type = typename backend::transform_type;
        using int_type = typename linalg::traits<backend>::int_type;

    private:
        enum : unsigned char { op_spf, op_spf_id, op_ident };            // the operator of a step, or the mean field of a chain
        enum : unsigned char { term_shift, term_identity, term_spf };    // what a chain evaluates

        struct op_ref
        {
            unsigned char kind;
            size_type index; // the spf / mean field term, or the identity
        };

        struct chain
        {
            size_type row, ci, col, ind, term;
            unsigned char what;
            op_ref mf;
            size_type idK, K, P, R, S, slot, xt, mt;
        };

        struct range { size_type begin, end; };
        struct row_block { size_type row, W, R, P, xt, mt, fill; };
        struct batch { range chains, runs, rows; size_type slots, xt, mt, mask, nptr; };

    public:
        void clear(){*this = multiset_action_batch();}

        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void apply(const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs, const void *node, size_type generation)
        {
            try
            {
                if (pairs.empty()){return;}
                if (!matches(v, h, cinf, hprim, res, pairs, node, generation)){CALL_AND_RETHROW(build(v, h, cinf, hprim, res, pairs, node, generation));}
                if (m_chains.empty()){return;}
                CALL_AND_RETHROW(refresh_mask(cinf, hprim));
                for (size_type i = 0; i < m_batches.size(); ++i){CALL_AND_RETHROW(evaluate(m_batches[i], m_grouped[i], v, h, cinf, hprim, res));}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply the batched terms of a multiset action.");
            }
        }

    private:
        using pair_key = std::array<size_type, 7>; // row, ci, whether the pair has an energy shift, the input and output shapes

        template <typename vtype, typename cinf_type, typename env_type, typename rtype>
        static pair_key key_of(const vtype &v, const cinf_type &cinf, const env_type &hprim, const rtype &res, const std::array<size_t, 2> &pr)
        {
            const auto a = v[cinf[pr[0]][pr[1]].col()].as_matrix();
            const auto r = res[pr[0]].as_matrix();
            return {{pr[0], pr[1], size_type(hprim.Eshift(pr[0], pr[1]) != T(0.0) ? 1 : 0), a.shape(0), a.shape(1), r.shape(0), r.shape(1)}};
        }

        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        bool matches(const vtype &v, const hnode &h, const cinf_type &cinf, const env_type &hprim, const rtype &res, const std::vector<std::array<size_t, 2>> &pairs, const void *node, size_type generation) const
        {
            if (node != m_node || generation != m_generation || static_cast<const void *>(&h) != m_env || static_cast<const void *>(&cinf) != m_cinf || pairs.size() != m_pairs.size()){return false;}
            for (size_type p = 0; p < pairs.size(); ++p){if (m_pairs[p] != key_of(v, cinf, hprim, res, pairs[p])){return false;}}
            return true;
        }

        size_type identity(size_type d){return m_ident.index(d);}

        size_type key(size_type c, size_type j) const {return m_dims[c * 2 * m_nmodes + j];}
        bool same_shape(size_type x, size_type y) const
        {
            for (size_type j = 0; j < 2 * m_nmodes; ++j){if (key(x, j) != key(y, j)){return false;}}
            return m_chains[x].K == m_chains[y].K && m_chains[x].P == m_chains[y].P;
        }

        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void build(const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res, const std::vector<std::array<size_t, 2>> &pairs, const void *node, size_type generation)
        {
            m_node = node; m_generation = generation; m_env = &h; m_cinf = &cinf;
            m_pairs.clear(); m_chains.clear(); m_ops.clear(); m_dims.clear(); m_runs.clear(); m_rows.clear(); m_batches.clear();
            m_grouped.clear();
            m_coeffs.clear();
            m_nmodes = terms::nmodes(v[cinf[pairs[0][0]][pairs[0][1]].col()]);
            const size_type n = m_nmodes;

            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1];
                const auto &c = cinf[row][ci];
                const size_type col = c.col();
                const bool cross = row != col;
                m_pairs.push_back(key_of(v, cinf, hprim, res, pr));
                const bool shift = m_pairs.back()[2] != 0;
                const auto &a = v[col];
                const auto &b = v[row];
                const auto am = a.as_matrix();
                const auto rm = res[row].as_matrix();
                // an empty block (a set with no active storage) contributes nothing
                if (am.size() == 0 || b.as_matrix().size() == 0 || rm.size() == 0){continue;}
                ASSERT(terms::nmodes(a) == n && terms::nmodes(b) == n, "The sets of a multiset node must have the same children.");

                auto add = [&](unsigned char what, size_type ind, size_type term)
                {
                    chain ch{};
                    ch.row = row; ch.ci = ci; ch.col = col; ch.ind = ind; ch.term = term; ch.what = what;
                    ch.K = am.shape(1);
                    ch.P = rm.shape(1);
                    ch.R = rm.shape(0);
                    ch.idK = identity(ch.K);
                    const bool mf_identity = (what == term_shift) || c.is_identity_mf_at(ind);
                    ch.mf = mf_identity ? (cross ? op_ref{op_spf_id, 0} : op_ref{op_ident, ch.idK}) : op_ref{op_spf, ind};
                    for (size_type s = 0; s < n; ++s)
                    {
                        size_type cri = 0;
                        const bool found = what == term_spf && terms::child_op(c, ind, term, s, cri);
                        m_ops.push_back(found ? op_ref{op_spf, cri} : (cross && !terms::site_operators ? op_ref{op_spf_id, 0} : op_ref{op_ident, identity(terms::dim(a, s))}));
                    }
                    for (size_type s = 0; s < n; ++s){m_dims.push_back(terms::dim(a, s));}
                    size_type R = 1;
                    for (size_type s = 0; s < n; ++s){m_dims.push_back(terms::dim(b, s)); R *= terms::dim(b, s);}
                    ASSERT(R == ch.R && (cross || ch.P == ch.K), "A multiset action term does not match the shape of its output.");
                    m_chains.push_back(ch);
                };

                if (shift){add(term_shift, 0, 0);}
                terms::enumerate(c, [&](bool id, size_type ind, size_type term){add(id ? term_identity : term_spf, ind, term);});
            }
            const size_type nchains = m_chains.size();
            if (nchains == 0){return;}

            // order the chains by shape, so that each run of equal shapes is contiguous
            std::vector<size_type> order(nchains);
            std::iota(order.begin(), order.end(), size_type(0));
            std::sort(order.begin(), order.end(), [this](size_type x, size_type y)
            {
                for (size_type j = 0; j < 2 * m_nmodes; ++j){if (key(x, j) != key(y, j)){return key(x, j) < key(y, j);}}
                if (m_chains[x].K != m_chains[y].K){return m_chains[x].K < m_chains[y].K;}
                if (m_chains[x].P != m_chains[y].P){return m_chains[x].P < m_chains[y].P;}
                return x < y;
            });
            {
                std::vector<chain> chains(nchains);
                std::vector<op_ref> ops(nchains * n);
                std::vector<size_type> dims(nchains * 2 * n);
                for (size_type i = 0; i < nchains; ++i)
                {
                    chains[i] = m_chains[order[i]];
                    std::copy_n(m_ops.begin() + order[i] * n, n, ops.begin() + i * n);
                    std::copy_n(m_dims.begin() + order[i] * 2 * n, 2 * n, dims.begin() + i * 2 * n);
                }
                m_chains.swap(chains);
                m_ops.swap(ops);
                m_dims.swap(dims);
            }

            // the largest intermediate of each chain: after step s it holds [a_{s+1}.., K, b_0..b_s]
            for (size_type i = 0; i < nchains; ++i)
            {
                size_type rest = m_chains[i].K, S = 0;
                for (size_type s = 0; s < n; ++s){rest *= key(i, s);}
                for (size_type s = 0; s + 1 < n; ++s){rest = rest / key(i, s) * key(i, n + s); S = std::max(S, rest);}
                m_chains[i].S = S;
            }

            // cut the chains into batches under the scratch budget
            const size_type budget = std::max<size_type>(multiset_action_batch_bytes() / sizeof(T), size_type(1));
            const size_type nslots = n > 2 ? 2 : (n == 2 ? 1 : 0);
            size_type begin = 0, used = 0, mask = 0, max_slots = 0, max_xt = 0;
            for (size_type i = 0; i <= nchains; ++i)
            {
                const size_type cost = i < nchains ? nslots * m_chains[i].S + m_chains[i].K * (m_chains[i].R + m_chains[i].P) : 0;
                if (i == nchains || (i > begin && used + cost > budget))
                {
                    batch b = plan_batch(begin, i, nslots, mask);
                    mask += b.mt;
                    max_slots = std::max(max_slots, b.slots);
                    max_xt = std::max(max_xt, b.xt);
                    m_batches.push_back(b);
                    begin = i;
                    used = 0;
                }
                used += cost;
            }

            // the grouped gemm of each batch is recorded on its first evaluation
            m_grouped.resize(m_batches.size());
            size_type max_mt = 0;
            for (const auto &b : m_batches){max_mt = std::max(max_mt, b.mt);}
            CALL_AND_HANDLE(m_slots.resize(1, std::max<size_type>(max_slots, 1)), "Failed to resize the batched action slots.");
            CALL_AND_HANDLE(m_xt.resize(1, std::max<size_type>(max_xt, 1)), "Failed to resize the batched action term stack.");
            CALL_AND_HANDLE(m_mt.resize(1, std::max<size_type>(max_mt, 1)), "Failed to resize the batched action mean field stack.");
            m_slots.set_scratch();
            m_xt.set_scratch();
            m_mt.set_scratch();
            CALL_AND_HANDLE(m_mask_host.resize(1, std::max<size_type>(mask, 1)), "Failed to resize the batched action coefficient mask.");
            m_coeffs.assign(nchains, T(0.0));
            m_mask_valid = false;
        }

        // runs, row blocks and offsets of the chains [begin, end)
        batch plan_batch(size_type begin, size_type end, size_type nslots, size_type mask)
        {
            batch b{};
            b.chains = {begin, end};
            b.mask = mask;
            b.runs.begin = m_runs.size();
            for (size_type i = begin; i < end; ++i)
            {
                if (i == begin || !same_shape(i - 1, i)){m_runs.push_back({i, i});}
                m_runs.back().end = i + 1;
            }
            b.runs.end = m_runs.size();

            // the row blocks, ordered by shape so that equal shapes share the closing gemm
            b.rows.begin = m_rows.size();
            for (size_type i = begin; i < end; ++i)
            {
                const chain &c = m_chains[i];
                size_type r = b.rows.begin;
                while (r < m_rows.size() && m_rows[r].row != c.row){++r;}
                if (r == m_rows.size()){m_rows.push_back({c.row, 0, c.R, c.P, 0, 0, 0});}
                m_rows[r].W += c.K;
            }
            b.rows.end = m_rows.size();
            std::sort(m_rows.begin() + b.rows.begin, m_rows.end(), [](const row_block &x, const row_block &y)
            {
                if (x.P != y.P){return x.P < y.P;}
                if (x.R != y.R){return x.R < y.R;}
                if (x.W != y.W){return x.W < y.W;}
                return x.row < y.row;
            });
            for (size_type r = b.rows.begin; r < b.rows.end; ++r)
            {
                m_rows[r].xt = b.xt;
                m_rows[r].mt = b.mt;
                b.xt += m_rows[r].W * m_rows[r].R;
                b.mt += m_rows[r].W * m_rows[r].P;
            }
            for (size_type i = begin; i < end; ++i)
            {
                chain &c = m_chains[i];
                size_type r = b.rows.begin;
                while (m_rows[r].row != c.row){++r;}
                c.xt = m_rows[r].xt + m_rows[r].fill * c.R;
                c.mt = m_rows[r].mt + m_rows[r].fill * c.P;
                m_rows[r].fill += c.K;
                c.slot = b.slots;
                b.slots += nslots * c.S;
            }
            const size_type nchains = end - begin;
            b.nptr = 3 * (nchains * (m_nmodes + 1) + (b.rows.end - b.rows.begin));
            return b;
        }

        // the coefficient of every chain, and the mask that scales the rows of MT by them
        template <typename cinf_type, typename env_type>
        void refresh_mask(const cinf_type &cinf, const env_type &hprim)
        {
            bool changed = !m_mask_valid;
            for (size_type i = 0; i < m_chains.size(); ++i)
            {
                const chain &ch = m_chains[i];
                const auto &c = cinf[ch.row][ch.ci];
                const T coeff = ch.what == term_shift ? T(hprim.Eshift(ch.row, ch.ci)) : terms::template coefficient<T>(c, ch.what == term_identity, ch.ind, ch.term);
                if (coeff != m_coeffs[i]){m_coeffs[i] = coeff; changed = true;}
            }
            if (!changed){return;}
            for (const auto &b : m_batches)
            {
                for (size_type i = b.chains.begin; i < b.chains.end; ++i)
                {
                    const chain &ch = m_chains[i];
                    std::fill_n(m_mask_host.read_write() + b.mask + ch.mt, ch.K * ch.P, m_coeffs[i]);
                }
            }
            CALL_AND_HANDLE(m_mask = m_mask_host, "Failed to upload the batched action coefficient mask.");
            m_mask_valid = true;
        }

        template <typename hnode, typename cinf_type, typename env_type>
        const dvt *op_pointer(hnode &h, const cinf_type &cinf, const env_type &hprim, const chain &c, const op_ref &o, size_type child)
        {
            if (o.kind == op_ident){return static_cast<const dvt *>(m_ident[o.index].read());}
            if constexpr (terms::site_operators)
            {
                if (child < m_nmodes)
                {
                    const auto &ix = cinf[c.row][c.ci][c.ind].spf_indexing()[o.index][0];
                    return static_cast<const dvt *>(m_sites(&hprim, hprim.mode_operators(c.row, c.ci)[ix[0]][ix[1]]).read());
                }
            }
            const auto &e = (child < m_nmodes ? terms::spf_node(h, child) : h())(c.row, c.ci);
            if (child < m_nmodes){return static_cast<const dvt *>((o.kind == op_spf ? e.spf(o.index) : e.spf_id()).read());}
            return static_cast<const dvt *>((o.kind == op_spf ? e.mf(o.index) : e.mf_id()).read());
        }

        template <typename vtype, typename hnode, typename cinf_type, typename env_type, typename rtype>
        void evaluate(const batch &b, typename batch_launches<T, backend>::plan_type &plan, const vtype &v, hnode &h, const cinf_type &cinf, const env_type &hprim, rtype &res)
        {
            const size_type n = m_nmodes;
            linalg::dispatch<backend>([&](auto ops)
            {
                dvt *slots = m_slots.write();
                dvt *xt = m_xt.write();
                dvt *mt = m_mt.write();
                void **p = m_launches.begin(b.nptr, plan);

                // the mode products, one group per child across the runs; the first group also transposes the mean fields into MT
                const size_type nsteps = std::max<size_type>(n, 1);
                for (size_type s = 0; s < nsteps; ++s)
                {
                    for (size_type r = b.runs.begin; r < b.runs.end && s < n; ++r)
                    {
                        const range run = m_runs[r];
                        const size_type cnt = run.end - run.begin;
                        // the legs of the chain before step s: [a_s.., K, b_0..b_{s-1}], of which a_s is contracted
                        size_type rest = m_chains[run.begin].K;
                        for (size_type j = 0; j < s; ++j){rest *= key(run.begin, n + j);}
                        for (size_type j = s + 1; j < n; ++j){rest *= key(run.begin, j);}
                        const size_type a = key(run.begin, s), bd = key(run.begin, n + s);
                        for (size_type i = run.begin; i < run.end; ++i)
                        {
                            const chain &c = m_chains[i];
                            const size_type j = m_launches.offset() + i - run.begin;
                            p[j] = const_cast<dvt *>(op_pointer(h, cinf, hprim, c, m_ops[i * n + s], s));
                            p[j + cnt] = const_cast<dvt *>(s == 0 ? static_cast<const dvt *>(v[c.col].as_matrix().read()) : slots + c.slot + ((s - 1) % 2) * c.S);
                            p[j + 2 * cnt] = (s + 1 == n) ? xt + c.xt : slots + c.slot + (s % 2) * c.S;
                        }
                        m_launches.record(backend::op_t, backend::op_t, bd, rest, a, a, rest, bd, false, cnt);
                    }

                    // the mean fields, transposed into MT
                    for (size_type r = b.runs.begin; r < b.runs.end && s == 0; ++r)
                    {
                        const range run = m_runs[r];
                        const size_type cnt = run.end - run.begin;
                        for (size_type i = run.begin; i < run.end; ++i)
                        {
                            const chain &c = m_chains[i];
                            const size_type j = m_launches.offset() + i - run.begin;
                            p[j] = const_cast<dvt *>(op_pointer(h, cinf, hprim, c, c.mf, n));
                            p[j + cnt] = const_cast<dvt *>(static_cast<const dvt *>(m_ident[c.idK].read()));
                            p[j + 2 * cnt] = mt + c.mt;
                        }
                        const chain &c0 = m_chains[run.begin];
                        m_launches.record(backend::op_t, backend::op_n, c0.P, c0.K, c0.K, c0.K, c0.K, c0.P, false, cnt);
                    }
                    m_launches.end_group();
                }

                // rb += XT^T MT, one group across the row shapes
                for (size_type r = b.rows.begin; r < b.rows.end;)
                {
                    size_type e = r + 1;
                    while (e < b.rows.end && m_rows[e].P == m_rows[r].P && m_rows[e].R == m_rows[r].R && m_rows[e].W == m_rows[r].W){++e;}
                    const size_type cnt = e - r;
                    for (size_type i = r; i < e; ++i)
                    {
                        const size_type j = m_launches.offset() + i - r;
                        p[j] = mt + m_rows[i].mt;
                        p[j + cnt] = xt + m_rows[i].xt;
                        p[j + 2 * cnt] = res[m_rows[i].row].as_matrix().read_write();
                    }
                    m_launches.record(backend::op_n, backend::op_t, m_rows[r].P, m_rows[r].R, m_rows[r].W, m_rows[r].P, m_rows[r].R, m_rows[r].P, true, cnt);
                    r = e;
                }
                m_launches.end_group();
                ASSERT(m_launches.offset() == b.nptr, "The batched action pointer table does not match its plan.");

                m_launches.stage();
                ASSERT(m_launches.ngroups() == nsteps + 1, "The batched action does not have a group per step and a closing group.");
                for (size_type g = 0; g < nsteps; ++g){CALL_AND_RETHROW(m_launches.issue(g));}
                const dvt one(1.0), zero(0.0);
                CALL_AND_HANDLE(ops.dgmv(false, false, int_type(b.mt), int_type(b.mt), one, static_cast<const dvt *>(m_mask.read()) + b.mask, int_type(1), mt, int_type(1), zero, mt, int_type(1)),
                                "Failed to scale the batched mean fields by their coefficients.");
                CALL_AND_RETHROW(m_launches.issue(nsteps));
                CALL_AND_RETHROW(m_launches.finish());
            });
        }

    private:
        const void *m_node = nullptr;
        const void *m_env = nullptr;
        const void *m_cinf = nullptr;
        size_type m_generation = 0;
        size_type m_nmodes = 0;
        std::vector<pair_key> m_pairs;

        std::vector<chain> m_chains;
        std::vector<op_ref> m_ops;     // the operator of each child of each chain
        std::vector<size_type> m_dims; // the input then the output dimension of each child of each chain
        std::vector<range> m_runs;
        std::vector<row_block> m_rows;
        std::vector<batch> m_batches;

        batch_identities<T, backend> m_ident;
        site_operator_cache<T, backend> m_sites;

        std::vector<T> m_coeffs;
        bool m_mask_valid = false;
        linalg::matrix<T, linalg::blas_backend> m_mask_host;
        mat m_mask;

        mat m_slots, m_xt, m_mt;
        batch_launches<T, backend> m_launches;
        std::vector<typename batch_launches<T, backend>::plan_type> m_grouped; // the grouped gemm of each batch
    };

    template <typename T, typename backend>
    using multiset_branch_action_batch = multiset_action_batch<T, backend, branch_action_terms>;
    template <typename T, typename backend>
    using multiset_bond_action_batch = multiset_action_batch<T, backend, bond_action_terms>;
    template <typename T, typename backend>
    using multiset_leaf_action_batch = multiset_action_batch<T, backend, leaf_action_terms>;
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MULTISET_ACTION_BATCH_HPP_
