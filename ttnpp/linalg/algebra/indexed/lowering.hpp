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

#ifndef PYTTN_LINALG_ALGEBRA_INDEXED_LOWERING_HPP_
#define PYTTN_LINALG_ALGEBRA_INDEXED_LOWERING_HPP_

// Lowering of indexed programs to one grouped gemm: the products of every instance of every statement are recorded into
// one pointer table and issued group by group, a group holding the nodes of one depth of one statement.  A program of many
// small products then takes a handful of launches.  A program that cannot be lowered is left to the instance by instance
// evaluation.

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "nodes.hpp"
#include "../../backends/dispatch.hpp"
#include "../../backends/grouped_gemm_plan.hpp"
#include "../../backends/gemm_ptr_batch.hpp"

namespace linalg
{
    namespace indexed
    {
        template <typename backend>
        struct lowers_to_grouped_gemm : std::false_type {};
#ifdef PYTTN_BUILD_CUDA
        template <>
        struct lowers_to_grouped_gemm<cuda_backend> : std::true_type {};
#endif

        template <typename X>
        struct is_scaled : std::false_type {};
        template <typename V, typename A>
        struct is_scaled<scaled<V, A>> : std::true_type {};

        template <typename T, typename backend>
        class gemm_program
        {
        public:
            using dvt = typename traits<linalg::matrix<T, backend>>::device_value_type;
            using op_type = typename backend::transform_type;
            using int_type = typename traits<backend>::int_type;

            // the plan is a cache and the table belongs to its owner, so a copy starts empty
            gemm_program() = default;
            gemm_program(const gemm_program &) {}
            gemm_program &operator=(const gemm_program &) { m_plan.clear(); m_last_outputs.clear(); m_last_products.clear(); m_last_diagonals.clear(); return *this; }

            // Evaluate the statements as one grouped gemm, statement after statement.  The instances it cannot express are left to
            // ctx, which evaluates them one by one at the end of their statement.  Returns false, having computed nothing, when
            // a statement is of a kind it does not know or no instance at all can be lowered.
            //
            // A nonzero key promises that the statements have the structure they had when last run with that key (the same
            // instances and shapes): the recorded program is then replayed, its pointers and coefficients taken afresh.
            template <typename Context, typename... Statements>
            bool run(Context &ctx, std::size_t key, Statements &...statements)
            {
                bool lowered = false;
                dispatch<backend>([&](auto)
                {
                    const bool replay = key != 0 && key == m_key && m_plan.built() && m_limits == grouped_gemm_small_limits() && replayed(statements...);
                    if (!replay)
                    {
                        m_key = 0;
                        m_limits = grouped_gemm_small_limits();
                        m_outputs.clear(); m_output_refs.clear(); m_products.clear(); m_product_refs.clear(); m_diagonals.clear(); m_diagonal_refs.clear();
                        m_scatters.clear(); m_scatter_refs.clear(); m_sources.clear(); m_source_refs.clear();
                        m_arena_size = 0;
                        m_group = 0;
                        m_statement_end.clear();
                        m_fallback.resize(sizeof...(Statements));
                        m_zero_first.assign(sizeof...(Statements), 0);
                        std::size_t k = 0;
                        if (!(lower(statements, k++) && ...) || (m_products.empty() && m_scatters.empty())){return;}
                        m_key = key;
                    }
                    lowered = true;
                    stage(replay, ctx.arena());
                    std::size_t g = 0;
                    std::size_t k = 0;
                    auto finish = [&](auto &st)
                    {
                        for (; g < m_statement_end[k]; ++g){m_table.grouped(m_plan, g);}
                        ctx.run_instances(st, m_fallback[k], m_zero_first[k] != 0);
                        conjugate_result(st);
                        ++k;
                    };
                    (finish(statements), ...);
                    m_table.finish();
                });
                return lowered;
            }

            // whether the last run lowered its statements, and how many of their units it left to the instance by instance evaluation
            bool lowered() const { return m_plan.built(); }
            std::size_t left_out() const { std::size_t n = 0; for (const auto &f : m_fallback){n += f.size();} return n; }

        private:
            static constexpr std::size_t npos = std::size_t(-1);

            // Walk the statements again, taking only the pointers of the outputs and products, in the order they were recorded;
            // false (nothing to replay) if the walk does not meet the recorded program.
            template <typename... Statements>
            bool replayed(Statements &...statements)
            {
                m_replay = true;
                m_ok = true;
                m_out_cursor = m_prod_cursor = m_diag_cursor = m_scat_cursor = m_src_cursor = 0;
                m_arena_size = 0;
                m_group = 0;
                std::size_t k = 0;
                (lower(statements, k++), ...);
                m_replay = false;
                return m_ok && m_out_cursor == m_outputs.size() && m_prod_cursor == m_products.size() && m_diag_cursor == m_diagonals.size() &&
                       m_scat_cursor == m_scatters.size() && m_src_cursor == m_sources.size();
            }

            // a view's buffer, or (p null) the arena, at an element offset
            struct ref { void *p; std::size_t offset; };

            // A tensor of one instance: row major of the given shape at p, read transposed (rank 2) and/or conjugated, times
            // alpha.  Outputs [first, last), the last of depth groups of computed nodes below it, compute it; a view has none.
            // An identity operand stands for an absent optional matrix.
            struct operand
            {
                ref p{nullptr, 0};
                std::size_t rank = 0;
                std::array<std::size_t, 3> shape{{1, 1, 1}};
                bool trans = false, conj = false, identity = false;
                T alpha = T(1.0);
                std::size_t first = 0, last = 0, depth = 0;
                std::size_t diagonal = npos;   // the diagonal item that computes it, if one does
                bool borrowed = false;         // the result of an earlier instance's chain, which its outputs may not be rescaled for
                bool computed() const { return first != last || diagonal != npos; }
                bool scalable() const { return computed() && !borrowed; }
            };

            // A gemm operand: the rows x cols matrix op(B) of the contiguous column major buffer B.
            struct matrix_operand
            {
                ref p;
                std::size_t rows, cols;
                op_type op;
                std::size_t ld() const { return (op == backend::op_n || op == backend::op_c) ? rows : cols; }
            };

            // Where a computed node writes: an arena buffer of its own, or a statement's output (placed), which at the root of a
            // sum every instance adds into slice by slice (shared), and which a subtracting statement accumulates into.
            struct target
            {
                bool shared, placed, accumulate;
                std::size_t group;
                ref base;
                std::size_t size;
            };

            struct output_record
            {
                std::size_t group;
                std::size_t m, n;
                T alpha, beta;
                bool transposed;   // the column major output holds the transpose of the row major result
                bool root;         // it writes a statement's output, so runs in the statement's last group
                std::size_t nproducts = 0;
                bool operator==(const output_record &o) const { return group == o.group && m == o.m && n == o.n && alpha == o.alpha && beta == o.beta && transposed == o.transposed && root == o.root; }
            };

            // a diagonal step: the group it runs in, its (npre, d, npost), whether its result is the (npost, d) transpose, its scale
            struct diagonal_record
            {
                std::size_t group, npre, d, npost;
                bool rotate;
                T alpha;
                bool operator==(const diagonal_record &o) const { return group == o.group && npre == o.npre && d == o.d && npost == o.npost && rotate == o.rotate && alpha == o.alpha; }
            };

            // a scatter (see grouped_gemm_plan::add_scatter): its group and the m x n column major block (leading dimension ld) it
            // writes, and its sources [sbegin, send), each a contiguous m x n block times its alpha
            struct scatter_record
            {
                std::size_t group, m, n, ld;
                bool accumulate;
                std::size_t sbegin, send;
                bool operator==(const scatter_record &o) const { return group == o.group && m == o.m && n == o.n && ld == o.ld && accumulate == o.accumulate && sbegin == o.sbegin && send == o.send; }
            };
            struct source_record
            {
                T alpha;
                bool operator==(const source_record &o) const { return alpha == o.alpha; }
            };

            struct product_record
            {
                std::size_t output, k, lda, ldb;
                op_type opA, opB;
                bool operator==(const product_record &o) const { return output == o.output && k == o.k && lda == o.lda && ldb == o.ldb && opA == o.opA && opB == o.opB; }
            };

            // ---------------------------------------------------------------- statements

            template <typename Out, typename A>
            bool lower(assignment<Out, sum_over<A>> &st, std::size_t k)
            {
                const sum_over<A> &s = st.expr;
                m_root.clear();
                target t{true, true, false, 0, ref{static_cast<void *>(st.out.write()), 0}, st.out.size()};
                lower_units(k, s.I.n, s.I.n, [&](std::size_t r){add(s.a, r, t, T(1.0));});
                // with no instance lowered nothing writes the output before the left out instances are added into it
                m_zero_first[k] = m_fallback[k].size() == s.I.n;
                return true;
            }

            template <typename Out, typename A>
            bool lower(assignment_each<Out, A> &st, std::size_t k)
            {
                lower_units(k, st.I.n, st.I.n, [&](std::size_t r)
                {
                    auto &&o = st.out[r];
                    void *p = st.subtract ? static_cast<void *>(o.read_write()) : static_cast<void *>(o.write());
                    target t{false, true, st.subtract, 0, ref{p, 0}, o.size()};
                    add(st.a, r, t, st.subtract ? T(-1.0) : T(1.0));
                });
                return true;
            }

            // each segment a unit: its instances (times the factor, distributed over them) summed into its output
            template <typename Out, typename A, typename F, typename Seg>
            bool lower(assignment_segmented<Out, A, F, Seg> &st, std::size_t k)
            {
                if constexpr (is_strided_block<std::decay_t<decltype(st.out[st.seg.key[0]])>>::value){return lower_strided(st, k);}
                else
                {
                    lower_units(k, st.seg.size(), st.seg.I.n, [&](std::size_t g)
                    {
                        auto &&o = st.out[st.seg.key[g]];
                        void *ptr = st.accumulate ? static_cast<void *>(o.read_write()) : static_cast<void *>(o.write());
                        target t{true, true, st.accumulate, 0, ref{ptr, 0}, o.size()};
                        m_root.clear();
                        const std::size_t first = st.seg.offset[g], last = st.seg.offset[g + 1];
                        if (first == last){m_ok = false;}
                        for (std::size_t p = first; p < last && m_ok; ++p)
                        {
                            if constexpr (std::is_same<F, no_factor>::value){add(st.s.a, p, t, T(1.0));}
                            else{add(product<A, F>{{}, st.s.a, st.f}, p, t, T(1.0));}
                        }
                    });
                    return true;
                }
            }

            // Each segment a unit adding into its strided block: the value of each of its instances (its coefficient taken apart) is a
            // source of one scatter per piece of the block, in the group after the deepest of them.
            template <typename Out, typename A, typename F, typename Seg>
            bool lower_strided(assignment_segmented<Out, A, F, Seg> &st, std::size_t k)
            {
                if (!std::is_same<F, no_factor>::value || !st.accumulate){return false;}
                lower_units(k, st.seg.size(), st.seg.I.n, [&](std::size_t g)
                {
                    const auto o = st.out[st.seg.key[g]];
                    const std::size_t first = st.seg.offset[g], last = st.seg.offset[g + 1], size = o.size();
                    m_values.clear();
                    std::size_t depth = 0;
                    for (std::size_t p = first; p < last && m_ok; ++p)
                    {
                        T alpha(1.0);
                        operand a = root_value(st.s.a, p, alpha);
                        if (!m_ok || a.rank != 2 || a.trans || a.conj || a.identity || a.shape[0] * a.shape[1] != size){m_ok = false; break;}
                        m_values.push_back({a.p, alpha * a.alpha});
                        depth = std::max(depth, a.depth);
                    }
                    if (!m_ok || m_values.empty()){return;}
                    const ref base{static_cast<void *>(o.dest->read_write()), 0};
                    o.pieces([&](std::size_t src, std::size_t dst, std::size_t rows, std::size_t cols, std::size_t ld)
                    {
                        // the row major rows x cols piece, as the column major cols x rows block, its leading dimension ld
                        if (m_replay)
                        {
                            if (m_scat_cursor == m_scatters.size()){m_ok = false; return;}
                            m_scatter_refs[m_scat_cursor++] = ref{base.p, dst};
                        }
                        else
                        {
                            m_scatters.push_back({m_group + depth, cols, rows, ld, true, m_sources.size(), m_sources.size() + m_values.size()});
                            m_scatter_refs.push_back(ref{base.p, dst});
                        }
                        for (const auto &v : m_values)
                        {
                            if (m_replay)
                            {
                                if (m_src_cursor == m_sources.size()){m_ok = false; return;}
                                m_sources[m_src_cursor].alpha = v.alpha;
                                m_source_refs[m_src_cursor++] = ref{v.p.p, v.p.offset + src};
                            }
                            else
                            {
                                m_sources.push_back({v.alpha});
                                m_source_refs.push_back(ref{v.p.p, v.p.offset + src});
                            }
                        }
                    });
                });
                return true;
            }

            // the value of a root, its coefficients taken into alpha
            template <typename N>
            operand root_value(const N &n, std::size_t r, T &alpha)
            {
                if constexpr (is_scaled<N>::value){alpha *= n.c(r); return root_value(n.a, r, alpha);}
                else{return value(n, r);}
            }

            // a dense contraction runs instance by instance through the backend's tensordot, at its place among the groups
            template <typename Out, typename D>
            bool lower(dense_assignment<Out, D> &st, std::size_t k)
            {
                m_fallback[k].resize(st.d.index().n);
                std::iota(m_fallback[k].begin(), m_fallback[k].end(), std::size_t(0));
                if (!m_replay){m_statement_end.push_back(m_group);}
                return true;
            }

            // a statement the lowering does not know runs instance by instance
            template <typename S>
            bool lower(S &, std::size_t) { return false; }

            // Record each of the n units (an instance, or a segment of them) of statement k, of instances instances in all; those
            // that cannot be lowered are left out (their records undone) for the fallback.  The statement's outputs then go in the
            // group after its deepest computed node.
            template <typename F>
            void lower_units(std::size_t k, std::size_t n, std::size_t instances, F &&unit)
            {
                m_chain_owner = nullptr;
                m_instances = instances;
                if (m_replay)
                {
                    const std::vector<std::size_t> &left_out = m_fallback[k];
                    for (std::size_t u = 0, f = 0; u < n; ++u)
                    {
                        if (f < left_out.size() && left_out[f] == u){++f; continue;}
                        unit(u);
                    }
                    return;
                }
                m_fallback[k].clear();
                const std::size_t first_output = m_outputs.size(), first_scatter = m_scatters.size();
                for (std::size_t u = 0; u < n; ++u)
                {
                    const std::size_t no = m_outputs.size(), np = m_products.size(), nd = m_diagonals.size(), na = m_arena_size;
                    const std::size_t ns = m_scatters.size(), nq = m_sources.size();
                    m_ok = true;
                    unit(u);
                    if (m_ok){continue;}
                    m_outputs.resize(no); m_output_refs.resize(no); m_products.resize(np); m_product_refs.resize(np);
                    m_diagonals.resize(nd); m_diagonal_refs.resize(nd);
                    m_scatters.resize(ns); m_scatter_refs.resize(ns); m_sources.resize(nq); m_source_refs.resize(nq);
                    m_arena_size = na;
                    m_chain_owner = nullptr;
                    for (std::size_t &o : m_root){if (o != npos && o >= no){o = npos;}}
                    m_fallback[k].push_back(u);
                }
                std::size_t last_group = m_group;
                for (std::size_t o = first_output; o < m_outputs.size(); ++o){last_group = std::max(last_group, m_outputs[o].group);}
                for (std::size_t q = first_scatter; q < m_scatters.size(); ++q){last_group = std::max(last_group, m_scatters[q].group);}
                for (std::size_t o = first_output; o < m_outputs.size(); ++o){if (m_outputs[o].root){m_outputs[o].group = last_group;}}
                for (std::size_t q = first_scatter; q < m_scatters.size(); ++q){m_scatters[q].group = last_group;}
                if (first_output != m_outputs.size() || first_scatter != m_scatters.size()){m_group = last_group + 1;}
                m_statement_end.push_back(m_group);
            }

            template <typename Out, typename A>
            static void conjugate_result(assignment<Out, sum_over<A>> &st)
            {
                if (st.expr.conjugate_result){st.out = linalg::conj(st.out);}
            }

            template <typename S>
            static void conjugate_result(S &) {}

            // instance r of the root of a statement, times alpha, written to t
            template <typename N>
            void add(const N &n, std::size_t r, target &t, const T &alpha)
            {
                if constexpr (is_scaled<N>::value){add(n.a, r, t, alpha * n.c(r));}
                else{contribute(n, r, t, alpha);}
            }

            // ---------------------------------------------------------------- views

            template <typename X>
            operand leaf(const X &x)
            {
                operand a;
                if constexpr (is_conjugated<X>::value){a = leaf(x.expression().obj()); a.conj = !a.conj;}
                else if constexpr (is_transposed<X>::value){a = leaf(x.matrix()); a.trans = !a.trans; a.conj = a.conj != is_transposed<X>::conjugated; if (a.rank != 2){m_ok = false;}}
                else if constexpr (traits<X>::rank >= 1 && traits<X>::rank <= 3)
                {
                    a.p = ref{const_cast<void *>(static_cast<const void *>(x.read())), 0};
                    a.rank = traits<X>::rank;
                    for (std::size_t i = 0; i < a.rank; ++i){a.shape[i] = x.shape(i);}
                }
                else{m_ok = false;}
                return a;
            }

            template <typename C>
            operand value(const element<C> &n, std::size_t r) { return leaf(n.items[r]); }

            template <typename X>
            operand value(const constant<X> &n, std::size_t) { return leaf(n.value); }

            template <typename A, bool conjugate>
            operand value(const unary<A, conjugate> &n, std::size_t r)
            {
                operand a = value(n.a, r);
                if (conjugate){a.conj = !a.conj;}
                else if (a.rank == 2){a.trans = !a.trans;}
                else{m_ok = false;}
                return a;
            }

            template <typename V, typename A>
            operand value(const scaled<V, A> &n, std::size_t r)
            {
                operand a = value(n.a, r);
                if (a.scalable()){scale(a, n.c(r));}
                else{a.alpha *= n.c(r);}
                return a;
            }

            template <typename A>
            operand value(const vectorised<A> &n, std::size_t r) { return flatten(value(n.a, r)); }

            template <typename M, typename C>
            operand value(const optional_element<M, C> &n, std::size_t r)
            {
                const M *m = n.items[r];
                if (m == nullptr){operand a; a.identity = true; return a;}
                operand a = leaf(*m);
                if (n.transposed){a.trans = !a.trans;}
                return a;
            }

            // each step a group of outputs, one per leading slice: slice e of the result is op x_e (a general operator step is left
            // to the instance by instance evaluation, an identity skipped)
            template <typename X, typename K>
            operand value(const chained<X, K> &n, std::size_t r) { return chain(n, r, nullptr, T(1.0)); }

            // The steps of chain r applied to its input, each a group after the last.  With root, the last step (a matrix one) writes
            // the target root times alpha directly, and m_rooted says so.  A chain of shared leading steps takes those it shares with
            // the one before it, which this program recorded last for the same chains, from that one (and is never rotated, so that
            // the steps of every chain are kept in the same layout); one shared whole is the earlier one's result, which may not be
            // rescaled.
            template <typename X, typename K>
            operand chain(const chained<X, K> &n, std::size_t r, target *root, const T &alpha)
            {
                constexpr bool shared = has_prefix<K>::value;
                const auto steps = n.chains.chain(r);
                std::size_t p = 0, last = 0, j = 0;
                if constexpr (shared)
                {
                    p = (r != 0 && m_chain_owner == static_cast<const void *>(&n.chains) && m_chain_last + 1 == r) ? n.chains.prefix(r) : 0;
                    p = std::min(p, m_chain_after.size());
                }
                for (const auto &st : steps){++j; if (!st.identity()){last = j;}}
                operand cur = p == 0 ? value(n.x, r) : m_chain_after[p - 1];
                if (cur.trans || cur.conj || cur.rank != 2){m_ok = false;}
                const std::size_t cols = cur.shape[1];
                // a statement of one instance keeps the sliced form: its slices are one launch, where rotating adds a product over
                // the whole tensor for each identity step
                if constexpr (!shared){if (m_ok && root == nullptr && m_instances > 1 && rotates(steps, cur.shape[0] * cols, cols)){return rotated(steps, cur);}}
                j = 0;
                bool own = false;
                for (const auto &st : steps)
                {
                    if (!m_ok){break;}
                    if (j++ < p){continue;}
                    if (!st.identity()){own = true; cur = step(st, cur, cols, j == last ? root : nullptr, alpha);}
                    if constexpr (shared)
                    {
                        if (m_chain_after.size() < j){m_chain_after.resize(j);}
                        m_chain_after[j - 1] = cur;
                    }
                }
                if constexpr (shared)
                {
                    if (!m_ok){m_chain_owner = nullptr; return cur;}
                    // a result written to the root is only complete at the end of its statement, so it is not shared
                    m_chain_after.resize(m_rooted && root != nullptr ? last - 1 : j);
                    m_chain_owner = static_cast<const void *>(&n.chains);
                    m_chain_last = r;
                    if (!own && p != 0){cur.borrowed = true;}
                }
                return cur;
            }

            // A step (not the identity) of a chain on cur, whose rows are cols wide, into the arena or (a matrix step) root: one output
            // per leading slice, or one product when the step acts on the last index.
            template <typename Step>
            operand step(const Step &st, const operand &cur, std::size_t cols, target *root, const T &alpha)
            {
                if (st.diag != nullptr){return diagonal(st, cur, {{st.npre * st.d_out * st.npost / cols, cols, 1}}, false);}
                if (st.op == nullptr){m_ok = false; return cur;}
                const operand op = leaf(*st.op);
                if (st.npre * st.d_in * st.npost != cur.shape[0] * cols || op.shape[0] != st.d_out || op.shape[1] != st.d_in){m_ok = false; return cur;}
                target arena{false, false, false, 0, ref{nullptr, 0}, 0};
                target &t = root != nullptr ? *root : arena;
                const T s = root != nullptr ? alpha : T(1.0);
                operand res = bind(t, 2, {{st.npre * st.d_out * st.npost / cols, cols, 1}}, cur.depth);
                if (st.npost == 1){multiply(output(t, 0, st.npre, st.d_out, 0, s), as_matrix(block(cur, 0, st.npre, st.d_in)), transpose(as_matrix(op)));}
                else
                {
                    for (std::size_t e = 0; e < st.npre; ++e)
                    {
                        const std::size_t in = e * st.d_in * st.npost, out = e * st.d_out * st.npost;
                        multiply(output(t, e, st.d_out, st.npost, out, s), as_matrix(op), as_matrix(block(cur, in, st.d_in, st.npost)));
                    }
                }
                if (root != nullptr){m_rooted = true;}
                return close(res);
            }

            // whether a chain steps through every mode before the last in turn, with a step that would split into slices
            template <typename Steps>
            static bool rotates(const Steps &steps, std::size_t size, std::size_t cols)
            {
                bool sliced = false, any = false;
                std::decay_t<decltype(*steps.begin())> prev{};
                for (const auto &st : steps)
                {
                    if (any ? (st.npre != prev.npre * prev.d_out || prev.npost != st.d_in * st.npost) : st.npre != 1){return false;}
                    if ((st.op == nullptr && st.diag == nullptr && !st.identity()) || st.npre * st.d_in * st.npost != size){return false;}
                    sliced = sliced || st.npre != 1;
                    size = size / st.d_in * st.d_out;
                    prev = st;
                    any = true;
                }
                return any && sliced && prev.npost == cols;
            }

            // A chain applied leg by leg: each step contracts the leading leg of [a_s .. a_{n-1}, K, b_0 .. b_{s-1}] and appends its
            // result, one product (by the identity for an identity step), so that the last leaves [K, b_0 .. b_{n-1}], the transpose of
            // the result.
            template <typename Steps>
            operand rotated(const Steps &steps, operand cur)
            {
                const std::size_t cols = cur.shape[1];
                std::size_t size = cur.shape[0] * cols;
                for (const auto &st : steps)
                {
                    if (!m_ok){break;}
                    const std::size_t rest = size / st.d_in;
                    if (st.diag != nullptr){cur = diagonal(st, block(cur, 0, st.d_in, rest), {{rest, st.d_out, 1}}, true); size = rest * st.d_out; continue;}
                    const operand op = leaf(st.op != nullptr ? *st.op : identity(st.d_in));
                    if (op.shape[0] != st.d_out || op.shape[1] != st.d_in){m_ok = false; break;}
                    target t{false, false, false, 0, ref{nullptr, 0}, 0};
                    operand res = bind(t, 2, {{rest, st.d_out, 1}}, cur.depth);
                    multiply(output(t, 0, rest, st.d_out, 0, T(1.0)), transpose(as_matrix(block(cur, 0, st.d_in, rest))), transpose(as_matrix(op)));
                    cur = close(res);
                    size = rest * st.d_out;
                }
                cur.shape = {{cols, size / cols, 1}};
                cur.trans = true;
                return cur;
            }

            // A diagonal step of x (contiguous, read as (npre, d, npost)) in a fresh arena buffer of the given shape, in the group
            // after x's: the (npost, d) transpose when rotating.
            template <typename Step>
            operand diagonal(const Step &st, const operand &x, const std::array<std::size_t, 3> &shape, bool rotate)
            {
                if constexpr (std::is_same<typename Step::diagonal_type, no_operator>::value){m_ok = false; return x;}
                else
                {
                    const std::size_t n = rotate ? x.shape[0] * x.shape[1] : st.npre * st.d_in * st.npost;
                    if (x.trans || x.conj || x.rank != 2 || st.diag->size() != st.d_in || x.shape[0] * x.shape[1] != n){m_ok = false; return x;}
                    target t{false, false, false, 0, ref{nullptr, 0}, 0};
                    operand res = bind(t, 2, shape, x.depth);
                    const ref d{const_cast<void *>(static_cast<const void *>(st.diag->read())), 0};
                    if (m_replay)
                    {
                        if (m_diag_cursor == m_diagonals.size()){m_ok = false; return x;}
                        res.diagonal = m_diag_cursor;
                        m_diagonals[m_diag_cursor].alpha = T(1.0);
                        m_diagonal_refs[m_diag_cursor++] = {t.base, d, x.p};
                    }
                    else
                    {
                        res.diagonal = m_diagonals.size();
                        m_diagonals.push_back({t.group, rotate ? 1 : st.npre, st.d_in, rotate ? x.shape[1] : st.npost, rotate, T(1.0)});
                        m_diagonal_refs.push_back({t.base, d, x.p});
                    }
                    return close(res);
                }
            }

            template <typename A, typename B>
            operand value(const product<A, B> &n, std::size_t r) { return computed(n, r); }

            template <typename A, typename B, std::size_t D>
            operand value(const contraction<A, B, D> &n, std::size_t r) { return computed(n, r); }

            template <typename A, typename M>
            operand value(const mode_contraction<A, M> &n, std::size_t r) { return computed(n, r); }

            template <typename A, typename B>
            operand value(const inner_product<A, B> &n, std::size_t r) { return computed(n, r); }

            // a node the lowering does not know makes the whole program run instance by instance
            template <typename N>
            operand value(const N &, std::size_t) { m_ok = false; return {}; }

            template <typename N>
            operand contribute(const N &, std::size_t, target &, const T &) { m_ok = false; return {}; }

            template <typename N>
            operand computed(const N &n, std::size_t r)
            {
                target t{false, false, false, 0, ref{nullptr, 0}, 0};
                return contribute(n, r, t, T(1.0));
            }

            // ---------------------------------------------------------------- computed nodes

            template <typename A, typename B>
            operand contribute(const product<A, B> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = value(n.a, r), b = value(n.b, r);
                return times(a, b, t, alpha);
            }

            // a mode chain written to a statement's output: its result times the identity
            template <typename X, typename K>
            operand contribute(const chained<X, K> &n, std::size_t r, target &t, const T &alpha)
            {
                // a target of its own (not one shared by the instances of a sum) is written by the chain's last step
                m_rooted = false;
                operand a = chain(n, r, t.shared ? nullptr : &t, alpha), b;
                if (m_rooted || !m_ok){return a;}
                b.identity = true;
                return times(a, b, t, alpha);
            }

            // a * b, with a vector on the left read as b^T a and an identity b as the identity matrix
            operand times(operand &a, operand &b, target &t, const T &alpha)
            {
                if (!m_ok || a.rank == 3 || b.rank == 3 || (a.rank == 1 && b.rank == 1)){m_ok = false; return {};}
                if (b.identity){b = leaf(identity(as_matrix(a).cols));}
                const T s = settle(t, alpha, a, b);
                const bool vector_left = a.rank == 1;
                const matrix_operand x = vector_left ? transpose(as_matrix(b)) : as_matrix(a);
                const matrix_operand y = vector_left ? as_matrix(a) : as_matrix(b);
                operand res = bind(t, (a.rank == 1 || b.rank == 1) ? 1 : 2, {{x.rows, y.cols, 1}}, std::max(a.depth, b.depth));
                multiply(output(t, 0, x.rows, y.cols, 0, s), x, y);
                return close(res);
            }

            // tensordot over the outer indices {0, 2} of two rank 3 tensors: one product per leading slice, summed
            template <typename A, typename B, std::size_t D>
            operand contribute(const contraction<A, B, D> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = value(n.a, r), b = value(n.b, r);
                bool split = false;
                if constexpr (D == 2){split = n.ia == axes(0, 2) && n.ib == axes(0, 2);}
                split = split && a.rank == 3 && b.rank == 3 && a.shape[0] == b.shape[0] && a.shape[2] == b.shape[2];
                const std::size_t nslices = a.shape[0], m = a.shape[1], nb = b.shape[1], k = a.shape[2];
                if (!m_ok || !split || !fits(m, nb, k, nslices)){m_ok = false; return {};}
                const T s = settle(t, alpha, a, b);
                operand res = bind(t, 2, {{m, nb, 1}}, std::max(a.depth, b.depth));
                const std::size_t o = output(t, 0, m, nb, 0, s);
                for (std::size_t i = 0; i < nslices; ++i){multiply(o, as_matrix(slice(a, i)), transpose(as_matrix(slice(b, i))));}
                return close(res);
            }

            // contract_mode(x, m, 0) with x of rank 3, or contract_mode(m, x, 1) with m a matrix: slice i of the result is m^T x_i,
            // or m x_i
            template <typename A, typename M>
            operand contribute(const mode_contraction<A, M> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = value(n.a, r), b = value(n.m, r);
                const bool tensor_first = a.rank == 3 && b.rank != 3 && n.mode == 0;
                const bool matrix_first = a.rank == 2 && b.rank == 3 && n.mode == 1;
                if (!m_ok || !(tensor_first || matrix_first)){m_ok = false; return {};}
                const operand &x = tensor_first ? a : b;
                const matrix_operand m = tensor_first ? transpose(as_matrix(b)) : as_matrix(a);
                const std::size_t nslices = x.shape[0], d2 = x.shape[2], c = m.rows;
                if (x.trans || m.cols != x.shape[1] || !fits(d2, c, m.cols, nslices)){m_ok = false; return {};}
                const T s = settle(t, alpha, a, b);
                operand res = bind(t, 3, {{nslices, c, d2}}, std::max(a.depth, b.depth));
                for (std::size_t i = 0; i < nslices; ++i){multiply(output(t, i, c, d2, i * c * d2, s), m, as_matrix(slice(x, i)));}
                return close(res);
            }

            // dot(a, b) as the product of the row of a and the column of b
            template <typename A, typename B>
            operand contribute(const inner_product<A, B> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = flatten(value(n.a, r)), b = flatten(value(n.b, r));
                if (!m_ok || a.shape[0] != b.shape[0] || a.shape[0] == 0){m_ok = false; return {};}
                const T s = settle(t, alpha, a, b);
                operand res = bind(t, 1, {{1, 1, 1}}, std::max(a.depth, b.depth));
                multiply(output(t, 0, 1, 1, 0, s), transpose(as_matrix(a)), as_matrix(b));
                return close(res);
            }

            // ---------------------------------------------------------------- recording

            // whether a node whose instance is nslices products of m x n x k each goes to the grouped gemm
            bool fits(std::size_t m, std::size_t n, std::size_t k, std::size_t nslices) const
            {
                if (m == 0 || n == 0 || k == 0 || nslices == 0){return false;}
                return m_limits.small(m, n, k) && m * n * k <= m_limits.max_work / nslices;
            }

            // The result of a node in its target (a fresh arena buffer, or the statement's output, which must have its size), in the
            // group after its operands' deepest.
            operand bind(target &t, std::size_t rank, const std::array<std::size_t, 3> &shape, std::size_t level)
            {
                const std::size_t size = shape[0] * shape[1] * shape[2];
                if (t.placed){if (size != t.size){m_ok = false;}}
                else{t.base = ref{nullptr, m_arena_size}; m_arena_size += size;}
                t.group = m_group + level;
                operand res;
                res.p = t.base;
                res.rank = rank;
                res.shape = shape;
                res.depth = level + 1;
                res.first = next_output();
                return res;
            }

            operand close(operand res)
            {
                res.last = next_output();
                return res;
            }

            // the index of the next output: the size of the program recorded so far, or in a replay the cursor into it (so that the
            // operands of a replay are computed by the same outputs as when recorded)
            std::size_t next_output() const { return m_replay ? m_out_cursor : m_outputs.size(); }

            // The scale of a node's new outputs.  The outputs of a sum are shared by every instance, so an instance's scale is
            // moved onto the outputs of one of its computed operands instead, or of a scaled copy of a when neither is computed (so
            // a unit scale there is structure: a replay that meets another one no longer matches and records afresh).
            T settle(const target &t, T alpha, operand &a, operand &b)
            {
                alpha *= a.alpha * b.alpha;
                a.alpha = b.alpha = T(1.0);
                if (!t.shared || alpha == T(1.0)){return alpha;}
                if (b.scalable()){scale(b, alpha);}
                else if (a.scalable()){scale(a, alpha);}
                else{a = scaled_copy(a, alpha);}
                return T(1.0);
            }

            // alpha a, as a matrix (or column) in the arena: a times the identity
            operand scaled_copy(const operand &a, const T &alpha)
            {
                if (a.rank == 3){m_ok = false; return a;}
                const matrix_operand x = as_matrix(a);
                target t{false, false, false, 0, ref{nullptr, 0}, 0};
                operand res = bind(t, a.rank, {{x.rows, a.rank == 1 ? 1 : x.cols, 1}}, a.depth);
                // times the identity on its shorter side (a wide B^H as I B^H, not B^H I with I as large as the rest of its legs)
                const std::size_t o = output(t, 0, x.rows, x.cols, 0, alpha);
                if (x.rows < x.cols){multiply(o, as_matrix(leaf(identity(x.rows))), x);}
                else{multiply(o, x, as_matrix(leaf(identity(x.cols))));}
                return close(res);
            }

            // the n x n identity, kept for the life of the program
            const linalg::matrix<T, backend> &identity(std::size_t n)
            {
                for (const auto &m : m_identities){if (m->shape(0) == n){return *m;}}
                linalg::matrix<T, blas_backend> id(n, n, T(0.0));
                for (std::size_t i = 0; i < n; ++i){id(i, i) = T(1.0);}
                m_identities.push_back(std::make_unique<linalg::matrix<T, backend>>(id));
                return *m_identities.back();
            }

            void scale(operand &a, const T &c)
            {
                if (a.diagonal != npos){m_diagonals[a.diagonal].alpha *= c;}
                for (std::size_t o = a.first; o < a.last; ++o){m_outputs[o].alpha *= c;}
            }

            // The output computing slice k (a rows x cols matrix at element offset) of the target.  A single column is held as
            // it is, anything else as its transpose (the column major view of a row major matrix).
            std::size_t output(const target &t, std::size_t k, std::size_t rows, std::size_t cols, std::size_t offset, const T &alpha)
            {
                // a later instance of a shared output can have deeper operands, and so need a later group, than the one that made it
                if (t.shared && k < m_root.size() && m_root[k] != npos)
                {
                    if (!m_replay){m_outputs[m_root[k]].group = std::max(m_outputs[m_root[k]].group, t.group);}
                    return m_root[k];
                }
                if (m_replay)
                {
                    if (m_out_cursor == m_outputs.size()){m_ok = false; return 0;}
                    const std::size_t o = m_out_cursor++;
                    m_outputs[o].alpha = alpha;
                    m_output_refs[o] = ref{t.base.p, t.base.offset + offset};
                    if (t.shared)
                    {
                        if (m_root.size() <= k){m_root.resize(k + 1, npos);}
                        m_root[k] = o;
                    }
                    return o;
                }
                const bool transposed = cols != 1;
                m_outputs.push_back({t.group, transposed ? cols : rows, transposed ? rows : cols, alpha, t.accumulate ? T(1.0) : T(0.0), transposed, t.placed, 0});
                m_output_refs.push_back(ref{t.base.p, t.base.offset + offset});
                if (t.shared)
                {
                    if (m_root.size() <= k){m_root.resize(k + 1, npos);}
                    m_root[k] = m_outputs.size() - 1;
                }
                return m_outputs.size() - 1;
            }

            // output o += x y.  A single row or column output with no products yet is held the other way round when that avoids a
            // conjugate without transpose.
            void multiply(std::size_t o, const matrix_operand &x, const matrix_operand &y)
            {
                output_record &out = m_outputs[o];
                if (m_replay)
                {
                    if (m_prod_cursor == m_products.size()){m_ok = false; return;}
                    m_product_refs[m_prod_cursor++] = out.transposed ? product_refs{y.p, x.p} : product_refs{x.p, y.p};
                    return;
                }
                for (int attempt = 0; attempt < 2; ++attempt)
                {
                    const matrix_operand a = canonical(out.transposed ? transpose(y) : x);
                    const matrix_operand b = canonical(out.transposed ? transpose(x) : y);
                    if (a.cols != b.rows || a.rows != out.m || b.cols != out.n){break;}
                    if (a.op != backend::op_c && b.op != backend::op_c)
                    {
                        m_products.push_back({o, a.cols, a.ld(), b.ld(), a.op, b.op});
                        m_product_refs.push_back({a.p, b.p});
                        ++out.nproducts;
                        return;
                    }
                    if (out.nproducts != 0 || (out.m != 1 && out.n != 1)){break;}
                    out.transposed = !out.transposed;
                    std::swap(out.m, out.n);
                }
                m_ok = false;
            }

            static matrix_operand as_matrix(const operand &a)
            {
                if (a.rank == 1){return {a.p, a.shape[0], 1, a.conj ? backend::op_c : backend::op_n};}
                if (a.trans){return {a.p, a.shape[1], a.shape[0], a.conj ? backend::op_c : backend::op_n};}
                return {a.p, a.shape[0], a.shape[1], a.conj ? backend::op_h : backend::op_t};
            }

            // a tensor read as the vector of its elements (a transposed matrix is not stored in that order)
            operand flatten(operand a)
            {
                if (a.trans){m_ok = false;}
                a.shape = {{a.shape[0] * a.shape[1] * a.shape[2], 1, 1}};
                a.rank = 1;
                return a;
            }

            static operand slice(const operand &a, std::size_t i) { return block(a, i * a.shape[1] * a.shape[2], a.shape[1], a.shape[2]); }

            // the rows x cols matrix at element offset of a's buffer
            static operand block(const operand &a, std::size_t offset, std::size_t rows, std::size_t cols)
            {
                operand s = a;
                s.rank = 2;
                s.shape = {{rows, cols, 1}};
                s.p.offset += offset;
                return s;
            }

            static matrix_operand transpose(matrix_operand x)
            {
                std::swap(x.rows, x.cols);
                if (x.op == backend::op_n){x.op = backend::op_t;}
                else if (x.op == backend::op_t){x.op = backend::op_n;}
                else if (x.op == backend::op_h){x.op = backend::op_c;}
                else{x.op = backend::op_h;}
                return x;
            }

            // a single row or column is read as a column, or as the conjugate transpose of a row when conjugated
            static matrix_operand canonical(matrix_operand x)
            {
                if (x.rows != 1 && x.cols != 1){return x;}
                x.op = (x.op == backend::op_n || x.op == backend::op_t) ? backend::op_n : backend::op_h;
                return x;
            }

            // ---------------------------------------------------------------- issue

            // Record the plan (unless it is the one of the last call) in emission order: group by group, each output in the order
            // it was made followed by its products; then fill and stage the pointer table.  A replay keeps the order, and the plan
            // too unless its coefficients changed.
            void stage(bool replay, linalg::matrix<T, backend> &arena_buffer)
            {
                if (!replay){order_records();}
                const bool same = m_plan.built() && m_outputs == m_last_outputs && m_products == m_last_products && m_diagonals == m_last_diagonals &&
                                  m_scatters == m_last_scatters && m_sources == m_last_sources;
                // the diagonals' pointers follow the gemms', three each, group by group
                const std::size_t ngemm = m_outputs.size() + 2 * m_products.size(), nscatter_base = ngemm + 3 * m_diagonals.size();
                if (!same)
                {
                    m_plan.clear();
                    std::size_t index = 0, g = 0, di = 0, si = 0, sp = nscatter_base;
                    auto close_group = [&]()
                    {
                        for (; di < m_diagonal_begin[g + 1]; ++di)
                        {
                            const diagonal_record &x = m_diagonals[m_diagonal_order[di]];
                            const std::size_t k = ngemm + 3 * di;
                            m_plan.add_diagonal(k, k + 1, k + 2, x.npre, x.d, x.npost, x.rotate, dvt(x.alpha));
                        }
                        for (; si < m_scatter_begin[g + 1]; ++si)
                        {
                            const scatter_record &x = m_scatters[m_scatter_order[si]];
                            m_plan.add_scatter(sp++, x.m, x.n, x.ld, x.accumulate);
                            for (std::size_t q = x.sbegin; q < x.send; ++q){m_plan.add_source(sp++, dvt(m_sources[q].alpha));}
                        }
                        m_plan.end_group();
                        ++g;
                    };
                    for (std::size_t o : m_output_order)
                    {
                        while (g < m_outputs[o].group){close_group();}
                        const output_record &x = m_outputs[o];
                        m_plan.add_output(index++, int_type(x.m), int_type(x.n), int_type(x.m), dvt(x.alpha), dvt(x.beta));
                        for (std::size_t q = m_product_begin[o]; q < m_product_begin[o + 1]; ++q, index += 2)
                        {
                            const product_record &y = m_products[m_product_order[q]];
                            m_plan.add_product(index, index + 1, int_type(y.k), int_type(y.lda), int_type(y.ldb), y.opA, y.opB);
                        }
                    }
                    while (g < m_group){close_group();}
                    m_plan.finalise(nscatter_base + m_scatters.size() + m_sources.size(), m_limits);
                    m_last_outputs = m_outputs;
                    m_last_products = m_products;
                    m_last_diagonals = m_diagonals;
                    m_last_scatters = m_scatters;
                    m_last_sources = m_sources;
                }
                else{m_plan.ensure(m_limits);}

                // the arena holds the nodes' buffers and then the plan's scratch.  It grows by half again at least: grown to each
                // slightly larger size as the bonds grow, its reallocations each reserved fresh address space with the driver until
                // the process ran out of it
                const std::size_t arena_size = m_arena_size + m_plan.scratch_elements();
                if (arena_buffer.size() < arena_size){arena_buffer.resize(1, std::max(arena_size, arena_buffer.size() + arena_buffer.size() / 2));}
                arena_buffer.set_scratch();
                dvt *arena = arena_size == 0 ? nullptr : static_cast<dvt *>(static_cast<void *>(arena_buffer.write()));
                auto at = [arena](const ref &x){return static_cast<void *>((x.p == nullptr ? arena : static_cast<dvt *>(x.p)) + x.offset);};

                void **p = m_table.host(m_plan.table_words());
                std::size_t index = 0;
                for (std::size_t o : m_output_order)
                {
                    p[index++] = at(m_output_refs[o]);
                    for (std::size_t q = m_product_begin[o]; q < m_product_begin[o + 1]; ++q)
                    {
                        p[index++] = at(m_product_refs[m_product_order[q]].a);
                        p[index++] = at(m_product_refs[m_product_order[q]].b);
                    }
                }
                for (std::size_t d : m_diagonal_order)
                {
                    p[index++] = at(m_diagonal_refs[d].out);
                    p[index++] = at(m_diagonal_refs[d].diag);
                    p[index++] = at(m_diagonal_refs[d].in);
                }
                for (std::size_t q : m_scatter_order)
                {
                    const scatter_record &x = m_scatters[q];
                    p[index++] = at(m_scatter_refs[q]);
                    for (std::size_t c = x.sbegin; c < x.send; ++c){p[index++] = at(m_source_refs[c]);}
                }
                p[index++] = m_plan.scratch_elements() == 0 ? nullptr : static_cast<void *>(arena + m_arena_size);
                m_table.stage(index, m_plan);
            }

            // outputs by group (stably) and the products of each output, in the order they were made
            void order_records()
            {
                const std::size_t no = m_outputs.size();
                m_output_order.resize(no);
                m_product_begin.assign(no + 1, 0);
                // a counting sort over the (few) groups
                m_fill.assign(m_group + 1, 0);
                for (const output_record &x : m_outputs){++m_fill[x.group + 1];}
                for (std::size_t g = 0; g < m_group; ++g){m_fill[g + 1] += m_fill[g];}
                for (std::size_t o = 0; o < no; ++o){m_output_order[m_fill[m_outputs[o].group]++] = o;}
                for (const product_record &y : m_products){++m_product_begin[y.output + 1];}
                for (std::size_t o = 0; o < no; ++o){m_product_begin[o + 1] += m_product_begin[o];}
                m_fill.assign(m_product_begin.begin(), m_product_begin.end() - 1);
                m_product_order.resize(m_products.size());
                for (std::size_t q = 0; q < m_products.size(); ++q){m_product_order[m_fill[m_products[q].output]++] = q;}
                // and the diagonals by group
                m_diagonal_begin.assign(m_group + 2, 0);
                for (const diagonal_record &x : m_diagonals){++m_diagonal_begin[x.group + 1];}
                for (std::size_t g = 0; g <= m_group; ++g){m_diagonal_begin[g + 1] += m_diagonal_begin[g];}
                m_fill.assign(m_diagonal_begin.begin(), m_diagonal_begin.end() - 1);
                m_diagonal_order.resize(m_diagonals.size());
                for (std::size_t d = 0; d < m_diagonals.size(); ++d){m_diagonal_order[m_fill[m_diagonals[d].group]++] = d;}
                // and the scatters by group
                m_scatter_begin.assign(m_group + 2, 0);
                for (const scatter_record &x : m_scatters){++m_scatter_begin[x.group + 1];}
                for (std::size_t g = 0; g <= m_group; ++g){m_scatter_begin[g + 1] += m_scatter_begin[g];}
                m_fill.assign(m_scatter_begin.begin(), m_scatter_begin.end() - 1);
                m_scatter_order.resize(m_scatters.size());
                for (std::size_t q = 0; q < m_scatters.size(); ++q){m_scatter_order[m_fill[m_scatters[q].group]++] = q;}
            }

            struct product_refs { ref a, b; };
            struct diagonal_refs { ref out, diag, in; };

            bool m_ok = true, m_replay = false;
            std::size_t m_key = 0, m_out_cursor = 0, m_prod_cursor = 0, m_diag_cursor = 0, m_scat_cursor = 0, m_src_cursor = 0;
            grouped_gemm_limits m_limits;
            std::size_t m_group = 0, m_arena_size = 0;
            std::vector<std::size_t> m_root, m_statement_end;
            std::vector<std::vector<std::size_t>> m_fallback;   // the left out instances of each statement
            std::vector<char> m_zero_first;
            std::vector<output_record> m_outputs, m_last_outputs;
            std::vector<ref> m_output_refs;
            std::vector<product_record> m_products, m_last_products;
            std::vector<product_refs> m_product_refs;
            std::vector<diagonal_record> m_diagonals, m_last_diagonals;
            std::vector<diagonal_refs> m_diagonal_refs;
            std::vector<std::size_t> m_diagonal_order, m_diagonal_begin;
            std::vector<scatter_record> m_scatters, m_last_scatters;
            std::vector<ref> m_scatter_refs, m_source_refs;
            std::vector<source_record> m_sources, m_last_sources;
            std::vector<std::size_t> m_scatter_order, m_scatter_begin;
            struct value_ref { ref p; T alpha; };
            std::vector<value_ref> m_values;                   // the values of the instances of a strided segment
            // the steps of the chain of shared leading steps recorded last: instance m_chain_last of the chains at m_chain_owner
            const void *m_chain_owner = nullptr;
            std::size_t m_instances = 0;                       // the instances of the statement being lowered (lower_units)
            bool m_rooted = false;
            std::size_t m_chain_last = 0;
            std::vector<operand> m_chain_after;
            std::vector<std::size_t> m_output_order, m_product_begin, m_product_order, m_fill;
            grouped_gemm_plan<dvt, backend> m_plan;
            ptr_batch_table<backend> m_table;
            std::vector<std::unique_ptr<linalg::matrix<T, backend>>> m_identities;
        };
    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_LOWERING_HPP_
