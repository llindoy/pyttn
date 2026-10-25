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

#ifndef PYTTN_LINALG_ALGEBRA_INDEXED_CONTEXT_HPP_
#define PYTTN_LINALG_ALGEBRA_INDEXED_CONTEXT_HPP_

#include <algorithm>
#include <atomic>
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>
#include <utility>

#include <common/force_inline.hpp>
#include "nodes.hpp"
#include "lowering.hpp"
#include "dense_core.hpp"
#include "../../backends/work_dispatch.hpp"

namespace linalg
{
    namespace indexed
    {
        // The temporaries one evaluating slot uses for a single instance: computed operands, and the workspaces that
        // contractions and conjugated products are bound to.  Buffers are kept between calls and only ever grow.
        // Each slot's counters are written for every instance, so slots are kept on separate cache lines.
        template <typename T, typename backend>
        class alignas(64) slot_scratch
        {
        public:
            using matrix_type = linalg::matrix<T, backend>;
            using vector_type = linalg::vector<T, backend>;

            explicit slot_scratch(std::size_t capacity = 0) : m_capacity(capacity) {}
            PYTTN_FORCE_INLINE void reset() { m_ntemps = m_nwork = 0; }

            // Pass node's value for instance r to k: in place if it is a view, otherwise through a temporary.
            template <typename N, typename K>
            PYTTN_FORCE_INLINE void operand(const N &n, std::size_t r, K &&k)
            {
                if constexpr (N::is_view){n.eval(r, *this, std::forward<K>(k));}
                else
                {
                    auto &t = materialise(n, r);
                    if constexpr (N::rank == 1){k(t.reinterpret_shape(t.size()));}
                    else{k(t);}
                }
            }

            // Evaluate node n for instance r into the next temporary (a vector is stored as an n x 1 column).
            template <typename N>
            PYTTN_FORCE_INLINE matrix_type &materialise(const N &n, std::size_t r)
            {
                static_assert(N::rank == 1 || N::rank == 2, "Only vector and matrix valued operands can be materialised.");
                matrix_type &t = next(m_temps, m_ntemps);
                n.eval(r, *this, [&](auto &&e)
                {
                    if constexpr (N::rank == 1){t.resize(e.shape()[0], 1); auto tv = t.reinterpret_shape(t.size()); tv = e;}
                    else{t.resize(e.shape()[0], e.shape()[1]); t = e;}
                });
                return t;
            }

            // a temporary rows x cols matrix (uninitialised), and one n x 1 column of zeros
            matrix_type &temporary(std::size_t rows, std::size_t cols)
            {
                matrix_type &t = next(m_temps, m_ntemps);
                t.resize(rows, cols);
                return t;
            }

            matrix_type &zeros(std::size_t n)
            {
                matrix_type &t = temporary(n, 1);
                t.fill_zeros();
                return t;
            }

            template <typename E>
            PYTTN_FORCE_INLINE E &&bind_workspace(E &&e)
            {
                matrix_type &w = next(m_work, m_nwork);
                const std::size_t n = e.bound_workspace_size();
                if (n != 0){w.resize(1, n);}
                e.bind_workspace(w);
                return std::forward<E>(e);
            }

            template <typename E>
            PYTTN_FORCE_INLINE E &&bind_conjugate_workspace(E &&e, std::size_t n)
            {
                matrix_type &w = next(m_work, m_nwork);
                if (w.size() < n){w.resize(1, n);}
                e.bind_conjugate_workspace(w);
                return std::forward<E>(e);
            }

            // the storage a general operator of a mode chain uses between its own steps
            vector_type &operator_scratch() { return m_operator_scratch; }

            // The steps of the last chain of shared leading steps (shared_mode_chains) the slot evaluated: instance last of the chains
            // at owner, its result after step j at after[j] (null: its input), held in buffers[j].
            struct chain_cache_type
            {
                const void *owner = nullptr;
                std::size_t last = 0;
                std::vector<std::unique_ptr<matrix_type>> buffers;
                std::vector<matrix_type *> after;
            };
            chain_cache_type &chain_cache() { return m_chain_cache; }
            void forget_chains() { m_chain_cache.owner = nullptr; }

        private:
            // pools hold their buffers by pointer, so references to them stay valid when a nested evaluation grows the pool
            using pool_type = std::vector<std::unique_ptr<matrix_type>>;

            PYTTN_FORCE_INLINE matrix_type &next(pool_type &pool, std::size_t &used)
            {
                if (used == pool.size())
                {
                    pool.push_back(std::make_unique<matrix_type>());
                    if (m_capacity != 0){pool.back()->reallocate(m_capacity);}
                }
                return *pool[used++];
            }

            pool_type m_temps, m_work;
            vector_type m_operator_scratch;
            chain_cache_type m_chain_cache;
            std::size_t m_ntemps = 0, m_nwork = 0;
            std::size_t m_capacity;
        };

        // the recorded program of a backend: a grouped gemm where the backend lowers statements, nothing otherwise
        struct no_program {};
        template <typename T, typename backend>
        using program_t = std::conditional_t<lowers_to_grouped_gemm<backend>::value, gemm_program<T, backend>, no_program>;

        // o += e, with a scalar times a tensor (the expression a scaled instance hands on) added by one axpy rather than an
        // element by element loop of complex products
        template <typename E> struct is_scaled_tensor : std::false_type {};
        template <typename V, typename R, typename B, std::size_t D>
        struct is_scaled_tensor<expression_templates::expression_tree<expression_templates::binary_expression<expression_templates::literal_type<V, B>, R, expression_templates::multiplication_op, B>, D, B>>
            : std::integral_constant<bool, is_tensor<R>::value> {};

        template <typename O, typename E>
        PYTTN_FORCE_INLINE void accumulate(O &o, E &&e)
        {
            using Ed = std::decay_t<E>;
            if constexpr (is_scaled_tensor<Ed>::value)
            {
                using value_type = typename traits<std::decay_t<O>>::value_type;
                using backend = typename traits<std::decay_t<O>>::backend_type;
                using dvt = typename device_type<value_type, backend>::type;
                const auto &x = e.right();
                const value_type c = static_cast<value_type>(typename Ed::value_type(e.left()));
                ASSERT(x.size() == o.size(), "Failed to accumulate a scaled tensor.  The two do not have the same size.");
                dispatch<backend>([&](auto ops){ ops.axpy(o.size(), dvt(c), static_cast<const dvt *>(static_cast<const void *>(x.read())), 1, static_cast<dvt *>(static_cast<void *>(o.read_write())), 1); });
            }
            else{o += e;}
        }

        // Owns the per-slot scratch and accumulators of indexed evaluations and decides how they are run: as one grouped gemm
        // where the backend lowers programs (gemm_program), otherwise statement by statement.  Copies start empty.
        template <typename T, typename backend>
        class context
        {
        public:
            context() = default;
            context(const context &o) : m_nthreads(o.m_nthreads), m_capacity(o.m_capacity) {}
            context &operator=(const context &o) { m_nthreads = o.m_nthreads; m_capacity = o.m_capacity; m_slots.clear(); m_acc.clear(); m_dense.clear(); return *this; }

            void set_nthreads(std::size_t n) { m_nthreads = std::max<std::size_t>(n, 1); }
            std::size_t nthreads() const { return m_nthreads; }

            // Buffers created from now on are allocated with room for capacity elements, so that steady-state evaluations
            // do not allocate.
            void reserve(std::size_t capacity) { m_capacity = std::max(m_capacity, capacity); }

            // The statements as one lowered program where the backend lowers them: program (a plan's, replayed while key, its
            // structure, is unchanged), or a transient one of the context (null, never replayed); otherwise statement by statement.
            template <typename Program, typename... Statements>
            void run_all(Program *program, std::size_t key, Statements &&...statements)
            {
                // the chains kept by the slots belong to an earlier evaluation, whose data may since have changed
                for (auto &slot : m_slots){slot.forget_chains();}
                // the host side of a device backend runs the instances like the cpu does
                if constexpr (lowers_to_grouped_gemm<backend>::value)
                {
                    if (!computeScope::on_host() && (program != nullptr ? *program : m_transient).run(*this, program != nullptr ? key : 0, statements...)){return;}
                }
                (run(std::move(statements)), ...);
            }

            // the scratch of the lowered programs, shared by all of them since one runs at a time
            linalg::matrix<T, backend> &arena() { return m_arena; }

            // out = sum over r of a (conjugated if requested): serially with one slot, otherwise over contiguous blocks of
            // instances per slot, the slots' partial sums added in slot order (dispatch_reduce).
            template <typename Out, typename A>
            void run(assignment<Out, sum_over<A>> &&st)
            {
                Out &out = st.out;
                const sum_over<A> &s = st.expr;
                const std::size_t nslots = std::min(m_nthreads, s.I.n);
                ensure_slots(nslots);

                auto add_instance = [&](std::size_t r, std::size_t w, auto &&acc)
                {
                    slot_scratch<T, backend> &scratch = m_slots[w];
                    scratch.reset();
                    s.a.eval(r, scratch, [&](auto &&e){ accumulate(acc, e); });
                };

                if (nslots <= 1)
                {
                    out.fill_zeros();
                    for (std::size_t r = 0; r < s.I.n; ++r){add_instance(r, 0, out);}
                }
                else
                {
                    for (std::size_t w = 0; w < nslots; ++w){m_acc[w].resize(out.size(), 1); m_acc[w].fill_zeros();}
                    dispatch_reduce<backend>(s.I.n, nslots, [&](std::size_t w){ return shaped_like(m_acc[w], out); }, out, add_instance);
                }
                if (s.conjugate_result){out = linalg::conj(out);}
            }

            // out[r] = a (or -= a) for every instance, the instances spread over the slots
            template <typename Out, typename A>
            void run(assignment_each<Out, A> &&st)
            {
                const std::size_t nslots = std::min(m_nthreads, st.I.n);
                ensure_slots(nslots);
                if (nslots <= 1){for (std::size_t r = 0; r < st.I.n; ++r){write_instance(st, r, m_slots[0]);}}
                else{dispatch_work_items<backend>(st.I.n, nslots, 0, [&](std::size_t r, std::size_t w){ write_instance(st, r, m_slots[w]); });}
            }

            // out[key[g]] (+)= sum over the instances of segment g (times f).  The slots share the work of the instances: a segment
            // runs on one slot, or a busy one is split over several, which sum their instances (in turns) into their accumulators, then
            // reduced into the segment's output in slot order.  So the order of the sums does not depend on which thread ran which slot.
            template <typename Out, typename A, typename F, typename Seg>
            void run(assignment_segmented<Out, A, F, Seg> &&st)
            {
                const std::size_t nseg = st.seg.size();
                plan_segments(st.seg);
                ensure_slots(m_nslot_used);
                if (m_nslot_used <= 1){for (std::size_t g = 0; g < nseg; ++g){write_segment(st, g, m_slots[0], m_acc[0]);}}
                else
                {
                    backend::parallel_slots(m_nslot_used, m_nthreads, [&](std::size_t slot)
                    {
                        for (std::size_t g = 0; g < nseg; ++g)
                        {
                            if (m_split[g] == 1){if (m_base[g] == slot){write_segment(st, g, m_slots[slot], m_acc[slot]);} continue;}
                            if (slot < m_base[g] || slot >= m_base[g] + m_split[g]){continue;}
                            // instances k of the segment with k mod split == slot - base, summed into the slot's accumulator
                            const std::size_t first = st.seg.offset[g], last = st.seg.offset[g + 1];
                            bool started = false;
                            for (std::size_t p = first + (slot - m_base[g]); p < last; p += m_split[g])
                            {
                                m_slots[slot].reset();
                                st.s.a.eval(p, m_slots[slot], [&](auto &&e)
                                {
                                    if (!started){m_acc[slot].resize(e.shape()[0], e.shape()[1]); m_acc[slot].fill_zeros(); started = true;}
                                    accumulate(m_acc[slot], e);
                                });
                            }
                            if (!started){m_acc[slot].resize(0, 0);}
                        }
                    });
                    for (std::size_t g = 0; g < nseg; ++g)
                    {
                        if (m_split[g] == 1){continue;}
                        // the slots that summed nothing (fewer instances than slots) hold empty accumulators
                        std::size_t nused = 0;
                        while (nused < m_split[g] && m_acc[m_base[g] + nused].size() != 0){++nused;}
                        auto &acc = m_acc[m_base[g]];
                        for (std::size_t j = 1; j < nused; ++j){acc += m_acc[m_base[g] + j];}
                        finish_segment(st, g, acc, m_slots[0]);
                    }
                }
            }

            // out[r] (+)= instance r of a dense contraction for every r, each run of instances of one key on one slot
            template <typename Out, typename D>
            void run(dense_assignment<Out, D> &&st)
            {
                const std::size_t n = st.d.index().n;
                m_runs.clear();
                for (std::size_t r = 0; r < n; ++r){if (r == 0 || st.d.key(r) != st.d.key(r - 1)){m_runs.push_back(r);}}
                m_runs.push_back(n);
                const std::size_t nruns = m_runs.size() - 1, nslots = std::min(m_nthreads, nruns);
                ensure_slots(nslots);
                auto run_of = [&](std::size_t g, std::size_t w){for (std::size_t r = m_runs[g]; r < m_runs[g + 1]; ++r){dense_core<T, backend>::evaluate(st.d, r, m_dense[w], st.out[r], st.accumulate);}};
                if (nslots <= 1){for (std::size_t g = 0; g < nruns; ++g){run_of(g, 0);}}
                else{dispatch_work_items<backend>(nruns, nslots, 0, run_of);}
            }

            // The instances rs of a statement the grouped gemm left out, evaluated one by one after the instances it computed:
            // added into the sum (which they alone make up when zero_first), or written to their outputs.
            template <typename Out, typename A>
            void run_instances(assignment<Out, sum_over<A>> &st, const std::vector<std::size_t> &rs, bool zero_first)
            {
                if (zero_first){st.out.fill_zeros();}
                if (rs.empty()){return;}
                ensure_slots(1);
                for (std::size_t r : rs)
                {
                    m_slots[0].reset();
                    st.expr.a.eval(r, m_slots[0], [&](auto &&e){ accumulate(st.out, e); });
                }
            }

            template <typename Out, typename A>
            void run_instances(assignment_each<Out, A> &st, const std::vector<std::size_t> &rs, bool)
            {
                ensure_slots(1);
                for (std::size_t r : rs){write_instance(st, r, m_slots[0]);}
            }

            template <typename Out, typename A, typename F, typename Seg>
            void run_instances(assignment_segmented<Out, A, F, Seg> &st, const std::vector<std::size_t> &segments, bool)
            {
                ensure_slots(1);
                for (std::size_t g : segments){write_segment(st, g, m_slots[0], m_acc[0]);}
            }

            template <typename Out, typename D>
            void run_instances(dense_assignment<Out, D> &st, const std::vector<std::size_t> &rs, bool)
            {
                ensure_slots(1);
                for (std::size_t r : rs){dense_core<T, backend>::evaluate(st.d, r, m_dense[0], st.out[r], st.accumulate);}
            }

        private:
            // segment g summed into its output, or into acc and then multiplied by the factor
            template <typename Out, typename A, typename F, typename Seg>
            static void write_segment(assignment_segmented<Out, A, F, Seg> &st, std::size_t g, slot_scratch<T, backend> &scratch, linalg::matrix<T, backend> &acc)
            {
                const std::size_t first = st.seg.offset[g], last = st.seg.offset[g + 1];
                if constexpr (is_strided_block<std::decay_t<decltype(st.out[st.seg.key[g]])>>::value)
                {
                    // each instance added into the block in turn
                    static_assert(std::is_same<F, no_factor>::value, "A strided block is written without a common factor.");
                    ASSERT(st.accumulate, "A strided block is only added to.");
                    const auto o = st.out[st.seg.key[g]];
                    for (std::size_t p = first; p < last; ++p)
                    {
                        scratch.reset();
                        st.s.a.eval(p, scratch, [&](auto &&e){ scatter_add(o, e, scratch); });
                    }
                }
                else if constexpr (std::is_same<F, no_factor>::value)
                {
                    // the first instance is assigned (zeros when there is none), the rest added
                    auto &&o = st.out[st.seg.key[g]];
                    if (!st.accumulate && first == last){o.fill_zeros();}
                    for (std::size_t p = first; p < last; ++p)
                    {
                        scratch.reset();
                        st.s.a.eval(p, scratch, [&](auto &&e)
                        {
                            if (p == first && !st.accumulate){o = e;}
                            else{accumulate(o, e);}
                        });
                    }
                }
                else
                {
                    acc.resize(0, 0);
                    for (std::size_t p = first; p < last; ++p)
                    {
                        scratch.reset();
                        st.s.a.eval(p, scratch, [&](auto &&e)
                        {
                            if (p == first){acc.resize(e.shape()[0], e.shape()[1]); acc.fill_zeros();}
                            accumulate(acc, e);
                        });
                    }
                    finish_segment(st, g, acc, scratch);
                }
            }

            // the summed instances acc of segment g into its output: out (+)= acc (times f)
            template <typename Out, typename A, typename F, typename Seg>
            static void finish_segment(assignment_segmented<Out, A, F, Seg> &st, std::size_t g, linalg::matrix<T, backend> &acc, slot_scratch<T, backend> &scratch)
            {
                auto &&o = st.out[st.seg.key[g]];
                if constexpr (is_strided_block<std::decay_t<decltype(o)>>::value){if (acc.size() != 0){scatter_add(o, acc, scratch);}}
                else if (acc.size() == 0){if (!st.accumulate){o.fill_zeros();}}
                else if constexpr (std::is_same<F, no_factor>::value)
                {
                    if (st.accumulate){o += acc;}
                    else{o = acc;}
                }
                else
                {
                    scratch.reset();
                    st.f.eval(0, scratch, [&](auto &&f)
                    {
                        if (st.accumulate){o += acc * f;}
                        else{o = acc * f;}
                    });
                }
            }

            // the strided block o += e: a tensor, or a scalar times one, added in place, anything else through a temporary
            template <typename X, typename E>
            static void scatter_add(const strided_block<X> &o, E &&e, slot_scratch<T, backend> &scratch)
            {
                using Ed = std::decay_t<E>;
                if constexpr (is_scaled_tensor<Ed>::value){scatter(o, e.right(), static_cast<T>(typename Ed::value_type(e.left())));}
                else if constexpr (is_tensor<Ed>::value){scatter(o, e, T(1.0));}
                else
                {
                    auto &t = scratch.temporary(e.shape()[0], e.shape()[1]);
                    t = e;
                    scatter(o, t, T(1.0));
                }
            }

            template <typename X, typename V>
            static void scatter(const strided_block<X> &o, const V &x, const T &c)
            {
                using dvt = typename device_type<T, backend>::type;
                const std::vector<std::size_t> &e = *o.extents;
                ASSERT(x.size() == o.size() && !e.empty(), "Failed to add to a strided block.  The instance does not have the block's size.");
                const std::size_t cols = e.back();
                CALL_AND_HANDLE(dispatch<backend>([&](auto ops){ ops.scatter_accumulate_block(dvt(c), o.offset, static_cast<const dvt *>(static_cast<const void *>(x.read())), x.size() / cols, cols,
                                                                                             static_cast<dvt *>(static_cast<void *>(o.dest->read_write())), e, *o.strides); }),
                                "Failed to add to a strided block.");
            }

            // The slots of the segments of seg: segment g runs on slots [base[g], base[g] + split[g]).  With at least as many threads
            // as segments each segment has its own slots, the spare ones given one at a time to the segment with the most instances
            // per slot; otherwise the segments go round robin over one slot per thread.
            template <typename Seg>
            void plan_segments(const Seg &seg)
            {
                const std::size_t nseg = seg.size(), nthreads = std::max<std::size_t>(m_nthreads, 1);
                m_split.assign(nseg, 1);
                m_base.assign(nseg, 0);
                auto work = [&](std::size_t g){return seg.offset[g + 1] - seg.offset[g];};
                if (nseg == 0){m_nslot_used = 1; return;}
                if (nthreads >= nseg)
                {
                    for (std::size_t e = nseg; e < nthreads; ++e)
                    {
                        std::size_t best = 0;
                        for (std::size_t g = 1; g < nseg; ++g){if (work(g) * m_split[best] > work(best) * m_split[g]){best = g;}}
                        if (work(best) <= m_split[best]){break;}
                        ++m_split[best];
                    }
                    m_nslot_used = 0;
                    for (std::size_t g = 0; g < nseg; ++g){m_base[g] = m_nslot_used; m_nslot_used += m_split[g];}
                }
                else
                {
                    m_nslot_used = nthreads;
                    for (std::size_t g = 0; g < nseg; ++g){m_base[g] = g % nthreads;}
                }
            }

            template <typename Out, typename A>
            static void write_instance(assignment_each<Out, A> &st, std::size_t r, slot_scratch<T, backend> &scratch)
            {
                scratch.reset();
                st.a.eval(r, scratch, [&](auto &&e)
                {
                    auto &&o = st.out[r];
                    if (st.subtract){o -= e;}
                    else{o = e;}
                });
            }

            void ensure_slots(std::size_t n)
            {
                while (m_slots.size() < std::max<std::size_t>(n, 1))
                {
                    m_slots.emplace_back(m_capacity);
                    m_acc.emplace_back();
                    m_dense.emplace_back();
                    if (m_capacity != 0){m_acc.back().reallocate(m_capacity);}
                }
            }

            template <typename Out>
            static auto shaped_like(linalg::matrix<T, backend> &acc, const Out &out)
            {
                return reshape(acc, out.shape(), std::make_index_sequence<traits<Out>::rank>());
            }

            template <typename Shape, std::size_t... I>
            static auto reshape(linalg::matrix<T, backend> &acc, const Shape &shape, std::index_sequence<I...>)
            {
                return acc.reinterpret_shape(shape[I]...);
            }

            std::size_t m_nthreads = 1;
            std::size_t m_capacity = 0;
            std::vector<slot_scratch<T, backend>> m_slots;
            std::vector<linalg::matrix<T, backend>> m_acc;
            std::vector<dense_workspace<T, backend>> m_dense;
            std::vector<std::size_t> m_split, m_base;   // the slots of each segment of a segmented statement
            std::vector<std::size_t> m_runs;            // the first instance of each run of a dense contraction
            std::size_t m_nslot_used = 1;
            program_t<T, backend> m_transient;
            linalg::matrix<T, backend> m_arena;
        };

        // The recorded evaluations of statements of a few structures (their instances, shapes and coefficients, as the owner
        // describes them): select(structure) before each evaluation picks the program recorded for that structure, or records one
        // afresh in the least recently used slot, and evaluate(ctx, plan, ...) replays it, only its pointers taken afresh.  So
        // statements that change only in the data they point at, or alternate between a few structures, are not recorded again.
        // The owner decides its lifetime, so nothing is cached that it did not ask for; a copy starts empty.
        template <typename T, typename backend>
        class plan
        {
        public:
            static constexpr std::size_t default_slots = 4;

            plan() = default;
            explicit plan(std::size_t nslots) : m_nslots(std::max<std::size_t>(nslots, 1)) {}
            plan(const plan &o) : m_nslots(o.m_nslots) {}
            plan &operator=(const plan &o) { m_nslots = o.m_nslots; m_slots.clear(); m_current = 0; m_bound = false; return *this; }

            // Select the program of the statements that b describes: b.binding(key) appends what their terms are made of (the
            // operators' identities, the shapes, the options), b.varying(c) the coefficients that can change under one binding, and
            // b.structure(s) what a recorded program depends on.  The structure is only made afresh when either of the first changed.
            template <typename Binding>
            plan &bind(const Binding &b)
            {
                m_next.clear();
                b.binding(m_next);
                m_next_coeffs.clear();
                b.varying(m_next_coeffs);
                if (!m_bound || m_next != m_binding || m_next_coeffs != m_coeffs)
                {
                    m_binding.swap(m_next);
                    m_coeffs.swap(m_next_coeffs);
                    m_structure.clear();
                    b.structure(m_structure);
                    select(m_structure);
                    m_bound = true;
                }
                return *this;
            }

            void select(const std::vector<std::size_t> &structure)
            {
                slot *oldest = nullptr;
                for (auto &s : m_slots)
                {
                    if (s.key != 0 && s.structure == structure){s.used = ++m_clock; m_current = std::size_t(&s - m_slots.data()); return;}
                    if (oldest == nullptr || s.used < oldest->used){oldest = &s;}
                }
                // the slots are made as needed and never move (a program's copy starts empty)
                if (m_slots.size() < m_nslots){m_slots.reserve(m_nslots); m_slots.emplace_back(); oldest = &m_slots.back();}
                oldest->structure = structure;
                oldest->key = next_key();
                oldest->used = ++m_clock;
                m_current = std::size_t(oldest - m_slots.data());
            }
            void clear() { for (auto &s : m_slots){s.key = 0; s.structure.clear();} m_bound = false; }

            program_t<T, backend> &program() { ASSERT(m_current < m_slots.size(), "A plan must select a structure before it is evaluated."); return m_slots[m_current].program; }
            std::size_t key() const { return m_current < m_slots.size() ? m_slots[m_current].key : 0; }

        private:
            struct slot { std::vector<std::size_t> structure; program_t<T, backend> program; std::size_t key = 0, used = 0; };
            static std::size_t next_key() { static std::atomic<std::size_t> count{0}; return ++count; }
            std::size_t m_nslots = default_slots;
            std::vector<slot> m_slots;
            std::size_t m_current = 0, m_clock = 0;
            // the binding and coefficients of the last bind, and scratch
            bool m_bound = false;
            std::vector<std::size_t> m_binding, m_next, m_structure;
            std::vector<T> m_coeffs, m_next_coeffs;
        };

        // The bits of a value, appended to a structure (coefficients are part of a recorded program).
        template <typename T>
        void append_bits(std::vector<std::size_t> &structure, const T &v)
        {
            static_assert(std::is_trivially_copyable<T>::value, "Only trivially copyable values have bits.");
            constexpr std::size_t n = (sizeof(T) + sizeof(std::size_t) - 1) / sizeof(std::size_t);
            std::size_t w[n] = {};
            std::memcpy(w, &v, sizeof(T));
            structure.insert(structure.end(), w, w + n);
        }

        // Evaluate the statements in order, with no recorded program kept.
        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, Statements &&...statements)
        {
            ctx.run_all(static_cast<program_t<T, backend> *>(nullptr), 0, std::forward<Statements>(statements)...);
        }

        // Evaluate the statements in order through plan p (see plan).
        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, plan<T, backend> &p, Statements &&...statements)
        {
            ctx.run_all(&p.program(), p.key(), std::forward<Statements>(statements)...);
        }
    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_CONTEXT_HPP_
