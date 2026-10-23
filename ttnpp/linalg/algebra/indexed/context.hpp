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
#include <memory>
#include <type_traits>
#include <deque>
#include <vector>
#include <utility>

#include <common/force_inline.hpp>
#include "nodes.hpp"
#include "lowering.hpp"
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
            std::size_t m_ntemps = 0, m_nwork = 0;
            std::size_t m_capacity;
        };

        // Owns the per-slot scratch and accumulators of indexed evaluations and decides how they are run: as one grouped gemm
        // where the backend lowers programs (gemm_program), otherwise statement by statement.  Copies start empty.
        template <typename T, typename backend>
        class context
        {
        public:
            context() = default;
            context(const context &o) : m_nthreads(o.m_nthreads), m_capacity(o.m_capacity) {}
            context &operator=(const context &o) { m_nthreads = o.m_nthreads; m_capacity = o.m_capacity; m_slots.clear(); m_acc.clear(); return *this; }

            void set_nthreads(std::size_t n) { m_nthreads = std::max<std::size_t>(n, 1); }
            std::size_t nthreads() const { return m_nthreads; }

            // Buffers created from now on are allocated with room for capacity elements, so that steady-state evaluations
            // do not allocate.
            void reserve(std::size_t capacity) { m_capacity = std::max(m_capacity, capacity); }

            // key: see gemm_program::run (zero when the caller does not track the structure of its statements); slot: the program
            // that records and replays them (see structure_key)
            template <typename... Statements>
            void run_all(std::size_t key, std::size_t slot, Statements &&...statements)
            {
                // the host side of a device backend runs the instances like the cpu does
                if constexpr (lowers_to_grouped_gemm<backend>::value)
                {
                    if (m_programs.size() <= slot){m_programs.resize(slot + 1);}
                    if (!computeScope::on_host() && m_programs[slot].run(*this, key, statements...)){return;}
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
                    s.a.eval(r, scratch, [&](auto &&e){ acc += e; });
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
            template <typename Out, typename A, typename F>
            void run(assignment_segmented<Out, A, F> &&st)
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
                                    m_acc[slot] += e;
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
                    st.expr.a.eval(r, m_slots[0], [&](auto &&e){ st.out += e; });
                }
            }

            template <typename Out, typename A>
            void run_instances(assignment_each<Out, A> &st, const std::vector<std::size_t> &rs, bool)
            {
                ensure_slots(1);
                for (std::size_t r : rs){write_instance(st, r, m_slots[0]);}
            }

            template <typename Out, typename A, typename F>
            void run_instances(assignment_segmented<Out, A, F> &st, const std::vector<std::size_t> &segments, bool)
            {
                ensure_slots(1);
                for (std::size_t g : segments){write_segment(st, g, m_slots[0], m_acc[0]);}
            }

        private:
            // segment g summed into its output, or into acc and then multiplied by the factor
            template <typename Out, typename A, typename F>
            static void write_segment(assignment_segmented<Out, A, F> &st, std::size_t g, slot_scratch<T, backend> &scratch, linalg::matrix<T, backend> &acc)
            {
                const std::size_t first = st.seg.offset[g], last = st.seg.offset[g + 1];
                if constexpr (std::is_same<F, no_factor>::value)
                {
                    auto &&o = st.out[st.seg.key[g]];
                    if (!st.accumulate){o.fill_zeros();}
                    for (std::size_t p = first; p < last; ++p)
                    {
                        scratch.reset();
                        st.s.a.eval(p, scratch, [&](auto &&e){ o += e; });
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
                            acc += e;
                        });
                    }
                    finish_segment(st, g, acc, scratch);
                }
            }

            // the summed instances acc of segment g into its output: out (+)= acc (times f)
            template <typename Out, typename A, typename F>
            static void finish_segment(assignment_segmented<Out, A, F> &st, std::size_t g, linalg::matrix<T, backend> &acc, slot_scratch<T, backend> &scratch)
            {
                auto &&o = st.out[st.seg.key[g]];
                if (acc.size() == 0){if (!st.accumulate){o.fill_zeros();} return;}
                if constexpr (std::is_same<F, no_factor>::value)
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

            // The slots of the segments of seg: segment g runs on slots [base[g], base[g] + split[g]).  With at least as many threads
            // as segments each segment has its own slots, the spare ones given one at a time to the segment with the most instances
            // per slot; otherwise the segments go round robin over one slot per thread.
            void plan_segments(const segments &seg)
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
            std::vector<std::size_t> m_split, m_base;   // the slots of each segment of a segmented statement
            std::size_t m_nslot_used = 1;
            struct no_program {};
            std::deque<std::conditional_t<lowers_to_grouped_gemm<backend>::value, gemm_program<T, backend>, no_program>> m_programs;
            linalg::matrix<T, backend> m_arena;
        };

        // Evaluate the statements in order.
        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, Statements &&...statements)
        {
            ctx.run_all(0, 0, std::forward<Statements>(statements)...);
        }

        // The structure of a caller's statements (their instances, shapes and coefficients): a caller that keeps its statements
        // takes a new key whenever they change, so that an evaluation under an unchanged key may replay the previous one.  A caller
        // that keeps several structures, evaluated in turn (one per environment node, say), gives each a slot of its own, so that
        // each replays its own program.
        struct structure_key
        {
            std::size_t value;
            std::size_t slot = 0;
            static structure_key next(std::size_t slot = 0) { static std::atomic<std::size_t> count{0}; return {++count, slot}; }
        };

        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, structure_key key, Statements &&...statements)
        {
            ctx.run_all(key.value, key.slot, std::forward<Statements>(statements)...);
        }
    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_CONTEXT_HPP_
