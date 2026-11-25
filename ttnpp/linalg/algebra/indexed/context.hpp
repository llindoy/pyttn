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
#include <cmath>
#include <cstddef>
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
        // The temporaries one evaluating slot uses for a single instance, kept between calls.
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

            // The last chain of shared leading steps the slot evaluated, with its intermediate results.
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

        // o += e, adding a scalar times a tensor by one axpy.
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

        // The work of each instance of a plan's statements (complex multiply-adds, from the bound shapes) and the split of the segmented
        // statement's instances over threads, made for one thread count and kept until the work or the thread count changes.
        struct statement_costs
        {
            // a whole segment g (part npos) or part of a split one, the instances [first, last), its work and whether it leads its segment
            struct unit { std::size_t g, first, last, part; double work; bool lead; };
            std::vector<double> instance, dense;
            std::size_t nthreads = 0, workers = 1, nparts = 0;
            bool inner = false;
            std::vector<unit> units;
            std::vector<std::array<std::size_t, 3>> split;   // a split segment: its index, first part and number of parts

            void changed() { nthreads = 0; }

            // Split the instances of seg, of work cost(r), over at most P threads: busy segments into parts of near equal work.
            template <typename Seg, typename Cost>
            void make(const Seg &seg, std::size_t P, bool weighed, Cost &&cost)
            {
                const std::size_t nseg = seg.size(), n = nseg == 0 ? 0 : seg.offset[nseg];
                double total = 0, largest = 0;
                for (std::size_t r = 0; r < n; ++r){total += cost(r); largest = std::max(largest, cost(r));}
                workers = weighed ? choose_workers(total, largest, n, P) : std::max<std::size_t>(std::min(P, n), 1);
                inner = weighed && workers == 1 && P > 1 && total >= inner_work && 2 * largest > total;
                nthreads = P; nparts = 0; units.clear(); split.clear();
                const double share = total / double(workers);
                for (std::size_t g = 0; g < nseg; ++g)
                {
                    const std::size_t first = seg.offset[g], last = seg.offset[g + 1];
                    double w = 0;
                    for (std::size_t r = first; r < last; ++r){w += cost(r);}
                    const std::size_t np = workers > 1 && w > share ? std::min<std::size_t>({last - first, workers, std::size_t(std::ceil(w / share))}) : 1;
                    if (np == 1){units.push_back({g, first, last, npos, w, true}); continue;}
                    // part k ends at the first instance where the running work passes (k + 1) w / np, leaving one instance for each part after it
                    split.push_back({{g, nparts, np}});
                    double run = 0;
                    std::size_t at = first, k = 0;
                    for (std::size_t r = first; r < last; ++r)
                    {
                        run += cost(r);
                        if (k + 1 < np && (run >= double(k + 1) * w / double(np) || last - r - 1 == np - k - 1))
                        {
                            units.push_back({g, at, r + 1, nparts + k, 0.0, k == 0});
                            at = r + 1; ++k;
                        }
                    }
                    units.push_back({g, at, last, nparts + k, 0.0, k == 0});
                    for (std::size_t u = units.size() - np; u < units.size(); ++u){for (std::size_t r = units[u].first; r < units[u].last; ++r){units[u].work += cost(r);}}
                    nparts += np;
                }
                // the largest units first, so that the threads taking them in turn end together
                std::sort(units.begin(), units.end(), [](const unit &a, const unit &b){ return a.work != b.work ? a.work > b.work : a.first != b.first ? a.first < b.first : a.g < b.g; });
            }
            static constexpr std::size_t npos = std::size_t(-1);
        };

        // Run the enclosing scope with BLAS on (at least) n threads.
        template <typename backend>
        struct scoped_blas_threads
        {
            std::size_t prev = 0;
            explicit scoped_blas_threads(std::size_t n)
            {
                if constexpr (std::is_same<backend, blas_backend>::value){if (backend::get_blas_num_threads() < n){prev = backend::get_blas_num_threads(); backend::set_blas_num_threads(n);}}
            }
            ~scoped_blas_threads() { if constexpr (std::is_same<backend, blas_backend>::value){if (prev != 0){backend::set_blas_num_threads(prev);}} }
            scoped_blas_threads(const scoped_blas_threads &) = delete;
            scoped_blas_threads &operator=(const scoped_blas_threads &) = delete;
        };

        // Owns the per-slot scratch and accumulators of indexed evaluations and runs them as one grouped gemm or statement by statement.
        template <typename T, typename backend>
        class context
        {
        public:
            context() = default;
            context(const context &o) : m_nthreads(o.m_nthreads), m_capacity(o.m_capacity) {}
            context &operator=(const context &o) { m_nthreads = o.m_nthreads; m_capacity = o.m_capacity; m_slots.clear(); m_acc.clear(); m_dense.clear(); m_copies.clear(); m_parts.clear(); return *this; }

            void set_nthreads(std::size_t n) { m_nthreads = std::max<std::size_t>(n, 1); }
            std::size_t nthreads() const { return m_nthreads; }

            // Allocate buffers created from now on with room for capacity elements.
            void reserve(std::size_t capacity) { m_capacity = std::max(m_capacity, capacity); }

            // Evaluate the statements as one lowered program where the backend lowers them, otherwise statement by statement.
            template <typename Program, typename... Statements>
            void run_all(Program *program, std::size_t key, statement_costs *costs, Statements &&...statements)
            {
                m_costs = costs;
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
            // the copies of operands an evaluation reads in another layout (see opexpr::plan), shared since one runs at a time
            std::vector<linalg::matrix<T, backend>> &copies() { return m_copies; }

            // out = sum over r of a (conjugated if requested), split over the slots.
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

            // out[key[g]] (+)= sum over the instances of segment g (times f), the segments and parts of the busy ones shared over the slots
            // by their work, each part summed into its own accumulator (the first, where it can, into the output) and the parts then added in order.
            template <typename Out, typename A, typename F, typename Seg>
            void run(assignment_segmented<Out, A, F, Seg> &&st)
            {
                constexpr bool direct = std::is_same<F, no_factor>::value && !is_strided_block<std::decay_t<decltype(st.out[0])>>::value;
                const std::size_t n = st.seg.size() == 0 ? 0 : st.seg.offset[st.seg.size()];
                const bool weighed = m_costs != nullptr && m_costs->instance.size() == n;
                statement_costs &sc = weighed ? *m_costs : m_uniform;
                if (!weighed || sc.nthreads != m_nthreads){sc.make(st.seg, m_nthreads, weighed, [&](std::size_t r){ return weighed ? sc.instance[r] : 1.0; });}
                ensure_slots(sc.workers);
                if (sc.workers <= 1)
                {
                    scoped_blas_threads<backend> blas(sc.inner ? m_nthreads : 1);
                    for (std::size_t g = 0; g < st.seg.size(); ++g){write_segment(st, g, st.seg.offset[g], st.seg.offset[g + 1], m_slots[0], m_acc[0]);}
                    return;
                }
                while (m_parts.size() < sc.nparts){m_parts.emplace_back(); if (m_capacity != 0){m_parts.back().reallocate(m_capacity);}}
                dispatch_work_items<backend>(sc.units.size(), sc.workers, 0, [&](std::size_t u, std::size_t w)
                {
                    const auto &x = sc.units[u];
                    if (x.part == statement_costs::npos || (direct && x.lead)){write_segment(st, x.g, x.first, x.last, m_slots[w], m_acc[w]);}
                    else{sum_range(st, x.first, x.last, m_slots[w], m_parts[x.part]);}
                });
                // each split segment: its later parts added to the output a chunk at a time, or (with a factor or a block) all its parts summed and
                // written, on one thread when the additions are too few to repay more
                double adds = 0;
                for (const auto &x : sc.split){adds += double(st.out[st.seg.key[x[0]]].size()) * double(x[2] - 1);}
                const std::size_t nw = adds < serial_work ? 1 : sc.workers, nc = direct ? nw : 1;
                dispatch_work_items<backend>(sc.split.size() * nc, nw, 0, [&](std::size_t i, std::size_t w)
                {
                    const auto &x = sc.split[i / nc];
                    if constexpr (direct)
                    {
                        auto &&o = st.out[st.seg.key[x[0]]];
                        const std::size_t c = i % nc, lo = o.size() * c / nc, hi = o.size() * (c + 1) / nc;
                        for (std::size_t k = 1; k < x[2]; ++k){add_range(o, m_parts[x[1] + k], lo, hi);}
                    }
                    else
                    {
                        auto &acc = m_parts[x[1]];
                        for (std::size_t k = 1; k < x[2]; ++k){acc += m_parts[x[1] + k];}
                        finish_segment(st, x[0], acc, m_slots[w]);
                    }
                });
            }

            // out[r] (+)= instance r of a dense contraction for every r, each run of instances of one key on one slot
            template <typename Out, typename D>
            void run(dense_assignment<Out, D> &&st)
            {
                const std::size_t n = st.d.index().n;
                m_runs.clear();
                for (std::size_t r = 0; r < n; ++r){if (r == 0 || st.d.key(r) != st.d.key(r - 1)){m_runs.push_back(r);}}
                m_runs.push_back(n);
                const std::size_t nruns = m_runs.size() - 1;
                // the runs by their work, the largest first
                const bool weighed = m_costs != nullptr && m_costs->dense.size() == n;
                double total = 0, largest = 0;
                m_run_work.assign(nruns, 0.0);
                for (std::size_t g = 0; g < nruns && weighed; ++g){for (std::size_t r = m_runs[g]; r < m_runs[g + 1]; ++r){m_run_work[g] += m_costs->dense[r];} total += m_run_work[g]; largest = std::max(largest, m_run_work[g]);}
                m_order.resize(nruns);
                for (std::size_t g = 0; g < nruns; ++g){m_order[g] = g;}
                std::sort(m_order.begin(), m_order.end(), [&](std::size_t a, std::size_t b){ return m_run_work[a] != m_run_work[b] ? m_run_work[a] > m_run_work[b] : a < b; });
                const std::size_t nslots = weighed ? choose_workers(total, largest, nruns, m_nthreads) : std::min(m_nthreads, nruns);
                ensure_slots(nslots);
                auto run_of = [&](std::size_t q, std::size_t w){const std::size_t g = m_order[q]; for (std::size_t r = m_runs[g]; r < m_runs[g + 1]; ++r){dense_core<T, backend>::evaluate(st.d, r, m_dense[w], st.out[r], st.accumulate);}};
                if (nslots <= 1){for (std::size_t q = 0; q < nruns; ++q){run_of(q, 0);}}
                else{dispatch_work_items<backend>(nruns, nslots, 0, run_of);}
            }

            // Evaluate one by one the instances of a statement that the grouped gemm left out.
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
                for (std::size_t g : segments){write_segment(st, g, st.seg.offset[g], st.seg.offset[g + 1], m_slots[0], m_acc[0]);}
            }

            template <typename Out, typename D>
            void run_instances(dense_assignment<Out, D> &st, const std::vector<std::size_t> &rs, bool)
            {
                ensure_slots(1);
                for (std::size_t r : rs){dense_core<T, backend>::evaluate(st.d, r, m_dense[0], st.out[r], st.accumulate);}
            }

        private:
            // the instances [first, last) of segment g summed into its output, or into acc and then multiplied by the factor
            template <typename Out, typename A, typename F, typename Seg>
            static void write_segment(assignment_segmented<Out, A, F, Seg> &st, std::size_t g, std::size_t first, std::size_t last, slot_scratch<T, backend> &scratch, linalg::matrix<T, backend> &acc)
            {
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
                    for (std::size_t p = first; p < last; ++p){add_instance(st.s.a, p, scratch, o, p != first || st.accumulate);}
                }
                else
                {
                    sum_range(st, first, last, scratch, acc);
                    finish_segment(st, g, acc, scratch);
                }
            }

            // acc = the sum of the instances [first, last) (none: empty)
            template <typename Out, typename A, typename F, typename Seg>
            static void sum_range(assignment_segmented<Out, A, F, Seg> &st, std::size_t first, std::size_t last, slot_scratch<T, backend> &scratch, linalg::matrix<T, backend> &acc)
            {
                acc.resize(0, 0);
                for (std::size_t p = first; p < last; ++p)
                {
                    if (p != first){add_instance(st.s.a, p, scratch, acc, true); continue;}
                    scratch.reset();
                    st.s.a.eval(p, scratch, [&](auto &&e)
                    {
                        acc.resize(e.shape()[0], e.shape()[1]); acc.fill_zeros();
                        accumulate(acc, e);
                    });
                }
            }

            // o += instance p of a (add) or o = it, written straight into o where a can (on the cpu)
            template <typename A, typename O>
            static void add_instance(const A &a, std::size_t p, slot_scratch<T, backend> &scratch, O &o, bool add)
            {
                scratch.reset();
                if constexpr (writes_into_v<A> && std::is_same<backend, blas_backend>::value){if (a.into(p, scratch, o, T(1.0), add)){return;}}
                a.eval(p, scratch, [&](auto &&e)
                {
                    if (add){accumulate(o, e);}
                    else{o = e;}
                });
            }

            // elements [lo, hi) of o += x
            template <typename O>
            static void add_range(O &o, const linalg::matrix<T, backend> &x, std::size_t lo, std::size_t hi)
            {
                using dvt = typename device_type<T, backend>::type;
                ASSERT(x.size() == o.size(), "Failed to add the parts of a segment.  They do not have the size of its output.");
                if (hi <= lo){return;}
                dispatch<backend>([&](auto ops){ ops.axpy(hi - lo, dvt(T(1.0)), static_cast<const dvt *>(static_cast<const void *>(x.read())) + lo, 1, static_cast<dvt *>(static_cast<void *>(o.read_write())) + lo, 1); });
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
            std::vector<linalg::matrix<T, backend>> m_parts;   // the sums of the parts of split segments
            std::vector<std::size_t> m_runs, m_order;           // the first instance of each run of a dense contraction, and the runs by work
            std::vector<double> m_run_work;
            statement_costs *m_costs = nullptr;                  // the work of the statements being run (null: unknown)
            statement_costs m_uniform;                          // the split of a statement of unknown work, by instance count
            program_t<T, backend> m_transient;
            linalg::matrix<T, backend> m_arena;
            std::vector<linalg::matrix<T, backend>> m_copies;
        };

        // The recorded programs of statements of a few structures, replayed when a statement's structure recurs.
        template <typename T, typename backend>
        class plan
        {
        public:
            static constexpr std::size_t default_slots = 4;
            statement_costs costs;   // the work of the instances, set by the caller whenever the shapes change

            plan() = default;
            explicit plan(std::size_t nslots) : m_nslots(std::max<std::size_t>(nslots, 1)) {}
            plan(const plan &o) : m_nslots(o.m_nslots) {}
            plan &operator=(const plan &o) { m_nslots = o.m_nslots; m_slots.clear(); m_current = 0; m_bound = false; costs = statement_costs(); return *this; }

            // Select the program of the statements that b describes, recording one afresh if none matches.
            template <typename Binding>
            plan &bind(const Binding &b)
            {
                m_next.clear();
                b.binding(m_next);
                if (!m_bound || m_next != m_binding)
                {
                    m_binding.swap(m_next);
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
            // the binding of the last bind, and scratch
            bool m_bound = false;
            std::vector<std::size_t> m_binding, m_next, m_structure;
        };

        // Evaluate the statements in order, with no recorded program kept.
        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, Statements &&...statements)
        {
            ctx.run_all(static_cast<program_t<T, backend> *>(nullptr), 0, nullptr, std::forward<Statements>(statements)...);
        }

        // Evaluate the statements in order through plan p (see plan).
        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, plan<T, backend> &p, Statements &&...statements)
        {
            ctx.run_all(&p.program(), p.key(), &p.costs, std::forward<Statements>(statements)...);
        }
    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_CONTEXT_HPP_
