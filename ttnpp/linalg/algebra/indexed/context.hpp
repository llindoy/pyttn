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
#include <array>
#include <cstddef>
#include <memory>
#include <type_traits>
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

            template <typename... Statements>
            void run_all(Statements &&...statements)
            {
                if constexpr (lowers_to_grouped_gemm<backend>::value){if (m_program.run(statements...)){return;}}
                (run(std::move(statements)), ...);
            }

            // out = sum over r of a (conjugated if requested): serially with one slot, otherwise over contiguous blocks of
            // instances per slot, the slots' partial sums added in slot order (dispatch_reduce).
            template <typename Out, typename A>
            void run(assignment<Out, sum_over<A>> &&st)
            {
                Out &out = st.out;
                const sum_over<A> &s = st.expr;
                const std::size_t nslots = std::min(m_nthreads, s.I.n);
                while (m_slots.size() < std::max<std::size_t>(nslots, 1))
                {
                    m_slots.emplace_back(m_capacity);
                    m_acc.emplace_back();
                    if (m_capacity != 0){m_acc.back().reallocate(m_capacity);}
                }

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

        private:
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
            struct no_program {};
            std::conditional_t<lowers_to_grouped_gemm<backend>::value, gemm_program<T, backend>, no_program> m_program;
        };

        // Evaluate the statements in order.
        template <typename T, typename backend, typename... Statements>
        void evaluate(context<T, backend> &ctx, Statements &&...statements)
        {
            ctx.run_all(std::forward<Statements>(statements)...);
        }
    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_CONTEXT_HPP_
