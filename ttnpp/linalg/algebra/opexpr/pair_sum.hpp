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

#ifndef PYTTN_LINALG_ALGEBRA_OPEXPR_PAIR_SUM_HPP_
#define PYTTN_LINALG_ALGEBRA_OPEXPR_PAIR_SUM_HPP_

// The two site matrix M = sum_r c_r X_r (x) Y_r and the projection onto the complement of a ket, each statement lowered to its
// fixed indexed program.

#include "symbols.hpp"
#include "../indexed/indexed.hpp"

namespace linalg
{
    namespace opexpr
    {
        // M = sum_{r<n} c_r X_r (x) Y_r, X_r a matrix whose columns contract the middle leg of the rank 3 Y_r: the matrix of the rows of
        // X_r by legs 0 and 2 of Y_r.  K says how it enters a product: M, dag(M), trans(M) or conj(M).
        enum class pair_op { none, dag, trans, conj };
        template <pair_op K, typename C, typename X, typename Y> struct pair_sum_t { const C &c; const X &x; const Y &y; std::size_t n; };
        template <typename C, typename X, typename Y> pair_sum_t<pair_op::none, C, X, Y> pair_sum(const C &c, const X &x, const Y &y, std::size_t n) { return {c, x, y, n}; }
        template <typename C, typename X, typename Y> pair_sum_t<pair_op::dag, C, X, Y> dag(const pair_sum_t<pair_op::none, C, X, Y> &m) { return {m.c, m.x, m.y, m.n}; }
        template <typename C, typename X, typename Y> pair_sum_t<pair_op::trans, C, X, Y> trans(const pair_sum_t<pair_op::none, C, X, Y> &m) { return {m.c, m.x, m.y, m.n}; }
        template <typename C, typename X, typename Y> pair_sum_t<pair_op::conj, C, X, Y> conj(const pair_sum_t<pair_op::none, C, X, Y> &m) { return {m.c, m.x, m.y, m.n}; }

        // M v, v a vector or a nested product (held by value)
        template <typename M, typename V> struct pair_apply { M m; V v; };
        template <typename V> struct held { using type = const V &; };
        template <typename M, typename V> struct held<pair_apply<M, V>> { using type = pair_apply<M, V>; };
        template <pair_op K, typename C, typename X, typename Y, typename V>
        pair_apply<pair_sum_t<K, C, X, Y>, typename held<V>::type> operator*(const pair_sum_t<K, C, X, Y> &m, const V &v) { return {m, v}; }

        // (|X_r|_F^2, |Y_r|_F^2): the squared norms of the factors of each term, rows 0 and 1 of the target
        template <typename C, typename X, typename Y> struct factor_norm2_t { pair_sum_t<pair_op::none, C, X, Y> m; };
        template <typename C, typename X, typename Y> factor_norm2_t<C, X, Y> factor_norm2(const pair_sum_t<pair_op::none, C, X, Y> &m) { return {m}; }

        // perp(a) R: 1 - a a^dagger applied to each of the first n items of R (items(R, n)), a a matrix or a rank 3 tensor open at its
        // middle leg
        template <typename X> struct items_t { X &x; std::size_t n; };
        template <typename X> items_t<X> items(X &x, std::size_t n) { return {x, n}; }
        template <typename A> struct perp_t { const A &a; };
        template <typename A> perp_t<A> perp(const A &a) { return {a}; }
        template <typename A, typename X> struct perp_apply { const A &a; items_t<X> r; };
        template <typename A, typename X> perp_apply<A, X> operator*(const perp_t<A> &p, const items_t<X> &r) { return {p.a, r}; }

        template <typename X> struct is_pair_expr : std::false_type {};
        template <pair_op K, typename C, typename X, typename Y> struct is_pair_expr<pair_sum_t<K, C, X, Y>> : std::true_type {};
        template <typename M, typename V> struct is_pair_expr<pair_apply<M, V>> : std::true_type {};
        template <typename C, typename X, typename Y> struct is_pair_expr<factor_norm2_t<C, X, Y>> : std::true_type {};
        template <typename A, typename X> struct is_pair_expr<perp_apply<A, X>> : std::true_type {};
        template <typename X, typename = std::enable_if_t<is_pair_expr<X>::value>> const X &as_rhs(const X &x) { return x; }

        namespace pair_lowering
        {
            namespace ix = linalg::indexed;
            template <typename X> struct unsupported : std::false_type {};

            template <typename S, typename E>
            void lower(S &, const E &) { static_assert(unsupported<E>::value, "Unsupported two site statement: write into(res) = dag(M) * (M * v) or conj(M) * (trans(M) * v) | scratch(t1) | with(ctx), into(H) = M | scratch(temp), into(N) = factor_norm2(M) | with(ctx) or into(R) = perp(a) * R | with(ctx)."); }

            // res = M^dagger (M v), t1 = M v in the scratch: M^dagger M v accumulated as its conjugate M^T conj(t1)
            template <typename S, typename C, typename X, typename Y, typename V>
            void lower(S &s, const pair_apply<pair_sum_t<pair_op::dag, C, X, Y>, pair_apply<pair_sum_t<pair_op::none, C, X, Y>, V>> &e)
            {
                static_assert(S::op == assign::set, "A two site matvec assigns.");
                const auto &M = e.m; const auto &v = e.v.v; auto &res = s.target.x; auto &m_t1 = scratch_of(s.rhs);
                ASSERT(&e.v.m.x == &M.x && &e.v.m.y == &M.y, "dag(M) * (M * v) applies the same M twice.");
                if (M.y.size() == 0 || M.n == 0){res = typename C::value_type(0.0) * v; return;}
                const ix::index_set r{M.n};
                const auto O1 = ix::family(r, M.x); const auto O2 = ix::family(r, M.y); const auto c = ix::coefficients(r, M.c);
                const std::size_t d0 = M.y[0].shape(0), d2 = M.y[0].shape(2);
                m_t1.resize(M.x[0].shape(0), 1);
                auto t1 = m_t1.reinterpret_shape(m_t1.size());
                auto Vt = v.reinterpret_shape(d0, 1, d2);
                auto R = res.reinterpret_shape(d0, 1, d2);
                ix::evaluate(context_of(s.ctx), ix::into(t1) = ix::sum(r, c[r] * O1[r] * ix::as_vector(ix::tensordot(O2[r], Vt, ix::axes(0, 2), ix::axes(0, 2)))),
                             ix::into(R) = ix::conj(ix::sum(r, ix::mode_product(O2[r], c[r] * (ix::trans(O1[r]) * linalg::conj(t1)), 0))));
            }

            // res = conj(M) (M^T v), t1 = M^T v in the scratch: conj(M M^dagger) v
            template <typename S, typename C, typename X, typename Y, typename V>
            void lower(S &s, const pair_apply<pair_sum_t<pair_op::conj, C, X, Y>, pair_apply<pair_sum_t<pair_op::trans, C, X, Y>, V>> &e)
            {
                static_assert(S::op == assign::set, "A two site matvec assigns.");
                const auto &M = e.m; const auto &v = e.v.v; auto &res = s.target.x; auto &m_t1 = scratch_of(s.rhs);
                ASSERT(&e.v.m.x == &M.x && &e.v.m.y == &M.y, "conj(M) * (trans(M) * v) applies the same M twice.");
                if (M.y.size() == 0 || M.n == 0){res = typename C::value_type(0.0) * v; return;}
                const ix::index_set r{M.n};
                const auto O1 = ix::family(r, M.x); const auto O2 = ix::family(r, M.y); const auto c = ix::coefficients(r, M.c);
                const std::size_t d0 = M.y[0].shape(0), d2 = M.y[0].shape(2);
                m_t1.resize(d0 * d2, 1);
                auto t1 = m_t1.reinterpret_shape(d0, 1, d2);
                ix::evaluate(context_of(s.ctx), ix::into(t1) = ix::sum(r, ix::mode_product(O2[r], c[r] * ix::trans(O1[r]) * v, 0)),
                             ix::into(res) = ix::sum(r, ix::conj(c[r]) * (ix::conj(O1[r]) * ix::as_vector(ix::tensordot(ix::conj(O2[r]), t1, ix::axes(0, 2), ix::axes(0, 2))))));
            }

            // H = M densely, as (rows of X) x (legs 0, 2 of Y), accumulated as (leg 0 of Y, rows of X, leg 2 of Y) in the scratch
            template <typename S, typename C, typename X, typename Y>
            void lower(S &s, const pair_sum_t<pair_op::none, C, X, Y> &M)
            {
                static_assert(S::op == assign::set, "A dense two site matrix assigns.");
                auto &res = s.target.x; auto &temp = scratch_of(s.rhs);
                if (M.n == 0){CALL_AND_HANDLE(res.fill_zeros(), "Failed to fill the two site energy object with zeros."); return;}
                CALL_AND_HANDLE(temp.fill_zeros(), "Failed to fill the two site energy object with zeros.");
                auto ttens = temp.reinterpret_shape(M.y[0].size(0), M.x[0].size(0), M.y[0].size(2));
                auto rtens = res.reinterpret_shape(M.x[0].size(0), M.y[0].size(0), M.y[0].size(2));
                for (std::size_t r = 0; r < M.n; ++r){CALL_AND_HANDLE(ttens += contract_mode(M.c[r] * M.x[r], M.y[r]), "Failed to contract element into res.");}
                rtens = linalg::transpose(ttens, {1, 0, 2});
            }

            template <typename S, typename C, typename X, typename Y>
            void lower(S &s, const factor_norm2_t<C, X, Y> &e)
            {
                static_assert(S::op == assign::set, "The factor norms assign.");
                auto N1 = s.target.x[0];
                auto N2 = s.target.x[1];
                const ix::index_set r{e.m.n};
                const auto O1 = ix::family(r, e.m.x); const auto O2 = ix::family(r, e.m.y);
                ix::evaluate(context_of(s.ctx), ix::into(N1)[r] = ix::dot(ix::conj(O1[r]), O1[r]), ix::into(N2)[r] = ix::dot(ix::conj(O2[r]), O2[r]));
            }

            // R_r -= a (a^dagger R_r), or with a rank 3 a, R_r -= a x_1 (A^dagger R_r) over legs 0 and 2
            template <typename S, typename A, typename X>
            void lower(S &s, const perp_apply<A, X> &e)
            {
                static_assert(S::op == assign::set, "A projection assigns: into(R) = perp(a) * R.");
                ASSERT(&s.target.x.x == &e.r.x && s.target.x.n == e.r.n, "A projection is in place: into(R) = perp(a) * R.");
                const ix::index_set r{e.r.n};
                const auto R = ix::family(r, e.r.x);
                if constexpr (linalg::traits<A>::rank == 2){ix::evaluate(context_of(s.ctx), ix::into(e.r.x)[r] -= e.a * (linalg::adjoint(e.a) * R[r]));}
                else{ix::evaluate(context_of(s.ctx), ix::into(e.r.x)[r] -= ix::mode_product(ix::tensordot(R[r], linalg::conj(e.a), ix::axes(0, 2), ix::axes(0, 2)), e.a, 1));}
            }
        } // namespace pair_lowering

        template <typename Stmt>
        struct lowering<Stmt, std::enable_if_t<is_pair_expr<std::decay_t<decltype(expr_of(std::declval<const Stmt &>().rhs))>>::value>>
        {
            template <typename S> static void run(S &s) { CALL_AND_RETHROW(pair_lowering::lower(s, expr_of(s.rhs))); }
        };
    } // namespace opexpr
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_OPEXPR_PAIR_SUM_HPP_
