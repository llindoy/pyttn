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

#ifndef PYTTN_LINALG_ALGEBRA_OPEXPR_SCALAR_SUM_HPP_
#define PYTTN_LINALG_ALGEBRA_OPEXPR_SCALAR_SUM_HPP_

// The scalar x = s N + sum(r, c[r] * v[r]) (or s + sum(...)) of a coefficient family c, a value family v (value(r): a 1 x 1 matrix)
// and N = entry(m) (a 1 x 1 matrix), each matrix read on the host, through the host matrix | scratch(h) gives.

#include "symbols.hpp"

namespace linalg
{
    namespace opexpr
    {
        struct scalar_terms { std::size_t n; term_index<scalar_terms> index() const { return {this}; } };   // r < n

        template <typename M> struct entry_t { const M &m; };
        template <typename M> entry_t<M> entry(const M &m) { return {m}; }
        template <typename S, typename M> struct scaled_entry { S s; const M &m; };
        template <typename S, typename M> scaled_entry<S, M> operator*(const S &s, const entry_t<M> &e) { return {s, e.m}; }

        template <typename C, typename V> struct coeff_value { const C &c; const V &v; };
        template <typename C, typename V> coeff_value<C, V> operator*(const at_term<C, scalar_terms> &c, const at_term<V, scalar_terms> &v) { return {c.f, v.f}; }
        template <typename C, typename V> struct scalar_sum_t { std::size_t n; coeff_value<C, V> x; };
        template <typename C, typename V> scalar_sum_t<C, V> sum(const term_index<scalar_terms> &r, const coeff_value<C, V> &x) { return {r.space->n, x}; }

        template <typename H, typename X> struct scalar_rhs { H head; X sum; };
        template <typename H, typename C, typename V> scalar_rhs<H, scalar_sum_t<C, V>> operator+(const H &h, const scalar_sum_t<C, V> &x) { return {h, x}; }
        template <typename X> struct is_scalar_rhs : std::false_type {};
        template <typename H, typename X> struct is_scalar_rhs<scalar_rhs<H, X>> : std::true_type {};
        template <typename H, typename X> const scalar_rhs<H, X> &as_rhs(const scalar_rhs<H, X> &x) { return x; }

        template <typename Stmt>
        struct lowering<Stmt, std::enable_if_t<is_scalar_rhs<std::decay_t<decltype(expr_of(std::declval<const Stmt &>().rhs))>>::value>>
        {
            template <typename H, typename T> static T read(H &, const linalg::matrix<T, linalg::blas_backend> &m) { return m(0, 0); }
            template <typename H, typename M> static auto read(H &h, const M &m) { h = m; return h(0, 0); }
            template <typename H, typename S> static S head(H &, const S &s) { return s; }
            template <typename H, typename S, typename M> static S head(H &h, const scaled_entry<S, M> &e) { return e.s * read(h, e.m); }

            template <typename S>
            static void run(S &s)
            {
                const auto &e = expr_of(s.rhs);
                auto &h = scratch_of(s.rhs);
                std::decay_t<decltype(s.target.x)> x = head(h, e.head);
                for (std::size_t r = 0; r < e.sum.n; ++r){x += e.sum.x.c.coeff(r) * read(h, e.sum.x.v.value(r));}
                if constexpr (S::op == assign::set){s.target.x = x;}
                else if constexpr (S::op == assign::add){s.target.x += x;}
                else{s.target.x -= x;}
            }
        };
    } // namespace opexpr
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_OPEXPR_SCALAR_SUM_HPP_
