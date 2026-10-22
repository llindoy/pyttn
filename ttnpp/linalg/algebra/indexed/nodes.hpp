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

#ifndef PYTTN_LINALG_ALGEBRA_INDEXED_NODES_HPP_
#define PYTTN_LINALG_ALGEBRA_INDEXED_NODES_HPP_

// Indexed expressions: a tensor expression written once for an instance r, then evaluated for every instance of an index.
// Each node knows its rank and evaluates itself for one instance by passing the equivalent linalg expression to a
// continuation, so that every temporary it builds lives until the expression has been used.

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>

#include <common/force_inline.hpp>

namespace linalg
{
    namespace indexed
    {
        // The instances r = 0, ..., n - 1 that an expression is evaluated over.
        struct index_set
        {
            std::size_t n;
        };

        struct node {};
        template <typename X>
        inline constexpr bool is_node = std::is_base_of_v<node, std::decay_t<X>>;

        // A node's operands are either cheap views (leaves, and transposes, conjugates and scalings of them) that are used in
        // place, or computed results that are written to a temporary of the evaluating slot first.  A node's depth is the
        // number of computed nodes on its longest path to a leaf.
        template <typename X>
        inline constexpr bool is_view = std::decay_t<X>::is_view;

        template <typename... I>
        constexpr std::array<int, sizeof...(I)> axes(I... i) { return {{static_cast<int>(i)...}}; }

        template <typename X>
        struct is_conjugated : std::false_type {};
        template <typename X, typename B, std::size_t R>
        struct is_conjugated<expression_templates::expression_tree<expression_templates::unary_expression<X, expression_templates::conjugation_op, B>, R, B>> : std::true_type {};

        // The number of elements an operand of a product refers to (used to size a conjugation workspace).
        template <typename X>
        std::size_t element_count(const X &x)
        {
            std::size_t n = 1;
            for (auto d : x.shape()){n *= d;}
            return n;
        }

        // ---------------------------------------------------------------- leaves

        // Element r of a family of tensors (a std::vector of them, for example).
        template <typename C>
        struct element : node
        {
            static constexpr bool is_view = true;
            static constexpr std::size_t depth = 0;
            static constexpr std::size_t rank = traits<typename C::value_type>::rank;
            const C &items;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &, K &&k) const { k(items[r]); }
        };

        template <typename C>
        struct family_of
        {
            const C &items;
            element<C> operator[](const index_set &) const { return {{}, items}; }
        };

        template <typename C>
        family_of<C> family(const index_set &, const C &items) { return {items}; }

        // The same tensor (or linalg expression) for every instance.
        template <typename X>
        struct constant : node
        {
            static constexpr bool is_view = true;
            static constexpr std::size_t depth = 0;
            static constexpr std::size_t rank = traits<X>::rank;
            X value;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t, S &, K &&k) const { k(value); }
        };

        template <typename X>
        auto as_node(X &&x)
        {
            if constexpr (is_node<X>){return std::forward<X>(x);}
            else{return constant<std::decay_t<X>>{{}, std::forward<X>(x)};}
        }

        // Coefficient r of a vector of scalars, optionally conjugated.
        template <typename V>
        struct coefficient
        {
            const V &values;
            bool conjugated = false;
            PYTTN_FORCE_INLINE auto operator()(std::size_t r) const { return conjugated ? linalg::conj(values[r]) : values[r]; }
        };

        template <typename V>
        struct coefficients_of
        {
            const V &values;
            coefficient<V> operator[](const index_set &) const { return {values}; }
        };

        template <typename V>
        coefficients_of<V> coefficients(const index_set &, const V &values) { return {values}; }

        template <typename V>
        coefficient<V> conj(coefficient<V> c) { c.conjugated = !c.conjugated; return c; }

        template <typename X>
        struct is_coefficient : std::false_type {};
        template <typename V>
        struct is_coefficient<coefficient<V>> : std::true_type {};

        // ---------------------------------------------------------------- unary nodes

        // trans(a), conj(a): the linalg transpose / conjugate of a's expression.
        template <typename A, bool conjugate>
        struct unary : node
        {
            static constexpr bool is_view = A::is_view;
            static constexpr std::size_t depth = A::depth;
            static constexpr std::size_t rank = A::rank;
            A a;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                a.eval(r, s, [&](auto &&x)
                {
                    if constexpr (conjugate){k(linalg::conj(x));}
                    else{k(linalg::trans(x));}
                });
            }
        };

        template <typename A, typename = std::enable_if_t<is_node<A>>>
        unary<std::decay_t<A>, false> trans(A &&a) { return {{}, std::forward<A>(a)}; }

        template <typename A, typename = std::enable_if_t<is_node<A>>>
        unary<std::decay_t<A>, true> conj(A &&a) { return {{}, std::forward<A>(a)}; }

        // c[r] * a
        template <typename V, typename A>
        struct scaled : node
        {
            static constexpr bool is_view = A::is_view;
            static constexpr std::size_t depth = A::depth;
            static constexpr std::size_t rank = A::rank;
            coefficient<V> c;
            A a;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const { a.eval(r, s, [&](auto &&x){ k(c(r) * x); }); }
        };

        template <typename V, typename A, typename = std::enable_if_t<is_node<A>>>
        scaled<V, std::decay_t<A>> operator*(const coefficient<V> &c, A &&a) { return {{}, c, std::forward<A>(a)}; }

        // as_vector(a): a computed column (n x 1) read as a vector of length n (a view onto the slot temporary holding a).
        template <typename A>
        struct vectorised : node
        {
            static constexpr bool is_view = true;
            static constexpr std::size_t depth = A::depth;
            static constexpr std::size_t rank = 1;
            A a;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                auto &t = s.materialise(a, r);
                k(t.reinterpret_shape(t.size()));
            }
        };

        template <typename A, typename = std::enable_if_t<is_node<A>>>
        vectorised<std::decay_t<A>> as_vector(A &&a) { return {{}, std::forward<A>(a)}; }

        // ---------------------------------------------------------------- products

        // a * b: a matrix-vector or matrix-matrix product.
        template <typename A, typename B>
        struct product : node
        {
            static constexpr bool is_view = false;
            static constexpr std::size_t depth = 1 + std::max(A::depth, B::depth);
            static constexpr std::size_t rank = A::rank + B::rank - 2;
            A a;
            B b;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                s.operand(a, r, [&](auto &&x)
                {
                    s.operand(b, r, [&](auto &&y)
                    {
                        // a conjugated right operand is conjugated into a workspace before the product
                        if constexpr (is_conjugated<std::decay_t<decltype(y)>>::value)
                        {
                            auto e = x * y;
                            k(s.bind_conjugate_workspace(e, element_count(y)));
                        }
                        else{k(x * y);}
                    });
                });
            }
        };

        template <typename A, typename B, typename = std::enable_if_t<(is_node<A> || is_node<B>) && !is_coefficient<std::decay_t<A>>::value>>
        auto operator*(A &&a, B &&b)
        {
            using An = decltype(as_node(std::forward<A>(a)));
            using Bn = decltype(as_node(std::forward<B>(b)));
            return product<An, Bn>{{}, as_node(std::forward<A>(a)), as_node(std::forward<B>(b))};
        }

        // tensordot(a, b, ia, ib): contraction of index ia[i] of a with index ib[i] of b.
        template <typename A, typename B, std::size_t D>
        struct contraction : node
        {
            static constexpr bool is_view = false;
            static constexpr std::size_t depth = 1 + std::max(A::depth, B::depth);
            static constexpr std::size_t rank = A::rank + B::rank - 2 * D;
            A a;
            B b;
            std::array<int, D> ia, ib;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                s.operand(a, r, [&](auto &&x)
                {
                    s.operand(b, r, [&](auto &&y){ k(s.bind_workspace(linalg::tensordot(x, y, ia, ib))); });
                });
            }
        };

        template <typename A, typename B, std::size_t D, typename = std::enable_if_t<is_node<A> || is_node<B>>>
        auto tensordot(A &&a, B &&b, const std::array<int, D> &ia, const std::array<int, D> &ib)
        {
            using An = decltype(as_node(std::forward<A>(a)));
            using Bn = decltype(as_node(std::forward<B>(b)));
            return contraction<An, Bn, D>{{}, as_node(std::forward<A>(a)), as_node(std::forward<B>(b)), ia, ib};
        }

        // mode_product(a, m, mode): linalg::contract_mode of tensor a with the matrix m (a computed column is used as n x 1).
        template <typename A, typename M>
        struct mode_contraction : node
        {
            static constexpr bool is_view = false;
            static constexpr std::size_t depth = 1 + std::max(A::depth, M::depth);
            static constexpr std::size_t rank = A::rank;
            A a;
            M m;
            std::size_t mode;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                s.operand(a, r, [&](auto &&x)
                {
                    if constexpr (M::is_view){m.eval(r, s, [&](auto &&y){ k(linalg::contract_mode(x, y, mode)); });}
                    else{k(linalg::contract_mode(x, s.materialise(m, r), mode));}
                });
            }
        };

        template <typename A, typename M, typename = std::enable_if_t<is_node<A> || is_node<M>>>
        auto mode_product(A &&a, M &&m, std::size_t mode)
        {
            using An = decltype(as_node(std::forward<A>(a)));
            using Mn = decltype(as_node(std::forward<M>(m)));
            return mode_contraction<An, Mn>{{}, as_node(std::forward<A>(a)), as_node(std::forward<M>(m)), mode};
        }

        // ---------------------------------------------------------------- reductions and statements

        // sum(r, a): the sum of a over every instance of r.
        template <typename A>
        struct sum_over
        {
            index_set I;
            A a;
            bool conjugate_result = false;
        };

        template <typename A, typename = std::enable_if_t<is_node<A>>>
        sum_over<std::decay_t<A>> sum(const index_set &I, A &&a) { return {I, std::forward<A>(a)}; }

        template <typename A>
        sum_over<A> conj(sum_over<A> s) { s.conjugate_result = !s.conjugate_result; return s; }

        // into(out) = sum(...): a statement writing a reduction into out.
        template <typename Out, typename Expr>
        struct assignment
        {
            Out &out;
            Expr expr;
        };

        template <typename Out>
        struct target
        {
            Out &out;
            template <typename A>
            assignment<Out, sum_over<A>> operator=(sum_over<A> s) const { return {out, std::move(s)}; }
        };

        template <typename Out>
        target<Out> into(Out &out) { return {out}; }

    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_NODES_HPP_
