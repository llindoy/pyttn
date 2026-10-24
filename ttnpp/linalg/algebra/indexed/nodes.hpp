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
#include <vector>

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
        // place, or computed results that are written to a temporary of the evaluating slot first.
        template <typename X>
        inline constexpr bool is_view = std::decay_t<X>::is_view;

        template <typename... I>
        constexpr std::array<int, sizeof...(I)> axes(I... i) { return {{static_cast<int>(i)...}}; }

        template <typename X>
        struct is_conjugated : std::false_type {};
        template <typename X, typename B, std::size_t R>
        struct is_conjugated<expression_templates::expression_tree<expression_templates::unary_expression<X, expression_templates::conjugation_op, B>, R, B>> : std::true_type {};

        // linalg::trans(m) or linalg::adjoint(m) of a matrix m
        template <typename X>
        struct is_transposed : std::false_type {};
        template <typename M, bool conjugate>
        struct is_transposed<expression_templates::transpose_expression<M, conjugate, void>> : std::true_type { static constexpr bool conjugated = conjugate; };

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

        // The same tensor (or linalg expression) for every instance: a reference to an lvalue, a copy of a temporary view.
        template <typename X>
        struct constant : node
        {
            static constexpr bool is_view = true;
            static constexpr std::size_t rank = traits<std::decay_t<X>>::rank;
            X value;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t, S &, K &&k) const { k(value); }
        };

        template <typename X>
        auto as_node(X &&x)
        {
            if constexpr (is_node<X>){return std::forward<X>(x);}
            else{return constant<X>{{}, std::forward<X>(x)};}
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

        template <typename A, typename = std::enable_if_t<is_node<A>>>
        auto adjoint(A &&a) { return trans(conj(std::forward<A>(a))); }

        // c[r] * a
        template <typename V, typename A>
        struct scaled : node
        {
            static constexpr bool is_view = A::is_view;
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

        // A matrix per instance that may be absent, standing for the identity, optionally transposed.
        struct identity_matrix {};

        template <typename M>
        struct optional_element : node
        {
            static constexpr bool is_view = true;
            static constexpr std::size_t rank = 2;
            const std::vector<const M *> &items;
            bool transposed;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &, K &&k) const
            {
                if (items[r] == nullptr){k(identity_matrix{});}
                else if (transposed){k(linalg::trans(*items[r]));}
                else{k(*items[r]);}
            }
        };

        template <typename M>
        struct optional_family_of
        {
            const std::vector<const M *> &items;
            bool transposed;
            optional_element<M> operator[](const index_set &) const { return {{}, items, transposed}; }
        };

        template <typename M>
        optional_family_of<M> optional_family(const index_set &, const std::vector<const M *> &items, bool transposed = false) { return {items, transposed}; }

        // The type of the general operators of a mode chain that has none.  A general operator is one the chain can only apply
        // through its apply(in, out), on a whole matrix (a site operator, say), in place of a matrix step.
        struct no_operator {};

        // One step of a mode chain: an operator applied to the middle index of the tensor read as (npre, d_in, npost), giving
        // (npre, d_out, npost).  The operator is the d_out x d_in matrix op, the diagonal matrix diag (d_in = d_out), or else the
        // general operator g (with npre = 1).
        template <typename M, typename G = no_operator, typename D = no_operator>
        struct mode_step
        {
            const M *op;
            const G *g;
            std::size_t npre, d_in, d_out, npost;
            const D *diag = nullptr;
        };

        // The chains of steps of the instances: chain r is the steps [begin[r], begin[r + 1]).
        template <typename M, typename G = no_operator, typename D = no_operator>
        struct mode_chains
        {
            std::vector<mode_step<M, G, D>> steps;
            std::vector<std::size_t> begin{0};

            void clear() { steps.clear(); begin.assign(1, 0); }
            // a square matrix step, a rectangular one, a general one
            void add(const M &op, std::size_t npre, std::size_t d, std::size_t npost) { steps.push_back({&op, nullptr, npre, d, d, npost}); }
            void add(const M &op, std::size_t npre, std::size_t d_in, std::size_t d_out, std::size_t npost) { steps.push_back({&op, nullptr, npre, d_in, d_out, npost}); }
            void add_general(const G &g, std::size_t d_in, std::size_t d_out, std::size_t npost) { steps.push_back({nullptr, &g, 1, d_in, d_out, npost}); }
            void add_diagonal(const D &diag, std::size_t npre, std::size_t d, std::size_t npost) { steps.push_back({nullptr, nullptr, npre, d, d, npost, &diag}); }
            void close() { begin.push_back(steps.size()); }
            std::size_t size() const { return begin.size() - 1; }
            // the kind and shape of every step, chain by chain (what a recorded program depends on, the operators aside)
            void structure(std::vector<std::size_t> &out) const
            {
                out.insert(out.end(), begin.begin(), begin.end());
                for (const auto &st : steps){out.insert(out.end(), {std::size_t(st.op != nullptr ? 0 : st.diag != nullptr ? 1 : 2), st.npre, st.d_in, st.d_out, st.npost});}
            }
        };

        // mode_chain(x, K): instance r applies the steps of chain r of K to the matrix x in turn, each a linalg::contract_mode
        // (x itself when the chain is empty).  The steps act on the modes before its last, whose dimension the result keeps.  The
        // result is handed out from the slot's temporaries, so the node is used in place like a view.
        template <typename X, typename M, typename G, typename D>
        struct chained : node
        {
            static constexpr bool is_view = true;
            static constexpr std::size_t rank = 2;
            X x;
            const mode_chains<M, G, D> &chains;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                x.eval(r, s, [&](auto &&a)
                {
                    const std::size_t first = chains.begin[r], last = chains.begin[r + 1], cols = a.shape(1);
                    if (first == last){k(a); return;}
                    typename S::matrix_type *src = nullptr;
                    for (std::size_t i = first; i < last; ++i)
                    {
                        const mode_step<M, G, D> &st = chains.steps[i];
                        auto &dst = s.temporary(st.npre * st.d_out * st.npost / cols, cols);
                        auto out = dst.reinterpret_shape(st.npre, st.d_out, st.npost);
                        if (src == nullptr){apply(st, a, out);}
                        else{apply(st, *src, out);}
                        src = &dst;
                    }
                    k(*src);
                });
            }

            template <typename In, typename Out>
            static void apply(const mode_step<M, G, D> &st, const In &in, Out &out)
            {
                // a step on the last mode is one product rather than one per leading slice
                if (st.op != nullptr && st.npost == 1){auto o = out.reinterpret_shape(st.npre, st.d_out); o = in.reinterpret_shape(st.npre, st.d_in) * linalg::trans(*st.op);}
                else if (st.op != nullptr){out = linalg::contract_mode(*st.op, in.reinterpret_shape(st.npre, st.d_in, st.npost));}
                else if constexpr (!std::is_same<D, no_operator>::value)
                {
                    if (st.diag != nullptr)
                    {
                        const auto x = in.reinterpret_shape(st.npre, st.d_in, st.npost);
                        for (std::size_t e = 0; e < st.npre; ++e){out[e] = (*st.diag) * x[e];}
                        return;
                    }
                    apply_general(st, in, out);
                }
                else{apply_general(st, in, out);}
            }

            template <typename In, typename Out>
            static void apply_general(const mode_step<M, G, D> &st, const In &in, Out &out)
            {
                if constexpr (!std::is_same<G, no_operator>::value)
                {
                    auto o = out.reinterpret_shape(st.d_out, st.npost);
                    st.g->apply(in.reinterpret_shape(st.d_in, st.npost), o);
                }
            }
        };

        template <typename X, typename M, typename G, typename D>
        auto mode_chain(X &&x, const mode_chains<M, G, D> &chains)
        {
            using Xn = decltype(as_node(std::forward<X>(x)));
            return chained<Xn, M, G, D>{{}, as_node(std::forward<X>(x)), chains};
        }

        // reshape(a, shapes): instance r of the matrix view a (a mode chain, say) read as the rank 3 tensor of shape shapes[r].
        template <typename A>
        struct reshaped : node
        {
            static_assert(A::is_view, "Only a view can be reshaped in place.");
            static constexpr bool is_view = true;
            static constexpr std::size_t rank = 3;
            A a;
            const std::vector<std::array<std::size_t, 3>> &shapes;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                a.eval(r, s, [&](auto &&x){ const auto &d = shapes[r]; k(x.reinterpret_shape(d[0], d[1], d[2])); });
            }
        };

        template <typename A, typename = std::enable_if_t<is_node<A>>>
        reshaped<std::decay_t<A>> reshape(A &&a, const std::vector<std::array<std::size_t, 3>> &shapes) { return {{}, std::forward<A>(a), shapes}; }

        // ---------------------------------------------------------------- products

        // a * b: a matrix-vector or matrix-matrix product.
        template <typename A, typename B>
        struct product : node
        {
            static constexpr bool is_view = false;
            static constexpr std::size_t rank = A::rank + B::rank - 2;
            A a;
            B b;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                s.operand(a, r, [&](auto &&x){ s.operand(b, r, [&](auto &&y){ multiply(s, x, y, k); }); });
            }

            // (overloads rather than if constexpr in the lambda above, which nvcc instantiates in full)
            template <typename S, typename X, typename K>
            static void multiply(S &, X &&x, const identity_matrix &, K &&k) { k(x); }

            // a conjugated right operand is conjugated into a workspace before the product
            template <typename S, typename X, typename Y, typename K, typename = std::enable_if_t<!std::is_same<std::decay_t<Y>, identity_matrix>::value>>
            static void multiply(S &s, X &&x, Y &&y, K &&k)
            {
                if constexpr (is_conjugated<std::decay_t<Y>>::value)
                {
                    auto e = x * y;
                    k(s.bind_conjugate_workspace(e, element_count(y)));
                }
                else{k(x * y);}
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

        // dot(a, b): the sum of the products of the elements of a and b, as a vector of length one.
        template <typename A, typename B>
        struct inner_product : node
        {
            static constexpr bool is_view = false;
            static constexpr std::size_t rank = 1;
            A a;
            B b;

            template <typename S, typename K>
            PYTTN_FORCE_INLINE void eval(std::size_t r, S &s, K &&k) const
            {
                // x as the 1 x n row of its elements; the reshaped views are made in the call to k, which they must outlive
                s.operand(a, r, [&](auto &&x)
                {
                    s.operand(b, r, [&](auto &&y)
                    {
                        if (element_count(y) == 0){auto &z = s.zeros(1); k(z.reinterpret_shape(1));}
                        else if constexpr (is_conjugated<std::decay_t<decltype(x)>>::value)
                        {
                            const auto &v = x.expression().obj();
                            k(linalg::conj(v.reinterpret_shape(1, element_count(v))) * y.reinterpret_shape(element_count(y)));
                        }
                        else{k(x.reinterpret_shape(1, element_count(x)) * y.reinterpret_shape(element_count(y)));}
                    });
                });
            }
        };

        template <typename A, typename B, typename = std::enable_if_t<is_node<A> || is_node<B>>>
        auto dot(A &&a, B &&b)
        {
            using An = decltype(as_node(std::forward<A>(a)));
            using Bn = decltype(as_node(std::forward<B>(b)));
            return inner_product<An, Bn>{{}, as_node(std::forward<A>(a)), as_node(std::forward<B>(b))};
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

        // into(out)[r] = a (or -= a): a statement writing instance r of a into out[r], for every instance.
        template <typename Out, typename A>
        struct assignment_each
        {
            Out &out;
            index_set I;
            A a;
            bool subtract;
        };

        template <typename Out>
        struct target_each
        {
            Out &out;
            index_set I;
            template <typename A, typename = std::enable_if_t<is_node<A>>>
            assignment_each<Out, std::decay_t<A>> operator=(A &&a) const { return {out, I, std::forward<A>(a), false}; }
            template <typename A, typename = std::enable_if_t<is_node<A>>>
            assignment_each<Out, std::decay_t<A>> operator-=(A &&a) const { return {out, I, std::forward<A>(a), true}; }
        };

        // Instances grouped into contiguous segments: segment g is the instances [offset[g], offset[g + 1]) and writes out[key[g]].
        struct segments
        {
            index_set I;
            const std::vector<std::size_t> &offset;
            const std::vector<std::size_t> &key;
            std::size_t size() const { return key.size(); }
        };

        // sum(r, a) * f: a sum times a factor common to its instances.
        struct no_factor {};

        template <typename A, typename F>
        struct sum_times
        {
            sum_over<A> s;
            F f;
        };

        template <typename A, typename F>
        auto operator*(sum_over<A> s, F &&f)
        {
            using Fn = decltype(as_node(std::forward<F>(f)));
            return sum_times<A, Fn>{std::move(s), as_node(std::forward<F>(f))};
        }

        // into(out)[seg] = sum(r, a) (* f): out[key[g]] is the sum of a over the instances of segment g (times f), for every g;
        // with += it is added to out[key[g]].
        template <typename Out, typename A, typename F>
        struct assignment_segmented
        {
            Out &out;
            segments seg;
            sum_over<A> s;
            F f;
            bool accumulate;
        };

        template <typename Out>
        struct target_segmented
        {
            Out &out;
            segments seg;
            template <typename A>
            assignment_segmented<Out, A, no_factor> operator=(sum_over<A> s) const { return {out, seg, std::move(s), {}, false}; }
            template <typename A, typename F>
            assignment_segmented<Out, A, F> operator=(sum_times<A, F> s) const { return {out, seg, std::move(s.s), std::move(s.f), false}; }
            template <typename A>
            assignment_segmented<Out, A, no_factor> operator+=(sum_over<A> s) const { return {out, seg, std::move(s), {}, true}; }
            template <typename A, typename F>
            assignment_segmented<Out, A, F> operator+=(sum_times<A, F> s) const { return {out, seg, std::move(s.s), std::move(s.f), true}; }
        };

        template <typename Out>
        struct target
        {
            Out &out;
            template <typename A>
            assignment<Out, sum_over<A>> operator=(sum_over<A> s) const { return {out, std::move(s)}; }
            target_each<Out> operator[](const index_set &I) const { return {out, I}; }
            target_segmented<Out> operator[](const segments &seg) const { return {out, seg}; }
        };

        template <typename Out>
        target<Out> into(Out &out) { return {out}; }

    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_NODES_HPP_
