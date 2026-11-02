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

#ifndef PYTTN_LINALG_ALGEBRA_OPEXPR_SYMBOLS_HPP_
#define PYTTN_LINALG_ALGEBRA_OPEXPR_SYMBOLS_HPP_

// The maths symbols of contraction statements, run by their assignment through a lowering chosen at compile time.

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <vector>

#include "terms.hpp"

namespace linalg
{
    namespace opexpr
    {
        // ---------------------------------------------------------------- indices
        // The block pairs of a dense statement: one pair, known at compile time.
        struct unit_pair
        {
            static constexpr std::size_t size() { return 1; }
            static constexpr std::size_t bra(std::size_t) { return 0; }
            static constexpr std::size_t ket(std::size_t) { return 0; }
        };

        // The block pairs of a statement over several blocks (the set pairs of a multiset node, say).
        struct pair_list
        {
            std::vector<std::array<std::size_t, 2>> items;   // pair p: its bra and ket block
            std::size_t size() const { return items.size(); }
            std::size_t bra(std::size_t p) const { return items[p][0]; }
            std::size_t ket(std::size_t p) const { return items[p][1]; }
        };

        template <typename I, std::size_t S> struct side { const I *space; };   // a (S = 0, the bra) or b (S = 1, the ket) of the pairs of I
        template <typename I> struct output_index { const I *space; };          // t
        template <typename I> struct term_range { const I *space; };            // r[t]
        template <typename I>
        struct term_index                                                       // r
        {
            const I *space;
            term_range<I> operator[](const output_index<I> &) const { return {space}; }
        };

        // The pairs, the outputs t of each pair and the terms r of each output, both numbered across the whole statement.
        template <typename Pairs = unit_pair>
        struct index_space
        {
            Pairs pairs;
            std::vector<std::size_t> outputs{0, 0};   // pair p: the outputs [outputs[p], outputs[p + 1])
            std::vector<std::size_t> terms{0};        // output o: the terms [terms[o], terms[o + 1])

            std::size_t npairs() const { return pairs.size(); }
            std::size_t bra(std::size_t p) const { return pairs.bra(p); }
            std::size_t ket(std::size_t p) const { return pairs.ket(p); }
            std::array<std::size_t, 2> outputs_of(std::size_t p) const { return {{outputs[p], outputs[p + 1]}}; }
            std::array<std::size_t, 2> terms_of(std::size_t o) const { return {{terms[o], terms[o + 1]}}; }
            auto index() const { return std::make_tuple(side<index_space, 0>{this}, side<index_space, 1>{this}, output_index<index_space>{this}, term_index<index_space>{this}); }
        };

        // ---------------------------------------------------------------- families
        // The factor of a term on one leg: a matrix, a diagonal, a general operator, or none (the identity).
        template <typename T, typename backend, typename G = indexed::no_operator>
        struct leg_factor
        {
            using general_type = G;
            const linalg::matrix<T, backend> *m = nullptr;
            const linalg::diagonal_matrix<T, backend> *d = nullptr;
            const G *g = nullptr;
            factor kind() const { return m != nullptr ? factor::matrix : d != nullptr ? factor::diagonal : g != nullptr ? factor::general : factor::none; }
        };

        template <typename F, typename I> struct at_term { const F &f; const I *space; };              // c[r], h[r]
        template <typename F, typename I, std::size_t S> struct block { const F &f; const I *space; };  // B[a], A[b]
        template <typename F, typename I, bool conjugate> struct bra { const F &f; const I *space; };   // dag(B[a]), trans(B[a])

        // The base of a family, giving it element access: c[r], h[r] (a coefficient or a leg family) and A[b], B[a] (a block family).
        // A coefficient family has coeff(r); a leg family nlegs(), factor(r, j) (a leg_factor) and, for tucker, stack(d, j, k) (null:
        // the identity); a block family block(i) (a tensor with storage()) and legs(i); a core family size(), pair(d), core(d),
        // dims(d) and output(d, w) (npos: none).  A specialised lowering may also ask a family for key(k) and bind(x).
        template <typename F>
        struct family
        {
            template <typename I> at_term<F, I> operator[](const term_index<I> &r) const { return {self(), r.space}; }
            template <typename I, std::size_t S> block<F, I, S> operator[](const side<I, S> &s) const { return {self(), s.space}; }
            const F &self() const { return static_cast<const F &>(*this); }
        };

        template <typename F, typename I> bra<F, I, true> dag(const block<F, I, 0> &x) { return {x.f, x.space}; }
        template <typename F, typename I> bra<F, I, false> trans(const block<F, I, 0> &x) { return {x.f, x.space}; }

        template <typename... F> struct kron_t { std::tuple<const F *...> legs; };
        template <typename W, typename... F> struct tucker_t { const W &core; std::tuple<const F *...> legs; };

        template <typename I, typename... F> kron_t<F...> kron(const at_term<F, I> &...h) { return {std::make_tuple(&h.f...)}; }
        template <typename W, typename... F> tucker_t<W, F...> tucker(const W &core, const F &...h) { return {core, std::make_tuple(&h...)}; }
        template <typename X> struct is_tucker : std::false_type {};
        template <typename W, typename... F> struct is_tucker<tucker_t<W, F...>> : std::true_type {};

        // ---------------------------------------------------------------- terms
        // A product c * bra * op * ket, each part optional (none) but the ket.
        struct none {};
        template <typename C, typename B, typename O, typename K> struct term { C c; B bra; O op; K ket; };

        template <typename X> struct is_term : std::false_type {};
        template <typename C, typename B, typename O, typename K> struct is_term<term<C, B, O, K>> : std::true_type {};

        template <typename F, typename I> term<at_term<F, I>, none, none, none> as_term(const at_term<F, I> &c) { return {c, {}, {}, {}}; }
        template <typename F, typename I, bool C> term<none, bra<F, I, C>, none, none> as_term(const bra<F, I, C> &b) { return {{}, b, {}, {}}; }
        template <typename F, typename I> term<none, none, none, block<F, I, 1>> as_term(const block<F, I, 1> &k) { return {{}, {}, {}, k}; }
        template <typename... F> term<none, none, kron_t<F...>, none> as_term(const kron_t<F...> &o) { return {{}, {}, o, {}}; }
        template <typename W, typename... F> term<none, none, tucker_t<W, F...>, none> as_term(const tucker_t<W, F...> &o) { return {{}, {}, o, {}}; }
        template <typename C, typename B, typename O, typename K> const term<C, B, O, K> &as_term(const term<C, B, O, K> &t) { return t; }

        // contract<indices<i...>, indices<j...>>(X[r], Y[r]): leg i_k of X contracted with leg j_k of Y, leaving X's free legs then
        // Y's, each in order (as tensordot does).  X and Y are families with tensor(r), a tensor with storage() and shape().
        template <int... i> struct indices { static constexpr std::size_t size = sizeof...(i); static constexpr std::array<int, sizeof...(i)> legs{{i...}}; };
        template <typename IX, typename IY, typename FX, typename FY, typename I> struct contract_t { const FX &x; const FY &y; const I *space; };

        template <typename IX, typename IY, typename FX, typename FY, typename I>
        contract_t<IX, IY, FX, FY, I> contract(const at_term<FX, I> &x, const at_term<FY, I> &y)
        {
            static_assert(IX::size == IY::size && IX::size > 0, "A contraction pairs the same number (one or more) of legs of X and Y.");
            return {x.f, y.f, x.space};
        }
        template <typename IX, typename IY, typename FX, typename FY, typename I> term<none, none, none, contract_t<IX, IY, FX, FY, I>> as_term(const contract_t<IX, IY, FX, FY, I> &x) { return {{}, {}, {}, x}; }

        template <typename X, typename = void> struct is_factor : std::false_type {};
        template <typename X> struct is_factor<X, std::void_t<decltype(as_term(std::declval<const X &>()))>> : std::true_type {};

        template <typename A, typename B>
        auto pick(const A &a, const B &b)
        {
            if constexpr (std::is_same<A, none>::value){return b;}
            else{static_assert(std::is_same<B, none>::value, "A term has at most one coefficient, bra, operator and ket."); return a;}
        }

        template <typename X, typename Y, typename = std::enable_if_t<is_factor<X>::value && is_factor<Y>::value>>
        auto operator*(const X &x, const Y &y)
        {
            const auto &l = as_term(x);
            const auto &r = as_term(y);
            static_assert(std::is_same<std::decay_t<decltype(l.ket)>, none>::value, "Nothing follows the ket of a term.");
            static_assert(std::is_same<std::decay_t<decltype(r.bra)>, none>::value || (std::is_same<std::decay_t<decltype(l.bra)>, none>::value && std::is_same<std::decay_t<decltype(l.op)>, none>::value), "The bra of a term comes first.");
            using C = decltype(pick(l.c, r.c)); using B = decltype(pick(l.bra, r.bra)); using O = decltype(pick(l.op, r.op)); using K = decltype(pick(l.ket, r.ket));
            return term<C, B, O, K>{pick(l.c, r.c), pick(l.bra, r.bra), pick(l.op, r.op), pick(l.ket, r.ket)};
        }


        // trace(x): x closed with the transpose of the blocks its ket's family is traced against (a TTNDO's standard branch, its ket the tilde one).
        template <typename C, typename O, typename F, typename I>
        auto trace(const term<C, none, O, block<F, I, 1>> &x)
        {
            using G = std::decay_t<decltype(x.ket.f.traced())>;
            return term<C, bra<G, I, false>, O, block<F, I, 1>>{x.c, {x.ket.f.traced(), x.ket.space}, x.op, x.ket};
        }

        // sum(r[t], x): the sum of term x over the terms r of every output t.
        template <typename I, typename X> struct sum_t { const I *space; X x; };

        template <typename I, typename X, typename = std::enable_if_t<is_factor<X>::value>>
        auto sum(const term_range<I> &r, const X &x)
        {
            using Xt = std::decay_t<decltype(as_term(x))>;
            static_assert(!is_tucker<decltype(Xt::op)>::value, "A dense core is not summed over the terms.");
            static_assert(!std::is_same<decltype(Xt::ket), none>::value, "A term has a ket.");
            return sum_t<I, Xt>{r.space, as_term(x)};
        }

        // The right hand side of a statement: a sum of terms and a dense core term (either none), and the leg left open.
        template <typename S, typename D> struct rhs_t { S sum; D dense; std::size_t open = npos; };

        template <typename I, typename X> rhs_t<sum_t<I, X>, none> as_rhs(const sum_t<I, X> &s) { return {s, {}}; }
        template <typename S, typename D> const rhs_t<S, D> &as_rhs(const rhs_t<S, D> &x) { return x; }
        // A term outside a sum: a dense core applied to a ket, or else the sum of the term over every term of its ket's pairs.
        template <typename X, typename = std::enable_if_t<is_term<X>::value>>
        auto as_rhs(const X &d)
        {
            static_assert(!std::is_same<decltype(X::ket), none>::value, "A term outside a sum is applied to a ket.");
            if constexpr (is_tucker<decltype(X::op)>::value){return rhs_t<none, X>{{}, d};}
            else{return as_rhs(sum(term_range<std::remove_cv_t<std::remove_pointer_t<decltype(d.ket.space)>>>{d.ket.space}, d));}
        }

        template <typename I, typename X, typename D, typename = std::enable_if_t<is_term<D>::value && is_tucker<decltype(D::op)>::value>>
        rhs_t<sum_t<I, X>, D> operator+(const sum_t<I, X> &s, const D &d) { return {s, d}; }
        template <typename I, typename X, typename D, typename = std::enable_if_t<is_term<D>::value && is_tucker<decltype(D::op)>::value>>
        rhs_t<sum_t<I, X>, D> operator+(const D &d, const sum_t<I, X> &s) { return {s, d}; }

        template <typename X, typename = void> struct is_expression : std::false_type {};
        template <typename X> struct is_expression<X, std::void_t<decltype(as_rhs(std::declval<const X &>()))>> : std::true_type {};

        // ---------------------------------------------------------------- with and open
        struct open_leg { std::size_t f; };
        inline open_leg open(std::size_t f) { return {f}; }

        // x | open(f): leg f left open, for a plain target.
        template <typename X, typename = std::enable_if_t<is_expression<X>::value>>
        auto operator|(const X &x, open_leg o)
        {
            auto r = as_rhs(x);
            r.open = o.f;
            return r;
        }

        // The policies choosing a statement's lowering: its specialisation where it has one, or (in tests) always the generic one.
        struct default_lowering {};
        struct force_generic {};
        struct no_plan {};

        template <typename Ctx, typename Plan, typename Policy> struct with_t { Ctx &ctx; Plan *plan; };

        template <typename Ctx> with_t<Ctx, no_plan, default_lowering> with(Ctx &ctx) { return {ctx, nullptr}; }
        template <typename Ctx, typename Plan> with_t<Ctx, Plan, default_lowering> with(Ctx &ctx, Plan &plan) { return {ctx, &plan}; }
        template <typename Ctx, typename Plan> with_t<Ctx, Plan, default_lowering> with(Ctx &ctx, Plan *plan) { return {ctx, plan}; }   // null: none kept
        template <typename Ctx, typename Plan, typename Policy> with_t<Ctx, Plan, Policy> with(Ctx &ctx, Plan &plan, Policy) { return {ctx, &plan}; }

        template <typename R, typename Ctx, typename Plan, typename Policy> struct bound { R rhs; Ctx &ctx; Plan *plan; };

        template <typename X, typename Ctx, typename Plan, typename Policy, typename = std::enable_if_t<is_expression<X>::value>>
        bound<std::decay_t<decltype(as_rhs(std::declval<const X &>()))>, Ctx, Plan, Policy> operator|(const X &x, const with_t<Ctx, Plan, Policy> &w) { return {as_rhs(x), w.ctx, w.plan}; }

        // x | scratch(t): t the working storage of the statement's lowering (an intermediate, a host readback matrix), before any with.
        struct no_context {};
        template <typename S> struct scratch_t { S &s; };
        template <typename S> scratch_t<S> scratch(S &s) { return {s}; }
        template <typename R, typename S> struct scratched { R x; S &s; };
        template <typename R> const R &expr_of(const R &r) { return r; }
        template <typename R, typename S> const R &expr_of(const scratched<R, S> &r) { return r.x; }
        template <typename R> struct needs_scratch : std::false_type {};
        template <typename R> void scratch_of(const R &) { static_assert(needs_scratch<R>::value, "This statement takes its working storage through | scratch(t)."); }
        template <typename R, typename S> S &scratch_of(const scratched<R, S> &r) { return r.s; }

        template <typename X, typename S, typename = std::enable_if_t<is_expression<X>::value>>
        bound<scratched<std::decay_t<decltype(as_rhs(std::declval<const X &>()))>, S>, no_context, no_plan, default_lowering> operator|(const X &x, const scratch_t<S> &t)
        {
            static no_context none;
            return {{as_rhs(x), t.s}, none, nullptr};
        }
        template <typename R, typename S, typename Ctx, typename Plan, typename Policy>
        bound<scratched<R, S>, Ctx, Plan, Policy> operator|(const bound<scratched<R, S>, no_context, no_plan, default_lowering> &b, const with_t<Ctx, Plan, Policy> &w) { return {b.rhs, w.ctx, w.plan}; }

        // ---------------------------------------------------------------- targets and statements
        enum class assign { set, add, subtract };

        // The targets: X(a, b)[t] (X(i, j, t), or X[t] with one pair), X[t], y[a] (y[i], or y itself with one pair) and x.
        template <typename X, typename I> struct pair_output { X &x; const I *space; };
        template <typename X, typename I> struct output { X &x; const I *space; };
        template <typename X, typename I> struct side_output { X &x; const I *space; };
        template <typename X> struct whole { X &x; };

        template <typename Target, typename R, typename Ctx, typename Plan, typename Policy, assign Op>
        struct statement
        {
            using policy = Policy;
            static constexpr assign op = Op;
            Target target;
            R rhs;
            Ctx &ctx;
            Plan *plan;
        };

        // The lowering of a statement type (primary: the generic one, see generic.hpp); a fast path is a specialisation.
        template <typename Stmt, typename = void> struct lowering;
        template <typename Stmt> struct generic_lowering;

        template <typename Stmt>
        void run(Stmt &&s)
        {
            using S = std::decay_t<Stmt>;
            if constexpr (std::is_same<typename S::policy, force_generic>::value){generic_lowering<S>::run(s);}
            else{lowering<S>::run(s);}
        }

        // A target's =, += and -=, each running its statement at once.
        template <typename Target>
        struct assignable
        {
            Target to;
            template <typename R, typename C, typename P, typename Q> void operator=(const bound<R, C, P, Q> &b) const { run(statement<Target, R, C, P, Q, assign::set>{to, b.rhs, b.ctx, b.plan}); }
            template <typename R, typename C, typename P, typename Q> void operator+=(const bound<R, C, P, Q> &b) const { run(statement<Target, R, C, P, Q, assign::add>{to, b.rhs, b.ctx, b.plan}); }
            template <typename R, typename C, typename P, typename Q> void operator-=(const bound<R, C, P, Q> &b) const { run(statement<Target, R, C, P, Q, assign::subtract>{to, b.rhs, b.ctx, b.plan}); }
        };

        template <typename X, typename I>
        struct pair_target
        {
            X &x;
            const I *space;
            assignable<pair_output<X, I>> operator[](const output_index<I> &) const { return {{x, space}}; }
        };

        template <typename X>
        struct target : assignable<whole<X>>
        {
            using assignable<whole<X>>::operator=;
            template <typename I> pair_target<X, I> operator()(const side<I, 0> &a, const side<I, 1> &) const { return {this->to.x, a.space}; }
            template <typename I> assignable<side_output<X, I>> operator[](const side<I, 0> &a) const { return {{this->to.x, a.space}}; }
            template <typename I> assignable<output<X, I>> operator[](const output_index<I> &t) const { return {{this->to.x, t.space}}; }
        };

        template <typename X> target<X> into(X &x) { return {{{x}}}; }
        template <typename X, typename = std::enable_if_t<!std::is_lvalue_reference<X>::value>> target<X> into(X &&x) { return {{{x}}}; }   // a view, for the statement
    } // namespace opexpr
} // namespace linalg

#include "generic.hpp"

#endif // PYTTN_LINALG_ALGEBRA_OPEXPR_SYMBOLS_HPP_
