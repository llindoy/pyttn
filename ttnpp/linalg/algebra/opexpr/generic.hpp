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

#ifndef PYTTN_LINALG_ALGEBRA_OPEXPR_GENERIC_HPP_
#define PYTTN_LINALG_ALGEBRA_OPEXPR_GENERIC_HPP_

// The generic lowering of a statement into indexed statements: mode chains, products and tensordots over segments, and dense contractions.

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <vector>

#include "symbols.hpp"

namespace linalg
{
    namespace opexpr
    {
        template <typename O> struct general_of { using type = indexed::no_operator; };
        template <typename F, typename... Fs> struct general_of<kron_t<F, Fs...>> { using type = typename std::decay_t<decltype(std::declval<const F &>().factor(0, 0))>::general_type; };
        template <typename S> struct sum_general { using type = indexed::no_operator; };
        template <typename I, typename C, typename B, typename O, typename K> struct sum_general<sum_t<I, term<C, B, O, K>>> : general_of<O> {};

        template <typename K> struct is_contraction : std::false_type {};
        template <typename IX, typename IY, typename FX, typename FY, typename J> struct is_contraction<contract_t<IX, IY, FX, FY, J>> : std::true_type {};
        template <typename B> struct is_dag_type : std::false_type {};
        template <typename F, typename I> struct is_dag_type<bra<F, I, true>> : std::true_type {};

        template <typename K, typename S, typename = void> struct binds : std::false_type {};
        template <typename K, typename S> struct binds<K, S, std::void_t<decltype(std::declval<const K &>().f.bind(std::declval<const S &>()))>> : std::true_type {};
        template <typename X, typename = void> struct has_open : std::false_type {};
        template <typename X> struct has_open<X, std::void_t<decltype(std::declval<const X &>().open())>> : std::true_type {};
        template <typename X, typename I, typename = void> struct has_space_access : std::false_type {};
        template <typename X, typename I> struct has_space_access<X, I, std::void_t<decltype(std::declval<X &>()(std::declval<const I &>(), std::size_t(0), std::size_t(0)))>> : std::true_type {};

        // The indexed context a statement runs through (a caller's buffer may hold it).
        template <typename T, typename backend> indexed::context<T, backend> &context_of(indexed::context<T, backend> &ctx) { return ctx; }

        // The item of a target that output o of pair p writes (through the target's own access where it has one).
        template <typename Tg, typename I>
        decltype(auto) item(const Tg &t, const I &sp, std::size_t p, std::size_t o)
        {
            using X = std::decay_t<decltype(t.x)>;
            const std::size_t k = o - sp.outputs_of(p)[0];
            if constexpr (std::is_same<Tg, whole<X>>::value){(void)k; return (t.x);}
            else if constexpr (has_space_access<X, I>::value){return t.x(sp, p, k);}
            else if constexpr (!std::is_same<Tg, side_output<X, I>>::value){return (t.x[k]);}
            else if constexpr (is_tensor<X>::value){(void)k; return (t.x);}
            else{(void)k; return (t.x[sp.bra(p)]);}
        }
        // The key that the items written together share (dense: by a pair's dense core).
        template <typename Tg, typename I>
        std::size_t key_of(const Tg &t, const I &sp, std::size_t p, std::size_t o, bool dense)
        {
            using X = std::decay_t<decltype(t.x)>;
            if constexpr (std::is_same<Tg, whole<X>>::value){return 0;}
            else if constexpr (std::is_same<Tg, side_output<X, I>>::value){if constexpr (has_space_access<X, I>::value){return t.x.key(sp, p);} else{return sp.bra(p);}}
            else if constexpr (std::is_same<Tg, output<X, I>>::value){return dense ? 0 : o - sp.outputs_of(p)[0];}
            else{return dense ? p : o;}
        }

        // The generic lowering's flattened statement, kept by the caller so that the backend replays its recorded programs.
        template <typename T, typename backend, typename G = indexed::no_operator>
        class generic_plan
        {
        public:
            using mat = linalg::matrix<T, backend>;
            using view_type = linalg::reinterpreted_tensor<T, 2, backend>;
            using const_view = linalg::reinterpreted_tensor<const T, 2, backend>;
            using factor_type = leg_factor<T, backend, G>;

            generic_plan() = default;
            generic_plan(const generic_plan &) {}
            generic_plan &operator=(const generic_plan &) { return *this; }

            template <typename Stmt>
            void run(const Stmt &s)
            {
                using R = decltype(s.rhs);
                constexpr bool has_sum = !std::is_same<decltype(R::sum), none>::value, has_dense = !std::is_same<decltype(R::dense), none>::value;
                static_assert(!has_dense || Stmt::op != assign::subtract, "A dense core term is not subtracted.");
                m_c.clear(); m_kets.clear(); m_bras.clear(); m_kshape.clear(); m_bshape.clear(); m_offset.assign(1, 0); m_outs.clear(); m_chains.clear();
                m_dense.clear(); m_ddims.clear(); m_stacks.clear(); m_stack_at.clear(); m_douts.clear(); m_dout_at.clear(); m_structure.clear();
                if constexpr (has_sum){CALL_AND_RETHROW(terms(s, s.rhs.sum.x, *s.rhs.sum.space));}
                if constexpr (has_dense){CALL_AND_RETHROW(dense(s, s.rhs.dense, *s.rhs.dense.ket.space));}
                if constexpr (Stmt::op == assign::set){if constexpr (has_sum){zero(s.target, *s.rhs.sum.space);} else{zero(s.target, *s.rhs.dense.ket.space);}}
                m_program.select(m_structure);
                if constexpr (has_sum){if constexpr (is_contraction<std::decay_t<decltype(s.rhs.sum.x.ket)>>::value){static_assert(!has_dense, "A sum of contractions has no dense core term."); CALL_AND_RETHROW(contractions(context_of(s.ctx), s.rhs.sum.x.ket)); return;}}
                CALL_AND_RETHROW((evaluate<has_sum, has_dense>(context_of(s.ctx))));
            }

        private:
            enum form : std::size_t { natural, in_place, column };   // B^H chain(A) over the legs before the last, tensordot(B*, chain(A)) on leg f, chain(A)

            template <typename Ts>
            static std::size_t product(const Ts &d, std::size_t first, std::size_t last)
            {
                std::size_t n = 1;
                for (std::size_t j = first; j < last; ++j){n *= d[j];}
                return n;
            }
            template <typename S> static const_view view(S storage, std::size_t rows, std::size_t cols) { return indexed::dense_core<T, backend>::view(storage, rows, cols); }
            template <typename M>
            static view_type out_view(M &&m, std::size_t rows, std::size_t cols)
            {
                ASSERT(m.size() == rows * cols, "The target of a statement does not have the shape of its result.");
                return indexed::dense_core<T, backend>::view(m.storage(), rows, cols);
            }

            // The legs of pair p's ket and bra (none: the ket's) into m_ka and m_kb, and the open leg: given by open(f), by the target, or
            // (with a bra) the last.
            template <typename Stmt, typename K, typename B, typename I>
            std::size_t legs(const Stmt &s, const K &ket, const B &bra, const I &sp, std::size_t p)
            {
                constexpr bool has_bra = !std::is_same<B, none>::value;
                const auto &ka = ket.f.legs(sp.ket(p));
                m_ka.assign(ka.begin(), ka.end());
                if constexpr (has_bra){const auto &kb = bra.f.legs(sp.bra(p)); m_kb.assign(kb.begin(), kb.end());}
                else{m_kb = m_ka;}
                if (s.rhs.open != npos){return s.rhs.open;}
                if constexpr (has_open<std::decay_t<decltype(s.target.x)>>::value){return s.target.x.open();}
                return has_bra ? m_ka.size() - 1 : npos;
            }

            // The instances (term, pair, output, key) in output order, then grouped by the target item they write.
            template <typename Stmt, typename I>
            void instances(const Stmt &s, const I &sp)
            {
                m_inst.clear();
                for (std::size_t p = 0; p < sp.npairs(); ++p)
                {
                    const auto os = sp.outputs_of(p);
                    for (std::size_t o = os[0]; o < os[1]; ++o)
                    {
                        const auto rs = sp.terms_of(o);
                        for (std::size_t r = rs[0]; r < rs[1]; ++r){m_inst.push_back({{r, p, o, key_of(s.target, sp, p, o, false)}});}
                    }
                }
                std::stable_sort(m_inst.begin(), m_inst.end(), [](const auto &u, const auto &v){ return u[3] < v[3]; });
            }
            // Whether instance i starts a segment (its target item differs from the last one's), opening it if so.
            bool segment(std::size_t i)
            {
                if (i != 0 && m_inst[i][3] == m_inst[i - 1][3]){return false;}
                if (i != 0){m_offset.push_back(i);}
                return true;
            }

            template <typename C> static T coeff(const C &c, std::size_t r) { if constexpr (std::is_same<C, none>::value){(void)c; (void)r; return T(1.0);} else{return c.f.coeff(r);} }

            // The steps of the factors of op's families on legs [0, last) but f of a ket of dims ka towards a bra of dims kb, the dims they
            // leave in m_dout.
            template <typename O>
            void chain(const O &op, std::size_t r, std::size_t f, std::size_t last, bool has_bra)
            {
                m_fac.clear();
                if constexpr (!std::is_same<O, none>::value){std::apply([&](const auto *...h){ (add_factors(*h, r), ...); }, op.legs);}
                std::size_t npre = 1, rest = product(m_ka, 0, m_ka.size());
                m_dout = m_ka;
                for (std::size_t j = 0; j < last; ++j)
                {
                    const std::size_t da = m_ka[j], npost = rest / da;
                    rest = npost;
                    const factor_type x = j < m_fac.size() && j != f ? m_fac[j] : factor_type{};
                    if (x.kind() == factor::none){npre *= da; continue;}
                    const std::size_t db = x.m != nullptr ? x.m->shape(0) : (x.d != nullptr || !has_bra ? da : m_kb[j]);
                    ASSERT(x.g == nullptr || npre == 1, "A general operator acts on the first leg.");
                    m_chains.steps.push_back({x.m, x.g, npre, da, db, npost, x.d});
                    m_dout[j] = db;
                    npre *= db;
                }
                m_chains.close();
            }
            template <typename F> void add_factors(const F &h, std::size_t r) { for (std::size_t j = 0; j < h.nlegs(); ++j){m_fac.push_back(h.factor(r, j));} }

            template <typename Stmt, typename C, typename B, typename O, typename K, typename I>
            void terms(const Stmt &s, const term<C, B, O, K> &x, const I &sp)
            {
                constexpr bool has_bra = !std::is_same<B, none>::value;
                const T sign = Stmt::op == assign::subtract ? T(-1.0) : T(1.0);
                ASSERT(x.ket.space == &sp, "The ket belongs to the pairs the terms are summed over.");
                instances(s, sp);
                for (std::size_t i = 0; i < m_inst.size(); ++i)
                {
                    const std::size_t r = m_inst[i][0], p = m_inst[i][1];
                    const std::size_t f = legs(s, x.ket, x.bra, sp, p), L = m_ka.size(), size_a = product(m_ka, 0, L), size_b = product(m_kb, 0, L);
                    if (i == 0){m_form = has_bra ? (f + 1 == L ? natural : in_place) : column; m_conj = is_dag_type<B>::value; m_structure.insert(m_structure.end(), {std::size_t(m_form), L, f, m_conj});}
                    m_c.push_back(sign * coeff(x.c, r));
                    chain(x.op, r, f, m_form == natural ? L - 1 : L, has_bra);
                    const auto &a = x.ket.f.block(sp.ket(p));
                    m_kets.push_back(m_form == natural ? view(a.storage(), size_a / m_ka[L - 1], m_ka[L - 1]) : view(a.storage(), size_a, 1));
                    if constexpr (has_bra)
                    {
                        const auto &b = x.bra.f.block(sp.bra(p));
                        m_bras.push_back(m_form == natural ? view(b.storage(), size_b / m_kb[L - 1], m_kb[L - 1]) : view(b.storage(), size_b, 1));
                        if (m_form == in_place)
                        {
                            m_bshape.push_back({{product(m_kb, 0, f), m_kb[f], product(m_kb, f + 1, L)}});
                            m_kshape.push_back({{product(m_dout, 0, f), m_ka[f], product(m_dout, f + 1, L)}});
                            m_structure.insert(m_structure.end(), m_bshape.back().begin(), m_bshape.back().end());
                            m_structure.insert(m_structure.end(), m_kshape.back().begin(), m_kshape.back().end());
                        }
                    }
                    m_structure.insert(m_structure.end(), {size_a, m_ka[L - 1], size_b, m_kb[L - 1]});
                    if (segment(i))
                    {
                        auto &&out = item(s.target, sp, p, m_inst[i][2]);
                        m_outs.push_back(has_bra ? out_view(out, m_kb[f], m_ka[f]) : out_view(out, out.size(), 1));
                        m_structure.insert(m_structure.end(), {m_outs.back().shape(0), m_outs.back().shape(1)});
                    }
                }
                if (!m_inst.empty()){m_offset.push_back(m_inst.size());}
                m_chains.structure(m_structure);
                m_structure.insert(m_structure.end(), m_offset.begin(), m_offset.end());
            }

            // ---------------------------------------------------------------- the sums of contractions
            // X and Y of each instance kept whole, their dims grouped about the contracted legs (see group), and its output.
            template <typename Stmt, typename C, typename IX, typename IY, typename FX, typename FY, typename J, typename I>
            void terms(const Stmt &s, const term<C, none, none, contract_t<IX, IY, FX, FY, J>> &x, const I &sp)
            {
                const T sign = Stmt::op == assign::subtract ? T(-1.0) : T(1.0);
                ASSERT(x.ket.space == &sp, "The contraction belongs to the terms it is summed over.");
                instances(s, sp);
                m_structure.insert(m_structure.end(), {npos, IX::size});
                for (std::size_t k = 0; k < IX::size; ++k){m_structure.insert(m_structure.end(), {std::size_t(IX::legs[k]), std::size_t(IY::legs[k])});}
                for (std::size_t i = 0; i < m_inst.size(); ++i)
                {
                    const auto &X = x.ket.x.tensor(m_inst[i][0]);
                    const auto &Y = x.ket.y.tensor(m_inst[i][0]);
                    for (std::size_t k = 0; k < IX::size; ++k){ASSERT(X.shape()[IX::legs[k]] == Y.shape()[IY::legs[k]], "The contracted legs of X and Y differ in size.");}
                    const std::size_t mx = group(X.shape(), IX::legs), my = group(Y.shape(), IY::legs);
                    m_c.push_back(sign * coeff(x.c, m_inst[i][0]));
                    m_kets.push_back(view(X.storage(), X.size(), 1));
                    m_bras.push_back(view(Y.storage(), Y.size(), 1));
                    if (segment(i)){m_outs.push_back(out_view(item(s.target, sp, m_inst[i][1], m_inst[i][2]), mx, my));}
                }
                if (!m_inst.empty()){m_offset.push_back(m_inst.size());}
                m_structure.insert(m_structure.end(), m_ddims.begin(), m_ddims.end());
                m_structure.insert(m_structure.end(), m_offset.begin(), m_offset.end());
            }

            // The dims of a tensor of shape d grouped about its contracted legs (sorted): (free, contracted, free, ..., free) into
            // m_ddims, a group with no legs being 1, and the size of its free legs.
            template <typename Shape, std::size_t D>
            std::size_t group(const Shape &d, std::array<int, D> legs)
            {
                std::sort(legs.begin(), legs.end());
                std::size_t g = 1, free = 1, k = 0;
                for (std::size_t l = 0; l < d.size(); ++l)
                {
                    if (k < D && legs[k] == int(l)){m_ddims.insert(m_ddims.end(), {g, std::size_t(d[l])}); g = 1; ++k;}
                    else{g *= d[l]; free *= d[l];}
                }
                ASSERT(k == D, "A contracted leg is past the last leg of its tensor.");
                m_ddims.push_back(g);
                return free;
            }

            // The leg of the grouped tensor of each contracted leg: 2 j + 1, for the leg j-th in order.
            template <std::size_t D>
            static std::array<int, D> grouped(const std::array<int, D> &legs)
            {
                std::array<int, D> a{};
                for (std::size_t k = 0; k < D; ++k){for (std::size_t j = 0; j < D; ++j){a[k] += legs[j] < legs[k] ? 2 : 0;} ++a[k];}
                return a;
            }

            template <typename S, std::size_t... J>
            static auto shaped(S storage, const std::size_t *d, std::index_sequence<J...>) { return indexed::dense_core<T, backend>::view(storage, d[J]...); }

            // Instance i of a sum of contractions, written to a slot temporary read as the matrix (X's free legs, Y's free legs).
            template <std::size_t D>
            struct contracted : indexed::node
            {
                static constexpr bool is_view = true;   // a view of the slot temporary it is written to
                static constexpr std::size_t rank = 2;
                const generic_plan *p;
                std::array<int, D> ix, iy;

                template <typename S, typename K>
                void eval(std::size_t i, S &s, K &&k) const
                {
                    constexpr std::size_t n = 2 * D + 1;
                    const std::size_t *dx = p->m_ddims.data() + 2 * n * i, *dy = dx + n;
                    std::array<std::size_t, n + 1> dz;
                    std::size_t mx = 1, my = 1;
                    for (std::size_t g = 0; g <= D; ++g){dz[g] = dx[2 * g]; dz[D + 1 + g] = dy[2 * g]; mx *= dx[2 * g]; my *= dy[2 * g];}
                    auto &t = s.temporary(mx, my);
                    const auto x = shaped(p->m_kets[i].storage(), dx, std::make_index_sequence<n>());
                    const auto y = shaped(p->m_bras[i].storage(), dy, std::make_index_sequence<n>());
                    auto z = shaped(t.storage(), dz.data(), std::make_index_sequence<n + 1>());
                    CALL_AND_HANDLE(z = s.bind_workspace(linalg::tensordot(x, y, ix, iy)), "Failed to evaluate a contraction.");
                    k(t);
                }
            };

            template <typename IX, typename IY, typename FX, typename FY, typename J>
            void contractions(indexed::context<T, backend> &ctx, const contract_t<IX, IY, FX, FY, J> &)
            {
                const indexed::index_set I{m_c.size()};
                m_keys.n = m_outs.size();
                const indexed::segments<std::vector<std::size_t>, indexed::identity_keys> seg{I, m_offset, m_keys};
                const contracted<IX::size> x{{}, this, grouped(IX::legs), grouped(IY::legs)};
                CALL_AND_RETHROW(indexed::evaluate(ctx, m_program, indexed::into(m_outs)[seg] += indexed::sum(I, indexed::coefficients_of<std::vector<T>>{m_c}[I] * x)));
            }

            // ---------------------------------------------------------------- the dense core terms
            struct dense_term { std::size_t key, nlegs, open, dims, legs, outs; bool keeps_open; const mat *core; const_view ket, bra; };

            template <typename Stmt, typename C, typename B, typename W, typename... F, typename K, typename I>
            void dense(const Stmt &s, const term<C, B, tucker_t<W, F...>, K> &x, const I &sp)
            {
                constexpr bool has_bra = !std::is_same<B, none>::value;
                static_assert(std::is_same<C, none>::value, "A dense core term carries its coefficients in the core.");
                static_assert(!has_bra || is_dag_type<B>::value, "A dense core term is closed with the adjoint of its bra.");
                const W &core = x.op.core;
                std::vector<std::size_t> order(core.size());
                for (std::size_t d = 0; d < order.size(); ++d){order[d] = d;}
                auto key = [&](std::size_t d){ return key_of(s.target, sp, core.pair(d), 0, true); };
                std::stable_sort(order.begin(), order.end(), [&](std::size_t u, std::size_t v){ return key(u) < key(v); });
                for (std::size_t d : order)
                {
                    const std::size_t p = core.pair(d), f = legs(s, x.ket, x.bra, sp, p), L = m_ka.size(), open = f == npos ? L : f;
                    const auto &rd = core.dims(d);
                    ASSERT(rd.size() == L, "A dense core has one index per leg.");
                    ASSERT(has_bra || f == npos || Stmt::op == assign::set, "A dense core term with an open leg and no bra writes its outputs, so is assigned.");
                    const auto &a = x.ket.f.block(sp.ket(p));
                    const const_view ket = view(a.storage(), product(m_ka, 0, L) / m_ka[L - 1], m_ka[L - 1]);
                    const const_view bra = [&](){ if constexpr (has_bra){const auto &b = x.bra.f.block(sp.bra(p)); return view(b.storage(), product(m_kb, 0, L) / m_kb[L - 1], m_kb[L - 1]);} else{return ket;} }();
                    m_dense.push_back({key(d), L, open, m_ddims.size(), m_stack_at.size(), m_dout_at.size(), !has_bra && f != npos, &core.core(d), ket, bra});
                    m_ddims.insert(m_ddims.end(), rd.begin(), rd.end());
                    m_ddims.insert(m_ddims.end(), m_ka.begin(), m_ka.end());
                    m_ddims.insert(m_ddims.end(), m_kb.begin(), m_kb.end());
                    // the stacks of the legs, those of the tucker's families in turn
                    for (std::size_t i = 0; i < L; ++i)
                    {
                        m_stack_at.push_back(m_stacks.size());
                        for (std::size_t j = 0; i != open && j < rd[i]; ++j){m_stacks.push_back(stack(x.op.legs, d, i, j));}
                    }
                    // the outputs of the indices of the open leg (one with none)
                    const std::size_t nw = open < L ? rd[open] : 1;
                    for (std::size_t w = 0; w < nw; ++w)
                    {
                        const std::size_t t = open < L ? core.output(d, w) : 0;
                        m_dout_at.push_back(t == npos ? npos : m_douts.size());
                        if (t == npos){continue;}
                        auto &&out = item(s.target, sp, p, sp.outputs_of(p)[0] + t);
                        m_douts.push_back(has_bra ? out_view(out, m_kb[f], m_ka[f]) : out_view(out, out.size(), 1));
                    }
                    m_structure.insert(m_structure.end(), {npos, m_dense.back().key, open, nw});
                    m_structure.insert(m_structure.end(), m_ddims.end() - 3 * L, m_ddims.end());
                }
            }

            template <typename Legs>
            static const mat *stack(const Legs &legs, std::size_t d, std::size_t i, std::size_t j)
            {
                const mat *m = nullptr;
                std::size_t first = 0;
                auto visit = [&](const auto &h){ if (i >= first && i < first + h.nlegs()){m = h.stack(d, i - first, j);} first += h.nlegs(); };
                std::apply([&](const auto *...h){ (visit(*h), ...); }, legs);
                return m;
            }

            // ---------------------------------------------------------------- zeroing and evaluation
            // Every item of the target set to zero (an assignment then adds its terms); y[a] and x once per pair.
            template <typename Tg, typename I>
            void zero(const Tg &t, const I &sp)
            {
                using X = std::decay_t<decltype(t.x)>;
                constexpr bool once = std::is_same<Tg, whole<X>>::value || (std::is_same<Tg, side_output<X, I>>::value && !has_space_access<X, I>::value);
                for (std::size_t p = 0; p < sp.npairs(); ++p)
                {
                    const auto os = sp.outputs_of(p);
                    for (std::size_t o = os[0]; o < os[1] || (once && o == os[0]); ++o){auto &&m = item(t, sp, p, o); if (m.size() != 0){m.fill_zeros();} if (once){break;}}
                }
            }

            // the dense terms (see indexed::dense_contract)
            struct dense_view
            {
                generic_plan *p;
                const dense_term &at(std::size_t r) const { return p->m_dense[r]; }
                indexed::index_set index() const { return indexed::index_set{p->m_dense.size()}; }
                std::size_t key(std::size_t r) const { return at(r).key; }
                std::size_t open(std::size_t r) const { return at(r).open; }
                bool keeps_open(std::size_t r) const { return at(r).keeps_open; }
                const mat &core(std::size_t r) const { return *at(r).core; }
                const const_view &ket(std::size_t r) const { return at(r).ket; }
                const const_view &bra(std::size_t r) const { return at(r).bra; }
                template <typename V>
                void dims(std::size_t r, V &rd, V &kd, V &bd) const
                {
                    const std::size_t n = at(r).nlegs, *x = p->m_ddims.data() + at(r).dims;
                    rd.assign(x, x + n); kd.assign(x + n, x + 2 * n); bd.assign(x + 2 * n, x + 3 * n);
                }
                const mat *stack(std::size_t r, std::size_t i, std::size_t j) const { return p->m_stacks[p->m_stack_at[at(r).legs + i] + j]; }
                struct outs
                {
                    const dense_view *d;
                    std::size_t r;
                    view_type *at(std::size_t w) const { const std::size_t q = d->p->m_dout_at[d->at(r).outs + w]; return q == npos ? nullptr : &d->p->m_douts[q]; }
                    view_type &operator[](std::size_t w) const { return *at(w); }
                };
                outs operator[](std::size_t r) const { return {this, r}; }
            };

            template <bool has_sum, bool has_dense>
            void evaluate(indexed::context<T, backend> &ctx)
            {
                const dense_view D{this};
                auto go = [&](auto &&...sparse)
                {
                    if constexpr (has_dense){CALL_AND_RETHROW(indexed::evaluate(ctx, m_program, indexed::into(D) += indexed::dense_contract(D), std::move(sparse)...));}
                    else{CALL_AND_RETHROW(indexed::evaluate(ctx, m_program, std::move(sparse)...));}
                };
                if constexpr (!has_sum){go();}
                else
                {
                    const indexed::index_set I{m_c.size()};
                    m_keys.n = m_outs.size();
                    const indexed::segments<std::vector<std::size_t>, indexed::identity_keys> seg{I, m_offset, m_keys};
                    const auto c = indexed::coefficients_of<std::vector<T>>{m_c}[I];
                    const indexed::element<std::vector<const_view>> K{{}, m_kets}, B{{}, m_bras};
                    auto sum = [&](auto &&e){ return indexed::into(m_outs)[seg] += indexed::sum(I, c * std::move(e)); };
                    if (m_form == column){go(sum(indexed::mode_chain(K, m_chains)));}
                    else if (m_form == natural && m_conj){go(sum(indexed::adjoint(B) * indexed::mode_chain(K, m_chains)));}
                    else if (m_form == natural){go(sum(indexed::trans(B) * indexed::mode_chain(K, m_chains)));}
                    else
                    {
                        auto chain = indexed::reshape(indexed::mode_chain(K, m_chains), m_kshape);
                        if (m_conj){go(sum(indexed::tensordot(indexed::conj(indexed::reshape(B, m_bshape)), chain, indexed::axes(0, 2), indexed::axes(0, 2))));}
                        else{go(sum(indexed::tensordot(indexed::reshape(B, m_bshape), chain, indexed::axes(0, 2), indexed::axes(0, 2))));}
                    }
                }
            }

            form m_form = natural;
            bool m_conj = true;
            std::vector<std::array<std::size_t, 4>> m_inst;     // instance i: its term, pair, output and key
            std::vector<factor_type> m_fac;
            std::vector<std::size_t> m_ka, m_kb, m_dout, m_structure, m_offset{0};
            std::vector<T> m_c;
            std::vector<const_view> m_kets, m_bras;
            std::vector<std::array<std::size_t, 3>> m_kshape, m_bshape;
            indexed::identity_keys m_keys{0};
            std::vector<view_type> m_outs, m_douts;
            indexed::mode_chains<mat, G, linalg::diagonal_matrix<T, backend>> m_chains;
            std::vector<dense_term> m_dense;
            std::vector<std::size_t> m_ddims, m_stack_at, m_dout_at;
            std::vector<const mat *> m_stacks;
            indexed::plan<T, backend> m_program;
        };

        template <typename Ctx> struct context_types;
        template <typename T, typename backend> struct context_types<indexed::context<T, backend>> { using value_type = T; using backend_type = backend; };

        // The generic lowering: the statement flattened into indexed statements through the caller's plan (none: a transient one).
        template <typename Stmt>
        struct generic_lowering
        {
            // a ket family that asks to see the statement before it is read (bind(s)) is given it first
            template <typename S, typename R>
            static void bind(const S &s, const R &r)
            {
                if constexpr (!std::is_same<decltype(R::sum), none>::value){if constexpr (binds<decltype(r.sum.x.ket), S>::value){r.sum.x.ket.f.bind(s);}}
                else if constexpr (binds<decltype(r.dense.ket), S>::value){r.dense.ket.f.bind(s);}
            }
            template <typename S>
            static void run(S &s)
            {
                bind(s, s.rhs);
                using C = context_types<std::decay_t<decltype(context_of(s.ctx))>>;
                using plan_type = generic_plan<typename C::value_type, typename C::backend_type, typename sum_general<decltype(s.rhs.sum)>::type>;
                if constexpr (std::is_same<std::remove_pointer_t<decltype(s.plan)>, no_plan>::value){plan_type p; p.run(s);}
                else{static_assert(std::is_same<std::remove_pointer_t<decltype(s.plan)>, plan_type>::value, "The generic lowering runs through a generic_plan."); s.plan->run(s);}
            }
        };

        template <typename Stmt, typename>
        struct lowering : generic_lowering<Stmt> {};
    } // namespace opexpr
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_OPEXPR_GENERIC_HPP_
