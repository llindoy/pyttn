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

#ifndef PYTTN_LINALG_ALGEBRA_OPEXPR_TERMS_HPP_
#define PYTTN_LINALG_ALGEBRA_OPEXPR_TERMS_HPP_

// Operator expressions over the sets of a node: a sum of Kronecker products of operators on the legs of the sets, written by an
// operator's adapter as a term list, planned once into indexed statements (indexed::mode_chain, indexed::dense_contract) and
// evaluated with the data of each call.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../indexed/indexed.hpp"

namespace linalg
{
    namespace opexpr
    {
        inline constexpr std::size_t npos = std::size_t(-1);

        // The factor of a term on one leg: none (the identity), a matrix, a diagonal, or a general operator (applied through its apply).
        enum class factor : std::uint8_t { none, matrix, diagonal, general };
        struct leg { factor kind = factor::none; std::size_t ref = npos; };

        // What an operand is, as the adapter that wrote the terms describes it (it fills the operands from these on every call).
        using source = std::array<std::size_t, 4>;

        // The terms of one statement over the blocks (set pairs) of a node, as an operator's adapter writes them:
        //
        //      with a bra:     out[o_t] = sum_t c_t  op(B_g) (x_{j != open} O_t,j) A_g          op(B) = B^H, or B^T
        //      without:        out[o_t] (+)= sum_t c_t  (x_{j < L-1} O_t,j) A_g  O_t,L-1^T        (leg open, if any, kept in place)
        //
        // over the legs j = 0..L-1 of the sets: the children, then the parent leg (the sets' columns).  Group g is a block, its ket and bra
        // sets (without a bra, the bra gives the legs of the output) and their legs.  The terms of an output are consecutive, and an
        // output the sparse terms write but none of them reach is zeroed.  A dense term is a dense core contracted with stacks of
        // matrices on the legs (see indexed::dense_contract).  Every ref indexes the operands of a call, filled from the sources.
        struct term_list
        {
            std::size_t nlegs = 0, open = npos;
            bool bra = false, conjugate = true, accumulate = false;
            std::vector<std::size_t> ket, bra_set, dims;    // group g: its sets, and its legs dims[2Lg, 2L(g + 1)), the ket's then the bra's
            std::vector<std::size_t> group, out, coeff;    // term t: its group, output and coefficient
            std::vector<leg> legs;                         // term t: its factors legs[Lt, L(t + 1))
            std::vector<std::size_t> shape;                // output o: rows and columns, and whether the sparse terms write it
            // A dense term of group g: its core (a ref), open leg (L: none) and whether it stays in place, the key its outputs are shared
            // by (consecutive equal keys run in order), and at data[first..] its core legs (L), the output of each index of the open
            // leg (one with none; npos: no output) and the stack of each other leg in turn (npos: the identity).
            struct dense_term { std::size_t group, core, open, key, first; bool keeps_open; };
            std::vector<dense_term> dense;
            std::vector<std::size_t> data;
            std::vector<source> refs, sets, outs, coeffs;  // the sources of the operands

            void clear()
            {
                ket.clear(); bra_set.clear(); dims.clear(); group.clear(); out.clear(); coeff.clear(); legs.clear(); shape.clear();
                dense.clear(); data.clear(); refs.clear(); sets.clear(); outs.clear(); coeffs.clear();
            }
            std::size_t ref(const source &s) { refs.push_back(s); return refs.size() - 1; }
            std::size_t output(const source &s, std::size_t rows, std::size_t cols, bool sparse)
            {
                outs.push_back(s);
                shape.insert(shape.end(), {rows, cols, std::size_t(sparse)});
                return outs.size() - 1;
            }
            // term t of group g into output o with coefficient c, its factors all none (returned)
            leg *add(std::size_t g, std::size_t o, const source &c)
            {
                group.push_back(g); out.push_back(o); coeffs.push_back(c); coeff.push_back(coeffs.size() - 1);
                legs.resize(legs.size() + nlegs);
                return legs.data() + legs.size() - nlegs;
            }
            std::size_t nterms() const { return group.size(); }
            const std::size_t *ket_legs(std::size_t g) const { return dims.data() + 2 * nlegs * g; }
            const std::size_t *bra_legs(std::size_t g) const { return ket_legs(g) + nlegs; }
        };

        // The data of one call: the refs (matrices, diagonals, general operators by the factor they are), the sets, outputs and coefficients.
        template <typename T, typename backend>
        struct operands
        {
            using mat = linalg::matrix<T, backend>;
            std::vector<const void *> refs;
            std::vector<typename mat::const_storage_type> sets;
            std::vector<typename mat::storage_type> outs;
            std::vector<T> coeffs;
            void clear() { refs.clear(); sets.clear(); outs.clear(); coeffs.clear(); }
        };

        // The plan of one statement of a node, kept by the caller (one per node, statement and options): the term list, remade by its
        // adapter when what it is made of (the binding) changes, and planned then into indexed statements of one of three layouts:
        //  - natural: the chain steps the legs before the parent leg in order (with a bra, B^H the chain; without, the chain times the
        //    parent leg's factor);
        //  - cycled (a bra, leg f < L-1 open, where the grouped gemm lowers it): the sets copied with their legs cycled to f+1..L-1, 0..f,
        //    the chain over the legs but f, B^H the chain;
        //  - in place (a bra, f < L-1, otherwise): the ket read as a column, the chain over every leg but f, contracted with the
        //    conjugated bra read as (legs before f, f, legs after f).
        // Where the grouped gemm lowers a chain that steps past its first leg, every leg it skips gets an identity step, so that it is
        // applied leg by leg.  The plan depends on the shapes alone; the factors, sets, outputs and coefficients are read on every call.
        template <typename T, typename backend, typename G>
        class plan
        {
        public:
            using mat = linalg::matrix<T, backend>;
            using diag = linalg::diagonal_matrix<T, backend>;
            using chains_type = indexed::mode_chains<mat, G, diag>;
            using view_type = linalg::reinterpreted_tensor<T, 2, backend>;
            using const_view_type = linalg::reinterpreted_tensor<const T, 2, backend>;
            enum class layout { natural, cycled, in_place };

            term_list terms;
            std::vector<mat> owned;   // matrices the terms own (dense copies of operators, say)

            plan() = default;
            plan(const plan &) {}
            plan &operator=(const plan &) { m_bound = false; return *this; }

            // Whether the binding differs from the last one (and so the terms must be made afresh and planned with make()).
            bool rebind(std::vector<std::size_t> &binding)
            {
                if (m_bound && binding == m_binding){return false;}
                m_binding.swap(binding);
                m_bound = true;
                return true;
            }
            void forget() { m_bound = false; }

            void make()
            {
                const term_list &t = terms;
                const std::size_t L = t.nlegs, f = t.open, n = t.nterms();
                m_layout = (!t.bra || f + 1 >= L) ? layout::natural : (indexed::lowers_to_grouped_gemm<backend>::value ? layout::cycled : layout::in_place);
                m_pos.clear();
                if (m_layout == layout::cycled){for (std::size_t s = 1; s < L; ++s){m_pos.push_back((f + s) % L);}}
                else{for (std::size_t j = 0; j + (m_layout == layout::in_place ? 0 : 1) < L; ++j){m_pos.push_back(j);}}
                m_chains.clear(); m_step.clear(); m_trailing.clear(); m_shapes.clear(); m_offset.assign(1, 0); m_seg.clear();
                m_structure.assign({std::size_t(m_layout), L, f, t.bra, t.conjugate, t.accumulate});
                m_structure.insert(m_structure.end(), t.dims.begin(), t.dims.end());
                m_structure.insert(m_structure.end(), t.shape.begin(), t.shape.end());
                for (std::size_t r = 0; r < n; ++r){chain(r);}
                // the segments: the outputs the sparse terms write, in order
                for (std::size_t o = 0, r = 0; o < t.outs.size(); ++o)
                {
                    if (!t.shape[3 * o + 2]){continue;}
                    while (r < n && t.out[r] == o){++r;}
                    m_seg.push_back(o);
                    m_offset.push_back(r);
                }
                m_structure.insert(m_structure.end(), m_offset.begin(), m_offset.end());
                for (const auto &d : t.dense)
                {
                    m_structure.insert(m_structure.end(), {npos, d.group, d.open, d.key, std::size_t(d.keeps_open)});
                    for (std::size_t q = d.first; q < d.first + dense_size(d); ++q){m_structure.push_back(q < d.first + L ? t.data[q] : t.data[q] == npos);}
                }
                copies();
                m_program.select(m_structure);
            }

            // The statement with the operands of this call, through the scratch of ctx (copies of the sets included).
            void evaluate(indexed::context<T, backend> &ctx, const operands<T, backend> &x)
            {
                using namespace indexed;
                for (std::size_t s = 0; s < m_step.size(); ++s)
                {
                    auto &st = m_chains.steps[s];
                    const void *p = m_step[s].ref == npos ? nullptr : x.refs[m_step[s].ref];
                    st.op = m_step[s].kind == factor::matrix ? static_cast<const mat *>(p) : nullptr;
                    st.diag = m_step[s].kind == factor::diagonal ? static_cast<const diag *>(p) : nullptr;
                    st.g = m_step[s].kind == factor::general ? static_cast<const G *>(p) : nullptr;
                }
                m_x = &x;
                fill_copies(ctx.copies());
                m_copy_store = &ctx.copies();
                m_views.clear();
                m_views.reserve(x.outs.size());
                for (std::size_t o = 0; o < x.outs.size(); ++o){m_views.emplace_back(subview(x.outs[o], 0, terms.shape[3 * o] * terms.shape[3 * o + 1]), true, terms.shape[3 * o], terms.shape[3 * o + 1]);}

                const index_set r{terms.nterms()};
                m_keys.n = m_seg.size();
                const segments<std::vector<std::size_t>, identity_keys> seg{r, m_offset, m_keys};
                const auto c = coefficients_of<coeff_view>{m_coeffs}[r];
                const element<ket_view> K{{}, m_ket};
                auto run = [&](auto &&sparse)
                {
                    if (terms.accumulate){CALL_AND_RETHROW(indexed::evaluate(ctx, m_program, into(m_dense_out) += dense_contract(m_dense), into(m_outs)[seg] += std::move(sparse)));}
                    else{CALL_AND_RETHROW(indexed::evaluate(ctx, m_program, into(m_dense_out) = dense_contract(m_dense), into(m_outs)[seg] = std::move(sparse)));}
                };
                if (m_layout == layout::in_place){run(sum(r, c * tensordot(element<slice_view>{{}, m_slices}, reshape(mode_chain(K, m_chains), m_shape_view), axes(0, 2), axes(0, 2))));}
                else if (!terms.bra){run(sum(r, c * mode_chain(K, m_chains) * optional_element<mat, trailing_view>{{}, m_trail, true}));}
                else if (terms.conjugate){run(sum(r, c * (adjoint(element<bra_view>{{}, m_bra}) * mode_chain(K, m_chains))));}
                else{run(sum(r, c * (trans(element<bra_view>{{}, m_bra}) * mode_chain(K, m_chains))));}
                m_x = nullptr;
            }

        private:
            // ---------------------------------------------------------------- planning
            // The steps of the chain of term r, along the legs of the layout.
            void chain(std::size_t r)
            {
                const term_list &t = terms;
                const std::size_t L = t.nlegs, f = t.open, g = t.group[r];
                const std::size_t *ka = t.ket_legs(g), *kb = t.bra_legs(g);
                const leg *lg = t.legs.data() + L * r;
                auto stepped = [&](std::size_t j){return j != f && lg[j].kind != factor::none;};
                bool pad = false;
                if (indexed::lowers_to_grouped_gemm<backend>::value){for (std::size_t s = 1; s < m_pos.size(); ++s){pad = pad || stepped(m_pos[s]);}}
                std::size_t rest = 1, npre = 1;
                for (std::size_t j = 0; j < L; ++j){rest *= ka[j];}
                m_structure.push_back(g);
                for (std::size_t j : m_pos)
                {
                    const std::size_t da = ka[j], npost = rest / da, db = stepped(j) ? kb[j] : da;
                    if (stepped(j) || pad)
                    {
                        const leg l = stepped(j) ? lg[j] : leg{};
                        m_chains.steps.push_back({nullptr, nullptr, npre, da, l.kind == factor::diagonal ? da : db, npost});
                        m_step.push_back(l);
                        m_structure.insert(m_structure.end(), {std::size_t(l.kind), npre, da, db, npost});
                    }
                    npre *= db;
                    rest = npost;
                }
                m_chains.close();
                const bool trailing = !t.bra && f + 1 != L && lg[L - 1].kind != factor::none;
                m_trailing.push_back(trailing ? lg[L - 1].ref : npos);
                m_structure.insert(m_structure.end(), {npos, std::size_t(trailing)});
                if (m_layout == layout::in_place)
                {
                    std::size_t pre = 1, post = 1;
                    for (std::size_t j = 0; j < L; ++j){if (j < f){pre *= kb[j];} else if (j > f){post *= kb[j];}}
                    m_shapes.push_back({{pre, ka[f], post}});
                }
            }

            // the sets read through copies: every set of a cycled layout, the bras of an in place one (conjugated)
            void copies()
            {
                m_copy_of.clear(); m_copy_src.clear(); m_slice_shapes.clear();
                if (m_layout == layout::natural){return;}
                auto add = [&](std::size_t s, std::size_t g, bool bra)
                {
                    if (m_copy_of.size() <= s){m_copy_of.resize(s + 1, npos);}
                    if (m_copy_of[s] == npos){m_copy_of[s] = m_copy_src.size(); m_copy_src.push_back({{s, g, std::size_t(bra)}});}
                };
                for (std::size_t g = 0; g < terms.ket.size(); ++g)
                {
                    if (m_layout == layout::cycled){add(terms.ket[g], g, false);}
                    add(terms.bra_set[g], g, true);
                }
                for (std::size_t r = 0; r < terms.nterms() && m_layout == layout::in_place; ++r)
                {
                    const std::size_t *kb = terms.bra_legs(terms.group[r]);
                    std::size_t pre = 1, post = 1;
                    for (std::size_t j = 0; j < terms.nlegs; ++j){if (j < terms.open){pre *= kb[j];} else if (j > terms.open){post *= kb[j];}}
                    m_slice_shapes.push_back({{pre, kb[terms.open], post}});
                }
            }

            void fill_copies(std::vector<mat> &store) const
            {
                if (store.size() < m_copy_src.size()){store.resize(m_copy_src.size());}
                for (std::size_t q = 0; q < m_copy_src.size(); ++q)
                {
                    const std::size_t s = m_copy_src[q][0], g = m_copy_src[q][1];
                    const std::size_t *legs = m_copy_src[q][2] ? terms.bra_legs(g) : terms.ket_legs(g);
                    std::size_t pre = 1, size = 1;
                    for (std::size_t j = 0; j < terms.nlegs; ++j){size *= legs[j]; if (j <= terms.open){pre *= legs[j];}}
                    const auto in = indexed::dense_core<T, backend>::view(m_x->sets[s], pre, size / pre);
                    mat &out = store[q];
                    if (m_layout == layout::in_place)
                    {
                        CALL_AND_HANDLE(out.resize(pre, size / pre), "Failed to resize a conjugated set.");
                        CALL_AND_HANDLE(out = in, "Failed to copy a set.");
                        CALL_AND_HANDLE(out = linalg::conj(out), "Failed to conjugate a set.");
                    }
                    else
                    {
                        const std::size_t af = legs[terms.open];
                        CALL_AND_HANDLE(out.resize(size / af, af), "Failed to resize a cycled set.");
                        auto o = out.reinterpret_shape(size / pre, pre);
                        CALL_AND_HANDLE(o = linalg::trans(in), "Failed to cycle the legs of a set.");
                    }
                }
            }

            std::size_t dense_size(const term_list::dense_term &d) const
            {
                const std::size_t L = terms.nlegs, *rd = terms.data.data() + d.first;
                std::size_t n = L + (d.open < L ? rd[d.open] : 1);
                for (std::size_t i = 0; i < L; ++i){if (i != d.open){n += rd[i];}}
                return n;
            }

            // ---------------------------------------------------------------- the families of the statements
            // the set of term r as the layout reads it: as it is, its cycled copy, or a column
            const_view_type set_of(std::size_t r, bool bra) const
            {
                const std::size_t g = terms.group[r], s = bra ? terms.bra_set[g] : terms.ket[g];
                const std::size_t *legs = bra ? terms.bra_legs(g) : terms.ket_legs(g), L = terms.nlegs;
                std::size_t size = 1;
                for (std::size_t j = 0; j < L; ++j){size *= legs[j];}
                if (m_layout == layout::cycled)
                {
                    const mat &m = (*m_copy_store)[m_copy_of[s]];
                    return m.reinterpret_shape(m.shape(0), m.shape(1));
                }
                const std::size_t cols = m_layout == layout::in_place ? 1 : legs[L - 1];
                return indexed::dense_core<T, backend>::view(m_x->sets[s], size / cols, cols);
            }

            struct ket_view { using value_type = mat; const plan *p; const_view_type operator[](std::size_t r) const { return p->set_of(r, false); } };
            struct bra_view { using value_type = mat; const plan *p; const_view_type operator[](std::size_t r) const { return p->set_of(r, true); } };
            struct slice_view
            {
                using value_type = linalg::tensor<T, 3, backend>;
                const plan *p;
                linalg::reinterpreted_tensor<const T, 3, backend> operator[](std::size_t r) const
                {
                    const auto &d = p->m_slice_shapes[r];
                    const mat &m = (*p->m_copy_store)[p->m_copy_of[p->terms.bra_set[p->terms.group[r]]]];
                    return m.reinterpret_shape(d[0], d[1], d[2]);
                }
            };
            struct shape_view { const plan *p; const std::array<std::size_t, 3> &operator[](std::size_t r) const { return p->m_shapes[r]; } };
            struct coeff_view { const plan *p; T operator[](std::size_t r) const { return p->m_x->coeffs[p->terms.coeff[r]]; } };
            struct trailing_view
            {
                const plan *p;
                const mat *operator[](std::size_t r) const { return p->m_trailing[r] == npos ? nullptr : static_cast<const mat *>(p->m_x->refs[p->m_trailing[r]]); }
            };
            struct out_view { using value_type = mat; plan *p; view_type &operator[](std::size_t g) const { return p->m_views[p->m_seg[g]]; } };

            // the dense terms (see indexed::dense_contract)
            struct dense_view
            {
                plan *p;
                const term_list::dense_term &at(std::size_t r) const { return p->terms.dense[r]; }
                const std::size_t *data(std::size_t r) const { return p->terms.data.data() + at(r).first; }
                indexed::index_set index() const { return {p->terms.dense.size()}; }
                std::size_t key(std::size_t r) const { return at(r).key; }
                std::size_t open(std::size_t r) const { return at(r).open; }
                bool keeps_open(std::size_t r) const { return at(r).keeps_open; }
                const mat &core(std::size_t r) const { return *static_cast<const mat *>(p->m_x->refs[at(r).core]); }
                const_view_type ket(std::size_t r) const { return set(r, p->terms.ket[at(r).group], p->terms.ket_legs(at(r).group)); }
                const_view_type bra(std::size_t r) const { return set(r, p->terms.bra_set[at(r).group], p->terms.bra_legs(at(r).group)); }
                const_view_type set(std::size_t, std::size_t s, const std::size_t *legs) const
                {
                    std::size_t size = 1;
                    for (std::size_t j = 0; j < p->terms.nlegs; ++j){size *= legs[j];}
                    return indexed::dense_core<T, backend>::view(p->m_x->sets[s], size / legs[p->terms.nlegs - 1], legs[p->terms.nlegs - 1]);
                }
                template <typename V>
                void dims(std::size_t r, V &rd, V &kd, V &bd) const
                {
                    const std::size_t L = p->terms.nlegs, *ka = p->terms.ket_legs(at(r).group), *kb = p->terms.bra_legs(at(r).group);
                    rd.assign(data(r), data(r) + L);
                    kd.assign(ka, ka + L);
                    bd.assign(kb, kb + L);
                }
                // matrix j of the stack of leg i (null: the identity)
                const mat *stack(std::size_t r, std::size_t i, std::size_t j) const
                {
                    const std::size_t L = p->terms.nlegs, o = at(r).open, *rd = data(r);
                    std::size_t q = L + (o < L ? rd[o] : 1);
                    for (std::size_t l = 0; l < i; ++l){if (l != o){q += rd[l];}}
                    const std::size_t ref = rd[q + j];
                    return ref == npos ? nullptr : static_cast<const mat *>(p->m_x->refs[ref]);
                }
                // the output of index w of the open leg (with none, of 0)
                struct outs
                {
                    const dense_view *d;
                    std::size_t r;
                    view_type *at(std::size_t w) const { const std::size_t o = d->data(r)[d->p->terms.nlegs + w]; return o == npos ? nullptr : &d->p->m_views[o]; }
                    view_type &operator[](std::size_t w) const { return *at(w); }
                };
                outs operator[](std::size_t r) const { return {this, r}; }
            };
            struct dense_out_view { const dense_view *d; typename dense_view::outs operator[](std::size_t r) const { return (*d)[r]; } };

            layout m_layout = layout::natural;
            bool m_bound = false;
            std::vector<std::size_t> m_binding, m_structure, m_pos;
            indexed::plan<T, backend> m_program;
            chains_type m_chains;
            std::vector<leg> m_step;                                    // the factor of each step
            std::vector<std::size_t> m_trailing, m_offset, m_seg;       // each term's trailing factor; the segments and their outputs
            indexed::identity_keys m_keys{0};
            std::vector<std::array<std::size_t, 3>> m_shapes, m_slice_shapes, m_copy_src;
            std::vector<std::size_t> m_copy_of;
            // during a call
            const operands<T, backend> *m_x = nullptr;
            std::vector<mat> *m_copy_store = nullptr;
            std::vector<view_type> m_views;
            ket_view m_ket{this};
            bra_view m_bra{this};
            slice_view m_slices{this};
            shape_view m_shape_view{this};
            coeff_view m_coeffs{this};
            trailing_view m_trail{this};
            out_view m_outs{this};
            dense_view m_dense{this};
            dense_out_view m_dense_out{&m_dense};
        };
    } // namespace opexpr
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_OPEXPR_TERMS_HPP_
