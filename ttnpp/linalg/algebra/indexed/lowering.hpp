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

#ifndef PYTTN_LINALG_ALGEBRA_INDEXED_LOWERING_HPP_
#define PYTTN_LINALG_ALGEBRA_INDEXED_LOWERING_HPP_

// Lowering of indexed programs to one grouped gemm: the products of every instance of every statement are recorded into
// one pointer table and issued group by group, a group holding the nodes of one depth of one statement.  A program of many
// small products then takes a handful of launches.  A program that cannot be lowered is left to the instance by instance
// evaluation.

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "nodes.hpp"
#include "../../backends/dispatch.hpp"
#include "../../backends/grouped_gemm_plan.hpp"
#include "../../backends/gemm_ptr_batch.hpp"

namespace linalg
{
    namespace indexed
    {
        template <typename backend>
        struct lowers_to_grouped_gemm : std::false_type {};
#ifdef PYTTN_BUILD_CUDA
        template <>
        struct lowers_to_grouped_gemm<cuda_backend> : std::true_type {};
#endif

        template <typename X>
        struct is_scaled : std::false_type {};
        template <typename V, typename A>
        struct is_scaled<scaled<V, A>> : std::true_type {};

        template <typename T, typename backend>
        class gemm_program
        {
        public:
            using dvt = typename traits<linalg::matrix<T, backend>>::device_value_type;
            using op_type = typename backend::transform_type;
            using int_type = typename traits<backend>::int_type;

            // the plan is a cache and the table belongs to its owner, so a copy starts empty
            gemm_program() = default;
            gemm_program(const gemm_program &) {}
            gemm_program &operator=(const gemm_program &) { m_plan.clear(); m_last_outputs.clear(); m_last_products.clear(); return *this; }

            // Evaluate the statements as one grouped gemm.  Returns false, having computed nothing, if one of them cannot be lowered.
            template <typename... Statements>
            bool run(Statements &...statements)
            {
                bool lowered = true;
                dispatch<backend>([&](auto)
                {
                    m_ok = true;
                    m_limits = grouped_gemm_small_limits();
                    m_outputs.clear(); m_output_refs.clear(); m_products.clear(); m_product_refs.clear();
                    m_arena_size = 0;
                    m_group = 0;
                    std::size_t remaining = sizeof...(Statements);
                    lowered = (lower(statements, --remaining == 0) && ...);
                    if (lowered){issue();}
                });
                if (lowered){(conjugate_result(statements), ...);}
                return lowered;
            }

        private:
            static constexpr std::size_t npos = std::size_t(-1);

            // a view's buffer, or (p null) the arena, at an element offset
            struct ref { void *p; std::size_t offset; };

            // A tensor of one instance: row major of the given shape at p, read transposed (rank 2) and/or conjugated, times
            // alpha.  Outputs [first, last) compute it; a view has none.
            struct operand
            {
                ref p{nullptr, 0};
                std::size_t rank = 0;
                std::array<std::size_t, 3> shape{{1, 1, 1}};
                bool trans = false, conj = false;
                T alpha = T(1.0);
                std::size_t first = 0, last = 0;
                bool computed() const { return first != last; }
            };

            // A gemm operand: the rows x cols matrix op(B) of the contiguous column major buffer B.
            struct matrix_operand
            {
                ref p;
                std::size_t rows, cols;
                op_type op;
                std::size_t ld() const { return (op == backend::op_n || op == backend::op_c) ? rows : cols; }
            };

            // Where a computed node writes: an arena buffer of its own, or, at the root of a sum, the statement's output, which
            // every instance adds into (slice by slice).
            struct target
            {
                bool shared;
                std::size_t group;
                ref base;
                std::size_t size;
            };

            struct output_record
            {
                std::size_t group;
                std::size_t m, n;
                T alpha;
                bool transposed;   // the column major output holds the transpose of the row major result
                bool operator==(const output_record &o) const { return group == o.group && m == o.m && n == o.n && alpha == o.alpha && transposed == o.transposed; }
            };

            struct product_record
            {
                std::size_t output, k, lda, ldb;
                op_type opA, opB;
                bool operator==(const product_record &o) const { return output == o.output && k == o.k && lda == o.lda && ldb == o.ldb && opA == o.opA && opB == o.opB; }
            };

            // ---------------------------------------------------------------- statements

            template <typename Out, typename A>
            bool lower(assignment<Out, sum_over<A>> &st, bool last)
            {
                const sum_over<A> &s = st.expr;
                // a conjugated result is only conjugated after the whole program, so no later statement may read it
                if (A::depth == 0 || s.I.n == 0 || (s.conjugate_result && !last)){return false;}
                target t{true, m_group + A::depth - 1, ref{static_cast<void *>(st.out.write()), 0}, st.out.size()};
                m_root.clear();
                for (std::size_t r = 0; r < s.I.n && m_ok; ++r){add(s.a, r, t, T(1.0));}
                m_group += A::depth;
                return m_ok;
            }

            template <typename Out, typename A>
            static void conjugate_result(assignment<Out, sum_over<A>> &st)
            {
                if (st.expr.conjugate_result){st.out = linalg::conj(st.out);}
            }

            // instance r of the root of a sum, times alpha, added into the shared outputs of t
            template <typename N>
            void add(const N &n, std::size_t r, target &t, const T &alpha)
            {
                if constexpr (is_scaled<N>::value){add(n.a, r, t, alpha * n.c(r));}
                else if constexpr (!N::is_view){contribute(n, r, t, alpha);}
                else{m_ok = false;}
            }

            // ---------------------------------------------------------------- views

            template <typename X>
            operand leaf(const X &x)
            {
                operand a;
                if constexpr (is_conjugated<X>::value){a = leaf(x.expression().obj()); a.conj = !a.conj;}
                else if constexpr (traits<X>::rank >= 1 && traits<X>::rank <= 3)
                {
                    a.p = ref{const_cast<void *>(static_cast<const void *>(x.read())), 0};
                    a.rank = traits<X>::rank;
                    for (std::size_t i = 0; i < a.rank; ++i){a.shape[i] = x.shape(i);}
                }
                else{m_ok = false;}
                return a;
            }

            template <typename C>
            operand value(const element<C> &n, std::size_t r) { return leaf(n.items[r]); }

            template <typename X>
            operand value(const constant<X> &n, std::size_t) { return leaf(n.value); }

            template <typename A, bool conjugate>
            operand value(const unary<A, conjugate> &n, std::size_t r)
            {
                operand a = value(n.a, r);
                if (conjugate){a.conj = !a.conj;}
                else if (a.rank == 2){a.trans = !a.trans;}
                else{m_ok = false;}
                return a;
            }

            template <typename V, typename A>
            operand value(const scaled<V, A> &n, std::size_t r)
            {
                operand a = value(n.a, r);
                if (a.computed()){scale(a, n.c(r));}
                else{a.alpha *= n.c(r);}
                return a;
            }

            template <typename A>
            operand value(const vectorised<A> &n, std::size_t r)
            {
                operand a = value(n.a, r);
                if (a.trans){m_ok = false;}
                a.shape = {{a.shape[0] * a.shape[1] * a.shape[2], 1, 1}};
                a.rank = 1;
                return a;
            }

            template <typename A, typename B>
            operand value(const product<A, B> &n, std::size_t r) { return computed(n, r); }

            template <typename A, typename B, std::size_t D>
            operand value(const contraction<A, B, D> &n, std::size_t r) { return computed(n, r); }

            template <typename A, typename M>
            operand value(const mode_contraction<A, M> &n, std::size_t r) { return computed(n, r); }

            template <typename N>
            operand computed(const N &n, std::size_t r)
            {
                target t{false, m_group + N::depth - 1, ref{nullptr, 0}, 0};
                return contribute(n, r, t, T(1.0));
            }

            // ---------------------------------------------------------------- computed nodes

            // a * b, with a vector on the left read as b^T a
            template <typename A, typename B>
            operand contribute(const product<A, B> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = value(n.a, r), b = value(n.b, r);
                if (!m_ok || a.rank == 3 || b.rank == 3 || (a.rank == 1 && b.rank == 1)){m_ok = false; return {};}
                const bool vector_left = a.rank == 1;
                const matrix_operand x = vector_left ? transpose(as_matrix(b)) : as_matrix(a);
                const matrix_operand y = vector_left ? as_matrix(a) : as_matrix(b);
                operand res = bind(t, (a.rank == 1 || b.rank == 1) ? 1 : 2, {{x.rows, y.cols, 1}});
                const T s = settle(t, alpha, a, b);
                multiply(output(t, 0, x.rows, y.cols, 0, s), x, y);
                return close(res);
            }

            // tensordot over the outer indices {0, 2} of two rank 3 tensors: one product per leading slice, summed
            template <typename A, typename B, std::size_t D>
            operand contribute(const contraction<A, B, D> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = value(n.a, r), b = value(n.b, r);
                bool split = false;
                if constexpr (D == 2){split = n.ia == axes(0, 2) && n.ib == axes(0, 2);}
                split = split && a.rank == 3 && b.rank == 3 && a.shape[0] == b.shape[0] && a.shape[2] == b.shape[2];
                const std::size_t nslices = a.shape[0], m = a.shape[1], nb = b.shape[1], k = a.shape[2];
                if (!m_ok || !split || !fits(m, nb, k, nslices)){m_ok = false; return {};}
                operand res = bind(t, 2, {{m, nb, 1}});
                const std::size_t o = output(t, 0, m, nb, 0, settle(t, alpha, a, b));
                for (std::size_t i = 0; i < nslices; ++i){multiply(o, as_matrix(slice(a, i)), transpose(as_matrix(slice(b, i))));}
                return close(res);
            }

            // contract_mode(a, m, 0): slice i of the result is m^T a_i
            template <typename A, typename M>
            operand contribute(const mode_contraction<A, M> &n, std::size_t r, target &t, const T &alpha)
            {
                operand a = value(n.a, r), b = value(n.m, r);
                if (!m_ok || a.rank != 3 || b.rank == 3 || n.mode != 0){m_ok = false; return {};}
                const matrix_operand mt = transpose(as_matrix(b));
                const std::size_t nslices = a.shape[0], d2 = a.shape[2], c = mt.rows;
                if (mt.cols != a.shape[1] || !fits(d2, c, mt.cols, nslices)){m_ok = false; return {};}
                operand res = bind(t, 3, {{nslices, c, d2}});
                const T s = settle(t, alpha, a, b);
                for (std::size_t i = 0; i < nslices; ++i){multiply(output(t, i, c, d2, i * c * d2, s), mt, as_matrix(slice(a, i)));}
                return close(res);
            }

            // ---------------------------------------------------------------- recording

            // whether a node whose instance is nslices products of m x n x k each goes to the grouped gemm
            bool fits(std::size_t m, std::size_t n, std::size_t k, std::size_t nslices) const
            {
                if (m == 0 || n == 0 || k == 0 || nslices == 0){return false;}
                return m_limits.small(m, n, k) && m * n * k <= m_limits.max_work / nslices;
            }

            // the result of a node in its target: a fresh arena buffer, or the shared output, which must have its size
            operand bind(target &t, std::size_t rank, const std::array<std::size_t, 3> &shape)
            {
                const std::size_t size = shape[0] * shape[1] * shape[2];
                if (t.shared){if (size != t.size){m_ok = false;}}
                else{t.base = ref{nullptr, m_arena_size}; m_arena_size += size;}
                operand res;
                res.p = t.base;
                res.rank = rank;
                res.shape = shape;
                res.first = m_outputs.size();
                return res;
            }

            operand close(operand res)
            {
                res.last = m_outputs.size();
                return res;
            }

            // The scale of a node's new outputs.  The outputs of a sum are shared by every instance, so an instance's scale is
            // moved onto the outputs of one of its computed operands instead.
            T settle(const target &t, T alpha, operand &a, operand &b)
            {
                alpha *= a.alpha * b.alpha;
                if (!t.shared || alpha == T(1.0)){return alpha;}
                operand &c = a.computed() ? a : b;
                if (!c.computed()){m_ok = false;}
                scale(c, alpha);
                return T(1.0);
            }

            void scale(operand &a, const T &c)
            {
                for (std::size_t o = a.first; o < a.last; ++o){m_outputs[o].alpha *= c;}
            }

            // The output computing slice k (a rows x cols matrix at element offset) of the target.  A single column is held as
            // it is, anything else as its transpose (the column major view of a row major matrix).
            std::size_t output(const target &t, std::size_t k, std::size_t rows, std::size_t cols, std::size_t offset, const T &alpha)
            {
                if (t.shared && k < m_root.size() && m_root[k] != npos){return m_root[k];}
                const bool transposed = cols != 1;
                m_outputs.push_back({t.group, transposed ? cols : rows, transposed ? rows : cols, alpha, transposed});
                m_output_refs.push_back(ref{t.base.p, t.base.offset + offset});
                if (t.shared)
                {
                    if (m_root.size() <= k){m_root.resize(k + 1, npos);}
                    m_root[k] = m_outputs.size() - 1;
                }
                return m_outputs.size() - 1;
            }

            // output o += x y
            void multiply(std::size_t o, matrix_operand x, matrix_operand y)
            {
                if (m_outputs[o].transposed){const matrix_operand yt = transpose(x); x = transpose(y); y = yt;}
                x = canonical(x);
                y = canonical(y);
                if (x.op == backend::op_c || y.op == backend::op_c || x.cols != y.rows || x.rows != m_outputs[o].m || y.cols != m_outputs[o].n){m_ok = false; return;}
                m_products.push_back({o, x.cols, x.ld(), y.ld(), x.op, y.op});
                m_product_refs.push_back({x.p, y.p});
            }

            static matrix_operand as_matrix(const operand &a)
            {
                if (a.rank == 1){return {a.p, a.shape[0], 1, a.conj ? backend::op_c : backend::op_n};}
                if (a.trans){return {a.p, a.shape[1], a.shape[0], a.conj ? backend::op_c : backend::op_n};}
                return {a.p, a.shape[0], a.shape[1], a.conj ? backend::op_h : backend::op_t};
            }

            static operand slice(const operand &a, std::size_t i)
            {
                operand s = a;
                s.rank = 2;
                s.shape = {{a.shape[1], a.shape[2], 1}};
                s.p.offset += i * a.shape[1] * a.shape[2];
                return s;
            }

            static matrix_operand transpose(matrix_operand x)
            {
                std::swap(x.rows, x.cols);
                if (x.op == backend::op_n){x.op = backend::op_t;}
                else if (x.op == backend::op_t){x.op = backend::op_n;}
                else if (x.op == backend::op_h){x.op = backend::op_c;}
                else{x.op = backend::op_h;}
                return x;
            }

            // a single row or column is read as a column, or as the conjugate transpose of a row when conjugated
            static matrix_operand canonical(matrix_operand x)
            {
                if (x.rows != 1 && x.cols != 1){return x;}
                x.op = (x.op == backend::op_n || x.op == backend::op_t) ? backend::op_n : backend::op_h;
                return x;
            }

            // ---------------------------------------------------------------- issue

            // Record the plan (unless it is the one of the last call) in emission order: group by group, each output in the order
            // it was made followed by its products; then fill and stage the pointer table and run the groups.
            void issue()
            {
                order_records();
                const bool same = m_plan.built() && m_outputs == m_last_outputs && m_products == m_last_products;
                if (!same)
                {
                    m_plan.clear();
                    std::size_t index = 0, g = 0;
                    for (std::size_t o : m_output_order)
                    {
                        for (; g < m_outputs[o].group; ++g){m_plan.end_group();}
                        const output_record &x = m_outputs[o];
                        m_plan.add_output(index++, int_type(x.m), int_type(x.n), int_type(x.m), dvt(x.alpha), dvt(0.0));
                        for (std::size_t q = m_product_begin[o]; q < m_product_begin[o + 1]; ++q, index += 2)
                        {
                            const product_record &y = m_products[m_product_order[q]];
                            m_plan.add_product(index, index + 1, int_type(y.k), int_type(y.lda), int_type(y.ldb), y.opA, y.opB);
                        }
                    }
                    for (; g < m_group; ++g){m_plan.end_group();}
                    m_plan.finalise(index, m_limits);
                    m_last_outputs = m_outputs;
                    m_last_products = m_products;
                }
                else{m_plan.ensure(m_limits);}

                if (m_arena.size() < m_arena_size){m_arena.resize(1, m_arena_size);}
                m_arena.set_scratch();
                dvt *arena = m_arena_size == 0 ? nullptr : static_cast<dvt *>(static_cast<void *>(m_arena.write()));
                auto at = [arena](const ref &x){return static_cast<void *>((x.p == nullptr ? arena : static_cast<dvt *>(x.p)) + x.offset);};

                void **p = m_table.host(m_plan.table_words());
                std::size_t index = 0;
                for (std::size_t o : m_output_order)
                {
                    p[index++] = at(m_output_refs[o]);
                    for (std::size_t q = m_product_begin[o]; q < m_product_begin[o + 1]; ++q)
                    {
                        p[index++] = at(m_product_refs[m_product_order[q]].a);
                        p[index++] = at(m_product_refs[m_product_order[q]].b);
                    }
                }
                m_table.stage(index, m_plan);
                for (std::size_t g = 0; g < m_plan.ngroups(); ++g){m_table.grouped(m_plan, g);}
                m_table.finish();
            }

            // outputs by group (stably) and the products of each output, in the order they were made
            void order_records()
            {
                const std::size_t no = m_outputs.size();
                m_output_order.resize(no);
                m_product_begin.assign(no + 1, 0);
                for (std::size_t o = 0; o < no; ++o){m_output_order[o] = o;}
                std::stable_sort(m_output_order.begin(), m_output_order.end(), [&](std::size_t i, std::size_t j){return m_outputs[i].group < m_outputs[j].group;});
                for (const product_record &y : m_products){++m_product_begin[y.output + 1];}
                for (std::size_t o = 0; o < no; ++o){m_product_begin[o + 1] += m_product_begin[o];}
                m_fill.assign(m_product_begin.begin(), m_product_begin.end() - 1);
                m_product_order.resize(m_products.size());
                for (std::size_t q = 0; q < m_products.size(); ++q){m_product_order[m_fill[m_products[q].output]++] = q;}
            }

            struct product_refs { ref a, b; };

            bool m_ok = true;
            grouped_gemm_limits m_limits;
            std::size_t m_group = 0, m_arena_size = 0;
            std::vector<std::size_t> m_root;
            std::vector<output_record> m_outputs, m_last_outputs;
            std::vector<ref> m_output_refs;
            std::vector<product_record> m_products, m_last_products;
            std::vector<product_refs> m_product_refs;
            std::vector<std::size_t> m_output_order, m_product_begin, m_product_order, m_fill;
            grouped_gemm_plan<dvt, backend> m_plan;
            ptr_batch_table<backend> m_table;
            linalg::matrix<T, backend> m_arena;
        };
    } // namespace indexed
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_LOWERING_HPP_
