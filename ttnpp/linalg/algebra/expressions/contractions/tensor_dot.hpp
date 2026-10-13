/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSOR_DOT_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSOR_DOT_HPP_

#include <type_traits>
#include <utility>
#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <vector>


#include "../permutations/transpose_expression.hpp"
#include "../permutations/tensor_transpose.hpp"

namespace linalg
{

    namespace expression_templates
    {
        template <typename a_type, typename b_type, size_t D>
        class sta_tensordot_expr_format
        {
            static_assert(traits<a_type>::rank >= D && traits<b_type>::rank >= D, "Failed to construct tensordot_expr object.  The two input tensor have rank larger than the contraction index arrays.");

        public:
            using a_tensor_type = a_type;
            using b_tensor_type = b_type;

            static constexpr size_t rank = traits<a_tensor_type>::rank + traits<b_tensor_type>::rank - (2 * D);
            static constexpr bool dynamic_rank = false;

            using backend_type = typename traits<a_tensor_type>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using shape_type = std::array<size_type, rank>;
            using inds_type = std::array<size_type, D>;

            using a_value_type = typename traits<a_tensor_type>::value_type;
            using b_value_type = typename traits<b_tensor_type>::value_type;
            using value_type = decltype(a_value_type() * b_value_type());

            using result_type = linalg::tensor<decltype(a_value_type() * b_value_type()), rank, backend_type>;

            using a_tensor_trans_type = linalg::tensor<typename std::remove_const<a_value_type>::type, traits<a_tensor_type>::rank, backend_type>;
            using b_tensor_trans_type = linalg::tensor<typename std::remove_const<b_value_type>::type, traits<b_tensor_type>::rank, backend_type>;

            // the shape and index containers are fixed size so there is nothing to resize
            template <typename Itype>
            static void resize(Itype & /*r*/, const size_type & /*d*/) {}

            static shape_type initial_shape() { return shape_type{{}}; }

            // a contraction over every index of both terms leaves no free indices at all.
            static void set_scalar_shape(shape_type & /*s*/) {}

            static size_type tensor_rank_a(const a_tensor_type & /*A*/) { return traits<a_tensor_type>::rank; }
            static size_type tensor_rank_b(const b_tensor_type & /*B*/) { return traits<b_tensor_type>::rank; }
        };

        // format policy used whenever either of the terms only has its rank determined at runtime
        template <typename a_type, typename b_type>
        class dyn_tensordot_expr_format
        {
        public:
            using a_tensor_type = a_type;
            using b_tensor_type = b_type;

            static constexpr size_t rank = 0;
            static constexpr bool dynamic_rank = true;

            using backend_type = typename traits<a_tensor_type>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using shape_type = std::vector<size_type>;
            using inds_type = std::vector<size_type>;

            using a_value_type = typename traits<a_tensor_type>::value_type;
            using b_value_type = typename traits<b_tensor_type>::value_type;
            using value_type = decltype(a_value_type() * b_value_type());

            using result_type = linalg::dynTensor<decltype(a_value_type() * b_value_type()), backend_type>;

            using a_tensor_trans_type = linalg::dynTensor<typename std::remove_const<a_value_type>::type, backend_type>;
            using b_tensor_trans_type = linalg::dynTensor<typename std::remove_const<b_value_type>::type, backend_type>;

            template <typename Itype>
            static void resize(Itype &r, const size_type &d) { r.resize(d); }

            static shape_type initial_shape() { return shape_type(); }

            // a contraction over every index of both terms leaves no free indices at all.
            static void set_scalar_shape(shape_type &s) { s.assign(1, 1); }

            static size_type tensor_rank_a(const a_tensor_type &A) { return A.tensor_rank(); }
            static size_type tensor_rank_b(const b_tensor_type &B) { return B.tensor_rank(); }
        };

        //how the tensordot is performed 
        enum class tensordot_strategy
        {
            materialise_gemm,   //transpose to use gemm
            batched_gemm        //use a batched contraction
        };

        //view into tensordot workspace
        template <typename T, typename backend>
        class tensordot_workspace_view : public dense_type
        {
        public:
            using value_type = T;
            using backend_type = backend;
            using size_type = typename traits<backend_type>::size_type;
            using device_value_type = typename device_type<T, backend_type>::type;
            using device_pointer = typename std::add_pointer<device_value_type>::type;
            using const_device_pointer = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;
            using shape_type = std::vector<size_type>;

            tensordot_workspace_view(device_pointer buf, const shape_type &_shape, const shape_type &_stride, size_type _totsize)
                : m_buffer(buf), m_shape(_shape), m_stride(_stride), m_totsize(_totsize) {}

            device_pointer buffer() { return m_buffer; }
            const_device_pointer buffer() const { return m_buffer; }
            const shape_type &shape() const { return m_shape; }
            const shape_type &stride() const { return m_stride; }
            const size_type &shape(size_type i) const { return m_shape[i]; }
            const size_type &stride(size_type i) const { return m_stride[i]; }
            const size_type &size() const { return m_totsize; }
            size_type tensor_rank() const { return static_cast<size_type>(m_shape.size()); }

            // the row major stride of a contiguous tensor of the given shape
            static shape_type contiguous_stride(const shape_type &_shape)
            {
                const size_type D = static_cast<size_type>(_shape.size());
                shape_type st(D, 1);
                for (size_type i = 1; i < D; ++i){st[D - (i + 1)] = _shape[D - i] * st[D - i];}
                return st;
            }

        protected:
            device_pointer m_buffer;
            const shape_type &m_shape;
            const shape_type &m_stride;
            size_type m_totsize;
        };

        // tensordot expression parameterised by a format policy
        template <typename format>
        class tensordot_expr<format, void> : public tensor_contraction_expression, public expression_base<tensordot_expr<format>, true>, public dense_type
        {
            using a_tensor_type = typename format::a_tensor_type;
            using b_tensor_type = typename format::b_tensor_type;

            static_assert(is_same_value<a_tensor_type, b_tensor_type>::value, "Failed to construct tensordot_expr object.  The two input tensors must have the same value_type.");
            static_assert(is_same_backend<a_tensor_type, b_tensor_type>::value, "Failed to construct tensordot_expr object.  The two input tensors must have the same backend type.");

            static_assert(is_dense<a_tensor_type>::value && is_dense<b_tensor_type>::value, "Failed to construct tensordot_expr object.  The two input tensor must both be dense tensors.");

            using a_value_type = typename format::a_value_type;
            using b_value_type = typename format::b_value_type;

        public:
            using format_type = format;
            using base_type = expression_base<tensordot_expr<format>, true>;
            static constexpr size_t rank = format::rank;
            static constexpr bool dynamic_rank = format::dynamic_rank;
            using backend_type = typename format::backend_type;
            using size_type = typename format::size_type;
            using shape_type = typename format::shape_type;
            using inds_type = typename format::inds_type;
            using ttype = typename backend_type::transform_type;

            using value_type = typename format::value_type;
            using result_type = typename format::result_type;

        protected:
            using a_tensor_trans_type = typename format::a_tensor_trans_type;
            using b_tensor_trans_type = typename format::b_tensor_trans_type;

            // the element type as the backend stores it
            using work_value_type = typename device_type<value_type, backend_type>::type;
            using work_pointer = typename std::add_pointer<work_value_type>::type;
            using const_work_pointer = typename std::add_pointer<typename std::add_const<work_value_type>::type>::type;

            using workspace_view_type = tensordot_workspace_view<value_type, backend_type>;

            // rank 2 views for gemm calls
            using a_mat_type = decltype(std::declval<const a_tensor_type &>().reinterpret_shape(std::declval<size_type>(), std::declval<size_type>()));
            using b_mat_type = decltype(std::declval<const b_tensor_type &>().reinterpret_shape(std::declval<size_type>(), std::declval<size_type>()));
            using product_type = matrix_matrix_product<a_mat_type, b_mat_type>;
            using product_value_type = typename product_type::value_type;

            // The buffers a permuted term is written into when no workspace has been bound.
            a_tensor_trans_type _trans_a;
            b_tensor_trans_type _trans_b;

            const a_tensor_type &_A;
            const b_tensor_type &_B;

            inds_type _Ainds;
            inds_type _Binds;

            size_type _D;

            bool _conjA = false;
            bool _conjB = false;

        public:
            template <typename icontainer1, typename icontainer2>
            tensordot_expr(const a_tensor_type &A, const b_tensor_type &B, const icontainer1 &cindsa, const icontainer2 &cindsb, bool conjA = false, bool conjB = false) : base_type(format::initial_shape()), _A(A), _B(B), _conjA(conjA), _conjB(conjB), m_coeff(value_type(1.0)), m_working(nullptr), m_working_size(0), m_conj_working(nullptr), m_conj_working_size(0)
            {
                ASSERT(cindsa.size() == cindsb.size(), "Failed to compute tensordot.  Contraction indices are not the same length.");
                _D = cindsa.size();

                format::resize(_Ainds, _D);
                format::resize(_Binds, _D);

                const size_type arank = format::tensor_rank_a(A);
                const size_type brank = format::tensor_rank_b(B);

                // check that the index arrays are all valid
                for (size_type i = 0; i < _D; ++i)
                {
                    ASSERT(cindsa[i] >= 0, "Failed to compute tensordot, A contraction index out of bounds.");
                    ASSERT(cindsb[i] >= 0, "Failed to compute tensordot, B contraction index out of bounds.");

                    _Ainds[i] = cindsa[i];
                    _Binds[i] = cindsb[i];

                    ASSERT(_Ainds[i] < arank, "Failed to compute tensordot, A contraction index out of bounds.");
                    ASSERT(_Binds[i] < brank, "Failed to compute tensordot, B contraction index out of bounds.");
                }
                {
                    std::set<size_type> sA(_Ainds.begin(), _Ainds.end());
                    std::set<size_type> sB(_Binds.begin(), _Binds.end());
                    ASSERT(sA.size() == _Ainds.size(), "Failed to compute tensordot, repeated A contraction index.");
                    ASSERT(sB.size() == _Binds.size(), "Failed to compute tensordot, repeated B contraction index.");
                }

                // work out the size of the final contracted array. This makes use of the numpy result order so the result indices will be ordered
                // uncontracted indices of A in order followed by uncontracted indices of B in order
                format::resize(this->m_shape, arank + brank - (2 * _D));
                size_type counter = 0;
                for (size_type i = 0; i < arank; ++i)
                {
                    if (std::find(_Ainds.begin(), _Ainds.end(), i) == _Ainds.end())
                    {
                        this->m_shape[counter] = A.shape(i);
                        ++counter;
                    }
                }
                for (size_type i = 0; i < brank; ++i)
                {
                    if (std::find(_Binds.begin(), _Binds.end(), i) == _Binds.end())
                    {
                        this->m_shape[counter] = B.shape(i);
                        ++counter;
                    }
                }

                //deal with the full contractions to scalar.
                if (counter == 0)
                {
                    format::set_scalar_shape(this->m_shape);
                }

                //set up the contraction plan
                CALL_AND_HANDLE(compute_plan(arank, brank), "Failed to construct tensordot_expr object.  Failed to plan the contraction.");
            }

            tensordot_expr(const tensordot_expr &o, const value_type &factor)
                : base_type(o.shape()), _A(o._A), _B(o._B), _Ainds(o._Ainds), _Binds(o._Binds), _D(o._D), _conjA(o._conjA), _conjB(o._conjB), m_coeff(o.m_coeff * factor), m_working(o.m_working), m_working_size(o.m_working_size), m_conj_working(o.m_conj_working), m_conj_working_size(o.m_conj_working_size), m_plan(o.m_plan)
            {
                m_plan.evaluated = false;
                m_plan.a_buffer = nullptr;
                m_plan.b_buffer = nullptr;
                m_cdesc_ready = o.m_cdesc_ready;
            }

            size_type ncontracted() const { return _D; }
            const a_tensor_type &Atensor() const { return _A; }
            const b_tensor_type &Btensor() const { return _B; }
            const inds_type &contraction_inds_A() const { return _Ainds; }
            const inds_type &contraction_inds_B() const { return _Binds; }
            const value_type &coeff() const { return m_coeff; }

        public:
            //a record of how the contraction will occur
            struct contraction_plan
            {
                bool evaluated = false;
                bool needs_transpose_a = true;
                bool needs_transpose_b = true;
                ttype opA = backend_type::op_t;
                ttype opB = backend_type::op_n;
                size_type m = 0;
                size_type n = 0;
                size_type k = 0;

                // whether each term enters the gemm transposed, and the extents of the two
                // rank 2 views as they are handed to it
                bool transA = true;
                bool transB = false;
                size_type arows = 0;
                size_type acols = 0;
                size_type brows = 0;
                size_type bcols = 0;

                // the number of elements each term stores.
                size_type asize = 0;
                size_type bsize = 0;

                //the startegy used for evaluating the gemm
                tensordot_strategy strategy = tensordot_strategy::materialise_gemm;
                size_type batch = 0;
                size_type kbatch = 0;
                size_type stride_a = 0;
                size_type stride_b = 0;

                // cuda backend only: the transpose free batched description, used when every operand of the call is host resident
                // (the device route is a single cutensor contraction and never looks at it)
                bool host_batched = false;
                ttype hb_opA = backend_type::op_n;
                ttype hb_opB = backend_type::op_t;
                size_type hb_batch = 0;
                size_type hb_kbatch = 0;
                size_type hb_stride_a = 0;
                size_type hb_stride_b = 0;

                // whether gemm needs a workspace for evaluating the conjugate
                bool conj_workspace = false;
                bool conj_workspace_on_a = false;

                std::vector<size_type> aperm;
                std::vector<size_type> bperm;
                std::vector<size_type> ashape;
                std::vector<size_type> bshape;
                std::vector<size_type> astride;
                std::vector<size_type> bstride;

                // the buffers the last evaluation actually read the two terms out of. 
                const void *a_buffer = nullptr;
                const void *b_buffer = nullptr;

                //The equivalent cutensor description of the plan
                std::vector<std::int64_t> cextA, cstrA;
                std::vector<std::int32_t> cmodeA;
                std::vector<std::int64_t> cextB, cstrB;
                std::vector<std::int32_t> cmodeB;
                std::vector<std::int64_t> cextC, cstrC;
                std::vector<std::int32_t> cmodeC;
            };

            const contraction_plan &plan() const { return m_plan; }

        public:

            // elements needed for the permuted copies of the terms, on the gemm route
            size_type gemm_transposition_working_size() const
            {
                return (m_plan.needs_transpose_a ? m_plan.asize : 0) + (m_plan.needs_transpose_b ? m_plan.bsize : 0);
            }

            // elements needed for the conjugation workspace, zero when the gemm does not need one
            size_type gemm_conjugation_working_size() const
            {
                if (!m_plan.conj_workspace){return 0;}
                return m_plan.conj_workspace_on_a ? m_plan.asize : m_plan.bsize;
            }

            // elements a single buffer has to provide to cover the whole gemm route
            size_type gemm_working_size() const { return gemm_transposition_working_size() + gemm_conjugation_working_size(); }

            size_type transposition_working_size() const
            {
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    // inside a host scope the call runs as gemm (no cutensor), so the cutensor plan cache is not consulted
                    if (backend_algebra<backend_type>::host_scope()){return gemm_transposition_working_size();}
                    return cutensor_working_size();
                }
#endif
                return gemm_transposition_working_size();
            }

            size_type conjugation_working_size() const
            {
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value){return 0;}
#endif
                return gemm_conjugation_working_size();
            }

            // elements a single buffer has to provide to cover the whole contraction
            size_type working_size() const { return transposition_working_size() + conjugation_working_size(); }

            bool requires_workspace() const { return working_size() != 0; }

            size_type host_batched_working_size() const
            {
                if (!m_plan.host_batched){return 0;}
                return gemm_transposition_working_size() + ((is_complex<value_type>::value && _conjA) ? m_plan.asize : 0);
            }

            size_type bound_workspace_size() const { return std::max(std::max(working_size(), gemm_working_size()), host_batched_working_size()); }

            template <typename working_type>
            tensordot_expr &bind_workspace(working_type &working)
            {
                static_assert(is_dense<working_type>(), "Failed to bind a tensordot workspace.  The input temporary object type is not a dense tensor.");
                static_assert(std::is_same<typename std::remove_cv<typename working_type::value_type>::type, value_type>::value, "Failed to bind a tensordot workspace.  The working_type tensor must have the same value_type as the input tensors.");
                static_assert(std::is_same<typename working_type::backend_type, backend_type>::value, "Failed to bind a tensordot workspace.  The working_type tensor must have the same backend_type as the input tensors.");
                try
                {
                    ASSERT(m_working == nullptr, "A working buffer has already been bound.");

                    const size_type required = (m_conj_working != nullptr) ? transposition_working_size() : working_size();
                    ASSERT(working.size() >= required, "The workspace array is not large enough to store the temporary objects.");
                    m_working = working.buffer();
                    m_working_size = working.size();
                    return *this;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to bind workspace buffer.");
                }
            }

            void unbind_workspace()
            {
                m_working = nullptr;
                m_working_size = 0;
            }

            template <typename conj_type>
            tensordot_expr &bind_conjugate_workspace(conj_type &cworking)
            {
                static_assert(is_dense<conj_type>(), "Failed to bind a tensordot conjugation workspace.  The input temporary object type is not a dense tensor.");
                static_assert(std::is_same<typename std::remove_cv<typename conj_type::value_type>::type, value_type>::value, "Failed to bind a tensordot conjugation workspace.  The conj_type tensor must have the same value_type as the input tensors.");
                static_assert(std::is_same<typename conj_type::backend_type, backend_type>::value, "Failed to bind a tensordot conjugation workspace.  The conj_type tensor must have the same backend_type as the input tensors.");
                try
                {
                    ASSERT(m_conj_working == nullptr, "A conjugate workspace buffer has already been bound.");
                    ASSERT(cworking.size() >= conjugation_working_size(), "The conjugate workspace array is not large enough to store the temporary objects.");
                    m_conj_working = cworking.buffer();
                    m_conj_working_size = cworking.size();
                    return *this;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to bind conjugate workspace buffer.");
                }
            }

            void unbind_conjugate_workspace()
            {
                m_conj_working = nullptr;
                m_conj_working_size = 0;
            }

        public:
            // function for evaluating the tensordot expression.  
            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value && (array_type::rank != 0 || is_dynamic_rank<array_type>::value), void>::type applicative(array_type &res, value_type beta = value_type(0.0), value_type coeff_scale = value_type(1.0))
            {
                apply_impl(res, beta, coeff_scale, std::integral_constant<bool, format::dynamic_rank>());
            }

            // res += expr and res -= expr.  
            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value && (array_type::rank != 0 || is_dynamic_rank<array_type>::value), void>::type addition_applicative(array_type &res, value_type coeff_scale = value_type(1.0))
            {
                CALL_AND_HANDLE(assert_result_shape(res), "Failed to addition assign tensordot.");
                apply_impl(res, value_type(1.0), coeff_scale, std::integral_constant<bool, format::dynamic_rank>());
            }

            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value && (array_type::rank != 0 || is_dynamic_rank<array_type>::value), void>::type subtraction_applicative(array_type &res, value_type coeff_scale = value_type(1.0))
            {
                CALL_AND_HANDLE(assert_result_shape(res), "Failed to subtraction assign tensordot.");
                apply_impl(res, value_type(1.0), -coeff_scale, std::integral_constant<bool, format::dynamic_rank>());
            }

        protected:
            //functions to see whether we can avoid performing the transpose
            static bool block_order(const inds_type &cinds, size_type D, size_type offset, std::vector<size_type> &order)
            {
                order.assign(D, 0);
                std::vector<bool> filled(D, false);
                for (size_type i = 0; i < D; ++i)
                {
                    const size_type c = cinds[i];
                    if (c < offset || (c - offset) >= D){return false;}
                    const size_type slot = c - offset;
                    if (filled[slot]){return false;}
                    filled[slot] = true;
                    order[slot] = i;
                }
                return true;
            }

            static bool is_block(const inds_type &cinds, const std::vector<size_type> &order, size_type D, size_type offset)
            {
                for (size_type i = 0; i < D; ++i){if (cinds[order[i]] != offset + i){return false;}}
                return true;
            }

            //function for splitting for use with batched gemm
            static size_type split_block(const inds_type &cinds, size_type D, size_type trank)
            {
                if (D < 2 || trank < D + 1){return 0;}

                std::vector<size_type> sorted(D);
                for (size_type i = 0; i < D; ++i){sorted[i] = cinds[i];}
                std::sort(sorted.begin(), sorted.end());

                size_type p = 0;
                while (p < D && sorted[p] == p){++p;}
                if (p == 0 || p == D){return 0;}

                const size_type q = D - p;
                for (size_type i = 0; i < q; ++i){if (sorted[p + i] != trank - q + i){return 0;}}
                return p;
            }

            //whether the two tensor splits agree for the batching
            static bool splits_agree(const inds_type &acinds, const inds_type &bcinds, size_type D, size_type p, size_type arank, size_type brank)
            {
                for (size_type i = 0; i < D; ++i)
                {
                    const bool alead = (acinds[i] < p);
                    const bool blead = (bcinds[i] < p);
                    if (alead != blead){return false;}
                    if (alead){if (acinds[i] != bcinds[i]){return false;}}
                    else{if (arank - acinds[i] != brank - bcinds[i]){return false;}}
                }
                return true;
            }

            // Whether batching is available on the current backendn
            static constexpr bool batched_strategy_available()
            {
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value){return false;}
#endif
                return true;
            }

            // The permutation that brings the contracted indices of an term to the front of the tensor
            static std::vector<size_type> contraction_first_order(const inds_type &cinds, const std::vector<size_type> &order, size_type D, size_type trank)
            {
                std::vector<size_type> perm;
                perm.reserve(trank);
                for (size_type i = 0; i < D; ++i){perm.push_back(cinds[order[i]]);}
                for (size_type i = 0; i < trank; ++i)
                {
                    if (std::find(perm.begin(), perm.end(), i) == perm.end()){perm.push_back(i);}
                }
                return perm;
            }

            void compute_plan(size_type arank, size_type brank)
            {
                size_type k = 1;
                for (size_type i = 0; i < _D; ++i){k *= _A.shape(_Ainds[i]);}

                m_plan.k = k;
                m_plan.asize = _A.size();
                m_plan.bsize = _B.size();
                m_plan.m = (k == 0 ? 0 : m_plan.asize / k);
                m_plan.n = (k == 0 ? 0 : m_plan.bsize / k);

                const size_type m = m_plan.m;
                const size_type n = m_plan.n;

                // choose the order in which the contracted modes are enumerated
                std::vector<size_type> order(_D);
                for (size_type i = 0; i < _D; ++i){order[i] = i;}

                //see if we can skip transposes
                std::vector<size_type> aorder, border;
                const bool a_can_skip_transpose = block_order(_Ainds, _D, 0, aorder) || block_order(_Ainds, _D, arank - _D, aorder);
                const bool b_can_skip_transpose = block_order(_Binds, _D, 0, border) || block_order(_Binds, _D, brank - _D, border);

                if (a_can_skip_transpose && b_can_skip_transpose){order = (aorder == border || m >= n) ? aorder : border;}
                else if (a_can_skip_transpose){order = aorder;}
                else if (b_can_skip_transpose){order = border;}

                // work out the layout of each term under that order.
                const bool a_front = is_block(_Ainds, order, _D, 0);
                const bool a_back = !a_front && is_block(_Ainds, order, _D, arank - _D);
                const bool b_front = is_block(_Binds, order, _D, 0);
                const bool b_back = !b_front && is_block(_Binds, order, _D, brank - _D);

                m_plan.needs_transpose_a = !(a_front || a_back);
                m_plan.needs_transpose_b = !(b_front || b_back);

                m_plan.transA = !a_back;
                m_plan.transB = b_back;

                m_plan.arows = m_plan.transA ? k : m;
                m_plan.acols = m_plan.transA ? m : k;
                m_plan.brows = m_plan.transB ? n : k;
                m_plan.bcols = m_plan.transB ? k : n;

                m_plan.strategy = tensordot_strategy::materialise_gemm;
                m_plan.batch = 0;
                m_plan.kbatch = 0;
                m_plan.stride_a = 0;
                m_plan.stride_b = 0;
                // set up batching behaviour
                if constexpr (batched_strategy_available())
                {
                    const size_type ap = split_block(_Ainds, _D, arank);
                    const size_type bp = (ap == 0) ? 0 : split_block(_Binds, _D, brank);
                    if (ap != 0 && ap == bp && splits_agree(_Ainds, _Binds, _D, ap, arank, brank))
                    {
                        // the batch index is the leading block
                        size_type nbatch = 1;
                        for (size_type i = 0; i < ap; ++i){nbatch *= _A.shape(i);}

                        if (nbatch != 0 && k % nbatch == 0)
                        {
                            m_plan.strategy = tensordot_strategy::batched_gemm;
                            m_plan.batch = nbatch;
                            m_plan.kbatch = k / nbatch;
                            m_plan.needs_transpose_a = false;
                            m_plan.needs_transpose_b = false;
                            m_plan.transA = false;
                            m_plan.transB = true;
                            m_plan.arows = m;
                            m_plan.acols = m_plan.kbatch;
                            m_plan.brows = n;
                            m_plan.bcols = m_plan.kbatch;
                            m_plan.stride_a = m * m_plan.kbatch;
                            m_plan.stride_b = n * m_plan.kbatch;
                        }
                    }
                }

#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    const size_type ap = split_block(_Ainds, _D, arank);
                    const size_type bp = (ap == 0) ? 0 : split_block(_Binds, _D, brank);
                    if (ap != 0 && ap == bp && splits_agree(_Ainds, _Binds, _D, ap, arank, brank) && m_plan.asize != 0 && m_plan.bsize != 0)
                    {
                        size_type nbatch = 1;
                        for (size_type i = 0; i < ap; ++i){nbatch *= _A.shape(i);}
                        if (nbatch != 0 && k % nbatch == 0)
                        {
                            m_plan.host_batched = true;
                            m_plan.hb_batch = nbatch;
                            m_plan.hb_kbatch = k / nbatch;
                            m_plan.hb_stride_a = m * m_plan.hb_kbatch;
                            m_plan.hb_stride_b = n * m_plan.hb_kbatch;
                            m_plan.hb_opA = _conjA ? backend_type::op_c : backend_type::op_n;
                            m_plan.hb_opB = _conjB ? backend_type::op_h : backend_type::op_t;
                        }
                    }
                }
#endif

                // set up the operation flags
                m_plan.opA = m_plan.transA ? (_conjA ? backend_type::op_h : backend_type::op_t) : (_conjA ? backend_type::op_c : backend_type::op_n);
                m_plan.opB = m_plan.transB ? (_conjB ? backend_type::op_h : backend_type::op_t) : (_conjB ? backend_type::op_c : backend_type::op_n);

                const bool a_needs_workspace = (m_plan.opA == backend_type::op_c);
                const bool b_needs_workspace = (m_plan.opB == backend_type::op_c);
                m_plan.conj_workspace = is_complex<value_type>::value && (a_needs_workspace != b_needs_workspace);
                m_plan.conj_workspace_on_a = a_needs_workspace;

                // now get the permutations ready
                m_plan.aperm.clear();
                m_plan.ashape.clear();
                m_plan.astride.clear();
                m_plan.bperm.clear();
                m_plan.bshape.clear();
                m_plan.bstride.clear();
                if (m_plan.needs_transpose_a)
                {
                    CALL_AND_HANDLE(m_plan.aperm = contraction_first_order(_Ainds, order, _D, arank), "Failed to compute tensordot.  Failed to construct the permutation of the left term.");
                    m_plan.ashape.resize(arank);
                    for (size_type i = 0; i < arank; ++i){m_plan.ashape[i] = _A.shape(m_plan.aperm[i]);}
                    m_plan.astride = workspace_view_type::contiguous_stride(m_plan.ashape);
                }
                if (m_plan.needs_transpose_b)
                {
                    CALL_AND_HANDLE(m_plan.bperm = contraction_first_order(_Binds, order, _D, brank), "Failed to compute tensordot.  Failed to construct the permutation of the right term.");
                    m_plan.bshape.resize(brank);
                    for (size_type i = 0; i < brank; ++i){m_plan.bshape[i] = _B.shape(m_plan.bperm[i]);}
                    m_plan.bstride = workspace_view_type::contiguous_stride(m_plan.bshape);
                }

#ifdef PYTTN_BUILD_CUDA
                // set up the cutensor description if running with cuda.
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    // the cutensor description (about a dozen small vectors) is built lazily: a host resident call never needs it
                    m_cdesc_ready = false;
                }
#endif
            }

            // the row major stride of a contiguous tensor of the given (int64) extents
            static std::vector<std::int64_t> contiguous_stride_64(const std::vector<std::int64_t> &ext)
            {
                const size_t D = ext.size();
                std::vector<std::int64_t> st(D, 1);
                for (size_t i = 1; i < D; ++i){st[D - (i + 1)] = ext[D - i] * st[D - i];}
                return st;
            }

            void ensure_cutensor_description() const
            {
                if (m_cdesc_ready){return;}
                const_cast<tensordot_expr *>(this)->compute_cutensor_description(format::tensor_rank_a(_A), format::tensor_rank_b(_B));
                m_cdesc_ready = true;
            }

            //setup cutensor description
            void compute_cutensor_description(size_type arank, size_type brank)
            {
                m_plan.cextA.resize(arank);
                m_plan.cmodeA.assign(arank, 0);
                m_plan.cextB.resize(brank);
                m_plan.cmodeB.assign(brank, 0);
                m_plan.cextC.clear();
                m_plan.cmodeC.clear();

                for (size_type i = 0; i < arank; ++i){m_plan.cextA[i] = static_cast<std::int64_t>(_A.shape(i));}
                for (size_type i = 0; i < brank; ++i){m_plan.cextB[i] = static_cast<std::int64_t>(_B.shape(i));}

                std::int32_t next = 1;
                for (size_type i = 0; i < _D; ++i)
                {
                    const std::int32_t label = next++;
                    m_plan.cmodeA[_Ainds[i]] = label;
                    m_plan.cmodeB[_Binds[i]] = label;
                }
                for (size_type i = 0; i < arank; ++i)
                {
                    if (std::find(_Ainds.begin(), _Ainds.end(), i) == _Ainds.end())
                    {
                        const std::int32_t label = next++;
                        m_plan.cmodeA[i] = label;
                        m_plan.cmodeC.push_back(label);
                        m_plan.cextC.push_back(m_plan.cextA[i]);
                    }
                }
                for (size_type i = 0; i < brank; ++i)
                {
                    if (std::find(_Binds.begin(), _Binds.end(), i) == _Binds.end())
                    {
                        const std::int32_t label = next++;
                        m_plan.cmodeB[i] = label;
                        m_plan.cmodeC.push_back(label);
                        m_plan.cextC.push_back(m_plan.cextB[i]);
                    }
                }

                // A full contraction leaves cuTENSOR with no result mode at all so we append A and C with an additional size 1 mode
                if (m_plan.cmodeC.empty())
                {
                    const std::int32_t label = next++;
                    m_plan.cmodeA.push_back(label);
                    m_plan.cextA.push_back(1);
                    m_plan.cmodeC.push_back(label);
                    m_plan.cextC.push_back(1);
                }

                m_plan.cstrA = contiguous_stride_64(m_plan.cextA);
                m_plan.cstrB = contiguous_stride_64(m_plan.cextB);
                m_plan.cstrC = contiguous_stride_64(m_plan.cextC);
            }

            // tcheck that the result shape is correct
            template <typename array_type>
            void assert_result_shape(const array_type &res) const
            {
                ASSERT(static_cast<size_type>(res.tensor_rank()) == static_cast<size_type>(this->m_shape.size()), "The result object does not have the same rank as the contraction.");
                for (size_type i = 0; i < static_cast<size_type>(this->m_shape.size()); ++i)
                {
                    ASSERT(res.shape(i) == this->m_shape[i], "The result object does not have the same shape as the contraction.");
                }
            }

            // Evaluate the contraction
            template <typename array_type>
            void apply_contraction(array_type &res, value_type beta, value_type coeff_scale)
            {
                ASSERT(res.buffer() != _A.buffer() && res.buffer() != _B.buffer(), "tensordot does not support inplace products.");

                for (size_type i = 0; i < _D; ++i){ASSERT(_A.shape(_Ainds[i]) == _B.shape(_Binds[i]), "Failed to compute tensordot.  Tensor dimensions are incompatible.");}
                if (m_working != nullptr){ASSERT(m_working_size >= ((m_conj_working != nullptr) ? transposition_working_size() : working_size()), "Failed to compute tensordot.  The bound workspace is not large enough to store the temporary objects.");}
                if (m_conj_working != nullptr){ASSERT(m_conj_working_size >= conjugation_working_size(), "Failed to compute tensordot.  The bound conjugation workspace is not large enough to store the temporary objects.");}

#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    // all operands host resident: cutensor cannot run, and the gemm route would materialise both permutations.  Take the transpose free batched route (what the blas backend does)
                    if (m_plan.host_batched && backend_algebra<backend_type>::host_resident(res.buffer(), _A.buffer(), _B.buffer()))
                    {
                        CALL_AND_RETHROW(apply_batched_impl(res, beta, coeff_scale, m_plan.hb_opA, m_plan.hb_opB, m_plan.hb_batch, m_plan.hb_kbatch, m_plan.hb_stride_a, m_plan.hb_stride_b));
                        return;
                    }
                    bool done = false;
                    CALL_AND_HANDLE(done = apply_contraction_cutensor(res, beta, coeff_scale), "Failed to compute tensordot.");
                    if (done){return;}
                }
#endif
                CALL_AND_RETHROW(apply_contraction_gemm(res, beta, coeff_scale));
            }

#ifdef PYTTN_BUILD_CUDA
            //direct cuTENSOR contraction
            template <typename array_type>
            bool apply_contraction_cutensor(array_type &res, value_type beta, value_type coeff_scale)
            {
                ensure_cutensor_description();
                if (m_plan.asize == 0 || m_plan.bsize == 0){return false;}

                const const_work_pointer aptr = _A.buffer();
                const const_work_pointer bptr = _B.buffer();
                const work_pointer cptr = res.buffer();

                const work_value_type alpha = to_device_scalar(m_coeff * coeff_scale);
                const work_value_type dbeta = to_device_scalar(beta);

                bool done = false;
                CALL_AND_HANDLE(done = backend_algebra<backend_type>::tensordot_contract(
                                    aptr, m_plan.cextA, m_plan.cstrA, m_plan.cmodeA, _conjA,
                                    bptr, m_plan.cextB, m_plan.cstrB, m_plan.cmodeB, _conjB,
                                    cptr, m_plan.cextC, m_plan.cstrC, m_plan.cmodeC,
                                    alpha, dbeta,
                                    static_cast<void *>(m_working), m_working_size * sizeof(work_value_type)),
                                "Failed to evaluate the cutensor contraction.");

                if (done)
                {
                    m_plan.evaluated = true;
                    m_plan.a_buffer = static_cast<const void *>(aptr);
                    m_plan.b_buffer = static_cast<const void *>(bptr);
                }
                return done;
            }

            // The plan's workspace requirement
            size_type cutensor_working_size() const
            {
                ensure_cutensor_description();
                if (!m_cutensor_ws_known)
                {
                    std::size_t bytes = 0;
                    const const_work_pointer aptr = _A.buffer();
                    const const_work_pointer bptr = _B.buffer();
                    CALL_AND_HANDLE(bytes = backend_algebra<backend_type>::tensordot_workspace(
                                        aptr, m_plan.cextA, m_plan.cstrA, m_plan.cmodeA, _conjA,
                                        bptr, m_plan.cextB, m_plan.cstrB, m_plan.cmodeB, _conjB,
                                        static_cast<const_work_pointer>(nullptr), m_plan.cextC, m_plan.cstrC, m_plan.cmodeC),
                                    "Failed to size the cutensor contraction workspace.");
                    m_cutensor_ws = (bytes + sizeof(work_value_type) - 1) / sizeof(work_value_type);
                    m_cutensor_ws_known = true;
                }
                return m_cutensor_ws;
            }
#endif


            static work_value_type to_device_scalar(const value_type &v)
            {
                if constexpr (is_complex<value_type>::value){return work_value_type(v.real(), v.imag());}
                else{return work_value_type(v);}
            }

            //Batched evaluation avoiding transpose
            template <typename array_type>
            void apply_contraction_batched(array_type &res, value_type beta, value_type coeff_scale)
            {
                CALL_AND_RETHROW(apply_batched_impl(res, beta, coeff_scale, m_plan.opA, m_plan.opB, m_plan.batch, m_plan.kbatch, m_plan.stride_a, m_plan.stride_b));
            }

            template <typename array_type>
            void apply_batched_impl(array_type &res, value_type beta, value_type coeff_scale, ttype opA, ttype opB, size_type pbatch, size_type pkbatch, size_type pstride_a, size_type pstride_b)
            {
                const value_type coeff = m_coeff * coeff_scale;

                const_work_pointer aptr = _A.buffer();
                const_work_pointer bptr = _B.buffer();

                linalg::tensor<value_type, 1, backend_type> conj_owned;
                if (opA == backend_type::op_c)
                {
                    if constexpr (is_complex<value_type>::value)
                    {
                        const size_type csize = m_plan.asize;
                        work_pointer cbuff = nullptr;
                        if (m_conj_working != nullptr && m_conj_working_size >= csize){cbuff = m_conj_working;}
                        else if (m_working != nullptr && m_working_size >= gemm_transposition_working_size() + csize){cbuff = m_working + gemm_transposition_working_size();}
                        else
                        {
                            CALL_AND_HANDLE(conj_owned.resize(csize), "Failed to compute tensordot.  Failed to allocate the conjugation workspace.");
                            cbuff = conj_owned.buffer();
                        }
                        CALL_AND_HANDLE(backend_algebra<backend_type>::complex_conjugate(csize, aptr, cbuff), "Failed to compute tensordot.  Failed to conjugate the left term.");
                        aptr = static_cast<const_work_pointer>(cbuff);
                    }
                    opA = backend_type::op_n;
                }

                m_plan.evaluated = true;
                m_plan.a_buffer = static_cast<const void *>(aptr);
                m_plan.b_buffer = static_cast<const void *>(bptr);

                const work_value_type alpha_dev = to_device_scalar(coeff);
                const work_value_type beta_dev = to_device_scalar(beta);
                CALL_AND_HANDLE(
                    backend_algebra<backend_type>::outer_contract(
                        opB, opA, m_plan.n, m_plan.m, pkbatch,
                        alpha_dev,
                        bptr, pkbatch, pstride_b,
                        aptr, pkbatch, pstride_a,
                        beta_dev,
                        static_cast<work_pointer>(nullptr), m_plan.n, m_plan.m * m_plan.n,
                        pbatch, res.buffer()),
                    "Failed to compute tensordot.  Failed to evaluate the batched contraction.");
            }

            template <typename array_type>
            void apply_contraction_gemm(array_type &res, value_type beta, value_type coeff_scale)
            {
                if (m_plan.strategy == tensordot_strategy::batched_gemm)
                {
                    CALL_AND_RETHROW(apply_contraction_batched(res, beta, coeff_scale));
                    return;
                }

                work_pointer working = m_working;
                if (working != nullptr && m_working_size < ((m_conj_working != nullptr) ? gemm_transposition_working_size() : gemm_working_size())){working = nullptr;}

                const bool copy_a = m_plan.needs_transpose_a;
                const bool copy_b = m_plan.needs_transpose_b;

                const size_type arows = m_plan.arows;
                const size_type acols = m_plan.acols;
                const size_type brows = m_plan.brows;
                const size_type bcols = m_plan.bcols;

                // the layout of a bound workspace - see the workspace protocol above
                const size_type off_b = copy_a ? m_plan.asize : 0;
                const size_type off_conj = gemm_transposition_working_size();

                const_work_pointer aptr = nullptr;
                const_work_pointer bptr = nullptr;

                if (copy_a)
                {
                    if (working != nullptr)
                    {
                        workspace_view_type win(working, m_plan.ashape, m_plan.astride, m_plan.asize);
                        CALL_AND_HANDLE(tensor_transpose_expression<a_tensor_type>(_A, m_plan.aperm).applicative(win), "Failed to compute tensordot.  Failed to permute the left term.");
                        aptr = win.buffer();
                    }
                    else
                    {
                        CALL_AND_HANDLE(_trans_a = tensor_transpose_expression<a_tensor_type>(_A, m_plan.aperm), "Failed to compute tensordot.  Failed to permute the left term.");
                        aptr = _trans_a.buffer();
                    }
                }
                else{aptr = _A.buffer();}

                if (copy_b)
                {
                    if (working != nullptr)
                    {
                        workspace_view_type win(working + off_b, m_plan.bshape, m_plan.bstride, m_plan.bsize);
                        CALL_AND_HANDLE(tensor_transpose_expression<b_tensor_type>(_B, m_plan.bperm).applicative(win), "Failed to compute tensordot.  Failed to permute the right term.");
                        bptr = win.buffer();
                    }
                    else
                    {
                        CALL_AND_HANDLE(_trans_b = tensor_transpose_expression<b_tensor_type>(_B, m_plan.bperm), "Failed to compute tensordot.  Failed to permute the right term.");
                        bptr = _trans_b.buffer();
                    }
                }
                else{bptr = _B.buffer();}

                // set up the matrix views
                a_mat_type amat(m_plan.asize, true, aptr, arows, acols);
                b_mat_type bmat(m_plan.bsize, true, bptr, brows, bcols);

                m_plan.evaluated = true;
                m_plan.a_buffer = static_cast<const void *>(aptr);
                m_plan.b_buffer = static_cast<const void *>(bptr);

                // now set up the gemm
                product_type prod(static_cast<product_value_type>(m_coeff), amat, bmat, m_plan.transA, m_plan.transB, _conjA, _conjB);

                // set up the conjugate workspace if we need to evaluate the conjugate of a tensor
                linalg::tensor<product_value_type, 2, backend_type> conj_owned;
                if (m_plan.conj_workspace)
                {
                    const size_type crows = m_plan.conj_workspace_on_a ? arows : brows;
                    const size_type ccols = m_plan.conj_workspace_on_a ? acols : bcols;

                    work_pointer cbuff = nullptr;
                    if (m_conj_working != nullptr){cbuff = m_conj_working;}
                    else if (working != nullptr){cbuff = working + off_conj;}

                    if (cbuff != nullptr)
                    {
                        reinterpreted_tensor<product_value_type, 2, backend_type> conj_view(crows * ccols, true, cbuff, crows, ccols);
                        CALL_AND_HANDLE(prod.bind_conjugate_workspace(conj_view), "Failed to compute tensordot.  Failed to bind the conjugation workspace.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(conj_owned.resize(crows, ccols), "Failed to compute tensordot.  Failed to allocate the conjugation workspace.");
                        CALL_AND_HANDLE(prod.bind_conjugate_workspace(conj_owned), "Failed to compute tensordot.  Failed to bind the conjugation workspace.");
                    }
                }

                auto resmat = res.reinterpret_shape(m_plan.m, m_plan.n);
                CALL_AND_HANDLE(prod.applicative(resmat, static_cast<product_value_type>(beta), static_cast<product_value_type>(coeff_scale)), "Failed to compute tensordot.  Failed to evaluate the matrix product.");
            }

            //The actual evaluations
            template <typename array_type>
            void apply_impl(array_type &res, value_type beta, value_type coeff_scale, std::true_type){CALL_AND_RETHROW(apply_contraction(res, beta, coeff_scale));}

            template <typename array_type>
            void apply_impl(array_type &res, value_type beta, value_type coeff_scale, std::false_type){CALL_AND_RETHROW(apply_contraction(res, beta, coeff_scale));}

        protected:
            value_type m_coeff;

            work_pointer m_working;
            size_type m_working_size;
            work_pointer m_conj_working;
            size_type m_conj_working_size;

            contraction_plan m_plan;

            mutable bool m_cutensor_ws_known = false;
            mutable bool m_cdesc_ready = false;
            mutable size_type m_cutensor_ws = 0;

        }; // tensordot

        template <typename a_tensor_type, typename b_tensor_type, typename i1_type, typename i2_type>
        class tensordot_format
        {
        public:
            using type = dyn_tensordot_expr_format<a_tensor_type, b_tensor_type>;
        };

        template <typename a_tensor_type, typename b_tensor_type, typename i1type, typename i2type, size_t D>
        class tensordot_format<a_tensor_type, b_tensor_type, std::array<i1type, D>, std::array<i2type, D>>
        {
        public:
            using type = typename std::conditional<
                is_dynamic_rank<a_tensor_type>::value || is_dynamic_rank<b_tensor_type>::value,
                dyn_tensordot_expr_format<a_tensor_type, b_tensor_type>,
                sta_tensordot_expr_format<a_tensor_type, b_tensor_type, D>>::type;
        };

    } // namespace expression_templates

    template <typename format>
    struct traits<expression_templates::tensordot_expr<format>>
    {
        using value_type = typename format::a_value_type;
        using backend_type = typename format::backend_type;
        using device_value_type = typename device_type<value_type, backend_type>::type;

        static constexpr size_t rank = format::rank;
        using shape_type = typename format::shape_type;
        using const_shape_reference = const shape_type &;
    };
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSOR_DOT_HPP_
