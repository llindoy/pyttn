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
#include "../../../backends/buffer_view.hpp"
#include "../../../backends/dispatch.hpp"
#include "tensordot_plan.hpp"

namespace linalg
{

    namespace expression_templates
    {

        //static tensor dot format, known rank at compile time.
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


        //dynamic tensor dot format, unknown rank at compile time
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
            using storage_type = buffer_view<device_value_type, backend_type>;
            using const_storage_type = buffer_view<const device_value_type, backend_type>;

            tensordot_workspace_view(const storage_type &store, const shape_type &_shape, const shape_type &_stride, size_type _totsize)
                : m_storage(store), m_shape(_shape), m_stride(_stride), m_totsize(_totsize) {}

            storage_type storage() { return m_storage; }
            const_storage_type storage() const { return const_storage_type(m_storage); }

            // pointers to the elements on the side the active computeScope selects
            const_device_pointer read() const { return m_storage.read(); }
            device_pointer write() { return m_storage.write(); }
            device_pointer read_write() { return m_storage.read_write(); }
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
            storage_type m_storage;
            const shape_type &m_shape;
            const shape_type &m_stride;
            size_type m_totsize;
        };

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
            using work_storage_type = buffer_view<work_value_type, backend_type>;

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
            tensordot_expr(const a_tensor_type &A, const b_tensor_type &B, const icontainer1 &cindsa, const icontainer2 &cindsb, bool conjA = false, bool conjB = false) : base_type(format::initial_shape()), _A(A), _B(B), _conjA(conjA), _conjB(conjB), m_coeff(value_type(1.0)), m_working_storage(), m_working_size(0), m_conj_working_storage(), m_conj_working_size(0)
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

                // work out the size of the final contracted array.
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

                if (counter == 0){format::set_scalar_shape(this->m_shape);}

                //set up the contraction plan
                CALL_AND_HANDLE(compute_plan(arank, brank), "Failed to construct tensordot_expr object.  Failed to plan the contraction.");
            }

            tensordot_expr(const tensordot_expr &o, const value_type &factor)
                : base_type(o.shape()), _A(o._A), _B(o._B), _Ainds(o._Ainds), _Binds(o._Binds), _D(o._D), _conjA(o._conjA), _conjB(o._conjB), m_coeff(o.m_coeff * factor), m_working_storage(o.m_working_storage), m_working_size(o.m_working_size), m_conj_working_storage(o.m_conj_working_storage), m_conj_working_size(o.m_conj_working_size), m_plan(o.m_plan)
            {
                m_plan.evaluated = false;
                m_cdesc_ready = o.m_cdesc_ready;
            }

            size_type ncontracted() const { return _D; }
            const a_tensor_type &Atensor() const { return _A; }
            const b_tensor_type &Btensor() const { return _B; }
            const inds_type &contraction_inds_A() const { return _Ainds; }
            const inds_type &contraction_inds_B() const { return _Binds; }
            const value_type &coeff() const { return m_coeff; }

        public:
            //how the contraction will be performed
            using contraction_plan = tensordot_plan<backend_type>;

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
                    if (computeScope::on_host()){return gemm_transposition_working_size();}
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
                    ASSERT(!m_working_storage.is_bound(), "A working buffer has already been bound.");

                    const size_type required = (m_conj_working_storage.is_bound()) ? transposition_working_size() : working_size();
                    ASSERT(working.size() >= required, "The workspace array is not large enough to store the temporary objects.");
                    m_working_storage = work_storage_type(working.storage());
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
                m_working_storage.reset();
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
                    ASSERT(!m_conj_working_storage.is_bound(), "A conjugate workspace buffer has already been bound.");
                    ASSERT(cworking.size() >= conjugation_working_size(), "The conjugate workspace array is not large enough to store the temporary objects.");
                    m_conj_working_storage = work_storage_type(cworking.storage());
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
                m_conj_working_storage.reset();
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
            void compute_plan(size_type arank, size_type brank)
            {
                std::vector<std::size_t> ashape(arank), bshape(brank);
                for (size_type i = 0; i < arank; ++i){ashape[i] = _A.shape(i);}
                for (size_type i = 0; i < brank; ++i){bshape[i] = _B.shape(i);}
                plan_tensordot(m_plan, ashape, bshape, _Ainds.data(), _Binds.data(), _D, _conjA, _conjB, is_complex<value_type>::value);

#ifdef PYTTN_BUILD_CUDA
                // the cutensor description is built lazily
                if constexpr (std::is_same<backend_type, cuda_backend>::value){m_cdesc_ready = false;}
#endif
            }

            // the row major stride of a contiguous tensor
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

                // Handling full contraction to scalar by appending a size 1 mode (so the result is a 1x1 matrix)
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

            // check that the result shape is correct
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
                ASSERT(!res.storage().overlaps(_A.storage()) && !res.storage().overlaps(_B.storage()), "tensordot does not support inplace products.");

                for (size_type i = 0; i < _D; ++i){ASSERT(_A.shape(_Ainds[i]) == _B.shape(_Binds[i]), "Failed to compute tensordot.  Tensor dimensions are incompatible.");}
                if (m_working_storage.is_bound()){ASSERT(m_working_size >= ((m_conj_working_storage.is_bound()) ? transposition_working_size() : working_size()), "Failed to compute tensordot.  The bound workspace is not large enough to store the temporary objects.");}
                if (m_conj_working_storage.is_bound()){ASSERT(m_conj_working_size >= conjugation_working_size(), "Failed to compute tensordot.  The bound conjugation workspace is not large enough to store the temporary objects.");}

#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    // if all tensors are on the host then we can't use cutensor, so we use the host batched gemm instead
                    if (m_plan.host_batched && computeScope::on_host())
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

                const work_value_type alpha = to_device_scalar(m_coeff * coeff_scale);
                const work_value_type dbeta = to_device_scalar(beta);

                // cutensor is not available on the host, where the contraction falls back to the gemm route
                bool done = false;
                CALL_AND_HANDLE(done = dispatch<backend_type>([&](auto ops)
                {
                    return ops.tensordot_contract(_A.read(), m_plan.cextA, m_plan.cstrA, m_plan.cmodeA, _conjA, _B.read(), m_plan.cextB, m_plan.cstrB, m_plan.cmodeB,
                                                  _conjB, res.read_write(), m_plan.cextC, m_plan.cstrC, m_plan.cmodeC, alpha, dbeta, static_cast<void *>(working_ptr()), m_working_size * sizeof(work_value_type));
                }), "Failed to evaluate the cutensor contraction.");

                if (done){m_plan.evaluated = true;}
                return done;
            }

            // The plan's workspace requirement
            size_type cutensor_working_size() const
            {
                ensure_cutensor_description();
                if (!m_cutensor_ws_known)
                {
                    std::size_t bytes = 0;
                    CALL_AND_HANDLE(bytes = dispatch<backend_type>([&](auto ops)
                    {
                        return ops.tensordot_workspace(_A.read(), m_plan.cextA, m_plan.cstrA, m_plan.cmodeA, _conjA, _B.read(), m_plan.cextB, m_plan.cstrB, m_plan.cmodeB,
                                                       _conjB, static_cast<const_work_pointer>(nullptr), m_plan.cextC, m_plan.cstrC, m_plan.cmodeC);
                    }), "Failed to size the cutensor contraction workspace.");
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

                // the conjugate of the left term is formed in a bound workspace if one is large enough, otherwise in an owned buffer
                const bool conj_a = (opA == backend_type::op_c) && is_complex<value_type>::value;
                const size_type csize = m_plan.asize;
                work_storage_type cstore;
                linalg::tensor<value_type, 1, backend_type> conj_owned;
                if (conj_a)
                {
                    if (m_conj_working_storage.is_bound() && m_conj_working_size >= csize){cstore = subview(m_conj_working_storage, 0, csize);}
                    else if (m_working_storage.is_bound() && m_working_size >= gemm_transposition_working_size() + csize){cstore = subview(m_working_storage, gemm_transposition_working_size(), csize);}
                    else
                    {
                        CALL_AND_HANDLE(conj_owned.resize(csize), "Failed to compute tensordot.  Failed to allocate the conjugation workspace.");
                        cstore = work_storage_type(conj_owned.storage());
                    }
                }
                if (opA == backend_type::op_c){opA = backend_type::op_n;}

                m_plan.evaluated = true;

                const work_value_type alpha_dev = to_device_scalar(coeff);
                const work_value_type beta_dev = to_device_scalar(beta);
                dispatch<backend_type>([&](auto ops)
                {
                    const_work_pointer aptr = _A.read();
                    const_work_pointer bptr = _B.read();
                    if constexpr (is_complex<value_type>::value)
                    {
                        if (conj_a)
                        {
                            work_pointer cbuff = cstore.write();
                            CALL_AND_HANDLE(ops.complex_conjugate(csize, aptr, cbuff), "Failed to compute tensordot.  Failed to conjugate the left term.");
                            aptr = static_cast<const_work_pointer>(cbuff);
                        }
                    }
                    // the batch is accumulated into the result, so its contents are kept
                    CALL_AND_HANDLE
                    (
                        ops.outer_contract(opB, opA, m_plan.n, m_plan.m, pkbatch, alpha_dev, bptr, pkbatch, pstride_b, aptr, pkbatch, pstride_a, beta_dev, static_cast<work_pointer>(nullptr), m_plan.n, m_plan.m * m_plan.n, pbatch, res.read_write()),
                        "Failed to compute tensordot.  Failed to evaluate the batched contraction."
                    );
                });
            }

            template <typename array_type>
            void apply_contraction_gemm(array_type &res, value_type beta, value_type coeff_scale)
            {
                if (m_plan.strategy == tensordot_strategy::batched_gemm)
                {
                    CALL_AND_RETHROW(apply_contraction_batched(res, beta, coeff_scale));
                    return;
                }

                const bool working = m_working_storage.is_bound() && m_working_size >= ((m_conj_working_storage.is_bound()) ? gemm_transposition_working_size() : gemm_working_size());

                const bool copy_a = m_plan.needs_transpose_a;
                const bool copy_b = m_plan.needs_transpose_b;

                const size_type arows = m_plan.arows;
                const size_type acols = m_plan.acols;
                const size_type brows = m_plan.brows;
                const size_type bcols = m_plan.bcols;

                // the layout of a bound workspace - see the workspace protocol above
                const size_type off_b = copy_a ? m_plan.asize : 0;
                const size_type off_conj = gemm_transposition_working_size();

                using a_storage_type = typename a_mat_type::storage_type;
                using b_storage_type = typename b_mat_type::storage_type;
                a_storage_type astore;
                b_storage_type bstore;

                if (copy_a)
                {
                    if (working)
                    {
                        workspace_view_type win(subview(m_working_storage, 0, m_plan.asize), m_plan.ashape, m_plan.astride, m_plan.asize);
                        CALL_AND_HANDLE(tensor_transpose_expression<a_tensor_type>(_A, m_plan.aperm).applicative(win), "Failed to compute tensordot.  Failed to permute the left term.");
                        astore = a_storage_type(subview(m_working_storage, 0, m_plan.asize));
                    }
                    else
                    {
                        CALL_AND_HANDLE(_trans_a = tensor_transpose_expression<a_tensor_type>(_A, m_plan.aperm), "Failed to compute tensordot.  Failed to permute the left term.");
                        astore = a_storage_type(_trans_a.storage());
                    }
                }
                else{astore = a_storage_type(_A.storage());}

                if (copy_b)
                {
                    if (working)
                    {
                        workspace_view_type win(subview(m_working_storage, off_b, m_plan.bsize), m_plan.bshape, m_plan.bstride, m_plan.bsize);
                        CALL_AND_HANDLE(tensor_transpose_expression<b_tensor_type>(_B, m_plan.bperm).applicative(win), "Failed to compute tensordot.  Failed to permute the right term.");
                        bstore = b_storage_type(subview(m_working_storage, off_b, m_plan.bsize));
                    }
                    else
                    {
                        CALL_AND_HANDLE(_trans_b = tensor_transpose_expression<b_tensor_type>(_B, m_plan.bperm), "Failed to compute tensordot.  Failed to permute the right term.");
                        bstore = b_storage_type(_trans_b.storage());
                    }
                }
                else{bstore = b_storage_type(_B.storage());}

                // set up the matrix views
                a_mat_type amat(astore, true, arows, acols);
                b_mat_type bmat(bstore, true, brows, bcols);

                m_plan.evaluated = true;

                // now set up the gemm
                product_type prod(static_cast<product_value_type>(m_coeff), amat, bmat, m_plan.transA, m_plan.transB, _conjA, _conjB);

                // set up the conjugate workspace if we need to evaluate the conjugate of a tensor
                linalg::tensor<product_value_type, 2, backend_type> conj_owned;
                if (m_plan.conj_workspace)
                {
                    const size_type crows = m_plan.conj_workspace_on_a ? arows : brows;
                    const size_type ccols = m_plan.conj_workspace_on_a ? acols : bcols;

                    work_storage_type cstore;
                    if (m_conj_working_storage.is_bound()){cstore = subview(m_conj_working_storage, 0, crows * ccols);}
                    else if (working){cstore = subview(m_working_storage, off_conj, crows * ccols);}

                    if (cstore.is_bound())
                    {
                        reinterpreted_tensor<product_value_type, 2, backend_type> conj_view(cstore, true, crows, ccols);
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

            //the bound workspaces.  Pointers to them are taken on the active side when the expression is evaluated.
            work_storage_type m_working_storage;
            size_type m_working_size;
            work_storage_type m_conj_working_storage;
            size_type m_conj_working_size;

            // the bound workspace is scratch, so its contents are not kept
            work_pointer working_ptr() { return m_working_storage.is_bound() ? m_working_storage.write() : nullptr; }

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
