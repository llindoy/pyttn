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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_CONTRACTION_332_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_CONTRACTION_332_HPP_

#include "../expression_base.hpp"
#include "../../../backends/buffer_view.hpp"
#include "../../../backends/dispatch.hpp"

namespace linalg
{
    namespace expression_templates
    {
        template <typename backend>
        struct requires_working_buffer
        {
            static constexpr bool value() { return false; }
        };

#ifdef PYTTN_BUILD_CUDA
        template <>
        struct requires_working_buffer<cuda_backend>
        {
            static constexpr bool value() { return true; }
        };
#endif

        template <typename T1, typename T2>
        class tensor_contraction_332 : public tensor_contraction_expression, public expression_base<tensor_contraction_332<T1, T2>, true>, public dense_type
        {
        public:
            static_assert(is_same_value<T1, T2>::value, "Failed to construct contraction_332 object.  The two input tensors must have the same value_type.");
            static_assert(is_same_backend<T1, T2>::value, "Failed to construct contraction_332 object.  The two input tensors must have the same backend type.");
            static_assert(T1::rank == 3 && T2::rank == 3, "Failed to construct contraction_332 object.  The two input tensor must be rank 3 and rank 2.");
            static_assert(is_dense<T1>::value && is_dense<T2>::value, "Failed to construct contraction_332 object.  The two input tensor must both be dense tensors.");

            using base_type = expression_base<tensor_contraction_332<T1, T2>, true>;
            using left_type = T1;
            using right_type = T2;
            using value_type = typename std::remove_cv<typename traits<T1>::value_type>::type;
            using device_value_type = typename std::remove_cv<typename traits<T1>::device_value_type>::type;


            using value_ptr = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;
            using backend_type = typename traits<T1>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using shape_type = std::array<size_type, 2>;
            using ttype = typename backend_type::transform_type;
            using storage_type = buffer_view<device_value_type, backend_type>;
            using const_storage_type = buffer_view<const device_value_type, backend_type>;

        protected:
            value_type m_coeff;
            const_storage_type m_Astorage;
            const_storage_type m_Bstorage;

            size_type m_Atotsize;
            size_type m_Btotsize;

            bool m_outer;
            ttype m_opA, m_opB;
            size_type m_t, m_m, m_n, m_k, m_ldA, m_ldB;
            size_type m_strideA, m_strideB;

            storage_type m_working_storage;
            storage_type m_conj_storage;

            size_type m_working_buffer_size;
            size_type m_conj_buffer_size;

            bool m_allocated_working;
            bool m_allocated_conj;

        protected:
            void initialise_state(const left_type &A, const right_type &B, size_type ind, bool conjA, bool conjB)
            {
                try
                {
                    ASSERT(ind <= 2, "Failed to construct rank 3, rank 3 tensor contraction expression.  The index not being contracted is out of bounds.");
                    for (size_type i = 0; i < 3; ++i)
                    {
                        if (i != ind)
                        {
                            ASSERT(A.shape(i) == B.shape(i), "Failed to construct rank 3, rank 3 tensor contraction expression.  The contraction indices do not have the same dimensions.");
                        }
                    }
                    this->m_shape[0] = A.shape(ind);
                    this->m_shape[1] = B.shape(ind);

                    switch (ind)
                    {
                    case (0):
                    {
                        // in this case C = A B^T with optional conjugations
                        m_outer = false;
                        m_Astorage = const_storage_type(A.storage());
                        m_ldA = A.shape(1) * A.shape(2);
                        m_Atotsize = A.size();
                        m_Bstorage = const_storage_type(B.storage());
                        m_ldB = B.shape(1) * B.shape(2);
                        m_Btotsize = B.size();

                        m_opA = conjA ? backend_type::op_c : backend_type::op_n;
                        m_opB = conjB ? backend_type::op_h : backend_type::op_t;

                        m_m = B.shape(0);
                        m_k = A.shape(1) * A.shape(2);
                        m_n = A.shape(0);
                        break;
                    };
                    case (1):
                    {
                        // in this case C_k = A_k B_k^T with optional conjugations
                        m_outer = true;
                        m_Astorage = const_storage_type(A.storage());
                        m_ldA = A.shape(2);
                        m_Atotsize = A.size();
                        m_Bstorage = const_storage_type(B.storage());
                        m_ldB = B.shape(2);
                        m_Btotsize = B.size();

                        m_opA = conjA ? backend_type::op_c : backend_type::op_n;
                        m_opB = conjB ? backend_type::op_h : backend_type::op_t;

                        m_m = B.shape(1);
                        m_k = A.shape(2);
                        m_n = A.shape(1);
                        m_t = A.shape(0);
                        m_strideA = A.shape(1) * A.shape(2);
                        m_strideB = B.shape(1) * B.shape(2);
                        break;
                    };
                    case (2):
                    {
                        m_outer = false;
                        m_Astorage = const_storage_type(A.storage());
                        m_ldA = A.shape(2);
                        m_Bstorage = const_storage_type(B.storage());
                        m_ldB = B.shape(2);

                        m_opA = conjA ? backend_type::op_h : backend_type::op_t;
                        m_Atotsize = A.size();
                        m_opB = conjB ? backend_type::op_c : backend_type::op_n;
                        m_Btotsize = B.size();

                        m_m = B.shape(2);
                        m_k = A.shape(0) * A.shape(1);
                        m_n = A.shape(2);
                        break;
                    };
                    };
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to initialise the state of a rank 3 and rank 3 tensor contraction expression.");
                }
            }

        public:
            tensor_contraction_332(value_type coeff, const left_type &A, const right_type &B, size_type ind, bool conjA = false, bool conjB = false)
            try : base_type(shape_type{{0, 0}}), m_coeff(coeff), m_Astorage(A.storage()), m_Bstorage(B.storage()), m_outer(false), m_strideA(0), m_strideB(0), m_working_storage(), m_conj_storage(), m_working_buffer_size(0), m_conj_buffer_size(0)
            {
                CALL_AND_HANDLE(initialise_state(A, B, ind, conjA, conjB), "initialise_state call failed.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct tensor_contraction_332 object.");
            }

            template <typename wbuff>
            tensor_contraction_332(value_type coeff, const left_type &A, const right_type &B, size_type ind, wbuff &working, bool conjA = false, bool conjB = false)
            try : base_type(shape_type{{0, 0}}), m_coeff(coeff), m_Astorage(A.storage()), m_Bstorage(B.storage()), m_outer(false), m_strideA(0), m_strideB(0), m_working_storage(), m_conj_storage(), m_working_buffer_size(0), m_conj_buffer_size(0)
            {
                CALL_AND_HANDLE(initialise_state(A, B, ind, conjA, conjB), "initialise_state call failed.");
                CALL_AND_HANDLE(bind_workspace(working), "Failed to bind working buffer.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct tensor_contraction_332 object.");
            }

            template <typename wbuff, typename cbuff>
            tensor_contraction_332(value_type coeff, const left_type &A, const right_type &B, size_type ind, wbuff &working, cbuff &cworking, bool conjA = false, bool conjB = false)
            try : base_type(shape_type{{0, 0}}), m_coeff(coeff), m_Astorage(A.storage()), m_Bstorage(B.storage()), m_outer(false), m_strideA(0), m_strideB(0), m_working_storage(), m_conj_storage(), m_working_buffer_size(0), m_conj_buffer_size(0)
            {
                CALL_AND_HANDLE(initialise_state(A, B, ind, conjA, conjB), "initialise_state call failed.");
                CALL_AND_HANDLE(bind_workspace(working), "Failed to bind working buffer.");
                CALL_AND_HANDLE(bind_conjugate_workspace(cworking), "Failed to bind conjugate working buffer.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct tensor_contraction_332 object.");
            }

            tensor_contraction_332(const tensor_contraction_332 &o, const value_type &factor)
            try : base_type(o.shape()), m_coeff(o.m_coeff * factor), m_Astorage(o.m_Astorage), m_Bstorage(o.m_Bstorage), m_Atotsize(o.m_Atotsize), m_Btotsize(o.m_Btotsize), m_outer(o.m_outer), m_opA(o.m_opA), m_opB(o.m_opB), m_t(o.m_t), m_m(o.m_m), m_n(o.m_n), m_k(o.m_k), m_ldA(o.m_ldA), m_ldB(o.m_ldB), m_strideA(o.m_strideA), m_strideB(o.m_strideB), m_working_storage(o.m_working_storage), m_conj_storage(o.m_conj_storage), m_working_buffer_size(o.m_working_buffer_size), m_conj_buffer_size(o.m_conj_buffer_size) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct tensor_contraction_332 object.");
            }

            template <typename working_type>
            tensor_contraction_332 &bind_workspace(working_type &working)
            {
                static_assert(is_dense<working_type>(), "Failed to construct contraction_332 object.  The input temporary object type is not a dense tensor.");
                static_assert(std::is_same<typename T1::value_type, typename working_type::value_type>::value, "Failed to construct contraction_332 object.  The working_type tensor must have the same value_type as the input tensors.");
                static_assert(std::is_same<typename T1::backend_type, typename working_type::backend_type>::value, "Failed to construct contraction_332 object.  The working_type tensor must have the same backend_type as the input tensors.");
                try
                {
                    ASSERT(!m_working_storage.is_bound(), "A working buffer has already been bound.");
                    m_working_storage = storage_type(working.storage());
                    m_working_buffer_size = working.size();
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
                m_working_buffer_size = 0;
            }

            template <typename conj_type>
            tensor_contraction_332 &bind_conjugate_workspace(conj_type &conj)
            {
                static_assert(is_dense<conj_type>(), "Failed to construct contraction_332 object.  The input conjorary object type is not a dense tensor.");
                static_assert(std::is_same<typename T1::value_type, typename conj_type::value_type>::value, "Failed to construct contraction_332 object.  The conj_type tensor must have the same value_type as the input tensors.");
                static_assert(std::is_same<typename T1::backend_type, typename conj_type::backend_type>::value, "Failed to construct contraction_332 object.  The conj_type tensor must have the same backend_type as the input tensors.");
                try
                {
                    ASSERT(!m_conj_storage.is_bound(), "A conjugate workspace buffer has already been bound.");
                    m_conj_storage = storage_type(conj.storage());
                    m_conj_buffer_size = conj.size();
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
                m_conj_storage.reset();
                m_conj_buffer_size = 0;
            }

            template <typename T3>
            void applicative(T3 &res, value_type beta = 0.0, value_type coeff_scale = 1.0)
            {
                /// static_assert(std::is_same<typename T3::value_type, typename T2::value_type>::value, "Failed to construct evaluate operator for tensor_contraction_332 object.  The result_type must have a compatible value_type.");
                static_assert(std::is_same<typename T3::backend_type, typename T2::backend_type>::value, "Failed to construct evaluate operator for tensor_contraction_332 object.  The result_type must have a compatible backend type.");
                static_assert(T3::rank == 2, "Failed to construct evaluate operator for tensor_contraction_332 object.  The result type must be a rank 3 tensor.");
                static_assert(is_dense<T3>::value, "Failed to construct evaluate operator for tensor_contraction_332 object.  The result type must be a dense tensor.");

                try
                {
                    ASSERT(!res.storage().overlaps(m_Astorage) && !res.storage().overlaps(m_Bstorage), "Failed to compute rank 3 rank 3 tensor contraction.  The rank 3 rank 3 tensor contraction does not support inplace products.");
                    value_type coeff = m_coeff * coeff_scale;

                    dispatch<backend_type>([&](auto ops)
                    {
                        // the result is fully overwritten by a gemm if beta is zero.  The outer contraction accumulates over the batch so its result is kept.
                        device_value_type *rbuff = (beta == value_type(0.0) && !m_outer) ? res.write() : res.read_write();

                        if (m_opA == backend_type::op_c && m_opB == backend_type::op_c)
                        {
                            ttype opA = backend_type::op_n;
                            ttype opB = backend_type::op_n;
                            if (is_complex<value_type>::value)
                            {
                                coeff = conj(coeff);
                                if (beta != value_type(0.0))
                                {
                                    beta = conj(beta);
                                    CALL_AND_HANDLE(ops.complex_conjugate(res.size(), rbuff, rbuff), "Failed to compute complex conjugate of result");
                                }
                                CALL_AND_HANDLE(eval_contraction(ops, res, rbuff, beta, coeff, m_Astorage.read(), m_Bstorage.read(), opA, opB), "Failed to evaluate contraction for rank 3 rank 3 contraction.");
                                CALL_AND_HANDLE(ops.complex_conjugate(res.size(), rbuff, rbuff), "Failed to compute complex conjugate of result");
                            }
                            else
                            {
                                CALL_AND_HANDLE(eval_contraction(ops, res, rbuff, beta, coeff, m_Astorage.read(), m_Bstorage.read(), opA, opB), "Failed to evaluate contraction for rank 3 rank 3 contraction.");
                            }
                        }
                        else
                        {
                            ttype opA = m_opA;
                            ttype opB = m_opB;
                            value_ptr Abuffer = m_Astorage.read();
                            value_ptr Bbuffer = m_Bstorage.read();
                            if (m_opA == backend_type::op_c && m_opB != backend_type::op_c)
                            {
                                opA = backend_type::op_n;
                                if (is_complex<value_type>::value)
                                {
                                    ASSERT(m_conj_storage.is_bound(), "The conjugate working space buffer has not been bound.");
                                    ASSERT(m_conj_buffer_size >= m_Atotsize, "The working space array is not large enough to store temporary objects.");
                                    device_value_type *cbuff = subview(m_conj_storage, 0, m_Atotsize).write();
                                    ops.complex_conjugate(m_Atotsize, Abuffer, cbuff);
                                    Abuffer = static_cast<value_ptr>(cbuff);
                                }
                            }
                            else if (m_opA != backend_type::op_c && m_opB == backend_type::op_c)
                            {
                                opB = backend_type::op_n;
                                if (is_complex<value_type>::value)
                                {
                                    ASSERT(m_conj_storage.is_bound(), "The conjugate working space buffer has not been bound.");
                                    ASSERT(m_conj_buffer_size >= m_Btotsize, "The working space array is not large enough to store temporary objects.");
                                    device_value_type *cbuff = subview(m_conj_storage, 0, m_Btotsize).write();
                                    ops.complex_conjugate(m_Btotsize, Bbuffer, cbuff);
                                    Bbuffer = static_cast<value_ptr>(cbuff);
                                }
                            }

                            CALL_AND_HANDLE(eval_contraction(ops, res, rbuff, beta, coeff, Abuffer, Bbuffer, opA, opB), "Failed to evaluate contraction for rank 3 rank 3 contraction.");
                            Abuffer = nullptr;
                            Bbuffer = nullptr;
                        }
                    });
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to evaluate rank 3 rank 3 tensor contraction.");
                }
            }

            template <typename T3>
            void addition_applicative(T3 &res, value_type coeff_scale = 1.0) { CALL_AND_RETHROW(applicative(res, 1.0, coeff_scale)); }

            template <typename T3>
            void subtraction_applicative(T3 &res, value_type coeff_scale = 1.0) { CALL_AND_RETHROW(applicative(res, value_type(1.0), value_type(-1.0) * coeff_scale)); }

            bool requires_workspace()
            {
                return m_outer && requires_working_buffer<backend_type>::value();
            }
            size_type working_size() const {return m_t*m_m*m_n;}
        protected:
            template <typename Ops, typename T3>
            void eval_contraction(Ops ops, T3 &res, device_value_type *rbuff, value_type _beta, value_type _coeff, value_ptr Abuffer, value_ptr Bbuffer, ttype opA, ttype opB)
            {
                device_value_type beta(_beta);
                device_value_type coeff(_coeff);
                try
                {
                    if (m_outer)
                    {
                        if (requires_working_buffer<backend_type>::value())
                        {
                            ASSERT(m_working_storage.is_bound(), "The working buffer has not been bound.");
                            ASSERT(m_working_buffer_size >= m_t * m_n * m_m, "Failed to construct rank 3, rank 3 tensor contraction with outer indices contracted.  The working buffer is not large enough to store the result.");
                        }

                        size_type ldres = res.shape(1);
                        size_type strideres = this->m_shape[0] * this->m_shape[1];
                        // the working buffer holds the batch of matrix products.  It is only required by some backends.
                        device_value_type *working = (m_working_storage.is_bound() && m_working_buffer_size >= m_t * m_n * m_m) ? subview(m_working_storage, 0, m_t * m_n * m_m).write() : nullptr;

                        // first we calculate all of the matrix products using batched_gemm
                        CALL_AND_HANDLE(ops.outer_contract(opB, opA, m_m, m_n, m_k, coeff, Bbuffer, m_ldB, m_strideB, Abuffer, m_ldA, m_strideA, beta, working, ldres, strideres, m_t, rbuff), "Error when making call to batched_gemm.");
                    }
                    else
                    {
                        size_type ldres = res.shape(1);
                        CALL_AND_HANDLE(ops.gemm(opB, opA, m_m, m_n, m_k, coeff, Bbuffer, m_ldB, Abuffer, m_ldA, beta, rbuff, ldres), "Error when making call to gemm.");
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to evaluate contraction.");
                }
            }
        }; // tensor_contraction_332

    } // namespace expression_templates
    template <typename T1, typename T2>
    struct traits<expression_templates::tensor_contraction_332<T1, T2>>
    {
        using value_type = typename traits<T1>::value_type;
        using backend_type = typename traits<T1>::backend_type;
        using device_value_type = typename device_type<value_type, backend_type>::type;

        using shape_type = std::array<typename traits<backend_type>::size_type, 2>;
        using const_shape_reference = const shape_type &;
        static constexpr size_t rank = 2;
    };
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_CONTRACTION_332_HPP_//
