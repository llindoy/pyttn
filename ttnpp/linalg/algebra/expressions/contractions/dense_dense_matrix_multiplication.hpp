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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_DENSE_MATRIX_MULTIPLICATION_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_DENSE_MATRIX_MULTIPLICATION_HPP_

#include "matrix_multiplication_base.hpp"
#include <type_traits>

namespace linalg
{

    namespace expression_templates
    {

        template <typename T1, typename T2>
        class matrix_matrix_product<T1, T2, typename std::enable_if<is_dense_matrix<T1>::value && is_dense_matrix<T2>::value && is_same_backend<T1, T2>::value && is_same_value<T1, T2>::value, void>::type>
            : public matrix_matrix_product_base<matrix_matrix_product<T1, T2, typename std::enable_if<is_dense_matrix<T1>::value && is_dense_matrix<T2>::value, void>::type>>
        {
        public:
            using value_type = typename std::remove_cv<typename traits<T1>::value_type>::type;
            using backend_type = typename traits<T1>::backend_type;
            using device_value_type = typename device_type<value_type, backend_type>::type;

            using size_type = typename traits<backend_type>::size_type;
            using self_type = matrix_matrix_product<T1, T2>;
            using base_type = matrix_matrix_product_base<self_type>;
            using left_type = T1;
            using right_type = T2;
            using value_ptr = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;
            static constexpr size_t rank = 2;

            using ttype = typename base_type::ttype;
            using const_storage_type = typename base_type::const_storage_type;

        protected:
            const_storage_type m_Astorage;
            const_storage_type m_Bstorage;
            size_type m_Asize, m_Bsize;
            size_type m_ldA, m_ldB;
            using base_type::m_coeff;
            using base_type::m_k;
            using base_type::m_m;
            using base_type::m_n;
            using base_type::m_opA;
            using base_type::m_opB;
            using base_type::m_working_storage;
            using base_type::m_working_size;

        public:
            matrix_matrix_product(const value_type &coeff, const left_type &A, const right_type &B, bool transA = false, bool transB = false, bool conjA = false, bool conjB = false)
            try : base_type(coeff, A.shape(), B.shape(), transA, transB, conjA, conjB), m_Astorage(A.storage()), m_Bstorage(B.storage()), m_Asize(A.size()), m_Bsize(B.size()), m_ldA(A.shape(1)), m_ldB(B.shape(1)) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix matrix product object.");
            }

            template <typename wbuff>
            matrix_matrix_product(const value_type &coeff, const left_type &A, const right_type &B, wbuff &working, bool transA = false, bool transB = false, bool conjA = false, bool conjB = false)
            try : base_type(coeff, A.shape(), B.shape(), working, transA, transB, conjA, conjB), m_Astorage(A.storage()), m_Bstorage(B.storage()), m_Asize(A.size()), m_Bsize(B.size()), m_ldA(A.shape(1)), m_ldB(B.shape(1)) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix matrix product object.");
            }

            template <typename V, typename = typename std::enable_if<std::is_convertible<V, value_type>::value, void>::type>
            matrix_matrix_product(const matrix_matrix_product &o, const V &factor)
            try : base_type(o, factor), m_Astorage(o.m_Astorage), m_Bstorage(o.m_Bstorage), m_Asize(o.m_Asize), m_Bsize(o.m_Bsize), m_ldA(o.m_ldA), m_ldB(o.m_ldB) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix matrix product object.");
            }

            matrix_matrix_product(const matrix_matrix_product &o, bool make_transpose = false, bool conjugate = false)
            try : base_type(o, make_transpose, conjugate)
            {
                if (make_transpose)
                {
                    m_Astorage = o.m_Bstorage;
                    m_Bstorage = o.m_Astorage;
                    m_Asize = o.m_Bsize;
                    m_Bsize = o.m_Asize;
                    m_ldA = o.m_ldB;
                    m_ldB = o.m_ldA;
                }
                else
                {
                    m_Astorage = o.m_Astorage;
                    m_Bstorage = o.m_Bstorage;
                    m_Asize = o.m_Asize;
                    m_Bsize = o.m_Bsize;
                    m_ldA = o.m_ldA;
                    m_ldB = o.m_ldB;
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix matrix product object.");
            }

            // performs the dense matrix matrix product.
            template <typename T3>
            void applicative_impl(T3 &res, value_type _beta = value_type(0.0), value_type coeff_scale = value_type(1.0))
            {
                try
                {
                    ASSERT(!res.storage().overlaps(m_Astorage) && !res.storage().overlaps(m_Bstorage), "The matrix matrix product does not support inplace products.");

                    value_type _coeff(m_coeff * coeff_scale);
                    if (m_opA == backend_type::op_c && m_opB == backend_type::op_c)
                    {
                        if (is_complex<value_type>::value)
                        {
                            _coeff = conj(_coeff);
                            device_value_type coeff(_coeff);
                            if (_beta != value_type(0.0))
                            {
                                _beta = conj(_beta);
                                device_value_type beta(_beta);
                                dispatch<backend_type>([&](auto ops)
                                {
                                    CALL_AND_HANDLE(ops.complex_conjugate(res.size(), res.read_write(), res.read_write()), "Failed to compute complex conjugate of result");
                                    CALL_AND_HANDLE(ops.gemm(backend_type::op_n, backend_type::op_n, m_m, m_n, m_k, coeff, m_Bstorage.read(), m_ldB, m_Astorage.read(), m_ldA, beta, res.read_write(), res.shape(1)), "Failed to compute matrix product.  Error when calling gemm.");
                                    CALL_AND_HANDLE(ops.complex_conjugate(res.size(), res.read_write(), res.read_write()), "Failed to compute complex conjugate of result");
                                });
                            }
                            else
                            {
                                device_value_type beta(_beta);
                                dispatch<backend_type>([&](auto ops)
                                {
                                    CALL_AND_HANDLE(ops.gemm(backend_type::op_n, backend_type::op_n, m_m, m_n, m_k, coeff, m_Bstorage.read(), m_ldB, m_Astorage.read(), m_ldA, beta, res.write(), res.shape(1)), "Failed to compute matrix product.  Error when calling gemm.");
                                    CALL_AND_HANDLE(ops.complex_conjugate(res.size(), res.read_write(), res.read_write()), "Failed to compute complex conjugate of result");
                                });
                            }
                        }
                        else
                        {
                            device_value_type beta(_beta);
                            device_value_type coeff(_coeff);
                            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.gemm(backend_type::op_n, backend_type::op_n, m_m, m_n, m_k, coeff, m_Bstorage.read(), m_ldB, m_Astorage.read(), m_ldA, beta, base_type::result_pointer(res, _beta), res.shape(1)); }), "Failed to compute matrix product.  Error when calling gemm.");
                        }
                    }
                    else
                    {
                        ttype opA = m_opA;
                        ttype opB = m_opB;
                        device_value_type coeff(_coeff);
                        bool conj_A = false;
                        bool conj_B = false;

                        if (m_opA == backend_type::op_c && m_opB != backend_type::op_c)
                        {
                            opA = backend_type::op_n;
                            if (is_complex<value_type>::value)
                            {
                                ASSERT(m_working_storage.is_bound(), "The workspace array has not been bound.");
                                ASSERT(m_working_size >= m_Asize, "The workspace array is not large enough to store temporary objects.");
                                conj_A = true;
                            }
                        }
                        else if (m_opA != backend_type::op_c && m_opB == backend_type::op_c)
                        {
                            opB = backend_type::op_n;
                            if (is_complex<value_type>::value)
                            {
                                ASSERT(m_working_storage.is_bound(), "The workspace array has not been bound.");
                                ASSERT(m_working_size >= m_Bsize, "The workspace array is not large enough to store temporary objects.");
                                conj_B = true;
                            }
                        }
                        device_value_type beta(_beta);

                        dispatch<backend_type>([&](auto ops)
                        {
                            value_ptr Abuffer = m_Astorage.read();
                            value_ptr Bbuffer = m_Bstorage.read();
                            if (conj_A)
                            {
                                device_value_type *working = this->working_pointer(m_Asize);
                                CALL_AND_HANDLE(ops.complex_conjugate(m_Asize, Abuffer, working), "Failed to compute complex conjugate array value.");
                                Abuffer = static_cast<value_ptr>(working);
                            }
                            else if (conj_B)
                            {
                                device_value_type *working = this->working_pointer(m_Bsize);
                                CALL_AND_HANDLE(ops.complex_conjugate(m_Bsize, Bbuffer, working), "Failed to compute complex conjugate array value.");
                                Bbuffer = static_cast<value_ptr>(working);
                            }
                            CALL_AND_HANDLE(ops.gemm(opB, opA, m_m, m_n, m_k, coeff, Bbuffer, m_ldB, Abuffer, m_ldA, beta, base_type::result_pointer(res, _beta), res.shape(1)), "Error when calling gemm.");
                        });
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to compute dense matrix - dense matrix product.");
                }
            }
        }; // matrix_matrix_product

    } // namespace expression_templates

    template <typename T1, typename T2>
    struct traits<expression_templates::matrix_matrix_product<T1, T2>>
    {
        using lvalue_type = typename traits<T1>::value_type;
        using rvalue_type = typename traits<T2>::value_type;
        using value_type = decltype(lvalue_type() * rvalue_type());
        using backend_type = typename traits<T1>::backend_type;
        using device_value_type = typename device_type<value_type, backend_type>::type;

        using shape_type = std::array<typename traits<backend_type>::size_type, 2>;
        using const_shape_reference = const shape_type &;
        static constexpr size_t rank = 2;
    };

} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_DENSE_MATRIX_MULTIPLICATION_HPP_
