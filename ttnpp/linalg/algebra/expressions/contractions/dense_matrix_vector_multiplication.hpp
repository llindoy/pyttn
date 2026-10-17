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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_MATRIX_VECTOR_MULTIPLICATION_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_MATRIX_VECTOR_MULTIPLICATION_HPP_

#include "matrix_vector_multiplication_base.hpp"
#include <type_traits>

namespace linalg
{

    namespace expression_templates
    {

        template <typename T1, typename T2>
        class matrix_vector_product<T1, T2, typename std::enable_if<is_dense_matrix<T1>::value && is_dense_vector<T2>::value, void>::type>
            : public matrix_vector_product_base<matrix_vector_product<T1, T2, typename std::enable_if<is_dense_matrix<T1>::value && is_dense_vector<T2>::value, void>::type>>
        {
        public:
            static_assert(is_same_value<T1, T2>::value, "Failed to construct contraction_332 object.  The two input tensors must have the same value_type.");
            static_assert(is_same_backend<T1, T2>::value, "Failed to construct contraction_332 object.  The two input tensors must have the same backend type.");

            using value_type = typename std::remove_cv<typename traits<T1>::value_type>::type;
            using backend_type = typename traits<T1>::backend_type;

            using device_value_type = typename device_type<value_type, backend_type>::type;
            using size_type = typename traits<T1>::size_type;
            using self_type = matrix_vector_product<T1, T2>;
            using base_type = matrix_vector_product_base<self_type>;
            using left_type = T1;
            using right_type = T2;
            using value_ptr = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;

            using ttype = typename backend_type::transform_type;
            static constexpr size_t rank = 1;
            using const_storage_type = typename base_type::const_storage_type;

        protected:
            const_storage_type m_Astorage;
            const_storage_type m_Xstorage;
            size_type m_Asize, m_Xsize;
            size_type m_ldA, m_incX;
            using base_type::m_coeff;
            using base_type::m_m;
            using base_type::m_n;
            using base_type::m_opA;
            using base_type::m_opX;
            using base_type::m_working_storage;
            using base_type::m_working_size;

        public:
            matrix_vector_product(const value_type &coeff, const left_type &A, const right_type &X, bool transA = false, bool conjA = false, bool conjX = false)
            try : base_type(coeff, A.shape(), X.shape(), transA, conjA, conjX), m_Astorage(A.storage()), m_Xstorage(X.storage()), m_Asize(A.size()), m_Xsize(X.size()), m_ldA(A.shape(1)), m_incX(X.incx()) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix vector product object.");
            }

            template <typename working_type>
            matrix_vector_product(const value_type &coeff, const left_type &A, const right_type &X, working_type &working_buffer, bool transA = false, bool conjA = false, bool conjX = false)
            try : base_type(coeff, A.shape(), X.shape(), working_buffer, transA, conjA, conjX), m_Astorage(A.storage()), m_Xstorage(X.storage()), m_Asize(A.size()), m_Xsize(X.size()), m_ldA(A.shape(1)), m_incX(X.incx()) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix vector product object.");
            }

            template <typename V, typename = typename std::enable_if<std::is_convertible<V, value_type>::value, void>::type>
            matrix_vector_product(const matrix_vector_product &o, const V &factor)
            try : base_type(o, factor), m_Astorage(o.m_Astorage), m_Xstorage(o.m_Xstorage), m_Asize(o.m_Asize), m_Xsize(o.m_Xsize), m_ldA(o.m_ldA), m_incX(o.m_incX) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix vector product object.");
            }

            matrix_vector_product(const matrix_vector_product &o, bool conjugate = false)
            try : base_type(o, conjugate)
            {
                m_Astorage = o.m_Astorage;
                m_Xstorage = o.m_Xstorage;
                m_Asize = o.m_Asize;
                m_Xsize = o.m_Xsize;
                m_ldA = o.m_ldA;
                m_incX = o.m_incX;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct dense dense matrix vector product object.");
            }

            // performs the dense matrix vector product. 
            template <typename T3>
            void applicative_impl(T3 &res, value_type _beta = value_type(0.0), value_type coeff_scale = value_type(1.0))
            {
                try
                {
                    ASSERT(!res.storage().overlaps(m_Astorage) && !res.storage().overlaps(m_Xstorage), "Failed to compute matrix vector product.  The matrix vector product does not support inplace products.");

                    dispatch<backend_type>([&](auto ops)
                    {
                        value_ptr Abuffer = m_Astorage.read();
                        value_ptr Xbuffer = m_Xstorage.read();
                        device_value_type *working = nullptr;
                        device_value_type *rbuff = base_type::result_pointer(res, _beta);

                        value_type _coeff( m_coeff * coeff_scale);

                        if (m_opX == backend_type::op_c)
                        {
                            if (m_opA == backend_type::op_c || m_opA == backend_type::op_h)
                            {
                                ttype opA;
                                if (m_opA == backend_type::op_c)
                                {
                                    opA = backend_type::op_n;
                                }
                                else
                                {
                                    opA = backend_type::op_t;
                                } // if (m_opA == backend_type::op_h)

                                if (is_complex<value_type>::value)
                                {
                                    _coeff = conj(_coeff);
                                    if (_beta != value_type(0.0))
                                    {
                                        _beta = conj(_beta);
                                        CALL_AND_HANDLE(ops.complex_conjugate(res.size(), rbuff, rbuff), "Failed to compute complex conjugate of result");
                                    }
                                    device_value_type beta(_beta);
                                    device_value_type coeff(_coeff);

                                    CALL_AND_HANDLE(ops.gemv(opA, m_m, m_n, coeff, Abuffer, m_ldA, Xbuffer, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                                    CALL_AND_HANDLE(ops.complex_conjugate(res.size(), rbuff, rbuff), "Failed to compute complex conjugate of result");
                                }
                                else
                                {
                                    device_value_type coeff(_coeff);
                                    device_value_type beta(_beta);
                                    CALL_AND_HANDLE(ops.gemv(opA, m_m, m_n, coeff, Abuffer, m_ldA, Xbuffer, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                                }
                            }
                            else
                            {
                                device_value_type beta(_beta);
                                device_value_type coeff(_coeff);

                                // now we need to explicitly conjugate Xbuffer
                                if (is_complex<value_type>::value)
                                {
                                    ASSERT(m_working_storage.is_bound(), "The working space buffer has not been bound.");
                                    ASSERT(m_working_size >= m_Xsize, "The working space array is not large enough to store temporary objects.");
                                    working = this->working_pointer(m_Xsize);
                                    CALL_AND_HANDLE(ops.complex_conjugate(m_Xsize, Xbuffer, working), "Failed to compute temporary complex conjugate array value.");
                                    CALL_AND_HANDLE(ops.gemv(m_opA, m_m, m_n, coeff, Abuffer, m_ldA, working, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(ops.gemv(m_opA, m_m, m_n, coeff, Abuffer, m_ldA, Xbuffer, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                                }
                            }
                        }
                        else
                        {
                            if (m_opA == backend_type::op_c)
                            {
                                ttype opA = backend_type::op_n;
                                if (is_complex<value_type>::value)
                                {
                                    ASSERT(m_working_storage.is_bound(), "The working space array is not large enough to store temporary objects.");
                                    ASSERT(m_working_size >= m_Xsize, "The working space array is not large enough to store temporary objects.");
                                    // conjugate X and the coefficients
                                    working = this->working_pointer(m_Xsize);
                                    CALL_AND_HANDLE(ops.complex_conjugate(m_Xsize, Xbuffer, working), "Failed to compute temporary complex conjugate array value.");
                                    _coeff = conj(_coeff);
                                    if (_beta != value_type(0.0))
                                    {
                                        _beta = conj(_beta);
                                        CALL_AND_HANDLE(ops.complex_conjugate(res.size(), rbuff, rbuff), "Failed to compute complex conjugate of result");
                                    }
                                    device_value_type beta(_beta);
                                    device_value_type coeff(_coeff);

                                    CALL_AND_HANDLE(ops.gemv(opA, m_m, m_n, coeff, Abuffer, m_ldA, working, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                                    CALL_AND_HANDLE(ops.complex_conjugate(res.size(), rbuff, rbuff), "Failed to compute complex conjugate of result");
                                }
                                else
                                {
                                    device_value_type coeff(_coeff);
                                    device_value_type beta(_beta);
                                    CALL_AND_HANDLE(ops.gemv(opA, m_m, m_n, coeff, Abuffer, m_ldA, Xbuffer, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                                }
                            }
                            else
                            {
                                device_value_type coeff(_coeff);
                                device_value_type beta(_beta);
                                CALL_AND_HANDLE(ops.gemv(m_opA, m_m, m_n, coeff, Abuffer, m_ldA, Xbuffer, m_incX, beta, rbuff, res.incx()), "Error when calling gemv.");
                            }
                        }
                    });
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to evaluate matrix vector product.");
                }
            }
        }; // matrix_vector_product

    } // namespace expression_templates

    template <typename T1, typename T2>
    struct traits<expression_templates::matrix_vector_product<T1, T2>>
    {
        using lvalue_type = typename traits<T1>::value_type;
        using rvalue_type = typename traits<T2>::value_type;
        using value_type = decltype(lvalue_type() * rvalue_type());
        using backend_type = typename traits<T1>::backend_type;
        using device_value_type = typename device_type<value_type, backend_type>::type;

        using shape_type = std::array<typename traits<backend_type>::size_type, 1>;
        using const_shape_reference = const shape_type &;
        static constexpr size_t rank = 1;
    };

} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_MATRIX_VECTOR_MULTIPLICATION_HPP_
