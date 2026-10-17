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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_CSR_MATRIX_VECTOR_MULTIPLICATION_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_CSR_MATRIX_VECTOR_MULTIPLICATION_HPP_

#include "matrix_vector_multiplication_base.hpp"

#include <type_traits>

namespace linalg
{

    namespace expression_templates
    {
        template <typename sparse_type, typename dense_type>
        class matrix_vector_product<sparse_type, dense_type,
                                    typename std::enable_if<is_dense_vector<dense_type>::value &&
                                                                is_csr_matrix_type<sparse_type>::value &&
                                                                has_same_backend<sparse_type, dense_type>::value &&
                                                                is_sparse_multiply_value<sparse_type, dense_type>::value,
                                                            void>::type> : public matrix_vector_product_base<matrix_vector_product<sparse_type, dense_type, void>>
        {
        public:
            using backend_type = typename traits<dense_type>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using index_type = typename traits<backend_type>::index_type;
            using left_type = sparse_type;
            using right_type = dense_type;
            using lvalue_type = typename traits<left_type>::value_type;
            using rvalue_type = typename traits<right_type>::value_type;
            using ldevice_value_type = typename traits<left_type>::device_value_type;
            using rdevice_value_type = typename traits<right_type>::device_value_type;

            using lvalue_ptr = typename std::add_pointer<typename std::add_const<ldevice_value_type>::type>::type;
            using rvalue_ptr = typename std::add_pointer<typename std::add_const<rdevice_value_type>::type>::type;
            using lstorage_type = buffer_view<const ldevice_value_type, backend_type>;
            using rstorage_type = buffer_view<const rdevice_value_type, backend_type>;
            using index_storage_type = buffer_view<const index_type, backend_type>;
            using index_ptr = typename std::add_pointer<typename std::add_const<index_type>::type>::type;

            using value_type = decltype(rvalue_type() * lvalue_type());
            using device_value_type = typename device_type<value_type, backend_type>::type;
            using self_type = matrix_vector_product<left_type, right_type>;
            using base_type = matrix_vector_product_base<self_type>;
            using ttype = typename backend_type::transform_type;

            static constexpr size_t rank = 1;

        protected:
            lstorage_type m_Astorage;
            index_storage_type m_rowptr;
            index_storage_type m_colind;
            rstorage_type m_Xstorage;

            size_type m_Asize, m_Xsize;
            size_type m_incX;

            using base_type::m_coeff;
            using base_type::m_m;
            using base_type::m_n;
            using base_type::m_opA;
            using base_type::m_opX;
            using base_type::m_working_storage;
            using base_type::m_working_size;

        public:
            matrix_vector_product(const value_type &coeff, const left_type &A, const right_type &X, bool transA = false, bool conjA = false, bool conjX = false)
            try : base_type(coeff, A.dims(), X.shape(), transA, conjA, conjX), m_Astorage(A.storage()), m_rowptr(A.topology().rowptr_storage()), m_colind(A.topology().colind_storage()), m_Xstorage(X.storage()), m_Asize(A.size()), m_Xsize(X.size()), m_incX(X.incx()) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct sparse dense matrix vector product object.");
            }

            template <typename working_type>
            matrix_vector_product(const value_type &coeff, const left_type &A, const right_type &X, working_type &working_buffer, bool transA = false, bool conjA = false, bool conjX = false)
            try : base_type(coeff, A.dims(), X.shape(), working_buffer, transA, conjA, conjX), m_Astorage(A.storage()), m_rowptr(A.topology().rowptr_storage()), m_colind(A.topology().colind_storage()), m_Xstorage(X.storage()), m_Asize(A.nnz()), m_Xsize(X.size()), m_incX(X.incx()) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct sparse dense matrix vector product object.");
            }

            matrix_vector_product(const matrix_vector_product &o, const value_type &factor)
            try : base_type(o, factor), m_Astorage(o.m_Astorage), m_rowptr(o.m_rowptr), m_colind(o.m_colind), m_Xstorage(o.m_Xstorage), m_Asize(o.m_Asize), m_Xsize(o.m_Xsize), m_incX(o.m_incX) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct sparse dense matrix vector product object.");
            }

            matrix_vector_product(const matrix_vector_product &o, bool conjugate = false)
            try : base_type(o, conjugate), m_Astorage(o.m_Astorage), m_rowptr(o.m_rowptr), m_colind(o.m_colind), m_Xstorage(o.m_Xstorage), m_Asize(o.m_Asize), m_Xsize(o.m_Xsize), m_incX(o.m_incX) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct sparse dense matrix vector product object.");
            }

            // This routine expects dense matrices in row major order.  And as such there is no need to perform the reordering of operations required for the dense dense matrix products.
            template <typename T3>
            void applicative_impl(T3 &res, value_type _beta = 0.0, value_type coeff_scale = 1.0)
            {
                try
                {
                    ASSERT(!res.storage().overlaps(m_Xstorage), "The matrix vector product does not support inplace products.");
                    device_value_type coeff(m_coeff * coeff_scale);
                    device_value_type beta(_beta);
                    size_type incc = res.incx();

                    ASSERT(m_opA == backend_type::op_h || m_opA == backend_type::op_t, "Transposed csr matrices are currently not supported.");
                    ttype opA = (m_opA == backend_type::op_h) ? backend_type::op_c : backend_type::op_n;
                    bool conjB = (m_opX == backend_type::op_c || m_opX == backend_type::op_h);

                    CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.csrmv(opA, conjB, m_n, m_m, m_Asize, coeff, m_Astorage.read(), m_rowptr.read(), m_colind.read(), m_Xstorage.read(), m_incX, beta, res.read_write(), incc); }), "Error when making call to backend::csrmv");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to compute csr matrix vector product.");
                }
            }
        }; // matrix_vector_product

    } // namespace expression_templates

} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_CSR_MATRIX_VECTOR_MULTIPLICATION_HPP_
