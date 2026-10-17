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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_LU_DECOMPOSITION_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_LU_DECOMPOSITION_HPP_

#include "../decompositions_common.hpp"
#include "../../backends/blas/blas_algebra.hpp"
#include "../../backends/blas/blas_backend.hpp"

namespace linalg
{

    namespace internal
    {
        struct lu_result_validation
        {
            template <typename matrix, typename ipiv_type>
            static void validate_ipiv(const matrix &m, ipiv_type &ipiv)
            {
                size_t minmn = m.shape(0) > m.shape(1) ? m.shape(1) : m.shape(0);
                if (ipiv.size() != minmn)
                {
                    CALL_AND_HANDLE(ipiv.resize(minmn), "Failed to reshape the pivot array.");
                }
            }

            template <typename matrix, typename mat2, typename mat3>
            static bool validate_L_U(const matrix &m, mat2 &L, mat3 &U)
            {
                bool is_wide = m.shape(0) > m.shape(1);
                size_t minmn = m.shape(0) > m.shape(1) ? m.shape(1) : m.shape(0);
                if (is_wide)
                {
                    L.resize(m.shape(0), m.shape(0));
                    U.resize(m.shape(0), m.shape(1));
                }
                else
                {
                    L.resize(m.shape(0), m.shape(1));
                    U.resize(m.shape(1), m.shape(1));
                }
                return is_wide;
            }
        };
    }

    // here we are performing an LU decomposition of the column major representation of the matrix of interest.  That is we are performing an LU decomposition of A^T
    template <typename matrix_type>
    class lu_decomposition<matrix_type, typename std::enable_if<is_dense_matrix<matrix_type>::value && std::is_same<typename traits<matrix_type>::backend_type, blas_backend>::value, void>::type>
    {
    public:
        using value_type = typename std::remove_cv<typename traits<matrix_type>::value_type>::type;
        using backend_type = typename traits<matrix_type>::backend_type;
        using size_type = typename traits<backend_type>::size_type;
        using mem_trans = memory::transfer<backend_type, backend_type>;

    public:
        lu_decomposition() {}

        template <typename mat_type, typename mat_typeb>
        internal::valid_decomp_matrix_type_2<matrix_type, mat_type, mat_typeb, void>
        operator()(const mat_type &A, mat_typeb &LU, vector<typename traits<backend_type>::int_type, backend_type> &ipiv)
        {
            try
            {
                CALL_AND_HANDLE(internal::lu_result_validation::validate_ipiv(A, ipiv), "Failed to validate pivot array.");
                CALL_AND_HANDLE(LU = A, "Failed to copy matrix.");
                CALL_AND_HANDLE(backend_algebra<blas_backend>::getrf(LU.size(1), LU.size(0), LU.read_write(), LU.size(1), ipiv.write()), "Lapack call failed.");
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating LU decomposition.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate LU decomposition.");
            }
        }

        template <typename mat_type, typename mat_typeb, typename mat_typec>
        internal::valid_decomp_matrix_type_3<matrix_type, mat_type, mat_typeb, mat_typec, void>
        operator()(const mat_type &A, mat_typeb &L, mat_typec &U, vector<typename traits<backend_type>::int_type, backend_type> &ipiv)
        {
            try
            {
                CALL_AND_HANDLE(internal::lu_result_validation::validate_ipiv(A, ipiv), "Failed to validate pivot array.");

                bool is_wide = validate_L_U(A, L, U); // the matrix we are working with is wide.  So the column major representation of it is narrow
                if (is_wide)
                {
                    CALL_AND_HANDLE(U = A, "Failed to copy matrix.");
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::getrf(U.size(1), U.size(0), U.read_write(), U.size(1), ipiv.write()), "Lapack call failed.");

                    // transfer the lower triangular part across to the L array.
                    L.fill_zeros();
                    for (size_t i = 0; i < A.size(0); ++i)
                    {
                        for (size_t j = 0; j < i; ++j)
                        {
                            L(i, j) = U(i, j);
                            U(i, j) = value_type(0.0);
                        }
                        L(i, i) = value_type(1.0);
                    }
                }
                else
                {
                    CALL_AND_HANDLE(L = A, "Failed to copy matrix.");
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::getrf(L.size(1), L.size(0), L.read_write(), L.size(1), ipiv.write()), "Lapack call failed.");

                    // transfer the upper triangular part across to the U array.
                    U.fill_zeros();
                    for (size_t i = 0; i < A.size(1); ++i)
                    {
                        for (size_t j = 0; j <= i; ++j)
                        {
                            U(i, j) = L(i, j);
                            L(i, j) = value_type(0.0);
                        }
                        L(i, i) = value_type(1.0);
                    }
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating LU decomposition.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate LU decomposition.");
            }
        }

        template <typename mat_type>
        typename std::enable_if<internal::valid_decomposition_matrix<mat_type, value_type, backend_type>::value, void>::type
        operator()(mat_type &A, vector<typename traits<backend_type>::int_type, backend_type> &ipiv)
        {
            try
            {
                CALL_AND_HANDLE(internal::lu_result_validation::validate_ipiv(A, ipiv), "Failed to validate pivot array.");
                CALL_AND_HANDLE(backend_algebra<blas_backend>::getrf(A.size(1), A.size(0), A.read_write(), A.size(1), ipiv.write()), "Lapack call failed.");
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating LU decomposition.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate LU decomposition.");
            }
        }

        // Solve A*X = B (square A only) given an already-computed in-place
        // LU factorisation (as produced by operator()(A, ipiv) above) - B is
        // overwritten with the solution X.  Mirrors that overload's
        // row-major/column-major "transpose trick" (LDA=LU.size(1),
        // LDB=B.size(1)), which is exact for square matrices since
        // size(0)==size(1) there.
        template <typename mat_type, typename mat_typeb>
        typename std::enable_if<internal::valid_decomposition_matrix<mat_type, value_type, backend_type>::value, void>::type
        solve(const mat_type &LU, const vector<typename traits<backend_type>::int_type, backend_type> &ipiv, mat_typeb &B, char trans = 'N')
        {
            try
            {
                ASSERT(LU.size(0) == LU.size(1), "Failed to solve linear system.  The LU factor is not a square matrix.");
                CALL_AND_HANDLE(backend_algebra<blas_backend>::getrs(trans, LU.size(1), B.size(1), const_cast<value_type *>(LU.read()), LU.size(1), const_cast<typename traits<backend_type>::int_type *>(ipiv.read()), B.read_write(), B.size(1)), "Lapack call failed.");
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("solving linear system from LU decomposition.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to solve linear system from LU decomposition.");
            }
        }
    };

} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_LU_DECOMPOSITION_HPP_//
