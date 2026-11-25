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

#ifndef PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_HERMITIAN_KRYLOV_EIGENSOLVER_HPP_
#define PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_HERMITIAN_KRYLOV_EIGENSOLVER_HPP_

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <algorithm>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <linalg/decompositions/eigensolvers/eigensolver.hpp>

namespace utils
{
    // Raised when an operator declared Hermitian is not, which the Krylov solvers pass on rather than treat as a numerical failure.
    class non_hermitian_operator : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    // Diagonalises the Hessenberg matrix of an Arnoldi iteration on an operator declared Hermitian from its real symmetric tridiagonal part.
    template <typename real_type>
    class hermitian_krylov_eigensolver
    {
    public:
        using size_type = std::size_t;

    protected:
        std::vector<real_type> m_d;
        std::vector<real_type> m_e;
        std::vector<real_type> m_z;
        std::vector<real_type> m_work;

        // Arnoldi on a Hermitian operator leaves an anti-Hermitian part of order k eps |H| in its Hessenberg matrix, which sqrt(eps) clears by
        // a factor of about 1e8 while staying far below the order one part of an operator that is not Hermitian.
        real_type m_tol = std::sqrt(std::numeric_limits<real_type>::epsilon());
        bool m_checked = false;

    public:
        const real_type &tolerance() const { return m_tol; }
        real_type &tolerance() { return m_tol; }

        // the next decomposition checks the Hessenberg matrix again
        void recheck() { m_checked = false; }

        // The largest anti-Hermitian element of the leading k x k Hessenberg matrix of arn relative to its largest element.
        template <typename arnoldi_type>
        static real_type anti_hermitian_part(const arnoldi_type &arn, size_type k)
        {
            using std::abs;
            real_type scale = 0;
            real_type dev = 0;
            for (size_type j = 0; j < k; ++j)
            {
                const size_type imax = std::min(j + 2, k);
                for (size_type i = 0; i < imax; ++i)
                {
                    const auto hij = arn.h(i, j);
                    scale = std::max(scale, real_type(abs(hij)));
                    if (i + 1 < j){dev = std::max(dev, real_type(abs(hij)));}
                    else if (i + 1 == j){dev = std::max(dev, real_type(abs(hij - std::conj(arn.h(j, i)))));}
                    else if (i == j){dev = std::max(dev, real_type(abs(std::imag(hij))));}
                }
            }
            return scale > real_type(0) ? dev / scale : real_type(0);
        }

        // Raises if the leading k x k Hessenberg matrix of arn is not Hermitian to within the tolerance.
        template <typename arnoldi_type>
        void check(const arnoldi_type &arn, size_type k) const
        {
            const real_type dev = anti_hermitian_part(arn, k);
            if (!(dev <= m_tol))
            {
                std::ostringstream oss;
                oss << "The operator was declared Hermitian but is not: the Krylov Hessenberg matrix has an anti-Hermitian part " << dev << " times its largest element, above the tolerance " << m_tol << ".  Clear the hermitian flag of the operator.";
                throw non_hermitian_operator(oss.str());
            }
        }

        // The eigenvalues and right and left eigenvectors of the leading k x k Hessenberg matrix of arn, laid out as the upper Hessenberg eigensolver lays them out.
        template <typename arnoldi_type, typename vals_type, typename rvecs_type, typename lvecs_type>
        void operator()(const arnoldi_type &arn, size_type k, vals_type &vals, rvecs_type &rvecs, lvecs_type &lvecs)
        {
#ifndef NDEBUG
            CALL_AND_RETHROW(check(arn, k));
#else
            if (!m_checked)
            {
                CALL_AND_RETHROW(check(arn, k));
                m_checked = true;
            }
#endif
            m_d.resize(k);
            m_e.resize(k > 1 ? k - 1 : 1);
            m_z.resize(k * k);
            m_work.resize(k > 1 ? 2 * k - 2 : 1);
            for (size_type i = 0; i < k; ++i){m_d[i] = std::real(arn.h(i, i));}
            for (size_type i = 0; i + 1 < k; ++i){m_e[i] = std::real(arn.h(i + 1, i));}
            if (k > 0){CALL_AND_HANDLE(linalg::backend_algebra<linalg::blas_backend>::stev('V', k, m_d.data(), m_e.data(), m_z.data(), k, m_work.data()), "Failed to diagonalise the tridiagonal Krylov matrix.");}

            // the eigenvectors are the columns of the column major z, and orthonormal so that they are their own left eigenvectors
            if (vals.shape(0) != vals.shape(1) || vals.nelems() != k){CALL_AND_HANDLE(vals.resize(k), "Failed to resize the eigenvalues.");}
            if (rvecs.shape(0) != k || rvecs.shape(1) != k){CALL_AND_HANDLE(rvecs.resize(k, k), "Failed to resize the right eigenvectors.");}
            if (lvecs.shape(0) != k || lvecs.shape(1) != k){CALL_AND_HANDLE(lvecs.resize(k, k), "Failed to resize the left eigenvectors.");}
            for (size_type j = 0; j < k; ++j)
            {
                vals(j, j) = m_d[j];
                for (size_type i = 0; i < k; ++i)
                {
                    rvecs(i, j) = m_z[i + j * k];
                    lvecs(i, j) = m_z[i + j * k];
                }
            }
        }
    };
}

#endif // PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_HERMITIAN_KRYLOV_EIGENSOLVER_HPP_
