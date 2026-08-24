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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_MATRIX_FUNCTIONS_MATRIX_EXPONENTIAL_PADE_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_MATRIX_FUNCTIONS_MATRIX_EXPONENTIAL_PADE_HPP_

#include "../decompositions_common.hpp"
#include "../lu_decomposition/lu_decomposition.hpp"

#include <array>
#include <cmath>

namespace linalg
{

    // Computes exp(scale*A) for a small dense matrix A via classical scaling-and-squaring with a degree-6 Pade rational approximant
    // (Higham, "The Scaling and Squaring Method for the Matrix Exponential Revisited", 2005)
    template <typename T, typename backend = blas_backend>
    class pade_matrix_exponential
    {
    public:
        using value_type = T;
        using real_type = typename get_real_type<T>::type;
        using backend_type = backend;
        using size_type = typename traits<backend_type>::size_type;
        using mat_type = matrix<value_type, backend_type>;

    protected:
        // degree-6 Pade coefficients for exp(x), c_k = (2m-k)!*m! / ((2m)!*k!*(m-k)!), m=6 
        static std::array<real_type, 7> pade6_coefficients()
        {
            const int m = 6;
            auto fact = [](int n) -> double
            {
                double r = 1.0;
                for (int i = 2; i <= n; ++i)
                {
                    r *= i;
                }
                return r;
            };
            std::array<real_type, 7> c;
            double f2m = fact(2 * m);
            double fm = fact(m);
            for (int k = 0; k <= m; ++k)
            {
                c[static_cast<size_t>(k)] = static_cast<real_type>(fact(2 * m - k) * fm / (f2m * fact(k) * fact(m - k)));
            }
            return c;
        }

        // conservative squaring threshold for degree-6 Pade
        static real_type theta6()
        {
            return real_type(1.0);
        }

        static real_type one_norm(const mat_type &A)
        {
            using std::abs;
            real_type nrm = 0;
            for (size_type j = 0; j < A.shape(1); ++j)
            {
                real_type colsum = 0;
                for (size_type i = 0; i < A.shape(0); ++i)
                {
                    colsum += abs(A(i, j));
                }
                if (colsum > nrm)
                {
                    nrm = colsum;
                }
            }
            return nrm;
        }

        static mat_type identity(size_type n)
        {
            mat_type I(n, n);
            I.fill_zeros();
            for (size_type i = 0; i < n; ++i)
            {
                I(i, i) = value_type(1.0);
            }
            return I;
        }

    public:
        mat_type operator()(const mat_type &A, value_type scale)
        {
            try
            {
                ASSERT(A.shape(0) == A.shape(1), "Failed to compute matrix exponential.  The matrix is not square.");
                size_type n = A.shape(0);
                if (n == 0)
                {
                    return mat_type(0, 0);
                }

                mat_type B0;
                CALL_AND_HANDLE(B0 = A * scale, "Failed to scale input matrix.");

                real_type nrm = one_norm(B0);
                int s = 0;
                real_type th = theta6();
                real_type scaled_norm = nrm;
                while (scaled_norm > th)
                {
                    ++s;
                    scaled_norm = nrm / std::pow(real_type(2.0), s);
                }

                mat_type B;
                if (s > 0)
                {
                    CALL_AND_HANDLE(B = B0 * (real_type(1.0) / std::pow(real_type(2.0), s)), "Failed to scale matrix for squaring.");
                }
                else
                {
                    B = B0;
                }

                std::array<real_type, 7> c = pade6_coefficients();
                mat_type I = identity(n);

                mat_type A2, A4, A6;
                CALL_AND_HANDLE(A2 = B * B, "Failed to compute B^2.");
                CALL_AND_HANDLE(A4 = A2 * A2, "Failed to compute B^4.");
                CALL_AND_HANDLE(A6 = A2 * A4, "Failed to compute B^6.");

                // V = c0*I + c2*A2 + c4*A4 + c6*A6  (even powers)
                // U = B*(c1*I + c3*A2 + c5*A4)      (odd powers, B factored out)
                mat_type V, Uinner, U;
                CALL_AND_HANDLE(V = c[0] * I + c[2] * A2 + c[4] * A4 + c[6] * A6, "Failed to form even Pade polynomial.");
                CALL_AND_HANDLE(Uinner = c[1] * I + c[3] * A2 + c[5] * A4, "Failed to form odd Pade polynomial.");
                CALL_AND_HANDLE(U = B * Uinner, "Failed to form odd Pade polynomial.");

                mat_type N, D;
                CALL_AND_HANDLE(N = V + U, "Failed to form Pade numerator.");
                CALL_AND_HANDLE(D = V - U, "Failed to form Pade denominator.");

                // solve D*X = N for X = Pade approximant of exp(B)
                vector<typename traits<backend_type>::int_type, backend_type> ipiv;
                lu_decomposition<mat_type> lu;
                CALL_AND_HANDLE(lu(D, ipiv), "Failed to factorise Pade denominator.");
                CALL_AND_HANDLE(lu.solve(D, ipiv, N), "Failed to solve Pade rational system.");
                mat_type X = N;

                for (int i = 0; i < s; ++i)
                {
                    mat_type X2;
                    CALL_AND_HANDLE(X2 = X * X, "Failed to square matrix during scaling-and-squaring.");
                    X = X2;
                }
                return X;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing Pade matrix exponential.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute Pade matrix exponential.");
            }
        }
    };

} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_MATRIX_FUNCTIONS_MATRIX_EXPONENTIAL_PADE_HPP_
