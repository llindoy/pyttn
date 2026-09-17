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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_MAXVOL_MAXVOL_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_MAXVOL_MAXVOL_HPP_

#include "../../utils/linalg_utils.hpp"
#include <common/exception_handling.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace linalg
{

    // Square maxvol: given a dense matrix A of shape n x r (n >= r), select r rows
    // maximising (approximately) the volume |det(A[rows,:])| of the resulting r x r
    // submatrix, via the classical greedy swap algorithm of Goreinov et al.
    template <typename T>
    class maxvol
    {
    public:
        using value_type = T;
        using real_type = typename get_real_type<T>::type;
        using size_type = std::size_t;

        maxvol() {}

        template <typename matrix_type>
        void operator()(const matrix_type &A, std::vector<size_type> &rows, matrix_type *Ainv_out = nullptr, real_type tol = real_type(1.01), size_type maxiter = 100)
        {
            const size_type n = A.shape(0);
            const size_type r = A.shape(1);
            ASSERT(n >= r, "Failed to compute maxvol decomposition.  The input matrix must be tall (n >= r).");
            ASSERT(r > 0, "Failed to compute maxvol decomposition.  The input matrix must have at least one column.");

            seed_rows(A, rows);

            std::vector<std::vector<value_type>> Ahat(r, std::vector<value_type>(r));
            for (size_type i = 0; i < r; ++i)
            {
                for (size_type j = 0; j < r; ++j)
                {
                    Ahat[i][j] = A(rows[i], j);
                }
            }
            std::vector<std::vector<value_type>> Ainv;
            invert(Ahat, Ainv);

            // C = A * Ainv,  shape n x r
            std::vector<std::vector<value_type>> C(n, std::vector<value_type>(r, value_type(0.0)));
            for (size_type i = 0; i < n; ++i)
            {
                for (size_type j = 0; j < r; ++j)
                {
                    value_type acc(0.0);
                    for (size_type k = 0; k < r; ++k)
                    {
                        acc += A(i, k) * Ainv[k][j];
                    }
                    C[i][j] = acc;
                }
            }

            std::vector<bool> is_selected(n, false);
            for (size_type i = 0; i < r; ++i)
            {
                is_selected[rows[i]] = true;
            }

            for (size_type iter = 0; iter < maxiter; ++iter)
            {
                size_type bi = 0, bj = 0;
                real_type bval(0.0);
                for (size_type i = 0; i < n; ++i)
                {
                    if (is_selected[i])
                    {
                        continue;
                    }
                    for (size_type j = 0; j < r; ++j)
                    {
                        real_type v = std::abs(C[i][j]);
                        if (v > bval)
                        {
                            bval = v;
                            bi = i;
                            bj = j;
                        }
                    }
                }
                if (bval <= tol)
                {
                    break;
                }

                size_type old_row = rows[bj];
                is_selected[old_row] = false;
                is_selected[bi] = true;
                rows[bj] = bi;

                // rank-1 update of C for the row swap at column bj
                value_type piv = C[bi][bj];
                std::vector<value_type> crow(r);
                for (size_type j = 0; j < r; ++j)
                {
                    crow[j] = C[bi][j];
                }
                crow[bj] -= value_type(1.0);
                for (size_type i = 0; i < n; ++i)
                {
                    value_type factor = C[i][bj] / piv;
                    for (size_type j = 0; j < r; ++j)
                    {
                        C[i][j] -= factor * crow[j];
                    }
                }
                for (size_type i = 0; i < r; ++i)
                {
                    value_type factor = Ainv[i][bj] / piv;
                    for (size_type j = 0; j < r; ++j)
                    {
                        Ainv[i][j] -= factor * crow[j];
                    }
                }
            }

            if (Ainv_out != nullptr)
            {
                Ainv_out->resize(r, r);
                for (size_type i = 0; i < r; ++i)
                {
                    for (size_type j = 0; j < r; ++j)
                    {
                        (*Ainv_out)(i, j) = Ainv[i][j];
                    }
                }
            }
        }

    protected:
        // Seed the initial row set via greedy partial-pivoting Gaussian elimination
        template <typename matrix_type>
        void seed_rows(const matrix_type &A, std::vector<size_type> &rows)
        {
            const size_type n = A.shape(0);
            const size_type r = A.shape(1);
            std::vector<std::vector<value_type>> W(n, std::vector<value_type>(r));
            for (size_type i = 0; i < n; ++i)
            {
                for (size_type j = 0; j < r; ++j)
                {
                    W[i][j] = A(i, j);
                }
            }

            rows.assign(r, 0);
            std::vector<bool> used(n, false);
            for (size_type k = 0; k < r; ++k)
            {
                size_type bi = 0;
                real_type bval(-1.0);
                for (size_type i = 0; i < n; ++i)
                {
                    if (used[i])
                    {
                        continue;
                    }
                    real_type v = std::abs(W[i][k]);
                    if (v > bval)
                    {
                        bval = v;
                        bi = i;
                    }
                }
                used[bi] = true;
                rows[k] = bi;

                value_type piv = W[bi][k];
                if (std::abs(piv) < real_type(1e-300))
                {
                    continue; // degenerate column; leave remaining rows for later steps
                }
                for (size_type i = 0; i < n; ++i)
                {
                    if (used[i])
                    {
                        continue;
                    }
                    value_type factor = W[i][k] / piv;
                    for (size_type j = k; j < r; ++j)
                    {
                        W[i][j] -= factor * W[bi][j];
                    }
                }
            }
        }

        // Gauss-Jordan inversion of a small square matrix, stored as a vector of rows.
        static void invert(const std::vector<std::vector<value_type>> &M, std::vector<std::vector<value_type>> &Minv)
        {
            const size_type r = M.size();
            std::vector<std::vector<value_type>> W = M;
            Minv.assign(r, std::vector<value_type>(r, value_type(0.0)));
            for (size_type i = 0; i < r; ++i)
            {
                Minv[i][i] = value_type(1.0);
            }

            for (size_type k = 0; k < r; ++k)
            {
                size_type piv_row = k;
                real_type piv_val = std::abs(W[k][k]);
                for (size_type i = k + 1; i < r; ++i)
                {
                    real_type v = std::abs(W[i][k]);
                    if (v > piv_val)
                    {
                        piv_val = v;
                        piv_row = i;
                    }
                }
                ASSERT(piv_val > real_type(0.0), "Failed to invert matrix in maxvol decomposition.  The selected submatrix is singular.");
                if (piv_row != k)
                {
                    std::swap(W[piv_row], W[k]);
                    std::swap(Minv[piv_row], Minv[k]);
                }

                value_type piv = W[k][k];
                for (size_type j = 0; j < r; ++j)
                {
                    W[k][j] /= piv;
                    Minv[k][j] /= piv;
                }
                for (size_type i = 0; i < r; ++i)
                {
                    if (i == k)
                    {
                        continue;
                    }
                    value_type factor = W[i][k];
                    if (factor == value_type(0.0))
                    {
                        continue;
                    }
                    for (size_type j = 0; j < r; ++j)
                    {
                        W[i][j] -= factor * W[k][j];
                        Minv[i][j] -= factor * Minv[k][j];
                    }
                }
            }
        }
    };

} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_MAXVOL_MAXVOL_HPP_
