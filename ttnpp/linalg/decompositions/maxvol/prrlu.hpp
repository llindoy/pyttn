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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_MAXVOL_PRRLU_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_MAXVOL_PRRLU_HPP_

#include "../../utils/linalg_utils.hpp"
#include <common/exception_handling.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

namespace linalg
{

    // Pivot search strategy for prrlu
    enum class pivot_strategy
    {
        full,
        rook
    };

    // Rank-revealing partial-pivoting LU ("prrLU") with a tolerance- and/or max-rank-driven stopping rule.  Pivots are accepted while
    // they exceed tol times scale, or tol times the first pivot when scale is zero.  The elimination then continues for up to nspare
    // spare pivots above a working-precision threshold, returned after the rank accepted ones.
    template <typename T>
    class prrlu
    {
    public:
        using value_type = T;
        using real_type = typename get_real_type<T>::type;
        using size_type = std::size_t;

        struct result
        {
            std::vector<size_type> rows;
            std::vector<size_type> cols;
            size_type rank = 0;
            real_type first_pivot = real_type(0.0);
            real_type last_accepted = real_type(0.0);
            real_type first_rejected = real_type(0.0);
        };

        prrlu() : m_rng(0) {}

        void seed(unsigned int s) { m_rng.seed(s); }

        template <typename matrix_type>
        void operator()(const matrix_type &A, result &res, real_type tol, size_type maxrank = 0, pivot_strategy strat = pivot_strategy::full, real_type scale = real_type(0.0), size_type nspare = 0)
        {
            const size_type n = A.shape(0);
            const size_type m = A.shape(1);
            ASSERT(n > 0 && m > 0, "Failed to compute prrlu decomposition.  The input matrix must be non-empty.");
            const size_type maxr = std::min(n, m);
            const size_type rmax = (maxrank == 0) ? maxr : std::min(maxrank, maxr);

            std::vector<std::vector<value_type>> W(n, std::vector<value_type>(m));
            for (size_type i = 0; i < n; ++i)
            {
                for (size_type j = 0; j < m; ++j)
                {
                    W[i][j] = A(i, j);
                }
            }

            std::vector<size_type> rowmap(n), colmap(m);
            for (size_type i = 0; i < n; ++i)
            {
                rowmap[i] = i;
            }
            for (size_type j = 0; j < m; ++j)
            {
                colmap[j] = j;
            }

            res.rows.clear();
            res.cols.clear();
            res.rank = 0;
            res.first_pivot = real_type(0.0);
            res.last_accepted = real_type(0.0);
            res.first_rejected = real_type(0.0);

            real_type first_pivot(0.0);
            const real_type spare_tol = std::numeric_limits<real_type>::epsilon() * real_type(100.0);
            bool spare = false;

            for (size_type k = 0; k < maxr && (spare || k < rmax); ++k)
            {
                size_type pi, pj;
                real_type pval;
                if (strat == pivot_strategy::full)
                {
                    find_pivot_full(W, k, n, m, pi, pj, pval);
                }
                else
                {
                    find_pivot_rook(W, k, n, m, pi, pj, pval);
                }

                if (k == 0)
                {
                    first_pivot = pval;
                    res.first_pivot = pval;
                }

                real_type ref = (scale > real_type(0.0)) ? scale : first_pivot;
                real_type threshold = (ref > real_type(0.0)) ? tol * ref : tol;
                if (!spare && (pval <= threshold || pval <= real_type(0.0)))
                {
                    res.first_rejected = pval;
                    spare = true;
                }
                if (spare && (k >= res.rank + nspare || pval <= spare_tol * ref || pval <= real_type(0.0)))
                {
                    break;
                }

                if (pi != k)
                {
                    std::swap(W[pi], W[k]);
                    std::swap(rowmap[pi], rowmap[k]);
                }
                if (pj != k)
                {
                    for (size_type i = 0; i < n; ++i)
                    {
                        std::swap(W[i][pj], W[i][k]);
                    }
                    std::swap(colmap[pj], colmap[k]);
                }

                value_type piv = W[k][k];
                for (size_type i = k + 1; i < n; ++i)
                {
                    value_type factor = W[i][k] / piv;
                    for (size_type j = k + 1; j < m; ++j)
                    {
                        W[i][j] -= factor * W[k][j];
                    }
                }

                res.rows.push_back(rowmap[k]);
                res.cols.push_back(colmap[k]);
                if (!spare)
                {
                    res.rank = k + 1;
                    res.last_accepted = pval;
                }
            }
        }

    protected:
        void find_pivot_full(const std::vector<std::vector<value_type>> &W, size_type k, size_type n, size_type m, size_type &pi, size_type &pj, real_type &pval)
        {
            pi = k;
            pj = k;
            pval = real_type(0.0);
            for (size_type i = k; i < n; ++i)
            {
                for (size_type j = k; j < m; ++j)
                {
                    real_type v = std::abs(W[i][j]);
                    if (v > pval)
                    {
                        pval = v;
                        pi = i;
                        pj = j;
                    }
                }
            }
        }

        void find_pivot_rook(const std::vector<std::vector<value_type>> &W, size_type k, size_type n, size_type m, size_type &pi, size_type &pj, real_type &pval)
        {
            std::uniform_int_distribution<size_type> coldist(k, m - 1);
            size_type j = coldist(m_rng);
            size_type i = k;
            for (size_type iter = 0; iter < n + m; ++iter)
            {
                real_type best(-1.0);
                size_type besti = k;
                for (size_type ii = k; ii < n; ++ii)
                {
                    real_type v = std::abs(W[ii][j]);
                    if (v > best)
                    {
                        best = v;
                        besti = ii;
                    }
                }
                bool row_changed = (besti != i);
                i = besti;

                real_type bestc(-1.0);
                size_type bestj = k;
                for (size_type jj = k; jj < m; ++jj)
                {
                    real_type v = std::abs(W[i][jj]);
                    if (v > bestc)
                    {
                        bestc = v;
                        bestj = jj;
                    }
                }
                bool col_changed = (bestj != j);
                j = bestj;

                if (!row_changed && !col_changed)
                {
                    break;
                }
            }
            pi = i;
            pj = j;
            pval = std::abs(W[i][j]);
        }

        std::mt19937 m_rng;
    };

} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_MAXVOL_PRRLU_HPP_
