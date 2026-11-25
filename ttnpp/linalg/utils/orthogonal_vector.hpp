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

#ifndef PYTTN_LINALG_UTILS_ORTHOGONAL_VECTOR_HPP_
#define PYTTN_LINALG_UTILS_ORTHOGONAL_VECTOR_HPP_

#include "linalg_utils.hpp"
#include "../dense.hpp"
#include "../backends/compute_scope.hpp"
#include "../backends/dispatch.hpp"
#include <cmath>
#include <limits>
#include <vector>

namespace linalg
{

    // Random vectors orthonormal to a set of orthonormal rows, drawn and orthonormalised as one block: block classical Gram-Schmidt
    // against the rows, then Cholesky QR of the block, both twice.  The gemms run on the active compute side and only the small gram
    // matrices cross to the host.  A block too close to dependent for Cholesky QR falls back to modified Gram-Schmidt on the host.
    template <typename T, typename backend>
    class orthogonal_vector
    {
    public:
        using real_type = typename get_real_type<T>::type;
        using size_type = typename traits<backend>::size_type;

    private:
        using dv = typename device_type<T, backend>::type;
        using matrix_type = matrix<T, backend>;
        using host_matrix = matrix<T, blas_backend>;

        static T conj_value(const T &v)
        {
            if constexpr (is_complex<T>::value){return std::conj(v);}
            else{return v;}
        }

        // One pass on the n rows of X (an n x d row major block, so a column major d x n one), on backend be: project out the k
        // orthonormal rows of O, then Y = R^{-H} X with R the Cholesky factor of the gram matrix of X, so that row i of Y spans rows
        // 0..i of X.  False if the squared residual of a row is at most tol2 times its squared norm before the projection (first
        // pass) or than tol2 (second).
        template <typename be>
        static bool cholesky_qr_pass(const T *O, size_type k, matrix<T, be> &X, matrix<T, be> &Y, real_type tol2, bool first)
        {
            using bdv = typename device_type<T, be>::type;
            const bdv *Ob = reinterpret_cast<const bdv *>(O);
            const size_type n = X.shape(0), d = X.shape(1);
            matrix<T, be> C, G, W;
            host_matrix Ch, Gh, Wh;
            if (k != 0)
            {
                C.resize(n, k);
                dispatch<be>([&](auto ops)
                {
                    ops.gemm(be::op_h, be::op_n, k, n, d, bdv(1), Ob, d, X.read(), d, bdv(0), C.write(), k);
                    ops.gemm(be::op_n, be::op_n, d, n, k, bdv(-1), Ob, d, C.read(), k, bdv(1), X.read_write(), d);
                });
                if (first){Ch = C;}
            }
            G.resize(n, n);
            dispatch<be>([&](auto ops){ ops.gemm(be::op_h, be::op_n, n, n, d, bdv(1), X.read(), d, X.read(), d, bdv(0), G.write(), n); });
            Gh = G;

            // column major, so <x_i, x_j> is Gh(j, i) and R(i, j) is r[i + j n]
            std::vector<T> r(n * n, T(0)), w(n * n, T(0));
            for (size_type j = 0; j < n; ++j)
            {
                real_type norm2 = 1;
                if (first)
                {
                    norm2 = std::real(Gh(j, j));
                    for (size_type l = 0; l < k; ++l){norm2 += std::norm(Ch(j, l));}
                }
                for (size_type i = 0; i < j; ++i)
                {
                    T s = Gh(j, i);
                    for (size_type l = 0; l < i; ++l){s -= conj_value(r[l + i * n]) * r[l + j * n];}
                    r[i + j * n] = s / r[i + i * n];
                }
                real_type r2 = std::real(Gh(j, j));
                for (size_type l = 0; l < j; ++l){r2 -= std::norm(r[l + j * n]);}
                if (!std::isfinite(r2) || !(r2 > tol2 * norm2)){return false;}
                r[j + j * n] = T(std::sqrt(r2));
            }
            // W = R^{-1}, upper triangular, column by column
            for (size_type j = 0; j < n; ++j)
            {
                w[j + j * n] = T(1) / r[j + j * n];
                for (size_type i = 0; i < j; ++i)
                {
                    T s(0);
                    for (size_type l = i; l < j; ++l){s += w[i + l * n] * r[l + j * n];}
                    w[i + j * n] = -s / r[j + j * n];
                }
            }
            Wh.resize(n, n);
            for (size_type j = 0; j < n; ++j){for (size_type i = 0; i < n; ++i){Wh(j, i) = w[i + j * n];}}
            W = Wh;
            dispatch<be>([&](auto ops){ ops.gemm(be::op_n, be::op_n, d, n, n, bdv(1), X.read(), d, W.read(), n, bdv(0), Y.write(), d); });
            return true;
        }

        // the block algorithm on backend be, whose memory O and P are in
        template <typename be>
        static bool block_orthonormalise_on(const T *O, size_type k, T *P, size_type n, size_type d)
        {
            using bdv = typename device_type<T, be>::type;
            matrix<T, be> A(n, d), B(n, d);
            dispatch<be>([&](auto ops){ ops.copy(reinterpret_cast<const bdv *>(P), n * d, A.write()); });
            if (!cholesky_qr_pass(O, k, A, B, real_type(1e-10), true)){return false;}
            if (!cholesky_qr_pass(O, k, B, A, real_type(0.25), false)){return false;}
            dispatch<be>([&](auto ops){ ops.copy(A.read(), n * d, reinterpret_cast<bdv *>(P)); });
            return true;
        }

    public:
        // Orthonormalise the n rows of the n x d block at P, in order, against the k orthonormal rows at O, both pointers on the active
        // compute side.  False, leaving P as it was, when the rows are too close to dependent (a row's residual at most 1e-5 of its
        // norm) for Cholesky QR.  On the host the work uses host temporaries, which a device backend would otherwise pin.
        static bool block_orthonormalise(const dv *O, size_type k, dv *P, size_type n, size_type d)
        {
            if (n == 0){return true;}
            if (n + k > d){return false;}
            const T *Oh = reinterpret_cast<const T *>(O);
            T *Ph = reinterpret_cast<T *>(P);
            if constexpr (!std::is_same<backend, blas_backend>::value)
            {
                if (computeScope::on_device()){return block_orthonormalise_on<backend>(Oh, k, Ph, n, d);}
            }
            return block_orthonormalise_on<blas_backend>(Oh, k, Ph, n, d);
        }

        // Orthonormalise the first nrequested candidate rows against the occupied rows, keeping them in order, and return how many are
        // independent.  Those are compacted to the front and the remaining requested rows are zeroed.
        template <typename occ_type, typename candidate_type>
        static size_type orthogonalize_and_compact(const occ_type &occupied, candidate_type &candidates, size_type nrequested)
        {
            ASSERT(nrequested <= candidates.shape(0), "Too many candidate vectors requested.");
            if (nrequested == 0){return 0;}
            const size_type k = occupied.shape(0);
            ASSERT(k == 0 || occupied.shape(1) == candidates.shape(1), "The occupied and candidate vectors have different dimensions.");
            if (block_orthonormalise(k == 0 ? nullptr : occupied.read(), k, candidates.read_write(), nrequested, candidates.shape(1))){return nrequested;}
            side_scope<backend> host(compute_side::host);
            return mgs_compact(occupied, candidates, nrequested);
        }

        // Fill rows iskip.. (up to the row dimension) of ct with random vectors orthonormal to each other and to its first iskip rows,
        // which must be orthonormal
        template <typename mattype>
        static void pad_random(mattype &&ct, size_type iskip, random_engine<backend> &rng, real_type tol = 1e-12)
        {
            const size_type d = ct.shape(1);
            const size_type nrows = std::min(ct.shape(0), d);
            ASSERT(iskip <= nrows, "Invalid occupied basis size.");
            if (iskip == nrows){return;}
            matrix_type P(nrows - iskip, d);
            rng.fill_normal(P);
            if (block_orthonormalise(iskip == 0 ? nullptr : ct.read(), iskip, P.read_write(), nrows - iskip, d))
            {
                dispatch<backend>([&](auto ops){ ops.copy(P.read(), (nrows - iskip) * d, ct.read_write() + iskip * d); });
                return;
            }
            side_scope<backend> host(compute_side::host);
            pad_random_mgs(ct, iskip, rng, tol);
        }

        // Fill x with a random unit vector orthogonal to the orthonormal rows of ct
        template <typename mattype, typename rettype>
        static void generate(mattype &&ct, rettype &&x, random_engine<backend> &rng, real_type /*tol*/ = 1e-12)
        {
            ASSERT(x.size() == ct.shape(1), "Cannot generate random vector output vector is not the correct size.");
            ASSERT(ct.shape(0) < ct.shape(1), "Cannot generate random orthogonal output vector if the matrix fully spans the space.");

            // a basis that is not finite, or that spans the space numerically, never gives a vector: give up rather than loop
            const size_type k = ct.shape(0);
            for (size_type attempt = 0; attempt < 64; ++attempt)
            {
                rng.fill_normal(x);
                if (block_orthonormalise(k == 0 ? nullptr : ct.read(), k, x.read_write(), 1, ct.shape(1))){return;}
            }
            RAISE_NUMERIC("Unable to generate a random vector orthogonal to the basis: the basis is not finite or spans the space.");
        }

    private:
        // modified Gram-Schmidt, twice, one candidate at a time, dropping those with no independent component
        template <typename occ_type, typename candidate_type>
        static size_type mgs_compact(const occ_type &occupied, candidate_type &candidates, size_type nrequested)
        {
            const size_type dim = candidates.shape(1);
            const real_type eps = std::numeric_limits<real_type>::epsilon();
            const real_type dim_scale = static_cast<real_type>(std::max<size_type>(1, dim));
            size_type accepted = 0;

            for (size_type i = 0; i < nrequested; ++i)
            {
                auto candidate = candidates[i];
                real_type initial_norm = std::sqrt(std::real(dot_product(conj(candidate), candidate)));
                if (!std::isfinite(initial_norm) || initial_norm == real_type(0)) continue;

                for (size_type pass = 0; pass < 2; ++pass)
                {
                    for (size_type j = 0; j < occupied.shape(0); ++j){candidate -= dot_product(conj(occupied[j]), candidate) * occupied[j];}
                    for (size_type j = 0; j < accepted; ++j){candidate -= dot_product(conj(candidates[j]), candidate) * candidates[j];}
                }

                real_type residual_norm = std::sqrt(std::real(dot_product(conj(candidate), candidate)));
                const real_type rank_tol = real_type(32) * eps * dim_scale * initial_norm;
                if (!std::isfinite(residual_norm) || residual_norm <= rank_tol) continue;

                candidate /= residual_norm;
                real_type final_norm = std::sqrt(std::real(dot_product(conj(candidate), candidate)));
                if (!std::isfinite(final_norm) || final_norm == real_type(0)) continue;
                if (final_norm != real_type(1)) candidate /= final_norm;

                if (accepted != i) candidates[accepted] = candidate;
                ++accepted;
            }

            for (size_type i = accepted; i < nrequested; ++i) candidates[i].fill_zeros();
            return accepted;
        }

        // one random row at a time, each retried until it has an independent component
        template <typename mattype>
        static void pad_random_mgs(mattype &&ct, size_type iskip, random_engine<backend> &rng, real_type tol)
        {
            const size_type max_attempts = 64;
            for (size_type i = iskip; i < std::min(ct.shape(0), ct.shape(1)); ++i)
            {
                bool vector_generated = false;
                for (size_type attempt = 0; attempt < max_attempts && !vector_generated; ++attempt)
                {
                    rng.fill_normal(ct[i]);
                    real_type initial_norm = std::sqrt(std::real(dot_product(conj(ct[i]), ct[i])));
                    if (!std::isfinite(initial_norm) || initial_norm <= tol) continue;

                    for (size_type pass = 0; pass < 2; ++pass)
                    {
                        for (size_type j = 0; j < i; ++j){ct[i] -= dot_product(conj(ct[j]), ct[i]) * ct[j];}
                    }
                    real_type norm = std::sqrt(std::real(dot_product(conj(ct[i]), ct[i])));
                    real_type rank_tol = real_type(32) * std::numeric_limits<real_type>::epsilon() * static_cast<real_type>(std::max<size_type>(1, ct.shape(1))) * initial_norm;
                    if (std::isfinite(norm) && norm > std::max(tol, rank_tol))
                    {
                        ct[i] /= norm;
                        vector_generated = true;
                    }
                }
                if (!vector_generated){RAISE_NUMERIC("Unable to generate a numerically independent random padding vector.");}
            }
        }
    };

} // linalg

#endif // PYTTN_LINALG_UTILS_ORTHOGONAL_VECTOR_HPP_
