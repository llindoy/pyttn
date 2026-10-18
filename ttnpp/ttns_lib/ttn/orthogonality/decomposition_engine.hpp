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

#ifndef PYTTN_TTNS_LIB_TTN_ORTHOGONALITY_DECOMPOSITION_ENGINE_HPP_
#define PYTTN_TTNS_LIB_TTN_ORTHOGONALITY_DECOMPOSITION_ENGINE_HPP_

#include <optional>
#include <common/exception_handling.hpp>
#include <common/zip.hpp>
#include <common/logging.hpp>
#include <common/force_inline.hpp>
#include <linalg/decompositions/singular_value_decomposition/singular_value_decomposition.hpp>
#include <linalg/decompositions/randomised_singular_value_decomposition/randomised_singular_value_decomposition.hpp>
#include <linalg/decompositions/eigensolvers/eigensolver.hpp>
#include <linalg/backends/dispatch.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace ttns
{
    namespace orthogonality
    {

        enum truncation_mode
        {
            weight_truncation = 0,
            singular_values_truncation = 1,
            // 2 is unused: it was second_order_truncation, never implemented, and the values are kept for serialised states
            discarded_norm_truncation = 3
        };

        // How the site decompositions factorise a node tensor
        //   gesvd      - svd
        //   qr_first   - Householder QR then SVD of R matrix - only useful for cuda
        //   randomised - randomised svd with exact svd fall back
        //   gram       -  eigen decomposition of gram matrix
        enum decomposition_mode
        {
            gesvd = 0,
            qr_first = 1,
            randomised = 2,
            gram = 3
        };

        // What a decomposition has to leave in S.  Only the first needs an SVD: a QR gives the other two, with a placeholder that
        // preserves the norm of the spectrum when its norm is all that is read, and with nothing when the spectrum is not read at all.
        enum class spectrum
        {
            values = 0,
            norm_only = 1,
            unused = 2
        };

        namespace detail
        {
            template <typename E, typename A, typename S, typename U, typename V, typename = void>
            struct svd_engine_has_mode : std::false_type{};
            template <typename E, typename A, typename S, typename U, typename V>
            struct svd_engine_has_mode<E, A, S, U, V, decltype(void(std::declval<E &>()(std::declval<const A &>(), std::declval<S &>(), std::declval<U &>(), std::declval<V &>(), true, linalg::svd_mode::gesvd)))> : std::true_type{};

            // Run the decomposition in the requested mode.  
            template <typename E, typename A, typename S, typename U, typename V>
            static inline typename std::enable_if<svd_engine_has_mode<E, A, S, U, V>::value, bool>::type svd_call(E &eng, const A &a, S &s, U &u, V &v, bool compute_full, linalg::svd_mode mode)
            {
                CALL_AND_RETHROW(return eng(a, s, u, v, compute_full, mode));
            }
            template <typename E, typename A, typename S, typename U, typename V>
            static inline typename std::enable_if<!svd_engine_has_mode<E, A, S, U, V>::value, bool>::type svd_call(E &eng, const A &a, S &s, U &u, V &v, bool compute_full, linalg::svd_mode)
            {
                CALL_AND_RETHROW(eng(a, s, u, v, compute_full));
                return true;
            }
        } // namespace detail

        // Fill columns k..n-1 of the row-major m x n matrix M with unit vectors orthogonal to one another
        template <typename Mtype, typename T, typename backend>
        void complete_isometry_columns(Mtype &M,
                                       typename linalg::traits<backend>::size_type m,
                                       typename linalg::traits<backend>::size_type n,
                                       typename linalg::traits<backend>::size_type k,
                                       linalg::matrix<T, backend> &pad_Q, linalg::matrix<T, backend> &pad_v,
                                       linalg::matrix<T, backend> &pad_w, linalg::matrix<T, backend> &pad_p)
        {
            using size_type = typename linalg::traits<backend>::size_type;
            using real_type = typename linalg::get_real_type<T>::type;
            if (n <= k){return;}
            ASSERT(n <= m, "Failed to complete the columns of a matrix to an orthonormal set.  It has fewer rows than columns.");
            using int_type = typename linalg::traits<backend>::int_type;
            using device_value_type = typename linalg::device_type<T, backend>::type;
            std::vector<T> candidate(m, T(0.0));
            for (size_type c = k; c < n; ++c)
            {
                bool placed = false;
                for (size_type j = 0; j < m && !placed; ++j)
                {
                    CALL_AND_HANDLE(pad_v.resize(m, 1), "Failed to resize the padding vector.");
                    std::fill(candidate.begin(), candidate.end(), T(0.0));
                    candidate[j] = T(1.0);
                    CALL_AND_HANDLE(linalg::copy_from_host_pointer(pad_v.storage(), candidate.data(), m), "Failed to stage a candidate padding column.");

                    if (c > 0)
                    {
                        CALL_AND_HANDLE(pad_Q.resize(m, c), "Failed to resize the padding projector.");
                        linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(m, c, M.read(), n, pad_Q.write(), c); });
                        CALL_AND_HANDLE(pad_w = linalg::adjoint(pad_Q) * pad_v, "Failed to project a candidate padding column.");
                        CALL_AND_HANDLE(pad_p = pad_Q * pad_w, "Failed to project a candidate padding column.");
                        linalg::dispatch<backend>([&](auto ops){ ops.axpy(static_cast<int_type>(m), device_value_type(T(-1.0)), pad_p.read(), 1, pad_v.read_write(), 1); });
                    }

                    auto flat = pad_v.reinterpret_shape(m);
                    const real_type nrm2 = std::abs(std::real(linalg::dot_product(linalg::conj(flat), flat)));
                    if (nrm2 > real_type(0.25))
                    {
                        linalg::dispatch<backend>([&](auto ops)
                        {
                            ops.scal(static_cast<int_type>(m), device_value_type(T(real_type(1.0) / std::sqrt(nrm2))), pad_v.read_write(), 1);
                            ops.copy_matrix_subblock(m, 1, pad_v.read(), 1, M.read_write() + c, n);
                        });
                        placed = true;
                    }
                }
                ASSERT(placed, "Failed to complete the columns of a matrix to an orthonormal set.");
            }
        }

        // The Hermitian eigendecomposition of a gram matrix.
        template <typename T, typename backend>
        class gram_eigensolver
        {
        public:
            using real_type = typename linalg::get_real_type<T>::type;

            //the side the eigendecomposition runs on is set by the computeScope of the decomposition step (see decomposition_scope),
            //except that a small one requested on the device is done on the host (host_svd_size)
            template <typename gram_type, typename vals_type, typename vecs_type>
            void operator()(gram_type &G, vals_type &vals, vecs_type &vecs)
            {
                std::optional<linalg::computeScope> host;
                if constexpr (!std::is_same<backend, linalg::blas_backend>::value)
                {
                    if (linalg::computeScope::on_device() && linalg::small_decomposition_on_host(G.shape(0), G.shape(1))){host.emplace(linalg::compute_side::host);}
                }
                CALL_AND_HANDLE(m_solver(G, vals, vecs), "Failed to diagonalise a gram matrix.");
            }

        private:
            linalg::eigensolver<linalg::hermitian_matrix<T, backend>> m_solver;
        };

        template <typename T, typename backend = linalg::blas_backend, bool use_divide_and_conquer = true>
        class decomposition_engine
        {
        public:
            using real_type = typename linalg::get_real_type<T>::type;
            using size_type = typename linalg::traits<backend>::size_type;
            using matrix_type = linalg::matrix<T, backend>;
            using dmat_type = linalg::diagonal_matrix<real_type, backend>;
            using dmat_host_type = linalg::diagonal_matrix<real_type>;
            using svd_engine = linalg::singular_value_decomposition<matrix_type, use_divide_and_conquer>;

        public:
            decomposition_engine() 
            {
#ifdef TRACE_LOG
                logging::trace("default construct decomposition engine.");
#endif
            }
            decomposition_engine(const decomposition_engine &o) = default;
            decomposition_engine(decomposition_engine &&o) = default;

            decomposition_engine &operator=(const decomposition_engine &o) = default;
            decomposition_engine &operator=(decomposition_engine &&o) = default;

            template <typename mat_type>
            void resize(const mat_type& m)
            {
#ifdef TRACE_LOG
                logging::trace("resized decomposition engine.");
#endif
                try
                {
                    if(m_temp.capacity() < m.capacity())
                    {
                        m_temp.reallocate(m.capacity());
                        m_temp2.reallocate(m.capacity());
                    }
                    m_temp.resize(m.shape(0), m.shape(1));
                    m_temp2.resize(m.shape(0), m.shape(1));

                    if(m_s.capacity() < m.shape(1)){m_s.reallocate(m.shape(1));}

                    //resize the svd object
                    CALL_AND_HANDLE(m_svd.resize(m.shape(0), m.shape(1), false), "Failed to resize svd object");
                    CALL_AND_HANDLE(m_svd.resize_work_space(this->query_work_size(m, m_temp, m_temp2)), "Failed to resize work space for svd object.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize decomposition engine object.");
                }            
            }

            template <typename decomp_type, typename resize_obj, typename Utype, typename Rtype>
            void resize(const resize_obj &A, Utype &U, Rtype &r, bool use_capacity = false)
            {
#ifdef TRACE_LOG
                logging::trace("resized decomposition engine.");
#endif
                try
                {
                    CALL_AND_HANDLE(resize_buffers<decomp_type>(A, use_capacity), "Failed to resize the buffers.");

                    size_type max_ws = 0;
                    // iterate over all nodes and determine the maximum worksize
                    for (auto &a : A)
                    {
                        size_type ws;
                        CALL_AND_HANDLE(ws = decomp_type::maximum_work_size_node(*this, a(), U, r, a.is_root(), use_capacity), "Failed to when attempting to query maximum work size for node.");
                        if (ws > max_ws){max_ws = ws;}
                    }
                    CALL_AND_HANDLE(m_svd.resize_work_space(max_ws), "Faile to resize work space for svd object.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize decomposition engine object.");
                }
            }

            void clear()
            {
#ifdef TRACE_LOG
                logging::trace("cleared decomposition engine.");
#endif
                try
                {
                    CALL_AND_HANDLE(m_s.clear(), "Failed to clear the s matrix.");
                    CALL_AND_HANDLE(m_temp.clear(), "Failed to clear a temporary working matrix.");
                    CALL_AND_HANDLE(m_temp2.clear(), "Failed to clear a temporary working matrix..");
                    CALL_AND_HANDLE(m_svd.clear(), "Failed to clear the svd engine.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to clear the decomposition engine object.");
                }
            }

            // svd work space for a decomposition of A.
            template <typename Atype, typename Utype, typename Vtype>
            size_type query_work_size(const Atype &A, Utype &U, Vtype &V)
            {
                try
                {
                    CALL_AND_HANDLE(m_s.resize(A.shape()), "Failed to resize m_s matrix.");
                    size_type ws;

                    CALL_AND_HANDLE(ws = m_svd.query_work_space(A, m_s, U, V, false), "Failed when making query work space call for the underlying svd object.");
                    return ws;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed when querying the work size for the decomposition engine object.");
                }
            }

        protected:
            // Put the singular values of the decomposition just computed into m_shost.
            template <typename Stype>
            void singular_values_to_host(const Stype &S)
            {
                CALL_AND_HANDLE(m_shost = S, "Failed to copy singular values to host.");
            }

            template <typename Utype>
            void resizeU(Utype &U, size_t m, size_t n, bool isometric = false)
            {
                ASSERT(U.shape(0) == m, "Something went horribly wrong if U.shape(0) != m");
                if (n == U.shape(1)){return;}

                CALL_AND_HANDLE(m_temp2.resize(m, n), "Failed to resize temporary array.");
                if (n > U.shape(1))
                {
                    m_temp2.fill_zeros();
                    linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(U.shape(0), U.shape(1), U.read(), U.shape(1), m_temp2.read_write(), n); });
                    if (isometric){CALL_AND_HANDLE(complete_isometry(m_temp2, m, n, U.shape(1)), "Failed to complete the padded columns of the U matrix to an orthonormal set.");}
                }
                else{linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(U.shape(0), n, U.read(), U.shape(1), m_temp2.write(), n); });}

                // and overwrite U with m_temp2
                CALL_AND_HANDLE(U = m_temp2, "Failed to copy U from m_temp2");
            }

            template <typename Stype>
            void resizeS(Stype &S, size_type n)
            {
                if (S.shape(0) == n && S.shape(1) == n){return;}
                size_type si = S.shape(0) < S.shape(1) ? S.shape(0) : S.shape(1);
                m_s.resize(n, n);
                if (n > S.shape(0))
                {
                    linalg::dispatch<backend>([&](auto ops)
                    {
                        ops.fill_n(m_s.write(), n, real_type(0.0));
                        ops.copy(S.read(), si, m_s.read_write());
                    });
                }
                else{linalg::dispatch<backend>([&](auto ops){ ops.copy(S.read(), n, m_s.write()); });}
                S = m_s;
            }

        public:
            // The cut a truncation makes: tol <= 0 and nchi == 0 keep the full rank
            struct truncation
            {
                real_type tol;
                size_type nchi;
                bool rel;
                truncation_mode mode;
                bool active() const { return tol > real_type(0) || nchi > 0; }
            };

            // What the factorisation of an m x n matrix leaves for the rank selection and its application
            struct factorisation
            {
                decomposition_mode route;  // gesvd or qr_first for an exact decomposition, gram or randomised
                size_type rows, cols;
                size_type width;           // the columns factorised: min(m, n), or the rank of the randomised sketch
                size_type rank;            // the rank the randomised sketch certified
                bool s_valid;              // whether S holds the singular values (a QR leaves R in V, unscaled)
                bool learn_rank;           // whether the rank kept updates the randomised rank guess
            };

            // Decompose A (m x n) as A = U V: factorise, select the rank kept, apply it
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            PYTTN_FORCE_INLINE size_type operator()(const Atype &A, Utype &U, Vtype &V, Stype &S, real_type tol = real_type(-1), size_type nchi = 0, bool rel_truncate = false, truncation_mode trunc_mode = truncation_mode::singular_values_truncation, bool save_shost = false, bool economy = false, decomposition_mode dmode = decomposition_mode::qr_first, spectrum needs = spectrum::values)
            {
#ifdef TRACE_LOG
                logging::trace("decomposing site tensor.");
#endif
                try
                {
                    const truncation trunc{tol, nchi, rel_truncate, trunc_mode};
                    factorisation f = factorise(A, U, V, S, trunc, save_shost, economy, dmode, needs);
                    size_type k = select_rank(f, trunc);
                    // the gram route has at most min(m, n) eigenvectors to keep, and keeps at least one
                    if (f.route == decomposition_mode::gram && (k == 0 || k > f.width))
                    {
                        f = factorise_exact(A, U, V, S, trunc, save_shost, decomposition_mode::qr_first, needs, false);
                        k = select_rank(f, trunc);
                    }
                    return apply_rank(f, k, A, U, V, S, save_shost);
                }
                catch (const common::invalid_value &ex)
                {
                    logging::error(ex.what());
                    RAISE_NUMERIC("applying the decomposition engine.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the decomposition engine.");
                }
            }

            // Factorise A by the route dmode asks for where it applies, and exactly otherwise.  The spectrum is left in S, and in
            // Shost() when the truncation reads it; the factors in U and V, or for the randomised route in the engine.
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            factorisation factorise(const Atype &A, Utype &U, Vtype &V, Stype &S, const truncation &trunc, bool save_shost, bool economy, decomposition_mode dmode, spectrum needs)
            {
                const size_type m = A.shape(0), n = A.shape(1);
                factorisation f{dmode, m, n, std::min(m, n), 0, true, false};
                if (dmode == decomposition_mode::randomised)
                {
                    if constexpr (std::is_same<Utype, matrix_type>::value && std::is_same<Vtype, matrix_type>::value)
                    {
                        // only a tolerance can certify a sketch, a bond cap alone having nothing to check it against
                        const bool criterion_supported = (trunc.mode == truncation_mode::singular_values_truncation) || (trunc.mode == truncation_mode::discarded_norm_truncation);
                        f.learn_rank = economy && trunc.tol > real_type(0) && criterion_supported && f.width >= m_rsvd_min_dim;
                        if (!f.learn_rank){++m_rsvd_stats.skipped;}
                        else if (randomised_factorise(A, trunc, f)){return f;}
                    }
                }
                else if (dmode == decomposition_mode::gram && gram_eligible(trunc) && gram_factorise(A, S, f)){return f;}
                CALL_AND_RETHROW(return factorise_exact(A, U, V, S, trunc, save_shost, dmode == decomposition_mode::gesvd ? dmode : decomposition_mode::qr_first, needs, f.learn_rank));
            }

            // The exact decomposition A = U S Vh, with Vh in V, or a QR (U R, R in V) when nothing reads the singular values
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            factorisation factorise_exact(const Atype &A, Utype &U, Vtype &V, Stype &S, const truncation &trunc, bool save_shost, decomposition_mode dmode, spectrum needs, bool learn_rank)
            {
                const size_type m = A.shape(0), n = A.shape(1), minmn = std::min(m, n);
                // whether anything reads S
                const bool s_read = trunc.active() || save_shost;
                const linalg::svd_mode qr_mode = (needs == spectrum::unused ? linalg::svd_mode::qr_no_values : linalg::svd_mode::qr_only);
                const linalg::svd_mode smode = (dmode == decomposition_mode::gesvd) ? linalg::svd_mode::gesvd : ((needs != spectrum::values && !s_read) ? qr_mode : linalg::svd_mode::qr_first);
                bool s_valid = true;

                CALL_AND_HANDLE(S.resize(minmn, minmn), "Failed to resize S matrix.");
                CALL_AND_HANDLE(U.resize(m, minmn), "Failed to resize the U matrix to the economy shape.");
                CALL_AND_HANDLE(V.resize(minmn, n), "Failed to resize the V matrix to the economy shape.");
                CALL_AND_HANDLE(s_valid = detail::svd_call(m_svd, A, S, U, V, false, smode), "Failed when evaluating the decomposition.")
                ASSERT(s_valid || !s_read, "The decomposition engine declined to compute singular values that are needed here.");
                if (trunc.tol > real_type(0)){CALL_AND_HANDLE(singular_values_to_host(S), "Failed to make the singular values available on the host.");}
                return factorisation{dmode, m, n, minmn, 0, s_valid, learn_rank};
            }

            // The rank the factorisation keeps under the truncation
            PYTTN_FORCE_INLINE size_type select_rank(const factorisation &f, const truncation &trunc) const
            {
                return f.route == decomposition_mode::randomised ? f.rank : select_rank(m_shost, f.width, f.rows, trunc);
            }

            // The rank kept from the spectrum s (width values, largest first) of a matrix with the given number of rows.  s is read
            // only when tol > 0.  A cut across several spectra selects from them merged and keeps each one's values above the cut.
            size_type select_rank(const dmat_host_type &s, size_type width, size_type rows, const truncation &trunc) const
            {
                size_type k = (trunc.nchi > 0) ? std::min(trunc.nchi, width) : width;
                if (trunc.tol > real_type(0))
                {
                    const real_type tol = trunc.tol;
                    real_type snorm = 1.0;
                    if (trunc.rel)
                    {
                        snorm = 0.0;
                        for (size_type i = 0; i < width; ++i){snorm += s(i, i) * s(i, i);}
                        snorm = std::sqrt(snorm);
                    }
                    size_type nb = 0;
                    if (trunc.mode == truncation_mode::singular_values_truncation)
                    {
                        for (size_type i = 0; i < width; ++i){if (std::abs(s(i, i)) > tol * snorm){++nb;}}
                    }
                    else if (trunc.mode == truncation_mode::discarded_norm_truncation)
                    {
                        const real_type ref = trunc.rel ? std::abs(s(0, 0)) : real_type(1.0);
                        real_type discarded = 0;
                        for (size_type ind = width; ind-- > 0;)
                        {
                            discarded += std::abs(s(ind, ind)) * std::abs(s(ind, ind));
                            if (std::sqrt(discarded) > tol * ref){nb = ind + 1; break;}
                        }
                    }
                    else if (trunc.mode == truncation_mode::weight_truncation)
                    {
                        real_type discarded_weight = 0;
                        nb = k;
                        for (size_type ind = width; ind-- > 0;)
                        {
                            discarded_weight += s(ind, ind) * s(ind, ind);
                            if (discarded_weight > tol * snorm * snorm){nb = ind + 1; break;}
                        }
                    }
                    else{RAISE_EXCEPTION("Failed to determine the truncated bond dimension.  Unknown truncation mode.");}
                    k = std::min(nb, k);
                }
                // a truncation keeps at least m_min_bond, where the matrix has the rows for it
                if (trunc.active() && k < m_min_bond){k = std::min(m_min_bond, rows);}
                return k;
            }

            // Keep k columns of U, values of S and rows of V = S Vh (or R) from the factorisation f; returns k
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            size_type apply_rank(const factorisation &f, size_type k, const Atype &A, Utype &U, Vtype &V, Stype &S, bool save_shost)
            {
                const size_type m = f.rows, n = f.cols, minmn = std::min(m, n);
                if (f.route == decomposition_mode::randomised)
                {
                    ASSERT(k <= f.width, "The randomised sketch has fewer columns than the rank requested.");
                    // leading k columns of U, leading k rows of S Vh, leading k singular values
                    U.resize(m, k);
                    linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(m, k, m_rsvd_u.read(), f.width, U.write(), k); });
                    V.resize(k, n);
                    linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(k, n, m_rsvd_svh.read(), n, V.write(), n); });
                    CALL_AND_HANDLE(S = m_rsvd_S, "Failed to copy the randomised singular values.");
                    CALL_AND_HANDLE(resizeS(S, k), "Failed to resize S matrix.");
                    if (save_shost){CALL_AND_HANDLE(singular_values_to_host(S), "Failed to copy singular values to host.");}
                    m_rsvd_fraction = real_type(k) / real_type(minmn);
                    ++m_rsvd_stats.accepted;
                    return k;
                }
                if (f.route == decomposition_mode::gram)
                {
                    const size_type r = f.width;
                    ASSERT(k > 0 && k <= r, "The gram route has fewer eigenvectors than the rank requested.");
                    // the kept eigenvectors are the first k columns
                    CALL_AND_HANDLE(m_gram_keep.resize(r, k), "Failed to resize the kept eigenvectors.");
                    linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(r, k, m_gram_vecs.read(), r, m_gram_keep.write(), k); });
                    if (m <= n)
                    {
                        CALL_AND_HANDLE(U.resize(m, k), "Failed to resize U.");
                        CALL_AND_HANDLE(U = m_gram_keep, "Failed to store the kept left singular vectors.");
                    }
                    else
                    {
                        // an orthonormal basis of A W_k, from its QR
                        CALL_AND_HANDLE(m_gram_AW.resize(m, k), "Failed to resize A W_k.");
                        CALL_AND_HANDLE(m_gram_AW = A * m_gram_keep, "Failed to form A W_k.");
                        CALL_AND_HANDLE(U.resize(m, k), "Failed to resize U.");
                        CALL_AND_HANDLE(m_temp.resize(k, k), "Failed to resize the QR's R factor.");
                        CALL_AND_HANDLE(m_s.resize(k, k), "Failed to resize the QR's unused singular values.");
                        CALL_AND_HANDLE(detail::svd_call(m_svd, m_gram_AW, m_s, U, m_temp, false, linalg::svd_mode::qr_only), "Failed to orthonormalise A W_k.");
                    }
                    CALL_AND_HANDLE(V.resize(k, n), "Failed to resize V.");
                    CALL_AND_HANDLE(V = linalg::adjoint(U) * A, "Failed to project A onto the kept basis.");
                    CALL_AND_HANDLE(resizeS(S, k), "Failed to resize S to the kept bond.");
                    if (save_shost){CALL_AND_HANDLE(singular_values_to_host(S), "Failed to copy singular values to host.");}
                    return k;
                }

                // a truncating decomposition returns an isometry, padded where the minimum bond is wider than min(m, n)
                CALL_AND_HANDLE(resizeU(U, m, k, true), "Failed to resize U matrix to make it compatible with expected bond dimension.");
                CALL_AND_HANDLE(resizeS(S, k), "Failed to resize S matrix to make it compatible with expected bond dimension.");
                if (save_shost){CALL_AND_HANDLE(singular_values_to_host(S), "Failed to copy singular values to host.");}
                if (f.learn_rank && minmn > 0){m_rsvd_fraction = real_type(k) / real_type(minmn);}

                // a QR leaves R in V, never truncated; otherwise V = S Vh over the first k rows of Vh, zero padded
                ASSERT(f.s_valid || k == V.shape(0), "A decomposition without singular values cannot be truncated.");
                if (f.s_valid)
                {
                    CALL_AND_HANDLE(m_temp2.resize(k, n), "Failed to resize temporary array.");
                    if (k > V.shape(0))
                    {
                        m_temp2.fill_zeros();
                        linalg::dispatch<backend>([&](auto ops){ ops.copy(V.read(), V.shape(0) * n, m_temp2.read_write()); });
                    }
                    else{linalg::dispatch<backend>([&](auto ops){ ops.copy(V.read(), k * n, m_temp2.write()); });}
                    CALL_AND_HANDLE(V = S * m_temp2, "Failed to compute V");
                }
                return k;
            }

            // Whether a truncation can be taken from the Gram matrix.
            static bool gram_eligible(const truncation &trunc)
            {
                if (trunc.tol <= real_type(0)){return trunc.nchi > 0;}
                const real_type floor = real_type(100) * std::numeric_limits<real_type>::epsilon();
                const real_type weight = (trunc.mode == truncation_mode::weight_truncation) ? trunc.tol : trunc.tol * trunc.tol;
                return weight >= floor;
            }

        protected:
            // The spectrum of A (m x n) from the eigendecomposition of its smaller Gram matrix, whose eigenvectors stay in the
            // engine.  False when A has no nonzero singular value, leaving the exact decomposition to it.
            template <typename Atype, typename Stype>
            bool gram_factorise(const Atype &A, Stype &S, factorisation &f)
            {
                const size_type m = f.rows, n = f.cols;
                if (m == 0 || n == 0){return false;}
                const bool wide = (m <= n);
                const size_type r = wide ? m : n;

                // the Gram matrix negated, so that the ascending eigenvalues come out as the singular values largest first
                CALL_AND_HANDLE(m_gram_G.resize(r, r), "Failed to resize the Gram matrix.");
                CALL_AND_HANDLE(m_gram_vecs.resize(r, r), "Failed to resize the Gram eigenvectors.");
                if (wide){CALL_AND_HANDLE(m_gram_G = A * linalg::adjoint(A), "Failed to form the Gram matrix A A^dagger.");}
                else{CALL_AND_HANDLE(m_gram_G = linalg::adjoint(A) * A, "Failed to form the Gram matrix A^dagger A.");}
                CALL_AND_HANDLE(m_gram_G *= real_type(-1), "Failed to negate the Gram matrix.");
                CALL_AND_HANDLE(m_gram_solver(m_gram_G, m_gram_vals, m_gram_vecs), "Failed to diagonalise the Gram matrix.");

                CALL_AND_HANDLE(m_shost = m_gram_vals, "Failed to copy the Gram eigenvalues to the host.");
                for (size_type i = 0; i < r; ++i)
                {
                    const real_type l = -m_shost(i, i);
                    m_shost(i, i) = l > real_type(0) ? std::sqrt(l) : real_type(0);
                }
                if (!(m_shost(0, 0) > real_type(0))){return false;}

                CALL_AND_HANDLE(S.resize(r, r), "Failed to resize S.");
                CALL_AND_HANDLE(S = m_shost, "Failed to copy the singular values to S.");
                f.route = decomposition_mode::gram;
                f.width = r;
                return true;
            }

        public:
            // The isometry X minimising ||A - X||_F
            template <typename Atype, typename Xtype>
            void nearest_isometry(const Atype &A, Xtype &X)
            {
#ifdef TRACE_LOG
                logging::trace("computing nearest isometry to tensor.");
#endif
                try
                {
                    CALL_AND_HANDLE(m_s.resize(A.shape(1), A.shape(1)), "Failed to resize S matrix.");
                    CALL_AND_HANDLE(m_temp2.resize(A.shape(0), A.shape(1)), "Failed to resize U matrix.");
                    CALL_AND_HANDLE(m_temp.resize(A.shape(1), A.shape(1)), "Failed to resize temporary Vh matrix.");
                    CALL_AND_HANDLE(m_svd(A, m_s, m_temp2, m_temp, A.shape(0) < A.shape(1)), "Failed when evaluating the decomposition.");

                    CALL_AND_HANDLE(X.resize(A.shape(0), A.shape(1)), "Failed to resize output isometry matrix.");
                    CALL_AND_HANDLE(X = m_temp2 * m_temp, "Failed to compute nearest isometry as U*Vh.");
                }
                catch (const common::invalid_value &ex)
                {
                    logging::error(ex.what());
                    RAISE_NUMERIC("computing the nearest isometry.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to compute the nearest isometry.");
                }
            }

        protected:
            // Fill columns k..n-1 of the m x n matrix M with unit vectors orthogonal to one another and
            // to its first k columns, reusing this engine's padding scratch buffers.
            template <typename Mtype>
            void complete_isometry(Mtype &M, size_type m, size_type n, size_type k)
            {
                CALL_AND_RETHROW(complete_isometry_columns(M, m, n, k, m_pad_Q, m_pad_v, m_pad_w, m_pad_p));
            }

        public:
            template <typename Vtype>
            void transposeV(Vtype &V)
            {
#ifdef TRACE_LOG
                logging::trace("transposing V tensor following operations.");
#endif                
                try
                {
                    if (std::is_same<backend, linalg::blas_backend>::value && V.shape(0) == V.shape(1)){CALL_AND_HANDLE(V = trans(V), "Failed to evaluate inplace transpose of V matrix.");}
                    else
                    {
                        CALL_AND_HANDLE(m_temp = trans(V), "Failed to evaluate transpose of V matrix into temporary buffer.");
                        CALL_AND_HANDLE(V = m_temp, "Failed to store transposed V matrix.");
                    }
                }
                catch (const common::invalid_value &ex)
                {
                    logging::critical(ex.what());
                    RAISE_NUMERIC("applying transposeV.");
                }
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to apply transposeV on result of decomposition engine.");
                }
            }

            const dmat_type &S() const{return m_s;}
            const dmat_host_type &Shost() const{return m_shost;}

            struct randomised_statistics
            {
                size_type accepted = 0;  // decompositions the randomised path returned
                size_type declined = 0;  // attempts that fell back to the exact SVD
                size_type retries = 0;   // rank doublings inside accepted or declined attempts
                size_type skipped = 0;   // requests not eligible (too small, not truncating, other criteria)
            };
            static constexpr real_type default_randomised_max_fraction()
            {
                return std::is_same<backend, linalg::blas_backend>::value ? real_type(0.35) : real_type(0.65);
            }

            size_type &randomised_min_dimension() { return m_rsvd_min_dim; }
            const size_type &randomised_min_dimension() const { return m_rsvd_min_dim; }
            real_type &randomised_max_fraction() { return m_rsvd_max_fraction; }
            const real_type &randomised_max_fraction() const { return m_rsvd_max_fraction; }
            size_type &randomised_oversampling() { return m_rsvd_p; }
            const size_type &randomised_oversampling() const { return m_rsvd_p; }
            size_type &randomised_power_iterations() { return m_rsvd_q; }
            const size_type &randomised_power_iterations() const { return m_rsvd_q; }
            real_type &randomised_cap_factor() { return m_rsvd_cap_factor; }
            const real_type &randomised_cap_factor() const { return m_rsvd_cap_factor; }
            // The narrowest bond a truncation may leave, where the matricisation has the rows for it
            size_type &minimum_truncated_bond() { return m_min_bond; }
            const size_type &minimum_truncated_bond() const { return m_min_bond; }
            const randomised_statistics &randomised_stats() const { return m_rsvd_stats; }
            void reset_randomised_stats() { m_rsvd_stats = randomised_statistics(); }

        protected:
            // Sketch A at a growing rank until the sketch certifies a rank for the truncation, leaving the sketch in the engine.
            // False when the sketch would grow past the size limit, leaving the exact decomposition to it.
            template <typename Atype>
            bool randomised_factorise(const Atype &A, const truncation &trunc, factorisation &f)
            {
                using int_type = typename linalg::traits<backend>::int_type;
                const size_type m = f.rows, n = f.cols, minmn = f.width, nchi = trunc.nchi;
                const size_type mn = m * n;

                ASSERT(trunc.tol > real_type(0), "The randomised truncation needs a tolerance to certify its sketch against.");
                const bool cap_rule = (nchi > 0 && m_rsvd_cap_factor > real_type(0));
                const size_type kmax = (nchi == 0) ? minmn : std::min(minmn, cap_rule ? nchi + std::max<size_type>(m_rsvd_p, 1) : nchi);
                size_type k = (m_rsvd_fraction > real_type(0)) ? static_cast<size_type>(std::ceil(real_type(1.1) * m_rsvd_fraction * real_type(minmn))) + 2 : minmn / 4;
                if (k > kmax){k = kmax;}
                if (k < m_min_bond){k = (minmn < m_min_bond ? minmn : m_min_bond);}

                // decide before touching A: a guess already past the limit goes straight to the exact SVD
                if (real_type(k + m_rsvd_p) > m_rsvd_max_fraction * real_type(minmn))
                {
                    ++m_rsvd_stats.declined;
                    return false;
                }
                ASSERT(static_cast<size_type>(A.size()) == mn, "The randomised decomposition needs a contiguous input matrix.");
                // the backend's own scalar type (cuda::std::complex on the cuda backend), and the real part of one
                using device_value_type = typename linalg::device_type<T, backend>::type;
                auto real_part = [](const device_value_type &z) -> real_type
                {
                    if constexpr (std::is_arithmetic<device_value_type>::value){return real_type(z);}
                    else{return real_type(z.real());}
                };
                const real_type anorm = std::sqrt(std::abs(real_part(linalg::dispatch<backend>([&](auto ops){ return device_value_type(ops.dot(true, static_cast<int_type>(mn), A.read(), 1, A.read(), 1)); }))));
                auto &rsvd = m_rsvd.get();

                while (true)
                {
                    if (real_type(k + m_rsvd_p) > m_rsvd_max_fraction * real_type(minmn))
                    {
                        ++m_rsvd_stats.declined;
                        return false;
                    }
                    CALL_AND_HANDLE(rsvd(A, m_rsvd_S, m_rsvd_u, m_rsvd_vh, k, m_rsvd_p, m_rsvd_q), "Failed to evaluate the randomised singular value decomposition.");

                    // the residual of the rank k approximation, formed explicitly: R = U (S Vh) - A
                    m_rsvd_svh.resize(k, n);
                    CALL_AND_HANDLE(m_rsvd_svh = m_rsvd_S * m_rsvd_vh, "Failed to scale the randomised right factor.");
                    m_rsvd_r.resize(m, n);
                    CALL_AND_HANDLE(m_rsvd_r = m_rsvd_u * m_rsvd_svh, "Failed to form the randomised approximation.");
                    const real_type res2 = std::abs(real_part(linalg::dispatch<backend>([&](auto ops)
                    {
                        ops.axpy(static_cast<int_type>(mn), device_value_type(T(-1.0)), A.read(), 1, m_rsvd_r.read_write(), 1);
                        return device_value_type(ops.dot(true, static_cast<int_type>(mn), m_rsvd_r.read(), 1, m_rsvd_r.read(), 1));
                    })));
                    CALL_AND_HANDLE(m_rsvd_shost = m_rsvd_S, "Failed to copy the randomised singular values to the host.");

                    f.rank = randomised_rank(k, m, res2, anorm, trunc);
                    if (f.rank > 0)
                    {
                        f.route = decomposition_mode::randomised;
                        f.width = k;
                        return true;
                    }

                    ++m_rsvd_stats.retries;
                    // grow by half, which lands closer to the rank needed than doubling and so wastes
                    // fewer attempts that overshoot the fraction limit
                    size_type knew = k + std::max<size_type>(k / 2, m_rsvd_p);
                    if (knew > kmax){knew = kmax;}
                    if (knew <= k)
                    {
                        ++m_rsvd_stats.declined;
                        return false;
                    }
                    k = knew;
                }
            }

            // The rank a rank k sketch with squared residual res2 certifies, by the criteria select_rank applies to an exact
            // spectrum, or 0 when it certifies none
            size_type randomised_rank(size_type k, size_type rows, real_type res2, real_type anorm, const truncation &trunc) const
            {
                const size_type nchi = trunc.nchi;
                real_type ref = real_type(1);
                if (trunc.rel){ref = (trunc.mode == truncation_mode::discarded_norm_truncation) ? std::abs(m_rsvd_shost(0, 0)) : anorm;}
                const real_type thresh = trunc.tol * ref;

                bool certified = false;
                size_type chi = k;
                if (std::sqrt(res2) <= thresh)
                {
                    certified = true;
                    if (trunc.mode == truncation_mode::singular_values_truncation)
                    {
                        // randomised singular values come out slightly low, so compare against a
                        // threshold a little below the requested one: a borderline value is kept
                        chi = 0;
                        for (size_type i = 0; i < k; ++i){if (std::abs(m_rsvd_shost(i, i)) > real_type(0.98) * thresh){++chi;}}
                    }
                    else
                    {
                        real_type disc2 = res2;
                        for (size_type i = k; i-- > 0;)
                        {
                            const real_type si = m_rsvd_shost(i, i);
                            const real_type d2 = disc2 + si * si;
                            if (std::sqrt(d2) > thresh){break;}
                            disc2 = d2;
                            chi = i;
                        }
                    }
                }

                if (certified && nchi > 0 && chi > nchi){certified = false;}
                if (!certified && nchi > 0 && m_rsvd_cap_factor > real_type(0) && k > nchi)
                {
                    real_type tail2 = 0;
                    for (size_type i = nchi; i < k; ++i){tail2 += m_rsvd_shost(i, i) * m_rsvd_shost(i, i);}
                    if (tail2 > real_type(0) && std::sqrt(res2 + tail2) <= m_rsvd_cap_factor * std::sqrt(tail2))
                    {
                        certified = true;
                        chi = nchi;
                    }
                }
                if (!certified){return 0;}
                if (chi < m_min_bond){chi = std::min(m_min_bond, std::min(k, rows));}
                return chi < 1 ? 1 : chi;
            }

            struct lazy_rsvd
            {
                using engine_type = linalg::randomised_singular_value_decomposition<matrix_type>;
                std::unique_ptr<engine_type> ptr;
                lazy_rsvd() = default;
                lazy_rsvd(const lazy_rsvd &) {}
                lazy_rsvd(lazy_rsvd &&) = default;
                lazy_rsvd &operator=(const lazy_rsvd &) { ptr.reset(); return *this; }
                lazy_rsvd &operator=(lazy_rsvd &&) = default;
                engine_type &get(){if (!ptr){ptr = std::make_unique<engine_type>();} return *ptr;}
            };

            lazy_rsvd m_rsvd;
            matrix_type m_rsvd_u, m_rsvd_vh, m_rsvd_svh, m_rsvd_r;
            dmat_type m_rsvd_S;
            dmat_host_type m_rsvd_shost;
            size_type m_rsvd_min_dim = 64;
            real_type m_rsvd_max_fraction = default_randomised_max_fraction();
            size_type m_rsvd_p = 8;
            size_type m_rsvd_q = 1;
            real_type m_rsvd_cap_factor = real_type(0);
            real_type m_rsvd_fraction = real_type(-1);
            randomised_statistics m_rsvd_stats;

        protected:
            template <typename decomp_type, typename resize_obj>
            void resize_buffers(const resize_obj &A, bool use_capacity = false)
            {
#ifdef TRACE_LOG
                logging::trace("resizing decomposition engine buffers given input tensor.");
#endif
                try
                {
                    std::array<size_type, 2> max_dim{{0, 0}};
                    size_type temp2_cap = 0;
                    // iterate over all nodes and determine the maximum dimension in each
                    for (const auto &a : A)
                    {
                        std::array<size_type, 2> dim = decomp_type::maximum_matrix_dimension_node(a(), use_capacity);
                        for (size_type i = 0; i < 2; ++i)
                        {
                            if (dim[i] > max_dim[i]){max_dim[i] = dim[i];}
                        }

                        size_type node_size = use_capacity ? a.maxcapacity() : a.maxsize();
                        if (node_size > temp2_cap){temp2_cap = node_size;}
                    }

                    // resize the svd object
                    CALL_AND_HANDLE(m_svd.resize(max_dim[0], max_dim[1], false), "Failed to resize svd object.");

                    // and the temporary buffer we use for constructing the temporary results into
                    CALL_AND_HANDLE(m_temp.resize(max_dim[1], max_dim[1]), "Failed to resize temporary buffer.");
                    CALL_AND_HANDLE(m_temp2.resize(1, temp2_cap), "Failed to resize second temporary buffer.");
                }
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to resize decomposition engine object.");
                }
            }

            dmat_host_type m_shost;
            dmat_type m_s;
            matrix_type m_temp;
            matrix_type m_temp2;
            // scratch for completing padded columns to an orthonormal set
            matrix_type m_pad_Q;
            matrix_type m_pad_v;
            matrix_type m_pad_w;
            matrix_type m_pad_p;
            size_type m_min_bond = 2;
            svd_engine m_svd;
            // scratch of the gram truncation
            matrix_type m_gram_G;
            matrix_type m_gram_vecs;
            matrix_type m_gram_keep;
            matrix_type m_gram_AW;
            dmat_type m_gram_vals;
            gram_eigensolver<T, backend> m_gram_solver;
        };
    } // namespace orthogonality
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ORTHOGONALITY_DECOMPOSITION_ENGINE_HPP_
