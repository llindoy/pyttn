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

#include <common/exception_handling.hpp>
#include <common/zip.hpp>
#include <common/logging.hpp>
#include <linalg/decompositions/singular_value_decomposition/singular_value_decomposition.hpp>
#include <linalg/decompositions/randomised_singular_value_decomposition/randomised_singular_value_decomposition.hpp>
#include <linalg/decompositions/eigensolvers/eigensolver.hpp>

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

            // Whether the engine keeps the singular values of its last decomposition on the host
            template <typename E, typename = void>
            struct svd_engine_has_host_values : std::false_type{};
            template <typename E>
            struct svd_engine_has_host_values<E, decltype(void(std::declval<const E &>().host_singular_values()), void(std::declval<const E &>().host_singular_value_data()))> : std::true_type{};

            template <typename E>
            static inline typename std::enable_if<svd_engine_has_host_values<E>::value, const typename E::real_type *>::type svd_host_values(const E &eng, std::size_t n)
            {
                if (static_cast<std::size_t>(eng.host_singular_values()) < n){return nullptr;}
                return eng.host_singular_value_data();
            }
            template <typename E>
            static inline typename std::enable_if<!svd_engine_has_host_values<E>::value, const typename E::real_type *>::type svd_host_values(const E &, std::size_t)
            {
                return nullptr;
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
            using ops = linalg::backend_algebra<backend>;
            using device_value_type = typename linalg::device_type<T, backend>::type;
            using memtransfer = linalg::memory::transfer<linalg::blas_backend, backend>;
            std::vector<T> candidate(m, T(0.0));
            for (size_type c = k; c < n; ++c)
            {
                bool placed = false;
                for (size_type j = 0; j < m && !placed; ++j)
                {
                    CALL_AND_HANDLE(pad_v.resize(m, 1), "Failed to resize the padding vector.");
                    std::fill(candidate.begin(), candidate.end(), T(0.0));
                    candidate[j] = T(1.0);
                    CALL_AND_HANDLE(memtransfer::copy(candidate.data(), m, pad_v.buffer()), "Failed to stage a candidate padding column.");

                    if (c > 0)
                    {
                        CALL_AND_HANDLE(pad_Q.resize(m, c), "Failed to resize the padding projector.");
                        ops::copy_matrix_subblock(m, c, M.buffer(), n, pad_Q.buffer(), c);
                        CALL_AND_HANDLE(pad_w = linalg::adjoint(pad_Q) * pad_v, "Failed to project a candidate padding column.");
                        CALL_AND_HANDLE(pad_p = pad_Q * pad_w, "Failed to project a candidate padding column.");
                        ops::axpy(static_cast<typename ops::int_type>(m), device_value_type(T(-1.0)), pad_p.buffer(), 1, pad_v.buffer(), 1);
                    }

                    auto flat = pad_v.reinterpret_shape(m);
                    const real_type nrm2 = std::abs(std::real(linalg::dot_product(linalg::conj(flat), flat)));
                    if (nrm2 > real_type(0.25))
                    {
                        ops::scal(static_cast<typename ops::int_type>(m), device_value_type(T(real_type(1.0) / std::sqrt(nrm2))), pad_v.buffer(), 1);
                        ops::copy_matrix_subblock(m, 1, pad_v.buffer(), 1, M.buffer() + c, n);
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

            template <typename gram_type, typename vals_type, typename vecs_type>
            void operator()(gram_type &G, vals_type &vals, vecs_type &vecs)
            {
                if constexpr (!std::is_same<backend, linalg::blas_backend>::value)
                {
                    const std::size_t n = G.shape(0);
                    if (linalg::host_eig_preferred(n, sizeof(T), sizeof(real_type)))
                    {
                        CALL_AND_HANDLE(m_hG = G, "Failed to copy a gram matrix to the host.");
                        m_hvecs.resize(n, n);
                        CALL_AND_HANDLE(m_hsolver(m_hG, m_hvals, m_hvecs, false), "Failed to diagonalise a gram matrix on the host.");
                        CALL_AND_HANDLE(vals = m_hvals, "Failed to copy the gram eigenvalues to the device.");
                        CALL_AND_HANDLE(vecs = m_hvecs, "Failed to copy the gram eigenvectors to the device.");
                        linalg::detail::host_svd_counter_data().host_eig.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    linalg::detail::host_svd_counter_data().device_eig.fetch_add(1, std::memory_order_relaxed);
                }
                CALL_AND_HANDLE(m_solver(G, vals, vecs), "Failed to diagonalise a gram matrix.");
            }

        private:
            linalg::eigensolver<linalg::hermitian_matrix<T, backend>> m_solver;
            linalg::matrix<T, linalg::blas_backend> m_hG;
            linalg::matrix<T, linalg::blas_backend> m_hvecs;
            linalg::diagonal_matrix<real_type, linalg::blas_backend> m_hvals;
            linalg::eigensolver<linalg::hermitian_matrix<T, linalg::blas_backend>> m_hsolver;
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
            // Put the singular values of the decomposition just computed into m_shost, taking
            // them from the engine directly when it already has them on the host.
            template <typename Stype>
            void singular_values_to_host(const Stype &S)
            {
                const size_type n = std::min(S.shape(0), S.shape(1));
                const real_type *hs = (n > 0) ? detail::svd_host_values(m_svd, static_cast<std::size_t>(n)) : nullptr;
                if (hs == nullptr)
                {
                    CALL_AND_HANDLE(m_shost = S, "Failed to copy singular values to host.");
                    return;
                }
                CALL_AND_HANDLE(m_shost.resize(S.shape(0), S.shape(1)), "Failed to resize the host singular values array.");
                for (size_type i = 0; i < n; ++i){m_shost(i, i) = hs[i];}
            }

            template <typename Stype>
            size_type get_truncated_bond_dimension(Stype &S, size_type ashape, size_type nrows, real_type tol = real_type(-1), size_type nchi = 0, bool rel_truncate = false, truncation_mode trunc_mode = truncation_mode::singular_values_truncation)
            {
#ifdef TRACE_LOG
                logging::trace("determining truncated bond dimension of tensor.");
#endif
                // determine the bond dimension to retain given the user specified tol and nchi arrays
                size_type bond_dimension = ashape;
                if (nchi > 0){bond_dimension = std::min(nchi, bond_dimension);}
                real_type snorm = 0.0;

                if (tol > real_type(0))
                {
                    CALL_AND_HANDLE(singular_values_to_host(S), "Failed to make the singular values available on the host.");
                    size_type nb = 0;
                    size_type sshape = std::min(S.shape(0), S.shape(1));
                    if (rel_truncate)
                    {
                        for (size_type i = 0; i < sshape; ++i){snorm += m_shost(i, i) * m_shost(i, i);}
                        snorm = std::sqrt(snorm);
                    }
                    else{snorm = 1.0;}
                    if (trunc_mode == truncation_mode::singular_values_truncation)
                    {
                        for (size_type i = 0; i < sshape; ++i)
                        {
                            if (std::abs(m_shost(i, i)) > tol * snorm){++nb;}
                        }
                    }
                    else if (trunc_mode == truncation_mode::discarded_norm_truncation)
                    {
                        const real_type ref = rel_truncate ? std::abs(m_shost(0, 0)) : real_type(1.0);
                        real_type discarded = 0;
                        nb = 0;
                        for (size_type i = 0; i < sshape; ++i)
                        {
                            size_type ind = sshape - (i + 1);
                            discarded += std::abs(m_shost(ind, ind)) * std::abs(m_shost(ind, ind));
                            if (std::sqrt(discarded) > tol * ref)
                            {
                                nb = ind + 1;
                                break;
                            }
                        }
                    }
                    else if (trunc_mode == truncation_mode::weight_truncation)
                    {
                        real_type discarded_weight = 0;
                        nb = bond_dimension;
                        for (size_type i = 0; i < sshape; ++i)
                        {
                            size_type ind = sshape - (i + 1);
                            discarded_weight += m_shost(ind, ind) * m_shost(ind, ind);
                            if (discarded_weight > tol * snorm * snorm)
                            {
                                nb = ind + 1;
                                break;
                            }
                        }
                    }
                    else{RAISE_EXCEPTION("Failed to determine the truncated bond dimension.  Unknown truncation mode.");}
                    //now truncate the bond dimension down
                    bond_dimension = std::min(nb, bond_dimension);
                    bond_dimension = std::max(std::min(m_min_bond, nrows), bond_dimension);
                }
                return bond_dimension;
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
                    linalg::backend_algebra<backend>::copy_matrix_subblock(U.shape(0), U.shape(1), U.buffer(), U.shape(1), m_temp2.buffer(), n);
                    if (isometric){CALL_AND_HANDLE(complete_isometry(m_temp2, m, n, U.shape(1)), "Failed to complete the padded columns of the U matrix to an orthonormal set.");}
                }
                else{linalg::backend_algebra<backend>::copy_matrix_subblock(U.shape(0), n, U.buffer(), U.shape(1), m_temp2.buffer(), n);}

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
                    using memfill = linalg::memory::filler<real_type, backend>;
                    memfill::fill(m_s.buffer(), n, real_type(0.0));
                    linalg::backend_algebra<backend>::copy(S.buffer(), si, m_s.buffer());
                }
                else{linalg::backend_algebra<backend>::copy(S.buffer(), n, m_s.buffer());}
                S = m_s;
            }

            template <typename Vtype>
            void resizeV(Vtype &V, size_t m, size_t n)
            {
                ASSERT(V.shape(1) == n, "Something went horribly wrong if V.shape(1) != n");

                // if n is greater than U.shape(1) then we need to add new columns filled with zero
                CALL_AND_HANDLE(m_temp2.resize(m, n), "Failed to resize temporary array.");
                if (m > V.shape(0))
                {
                    m_temp2.fill_zeros();
                    linalg::backend_algebra<backend>::copy(V.buffer(), V.shape(0) * V.shape(1), m_temp2.buffer());
                }
                else{linalg::backend_algebra<backend>::copy(V.buffer(), m * V.shape(1), m_temp2.buffer());}

                CALL_AND_HANDLE(V = m_temp2, "Failed to copy U from m_temp2");
            }

        public:
            // Decompose A (m x n) as A = U V
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            size_type operator()(const Atype &A, Utype &U, Vtype &V, Stype &S, real_type tol = real_type(-1), size_type nchi = 0, bool rel_truncate = false, truncation_mode trunc_mode = truncation_mode::singular_values_truncation, bool save_shost = false, bool economy = false, decomposition_mode dmode = decomposition_mode::qr_first, spectrum needs = spectrum::values)
            {
#ifdef TRACE_LOG
                logging::trace("decomposing site tensor.");
#endif
                try
                {
                    const size_type minmn = (A.shape(0) < A.shape(1) ? A.shape(0) : A.shape(1));
                    // whether the exact decomposition below should update the randomised rank guess
                    bool learn_rank = false;
                    if (dmode == decomposition_mode::randomised)
                    {
                        size_type chi = 0;
                        bool eligible = false;
                        if constexpr (randomised_supported && std::is_same<Utype, matrix_type>::value && std::is_same<Vtype, matrix_type>::value)
                        {
                            // only a tolerance can certify a sketch, a bond cap alone having nothing to check it against
                            const bool certifiable = (tol > real_type(0));
                            const bool criterion_supported = (trunc_mode == truncation_mode::singular_values_truncation) || (trunc_mode == truncation_mode::discarded_norm_truncation);
                            eligible = economy && certifiable && criterion_supported && minmn >= m_rsvd_min_dim;
                            if (eligible)
                            {
                                CALL_AND_HANDLE(chi = randomised_truncation(A, U, V, S, tol, nchi, rel_truncate, trunc_mode, save_shost), "Failed to evaluate the randomised truncation.");
                            }
                            else{++m_rsvd_stats.skipped;}
                        }
                        if (chi > 0){return chi;}
                        dmode = decomposition_mode::qr_first;
                        learn_rank = eligible;
                    }
                    // a truncation through the Gram matrix, 
                    if (dmode == decomposition_mode::gram)
                    {
                        size_type chi = 0;
                        if (gram_eligible(tol, nchi, rel_truncate, trunc_mode))
                        {
                            CALL_AND_HANDLE(chi = gram_truncation(A, U, V, S, tol, nchi, rel_truncate, trunc_mode, save_shost), "Failed to evaluate the gram truncation.");
                        }
                        if (chi > 0){return chi;}
                        dmode = decomposition_mode::qr_first;
                    }
                    (void)economy;
                    // the largest bond dimension this decomposition can return
                    const size_type maxchi = minmn;
                    // whether anything in this routine reads S
                    const bool s_read_here = (tol > real_type(0)) || (nchi > 0) || save_shost;
                    const linalg::svd_mode qr_mode = (needs == spectrum::unused ? linalg::svd_mode::qr_no_values : linalg::svd_mode::qr_only);
                    const linalg::svd_mode smode = (dmode == decomposition_mode::gesvd) ? linalg::svd_mode::gesvd : ((needs != spectrum::values && !s_read_here) ? qr_mode : linalg::svd_mode::qr_first);
                    bool s_valid = true;

                    // check that the temporary arrays have the linalg::backend_algebra<backend>:: capacity
                    CALL_AND_HANDLE(S.resize(maxchi, maxchi), "Failed to resize S matrix.");
                    CALL_AND_HANDLE(U.resize(A.shape(0), minmn), "Failed to resize the U matrix to the economy shape.");
                    CALL_AND_HANDLE(m_temp.resize(minmn, A.shape(1)), "Failed to resize the temporary V matrix to the economy shape.");
                    CALL_AND_HANDLE(s_valid = detail::svd_call(m_svd, A, S, U, m_temp, false, smode), "Failed when evaluating the decomposition.")
                    ASSERT(s_valid || !s_read_here, "The decomposition engine declined to compute singular values that are needed here.");

                    const bool truncating = (tol > real_type(0)) || (nchi > 0);
                    size_type bond_dimension = get_truncated_bond_dimension(S, maxchi, A.shape(0), tol, nchi, rel_truncate, trunc_mode);
                    if (truncating && bond_dimension < m_min_bond)
                    {
                        bond_dimension = std::min(m_min_bond, static_cast<size_type>(A.shape(0)));
                    }
                    // a truncating decomposition returns an isometry
                    if (truncating && bond_dimension > static_cast<size_type>(A.shape(0))){bond_dimension = A.shape(0);}

                    // now we need to ensure that the U matrix and R = S*V matrix are all the correct sizes
                    CALL_AND_HANDLE(resizeU(U, A.shape(0), bond_dimension, true), "Failed to resize U matrix to make it compatible with expected bond dimension.");
                    CALL_AND_HANDLE(resizeS(S, bond_dimension), "Failed to resize S matrix to make it compatible with expected bond dimension.");
                    CALL_AND_HANDLE(resizeV(m_temp, bond_dimension, A.shape(1)), "Failed to resize V matrix to make it compatible with expected bond dimension.");

                    if (save_shost){CALL_AND_HANDLE(singular_values_to_host(S), "Failed to copy singular values to host.");}

                    if (learn_rank && minmn > 0){m_rsvd_fraction = real_type(bond_dimension) / real_type(minmn);}

                    if (s_valid){CALL_AND_HANDLE(V = S * m_temp, "Failed to compute V");}
                    else
                    {
                        CALL_AND_HANDLE(V = m_temp, "Failed to copy the bond matrix R into V");
                    }

                    return bond_dimension;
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

            // Whether a truncation can be taken from the Gram matrix. 
            static bool gram_eligible(real_type tol, size_type nchi, bool /*rel_truncate*/, truncation_mode trunc_mode)
            {
                if (tol <= real_type(0)){return nchi > 0;}
                const real_type floor = real_type(100) * std::numeric_limits<real_type>::epsilon();
                const real_type weight = (trunc_mode == truncation_mode::weight_truncation) ? tol : tol * tol;
                return weight >= floor;
            }

            // The truncation of A (m x n) from the eigendecomposition of its smaller Gram matrix
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            size_type gram_truncation(const Atype &A, Utype &U, Vtype &V, Stype &S, real_type tol, size_type nchi, bool rel_truncate, truncation_mode trunc_mode, bool save_shost)
            {
                const size_type m = A.shape(0);
                const size_type n = A.shape(1);
                if (m == 0 || n == 0){return 0;}
                const bool wide = (m <= n);
                const size_type r = wide ? m : n;

                // the Gram matrix negated, so that the ascending eigenvalues come out as the singular values largest first
                CALL_AND_HANDLE(m_gram_G.resize(r, r), "Failed to resize the Gram matrix.");
                CALL_AND_HANDLE(m_gram_vecs.resize(r, r), "Failed to resize the Gram eigenvectors.");
                if (wide){CALL_AND_HANDLE(m_gram_G = A * linalg::adjoint(A), "Failed to form the Gram matrix A A^dagger.");}
                else{CALL_AND_HANDLE(m_gram_G = linalg::adjoint(A) * A, "Failed to form the Gram matrix A^dagger A.");}
                CALL_AND_HANDLE(m_gram_G *= real_type(-1), "Failed to negate the Gram matrix.");
                CALL_AND_HANDLE(m_gram_solver(m_gram_G, m_gram_vals, m_gram_vecs), "Failed to diagonalise the Gram matrix.");

                linalg::diagonal_matrix<real_type, linalg::blas_backend> sv(r, r);
                {
                    linalg::diagonal_matrix<real_type, linalg::blas_backend> lam;
                    CALL_AND_HANDLE(lam = m_gram_vals, "Failed to copy the Gram eigenvalues to the host.");
                    for (size_type i = 0; i < r; ++i)
                    {
                        const real_type l = -lam(i, i);
                        sv(i, i) = l > real_type(0) ? std::sqrt(l) : real_type(0);
                    }
                }
                if (!(sv(0, 0) > real_type(0))){return 0;}

                // the bond, by the criteria the exact decomposition applies to its singular values
                CALL_AND_HANDLE(S.resize(r, r), "Failed to resize S.");
                CALL_AND_HANDLE(S = sv, "Failed to copy the singular values to S.");
                size_type k = get_truncated_bond_dimension(S, r, m, tol, nchi, rel_truncate, trunc_mode);
                if (k < m_min_bond){k = std::min(m_min_bond, m);}
                // the floor can ask for more columns than the Gram matrix has eigenvectors, which only the exact route can complete
                if (k == 0 || k > r){return 0;}

                // the kept eigenvectors are the first k columns
                CALL_AND_HANDLE(m_gram_keep.resize(r, k), "Failed to resize the kept eigenvectors.");
                linalg::backend_algebra<backend>::copy_matrix_subblock(r, k, m_gram_vecs.buffer(), r, m_gram_keep.buffer(), k);
                if (wide)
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

            template <typename Atype, typename Utype, typename Stype>
            void pad_buffer(const Atype &A, Utype &U, Stype &S, size_type bond_dimension)
            {
#ifdef TRACE_LOG
                logging::trace("padding tensor buffers to linalg::backend_algebra<backend>:: bond dimension.");
#endif
                CALL_AND_HANDLE(m_temp2.resize(A.shape(0), bond_dimension), "Failed to resize the second temporary matrix so that it has the linalg::backend_algebra<backend>:: shape.");

                using memfill = linalg::memory::filler<real_type, backend>;
                try
                {
                    linalg::backend_algebra<backend>::fill_matrix_block(U.buffer(), U.shape(0), bond_dimension, m_temp2.buffer(), m_temp2.shape(0), bond_dimension);
                }
                catch (const std::exception &ex)
                {
                    RAISE_EXCEPTION("Failed to zero pad the U matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }

                CALL_AND_HANDLE(U.resize(U.shape(0), bond_dimension), "Failed to resize the U matrix.");

                // we might want to change this for a swap operation
                CALL_AND_HANDLE(U = m_temp2, "Failed to assign the U matrix.");

                CALL_AND_HANDLE(S.resize(bond_dimension, bond_dimension), "Failed to resize the S matrix.");

                try{memfill::fill(S.buffer() + A.shape(0), bond_dimension - A.shape(0), real_type(0.0));}
                catch (const std::exception &ex){RAISE_EXCEPTION("Failed to zero pad the S matrix so that it has the linalg::backend_algebra<backend>:: shape.");}
            }

            template <typename Utype>
            void truncateU(Utype &U, size_type bond_dimension)
            {
#ifdef TRACE_LOG
                logging::trace("truncating U tensor to linalg::backend_algebra<backend>:: bond dimension.");
#endif
                CALL_AND_HANDLE(m_temp2.resize(U.shape(0), bond_dimension), "Failed to resize temp buffer");
                try{linalg::backend_algebra<backend>::copy_matrix_subblock(U.shape(0), bond_dimension, U.buffer(), U.shape(1), m_temp2.buffer(), bond_dimension);}
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to zero pad the U matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }
                CALL_AND_HANDLE(U.resize(U.shape(0), bond_dimension), "Failed to resize the U matrix.");
                CALL_AND_HANDLE(U = m_temp2, "Failed to assign the U matrix.");
            }

            template <typename Utype>
            void truncateV(Utype &V, size_type bond_dimension)
            {
#ifdef TRACE_LOG
                logging::trace("truncating V tensor to linalg::backend_algebra<backend>:: bond dimension.");
#endif
                CALL_AND_HANDLE(m_temp2.resize(bond_dimension, V.shape(1)), "Failed to resize temp buffer");
                try{linalg::backend_algebra<backend>::copy_matrix_subblock(bond_dimension, V.shape(1), V.buffer(), V.shape(0), m_temp2.buffer(), V.shape(1));}
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to zero pad the U matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }
                CALL_AND_HANDLE(V.resize(bond_dimension, V.shape(1)), "Failed to resize the U matrix.");
                CALL_AND_HANDLE(V = m_temp2, "Failed to assign the U matrix.");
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
            svd_engine &svd() { return m_svd; }

            struct randomised_statistics
            {
                size_type accepted = 0;  // decompositions the randomised path returned
                size_type declined = 0;  // attempts that fell back to the exact SVD
                size_type retries = 0;   // rank doublings inside accepted or declined attempts
                size_type skipped = 0;   // requests not eligible (too small, not truncating, other criteria)
            };
            // every backend with a randomised engine; the operations above are all backend generic
            static constexpr bool randomised_supported = true;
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
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            size_type randomised_truncation(const Atype &A, Utype &U, Vtype &V, Stype &S, real_type tol, size_type nchi, bool rel_truncate, truncation_mode trunc_mode, bool save_shost)
            {
                using ops = linalg::backend_algebra<backend>;
                const size_type m = A.shape(0), n = A.shape(1);
                const size_type minmn = (m < n ? m : n);
                const size_type mn = m * n;

                ASSERT(tol > real_type(0), "The randomised truncation needs a tolerance to certify its sketch against.");
                const bool cap_rule = (nchi > 0 && m_rsvd_cap_factor > real_type(0));
                const size_type kmax = (nchi == 0) ? minmn : std::min(minmn, cap_rule ? nchi + std::max<size_type>(m_rsvd_p, 1) : nchi);
                size_type k = (m_rsvd_fraction > real_type(0)) ? static_cast<size_type>(std::ceil(real_type(1.1) * m_rsvd_fraction * real_type(minmn))) + 2 : minmn / 4;
                if (k > kmax){k = kmax;}
                if (k < m_min_bond){k = (minmn < m_min_bond ? minmn : m_min_bond);}

                // decide before touching A: a guess already past the limit goes straight to the exact SVD
                if (real_type(k + m_rsvd_p) > m_rsvd_max_fraction * real_type(minmn))
                {
                    ++m_rsvd_stats.declined;
                    return 0;
                }
                ASSERT(static_cast<size_type>(A.size()) == mn, "The randomised decomposition needs a contiguous input matrix.");
                // the backend's own scalar type (cuda::std::complex on the cuda backend), and the real part of one
                using device_value_type = typename linalg::device_type<T, backend>::type;
                auto real_part = [](const device_value_type &z) -> real_type
                {
                    if constexpr (std::is_arithmetic<device_value_type>::value){return real_type(z);}
                    else{return real_type(z.real());}
                };
                const real_type anorm = std::sqrt(std::abs(real_part(ops::dot(true, static_cast<typename ops::int_type>(mn), A.buffer(), 1, A.buffer(), 1))));
                auto &rsvd = m_rsvd.get();

                while (true)
                {
                    if (real_type(k + m_rsvd_p) > m_rsvd_max_fraction * real_type(minmn))
                    {
                        ++m_rsvd_stats.declined;
                        return 0;
                    }
                    CALL_AND_HANDLE(rsvd(A, m_rsvd_S, m_rsvd_u, m_rsvd_vh, k, m_rsvd_p, m_rsvd_q), "Failed to evaluate the randomised singular value decomposition.");

                    // the residual of the rank k approximation, formed explicitly: R = U (S Vh) - A
                    m_rsvd_svh.resize(k, n);
                    CALL_AND_HANDLE(m_rsvd_svh = m_rsvd_S * m_rsvd_vh, "Failed to scale the randomised right factor.");
                    m_rsvd_r.resize(m, n);
                    CALL_AND_HANDLE(m_rsvd_r = m_rsvd_u * m_rsvd_svh, "Failed to form the randomised approximation.");
                    ops::axpy(static_cast<typename ops::int_type>(mn), device_value_type(T(-1.0)), A.buffer(), 1, m_rsvd_r.buffer(), 1);
                    const real_type res2 = std::abs(real_part(ops::dot(true, static_cast<typename ops::int_type>(mn), m_rsvd_r.buffer(), 1, m_rsvd_r.buffer(), 1)));
                    CALL_AND_HANDLE(m_rsvd_shost = m_rsvd_S, "Failed to copy the randomised singular values to the host.");

                    // the same criteria as get_truncated_bond_dimension
                    real_type ref = real_type(1);
                    if (rel_truncate){ref = (trunc_mode == truncation_mode::discarded_norm_truncation) ? std::abs(m_rsvd_shost(0, 0)) : anorm;}
                    const real_type thresh = tol * ref;

                    bool certified = false;
                    size_type chi = k;
                    if (tol > real_type(0))
                    {
                        if (std::sqrt(res2) <= thresh)
                        {
                            certified = true;
                            if (trunc_mode == truncation_mode::singular_values_truncation)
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
                    }

                    if (certified && nchi > 0 && chi > nchi){certified = false;}
                    if (!certified && cap_rule && k > nchi)
                    {
                        real_type tail2 = 0;
                        for (size_type i = nchi; i < k; ++i){tail2 += m_rsvd_shost(i, i) * m_rsvd_shost(i, i);}
                        if (tail2 > real_type(0) && std::sqrt(res2 + tail2) <= m_rsvd_cap_factor * std::sqrt(tail2))
                        {
                            certified = true;
                            chi = nchi;
                        }
                    }

                    if (certified)
                    {
                        if (nchi > 0 && chi > nchi){chi = nchi;}
                        if (chi < m_min_bond){chi = std::min(m_min_bond, std::min(k, m));}
                        if (chi < 1){chi = 1;}

                        // leading chi columns of U, leading chi rows of S Vh, leading chi singular values
                        U.resize(m, chi);
                        ops::copy_matrix_subblock(m, chi, m_rsvd_u.buffer(), k, U.buffer(), chi);
                        V.resize(chi, n);
                        ops::copy_matrix_subblock(chi, n, m_rsvd_svh.buffer(), n, V.buffer(), n);
                        CALL_AND_HANDLE(S = m_rsvd_S, "Failed to copy the randomised singular values.");
                        CALL_AND_HANDLE(resizeS(S, chi), "Failed to resize S matrix.");
                        if (save_shost){CALL_AND_HANDLE(m_shost = S, "Failed to copy singular values to host.");}

                        m_rsvd_fraction = real_type(chi) / real_type(minmn);
                        ++m_rsvd_stats.accepted;
                        return chi;
                    }

                    ++m_rsvd_stats.retries;
                    // grow by half, which lands closer to the rank needed than doubling and so wastes
                    // fewer attempts that overshoot the fraction limit
                    size_type knew = k + std::max<size_type>(k / 2, m_rsvd_p);
                    if (knew > kmax){knew = kmax;}
                    if (knew <= k)
                    {
                        ++m_rsvd_stats.declined;
                        return 0;
                    }
                    k = knew;
                }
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
