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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_SPARSE_ARNOLDI_ITERATION_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_SPARSE_ARNOLDI_ITERATION_HPP_

#include <limits>
#include <algorithm>
#include <vector>

#include "../../linalg_forward_decl.hpp"
#include "../../algebra/algebra.hpp"
#include <common/omp.hpp>
#include <linalg/backends/residency_types.hpp>
#ifdef PYTTN_PROFILE_SWEEP
#include <chrono>
#endif

namespace linalg
{
#ifdef PYTTN_PROFILE_SWEEP
    // Wall-clock split of the Krylov construction: operator applications versus the
    // Gram-Schmidt orthogonalisation (BLAS-1 on the full vector).  Profiling only.
    struct arnoldi_profile
    {
        double action_s = 0.0;
        double orth_s = 0.0;
        double reset_s = 0.0;   // arnoldi reset_zeros
        double combine_s = 0.0; // expmv: x = Q^T y and the copy out
        double small_s = 0.0;   // expmv: small dense eigen/exponential work
        double setup_s = 0.0;   // multiset update buffer flatten + original copy
        double unpack_s = 0.0;  // multiset restore_inactive + unpack
        std::size_t nactions = 0;
        std::size_t nexpmv = 0;
        static arnoldi_profile &get()
        {
            static arnoldi_profile p;
            return p;
        }
        void reset() { *this = arnoldi_profile(); }
    };
#endif

    template <typename T, typename backend>
    class arnoldi_iteration
    {
    public:
        using value_type = T;
        using real_type = typename get_real_type<T>::type;
        using backend_type = backend;
        using size_type = typename traits<backend_type>::size_type;

    protected:
        size_type m_max_krylov_dim;
        size_type m_max_dim;
        size_type m_krylov_dim;
        size_type m_dim;
        size_type m_cur_krylov_dim;
        matrix<value_type, backend_type> m_Q; // the krylov subspace vectors.  Here the rows of the matrix Q form the orthonormal basis
        vector<value_type, backend_type> m_w;
        matrix<value_type> m_H;  // the upper hessenberg matrix representing the operator in the krylov subspace.  Here this is stored in column major order
                                 // this matrix is only the size of the active krylov subspace
        matrix<value_type> m_Hv; // a buffer for storing the upper hessenberg matrix representation in the krylov subspac.  This buffer allows for the maximum
                                 // krylov subspace dimension to be stored.

        real_type m_threshold;
        // Optional breakdown floor proportional to the operator's own magnitude,
        // and optional deflated restart on breakdown.  Both default to off, so
        // the expmv Krylov path and the DMRG eigensolvers are unaffected; only
        // the subspace-expansion engines turn them on.  See breakdown_threshold()
        // and restart_from_fresh_direction().
        real_type m_relative_threshold = 0;
        bool m_deflated_restart = false;
        // host staging buffer for the deflated restart's trial directions; only
        // ever allocated if a restart actually happens.
        mutable vector<value_type, blas_backend> m_restart_host;
        // running max magnitude of Hessenberg entries computed so far this
        // call - used to make the breakdown threshold relative to the
        // operator's actual scale rather than a fixed absolute value.
        real_type m_hscale;
        // formation-stability diagnostics: set when the running Hessenberg
        // magnitude goes non-finite or beyond the abort threshold during
        // formation, together with the largest FINITE magnitude observed -
        // the caller can use the latter to choose a stabilising rescale of
        // the operator REPRESENTATION (not the timestep)
        bool m_overflowed = false;
        real_type m_hscale_finite = 0;
        static constexpr real_type overflow_threshold() { return real_type(1e100); }

        // two quantities useful for setting the error estimate
        real_type m_beta;

        /*
         * Chunked BLAS-1 for the flat Krylov vectors (blas backend, m_nthreads > 1 only).
         *
         * The multiset update runs expmv on the flattened set vector, and while the operator
         * applications inside it are parallelised over sets, the Gram-Schmidt sweep, the
         * scaling of the new basis vector and the final Q^T y combination are level-1 passes
         * over the whole flat vector on one thread (BLAS libraries do not thread level-1
         * routines), so they bound the speed-up of a set-parallel run.  When the owner hands
         * over its worker count these passes are split into m_nthreads contiguous chunks run
         * through blas_backend::parallel_for, the per-element arithmetic is unchanged and the
         * partial dot products are reduced in fixed chunk order, so a given thread count is
         * deterministic and differs from the serial expression path only through the
         * reduction order of the dot products.  With m_nthreads == 1 (the default, and always
         * on the cuda backend) the expression path is used unchanged.
         */
        size_type m_nthreads = 1;

        static constexpr bool chunked_blas1_available()
        {
#ifdef USE_OPENMP
            return std::is_same<backend_type, blas_backend>::value;
#else
            return false;
#endif
        }
        bool chunked() const { return chunked_blas1_available() && m_nthreads > 1; }

        template <typename F>
        void for_each_chunk(size_type n, F &&f) const
        {
            const size_type nchunks = std::min(m_nthreads, n);
            const size_type chunk = (n + nchunks - 1) / nchunks;
            blas_backend::parallel_for(nchunks, nchunks, size_type(0), size_type(1), [&](size_type c, size_type)
                                       {
                                           const size_type s = c * chunk;
                                           const size_type e = std::min(n, s + chunk);
                                           if (s < e) { f(c, s, e - s); }
                                       });
        }

        using blas_int_type = typename traits<blas_backend>::int_type;

        // conj(x) . y with the chunk partial sums reduced in chunk order
        value_type chunked_conj_dot(size_type n, const value_type *x, const value_type *y) const
        {
            std::vector<value_type> partial(std::min(m_nthreads, n), value_type(0.0));
            for_each_chunk(n, [&](size_type c, size_type s, size_type m)
                           { partial[c] = backend_algebra<blas_backend>::dot(true, static_cast<blas_int_type>(m), x + s, blas_int_type(1), y + s, blas_int_type(1)); });
            value_type ret(0.0);
            for (const auto &p : partial) { ret += p; }
            return ret;
        }

        // y = x / a
        void chunked_divided_copy(size_type n, const value_type *x, real_type a, value_type *y) const
        {
            for_each_chunk(n, [&](size_type, size_type s, size_type m)
                           {
                               for (size_type k = s; k < s + m; ++k) { y[k] = x[k] / a; }
                           });
        }

        // the raw pointers below only exist on the blas backend, so the bodies of these
        // wrappers are compiled only there (the callers test chunked() first)
        value_type *row(size_type i) { return m_Q.buffer() + i * m_Q.shape(1); }
        const value_type *row(size_type i) const { return m_Q.buffer() + i * m_Q.shape(1); }
        size_type flat_dim() const { return m_Q.shape(1); }

        /*
         * The chunked form of orthogonalise_w: w *= scale, then the modified Gram-Schmidt sweep
         * against q_0..q_{i-1}, then ||w||, as ONE OpenMP region rather than one region per
         * dot/axpy - the level-1 passes are tens of microseconds each at the flat sizes seen
         * here, so per-region fork/join would otherwise be a large fraction of the cost.  Every
         * thread owns a fixed contiguous chunk of w and of each q_j; only the dot-product
         * reductions synchronise (barrier, then a single thread sums the partials in chunk order
         * and publishes the Hessenberg entry).  Deflation is not supported on this path (it is
         * only ever requested by the eigensolvers, which run with one thread).
         */
        real_type chunked_orthogonalise_w(size_type i, real_type scale)
        {
            if constexpr (chunked_blas1_available())
            {
                using std::sqrt;
                using std::abs;
                const size_type n = flat_dim();
                const size_type nt = std::min(m_nthreads, n);
                value_type *w = m_w.buffer();
                std::vector<value_type> partial(nt, value_type(0.0));
                value_type h(0.0);
                real_type norm(0.0);

                blas_backend::scoped_single_thread blas_guard;
#pragma omp parallel num_threads(static_cast<int>(nt)) default(shared)
                {
                    // chunk the vector over the team actually granted (it may be smaller than nt,
                    // e.g. inside an enclosing parallel region with nesting disabled) so that every
                    // element is covered whatever the team size
                    const size_type nteam = static_cast<size_type>(omp_get_num_threads());
                    const size_type chunk = (n + nteam - 1) / nteam;
                    const size_type c = static_cast<size_type>(omp_get_thread_num());
                    const size_type s = std::min(n, c * chunk);
                    const blas_int_type m = static_cast<blas_int_type>(std::min(n, s + chunk) - s);
                    if (m > 0) { backend_algebra<blas_backend>::scal(m, value_type(scale), w + s, blas_int_type(1)); }
                    for (size_type j = 0; j < i; ++j)
                    {
                        partial[c] = (m > 0 ? backend_algebra<blas_backend>::dot(true, m, row(j) + s, blas_int_type(1), w + s, blas_int_type(1)) : value_type(0.0));
#pragma omp barrier
#pragma omp single
                        {
                            h = value_type(0.0);
                            for (const auto &p : partial) { h += p; }
                            m_Hv(i - 1, j) = h;
                            const real_type hij = abs(h);
                            if (!std::isfinite(hij) || hij > overflow_threshold()) { m_overflowed = true; }
                            else if (hij > m_hscale_finite) { m_hscale_finite = hij; }
                            if (hij > m_hscale) { m_hscale = hij; }
                        }
                        // (implicit barrier after the single publishes h before anyone reads it)
                        if (m > 0) { backend_algebra<blas_backend>::axpy(m, -h, row(j) + s, blas_int_type(1), w + s, blas_int_type(1)); }
                    }
                    partial[c] = (m > 0 ? backend_algebra<blas_backend>::dot(true, m, w + s, blas_int_type(1), w + s, blas_int_type(1)) : value_type(0.0));
#pragma omp barrier
#pragma omp single
                    {
                        value_type nrm2(0.0);
                        for (const auto &p : partial) { nrm2 += p; }
                        norm = sqrt(real(nrm2));
                    }
                }
                return norm;
            }
            else
            {
                (void)i;
                (void)scale;
                return real_type(0.0);
            }
        }
        // q_i = w / norm
        void chunked_set_row_from_w(size_type i, real_type norm)
        {
            if constexpr (chunked_blas1_available()) { chunked_divided_copy(flat_dim(), m_w.buffer(), norm, row(i)); }
        }
        // beta = ||v||, q_0 = v / beta for a dense input vector v
        template <typename vec_type>
        void chunked_set_first_row(const vec_type &vec)
        {
            if constexpr (chunked_blas1_available())
            {
                using std::sqrt;
                m_beta = sqrt(real(chunked_conj_dot(flat_dim(), vec.buffer(), vec.buffer())));
                chunked_divided_copy(flat_dim(), vec.buffer(), m_beta, row(0));
            }
        }

    public:
        // number of threads used for the chunked level-1 passes over the Krylov vectors (blas backend only)
        size_type nthreads() const { return m_nthreads; }
        void set_nthreads(size_type n) { m_nthreads = (n < 1 ? 1 : n); }

        // out = Q^T y over the current basis, chunked over the vector index; returns false (out untouched)
        // when the chunked path is not in use so the caller falls back to the expression evaluation
        template <typename P1, typename P2>
        bool chunked_combine(P1 y, P2 out) const
        {
            if constexpr (chunked_blas1_available())
            {
                if (!chunked()) { return false; }
                const size_type n = flat_dim();
                const size_type k = m_Q.shape(0);
                for_each_chunk(n, [&](size_type, size_type s, size_type m)
                               {
                                   for (size_type j = s; j < s + m; ++j) { out[j] = value_type(0.0); }
                                   for (size_type i = 0; i < k; ++i)
                                   {
                                       backend_algebra<blas_backend>::axpy(static_cast<blas_int_type>(m), y[i], row(i) + s, blas_int_type(1), out + s, blas_int_type(1));
                                   }
                               });
                return true;
            }
            else { return false; }
        }

    public:
        arnoldi_iteration() : m_max_krylov_dim(0), m_max_dim(0), m_krylov_dim(0), m_dim(0), m_threshold(1e-14), m_hscale(0), m_beta(0) {}
        arnoldi_iteration(size_type krylov_dim, size_type max_dim)
        try : m_max_krylov_dim(0), m_max_dim(0), m_threshold(1e-14), m_hscale(0), m_beta(0)
        {
            resize(krylov_dim, max_dim);
        }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct arnoldi iteration object.");
        }

        arnoldi_iteration(const arnoldi_iteration &o) = default;
        arnoldi_iteration(arnoldi_iteration &&o) = default;

        arnoldi_iteration &operator=(const arnoldi_iteration &o) = default;
        arnoldi_iteration &operator=(arnoldi_iteration &&o) = default;

        void resize(size_type krylov_dim, size_type dim)
        {
            try
            {
                if (krylov_dim > m_max_krylov_dim)
                {
                    m_max_krylov_dim = krylov_dim;
                }
                if (dim > m_max_dim)
                {
                    m_max_dim = dim;
                }

                m_krylov_dim = krylov_dim;
                m_dim = dim;

                CALL_AND_HANDLE(m_Q.resize(krylov_dim + 1, dim), "Failed to resize the arnoldi vectors.");
                CALL_AND_HANDLE(m_w.resize(dim), "Failed to resize the temporary arnoldi vector.");
                CALL_AND_HANDLE(m_H.resize(krylov_dim, krylov_dim), "Failed to resize the resultant upper hessenberg matrix storing the operator in the krylov subspace.");
                CALL_AND_HANDLE(m_Hv.resize(krylov_dim, krylov_dim + 1), "Failed to resize the resultant upper hessenberg matrix storing the operator in the krylov subspace.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize arnoldi iteration object.");
            }
        }

        void reallocate(size_type krylov_dim, size_type dim)
        {
            try
            {
                m_max_krylov_dim = krylov_dim;
                m_max_dim = dim;

                m_krylov_dim = krylov_dim;
                m_dim = dim;

                CALL_AND_HANDLE(m_Q.reallocate(krylov_dim + 1, dim), "Failed to reallocate the arnoldi vectors.");
                CALL_AND_HANDLE(m_w.reallocate(dim), "Failed to reallocate the temporary arnoldi vector.");
                CALL_AND_HANDLE(m_H.reallocate(krylov_dim, krylov_dim), "Failed to reallocate the resultant upper hessenberg matrix storing the operator in the krylov subspace.");
                CALL_AND_HANDLE(m_Hv.reallocate(krylov_dim, krylov_dim + 1), "Failed to reallocate the resultant upper hessenberg matrix storing the operator in the krylov subspace.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to reallocate arnoldi iteration object.");
            }
        }

        void deallocate()
        {
            try
            {
                m_krylov_dim = 0;
                m_dim = 0;
                m_max_krylov_dim = 0;
                m_max_dim = 0;
                CALL_AND_HANDLE(m_Q.deallocate(), "Failed to deallocate the arnoldi vectors.");
                CALL_AND_HANDLE(m_w.deallocate(), "Failed to deallocate the temporary arnoldi vector.");
                CALL_AND_HANDLE(m_H.deallocate(), "Failed to deallocate the resultant upper hessenberg matrix storing the operator in the krylov subspace.");
                CALL_AND_HANDLE(m_Hv.deallocate(), "Failed to deallocate the resultant upper hessenberg matrix storing the operator in the krylov subspace.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to deallocate arnoldi iteration object.");
            }
        }

        void clear()
        {
            CALL_AND_RETHROW(deallocate());
        }

        /*
         * The Krylov basis and the Gram-Schmidt working vector are SCRATCH:
         * every partial_krylov_step resets and rebuilds them from the vector it
         * was handed, and the result leaves through the caller's own buffer, so
         * nothing reads what a previous node's iteration left in them.
         *
         * m_H and m_Hv are deliberately NOT marked: they are blas_backend
         * matrices (the small Hessenberg representation is diagonalised on the
         * host whatever the state's placement), so they are not device
         * allocations and the registry knows nothing about them in the first
         * place.
         */
        void mark_buffers_scratch() const
        {
            using namespace linalg::residency;
            mark_scratch<backend_type>(m_Q);
            mark_scratch<backend_type>(m_w);
        }

        void reset_zeros()
        {
            mark_buffers_scratch();
            // m_Q and m_w are not zeroed: every row of m_Q that is ever read is written first
            // (q0 from the input vector, qi from m_w after the orthogonalisation) and m_w is
            // overwritten by each operator application, so the fill was a full pass over the
            // Krylov basis per expmv call with no effect on the result.
            m_H.fill_zeros();
            m_Hv.fill_zeros();
            m_beta = 0.0;
            m_hscale = 0.0;
            m_overflowed = false;
            m_hscale_finite = 0.0;
        }

        //////////////////////////////////////////////////////////////////////////////////////////////////////////
        // Function for computing the krylov subspace using the inbuilt scalar multiplication function for a    //
        // matrix and a vector.                                                                                 //
        //////////////////////////////////////////////////////////////////////////////////////////////////////////
        template <typename vec_type, typename... Args>
        bool operator()(const vec_type &vec, real_type scale, Args &&...args)
        {
            CALL_AND_HANDLE(return partial_krylov_step(vec, scale, 0, m_krylov_dim, std::forward<Args>(args)...), "Failed to compute the krylov subspace.");
        }

        template <typename vec_type, typename... Args>
        bool partial_krylov_step(const vec_type &vec, real_type scale, size_type istart, size_type iend, Args &&...args)
        {
            try
            {
                ASSERT(m_krylov_dim != 0, "Failed to compute the partial krylov subspace. Cannot construct a krylov subspace with dim of 0.");
                ASSERT(istart <= iend, "Failed to compute the partial krylov subspace.  The starting index must be smaller than the final index.");
                ASSERT(iend <= m_krylov_dim, "Failed to compute the partial krylov subspace.  The final index is larger than the maximum krylov subspace dimension.");

                CALL_AND_HANDLE(reset_krylov_subspace_dimension(vec.size()), "Failed to compute the partial krylov subspace.  Failed to initialise the krylov subspace vector storage.");
                bool iteration_completed_early = false;

                using std::sqrt;

                auto wp = m_w.reinterpret_shape(vec.shape());
                const bool use_chunked = chunked();
                size_t cur_krylov_dim = 0;
                for (size_type i = istart; i <= iend && !iteration_completed_early; ++i)
                {
                    cur_krylov_dim = i;
                    if (i == 0)
                    {
                        if (use_chunked)
                        {
                            chunked_set_first_row(vec);
                        }
                        else
                        {
                            auto q0 = m_Q[0];
                            q0 = vec.reinterpret_shape(q0.size());
                            real_type fnorm = sqrt(real(dot_product(conj(q0), q0)));
                            m_beta = fnorm;
                            q0 = q0 / fnorm;
                        }
                    }
                    else
                    {
                        auto qp = m_Q[i - 1]; // get the previous vector
                        auto qi = m_Q[i];     // and the new vector we are trying to construct

                        auto rqp = qp.reinterpret_shape(vec.shape()); // get this object shaped correctly for apply the operator defined by args

                        // now apply the operator defined by args that is potentially scaled
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t_act = std::chrono::high_resolution_clock::now();
#endif
                        CALL_AND_HANDLE(compute_action(rqp, wp, std::forward<Args>(args)...), "Failed to compute the partial krylov subspace.  Failed to evaluate action on vector.");
#ifdef PYTTN_PROFILE_SWEEP
                        arnoldi_profile::get().action_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_act).count();
                        ++arnoldi_profile::get().nactions;
#endif
                        real_type norm;
                        CALL_AND_HANDLE(norm = orthogonalise_w(i, scale, use_chunked, []() {}, false), "Failed to compute the partial krylov subspace.  Failed to orthogonalise the new vector against the krylov subspace.");
                        if (!std::isfinite(norm) || norm > overflow_threshold())
                        {
                            m_overflowed = true;
                        }
                        else if (norm > m_hscale_finite) { m_hscale_finite = norm; }
                        if (m_overflowed)
                        {
                            // abort formation: the subspace beyond this point
                            // is numerically meaningless, and completing it
                            // wastes operator applications
                            cur_krylov_dim = (i > 1) ? (i - 1) : 1;
                            CALL_AND_HANDLE(finalise_krylov_rep(cur_krylov_dim), "Failed to finalise krylov representation after overflow abort.");
                            return true;
                        }
                        cur_krylov_dim = i;
                        m_Hv(i - 1, i) = norm;
                        if (norm < breakdown_threshold())
                        {
                            // invariant subspace - continue in its complement if the
                            // caller asked for that, otherwise stop as before
                            bool restarted = false;
                            if (m_deflated_restart && i < iend)
                            {
                                m_Hv(i - 1, i) = value_type(0);
                                CALL_AND_HANDLE(restarted = restart_from_fresh_direction(i, use_chunked), "Failed to restart the krylov iteration after a breakdown.");
                                if (!restarted){m_Hv(i - 1, i) = norm;}
                            }
                            iteration_completed_early = !restarted;
                        }
                        else if (use_chunked)
                        {
                            chunked_set_row_from_w(i, norm);
                        }
                        else
                        {
                            qi = m_w / norm;
                        }
                    }
                }
                CALL_AND_HANDLE(finalise_krylov_rep(cur_krylov_dim), "Failed to compute partial krylov subspace.  Failed when finalising the iteration.");
                return iteration_completed_early;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing the partial krylov subspace.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the partial krylov subspace.");
            }
        }

    protected:
        // Scales the freshly computed w = A q_{i-1}, applies the caller's deflation of w when
        // requested, orthogonalises it against q_0..q_{i-1} (modified Gram-Schmidt, recording
        // the Hessenberg column and the running scale) and returns ||w||.  Shared by the plain
        // and deflated Krylov steps; the chunked region is used when requested and no deflation
        // is needed.
        template <typename Deflate>
        real_type orthogonalise_w(size_type i, real_type scale, bool use_chunked, Deflate &&deflate, bool deflation)
        {
            using std::sqrt;
            using std::abs;
#ifdef PYTTN_PROFILE_SWEEP
            auto _t_orth = std::chrono::high_resolution_clock::now();
#endif
            real_type norm;
            if (use_chunked && !deflation)
            {
                norm = chunked_orthogonalise_w(i, scale);
            }
            else
            {
                m_w *= scale;
                if (deflation)
                {
                    CALL_AND_HANDLE(deflate(), "Deflation step failed.");
                }

                // now we orthogonalise this vector against the current krylov subspace
                for (size_type j = 0; j < i; ++j)
                {
                    auto qj = m_Q[j];
                    CALL_AND_HANDLE(m_Hv(i - 1, j) = dot_product(conj(qj), m_w), "Failed to compute the partial krylov subspace.  Failed to compute overlap necessary for modified Gram-Schmitd.");
                    CALL_AND_HANDLE(m_w -= m_Hv(i - 1, j) * qj, "Failed to compute partial krylov subspace.  Failed to orthogonalise vector.");
                    real_type hij = abs(m_Hv(i - 1, j));
                    if (!std::isfinite(hij) || hij > overflow_threshold())
                    {
                        m_overflowed = true;
                    }
                    else if (hij > m_hscale_finite) { m_hscale_finite = hij; }
                    if (hij > m_hscale) { m_hscale = hij; }
                }
                norm = sqrt(real(dot_product(conj(m_w), m_w)));
            }
#ifdef PYTTN_PROFILE_SWEEP
            arnoldi_profile::get().orth_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_orth).count();
#endif
            return norm;
        }


        /*
         * Continue an Arnoldi iteration whose Krylov space has just become
         * invariant, instead of stopping at i vectors.
         *
         * Why this is needed.  utils::arnoldi restarts its iteration from the
         * converged dominant Ritz vector (arnoldi.hpp: get_vecs_and_vals writes it
         * into x[0], the next outer iteration seeds from x[0]).  A converged
         * eigenvector generates a one-dimensional invariant subspace, so the very
         * first step breaks down and the call returns ONE Ritz value however many
         * were asked for.  The subspace expansion asks for up to twelve and uses
         * the count it gets back, so it then sees only the dominant eigenvalue and
         * spawns one bond direction - while the operator's genuine second, third,
         * ... eigenvalues (measured here: 1.9e-8, 1.3e-8, 5.6e-9, ... against a
         * leading 3.2e-7, all well clear of round-off) are simply never formed.
         * Worse, whether the breakdown is detected at all depends on where the
         * round-off residual of the converged vector falls relative to an absolute
         * 1e-14: above it, the iteration carries on from the normalised residual -
         * which has a component along every eigenvector - and all twelve come back.
         * That is the observed dependence of the spawn count on the order the
         * Hamiltonian sum was accumulated in (term batch size, thread count).
         *
         * The fix is to treat a breakdown as what it is - an exhausted invariant
         * subspace, not an exhausted problem - and continue in its orthogonal
         * complement.  The trial directions are the canonical basis vectors in
         * order, so no RNG is involved and a run is reproducible; each is
         * orthogonalised against q_0..q_{i-1} twice (one MGS pass loses
         * orthogonality when the discarded component dominates) and accepted on the
         * first one that keeps a usable norm.  With i < n at least one e_k must
         * retain a component of 1/sqrt(n), so the 0.5/sqrt(n) cut only rejects
         * directions that are genuinely inside the span.
         *
         * The Hessenberg coupling between the old block and the new one is exactly
         * zero (that is what invariant means), and the caller sets it to a hard
         * zero rather than to the round-off residual, which is what makes the
         * resulting Ritz values independent of that residual.
         */
        bool restart_from_fresh_direction(size_type i, bool use_chunked)
        {
            using std::sqrt;
            const size_type n = flat_dim();
            if (i == 0 || i >= n){return false;}
            if (m_restart_host.size() != n)
            {
                CALL_AND_HANDLE(m_restart_host.resize(n), "Failed to resize the krylov restart staging buffer.");
            }
            CALL_AND_HANDLE(m_restart_host.fill_zeros(), "Failed to zero the krylov restart staging buffer.");
            const real_type accept = real_type(0.5) / sqrt(real_type(n));
            auto qi = m_Q[i];
            for (size_type k = 0; k < n; ++k)
            {
                m_restart_host[k] = value_type(1);
                CALL_AND_HANDLE(m_w = m_restart_host, "Failed to stage the krylov restart direction.");
                m_restart_host[k] = value_type(0);
                for (size_type pass = 0; pass < 2; ++pass)
                {
                    for (size_type j = 0; j < i; ++j)
                    {
                        auto qj = m_Q[j];
                        value_type overlap;
                        CALL_AND_HANDLE(overlap = dot_product(conj(qj), m_w), "Failed to orthogonalise the krylov restart direction.");
                        CALL_AND_HANDLE(m_w -= overlap * qj, "Failed to orthogonalise the krylov restart direction.");
                    }
                }
                real_type norm;
                CALL_AND_HANDLE(norm = sqrt(real(dot_product(conj(m_w), m_w))), "Failed to normalise the krylov restart direction.");
                if (std::isfinite(norm) && norm > accept)
                {
                    if (use_chunked){chunked_set_row_from_w(i, norm);}
                    else {qi = m_w / norm;}
                    return true;
                }
            }
            return false;
        }

        template <typename x_type, typename vecs_type>
        void deflation_step(x_type &x, const vecs_type &vec, size_type vindex)
        {
            for (size_type j = 0; j < vindex; ++j)
            {
                auto qj = vec[j];
                value_type overlap;
                CALL_AND_HANDLE(overlap = dot_product(conj(qj), x), "Failed to compute the partial krylov subspace.  Failed to compute overlap necessary for modified Gram-Schmitd.");
                CALL_AND_HANDLE(x -= overlap * qj, "Failed to compute partial krylov subspace.  Failed to orthogonalise vector.");
            }
        }

    public:
        template <typename vecs_type, typename... Args>
        bool partial_krylov_step(const vecs_type &vec, size_type vindex, real_type scale, size_type istart, size_type iend, bool deflation, Args &&...args)
        {
            try
            {
                ASSERT(m_krylov_dim != 0, "Failed to compute the partial krylov subspace. Cannot construct a krylov subspace with dim of 0.");
                ASSERT(istart <= iend, "Failed to compute the partial krylov subspace.  The starting index must be smaller than the final index.");
                ASSERT(iend <= m_krylov_dim, "Failed to compute the partial krylov subspace.  The final index is larger than the maximum krylov subspace dimension.");

                CALL_AND_HANDLE(reset_krylov_subspace_dimension(vec.size(1)), "Failed to compute the partial krylov subspace.  Failed to initialise the krylov subspace vector storage.");
                bool iteration_completed_early = false;

                using std::sqrt;

                auto wp = m_w.reinterpret_shape(vec.shape(1));
                const bool use_chunked = chunked();
                size_t cur_krylov_dim = 0;
                for (size_type i = istart; i <= iend && !iteration_completed_early; ++i)
                {
                    cur_krylov_dim = i;
                    if (i == 0)
                    {
                        auto q0 = m_Q[0];
                        q0 = vec[vindex].reinterpret_shape(q0.size());
                        real_type fnorm = sqrt(real(dot_product(conj(q0), q0)));
                        m_beta = fnorm;
                        q0 = q0 / fnorm;

                        if (deflation)
                        {
                            CALL_AND_HANDLE(deflation_step(q0, vec, vindex), "Deflation step failed.");
                        }
                    }
                    else
                    {
                        auto qp = m_Q[i - 1]; // get the previous vector
                        auto qi = m_Q[i];     // and the new vector we are trying to construct

                        auto rqp = qp.reinterpret_shape(vec.shape(1)); // get this object shaped correctly for apply the operator defined by args

                        // now apply the operator defined by args that is potentially scaled
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t_act = std::chrono::high_resolution_clock::now();
#endif
                        CALL_AND_HANDLE(compute_action(rqp, wp, std::forward<Args>(args)...), "Failed to compute the partial krylov subspace.  Failed to evaluate action on vector.");
#ifdef PYTTN_PROFILE_SWEEP
                        arnoldi_profile::get().action_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_act).count();
                        ++arnoldi_profile::get().nactions;
#endif
                        real_type norm;
                        CALL_AND_HANDLE(norm = orthogonalise_w(i, scale, use_chunked, [&]() { deflation_step(m_w, vec, vindex); }, deflation),
                                        "Failed to compute the partial krylov subspace.  Failed to orthogonalise the new vector against the krylov subspace.");
                        if (!std::isfinite(norm) || norm > overflow_threshold())
                        {
                            m_overflowed = true;
                        }
                        else if (norm > m_hscale_finite) { m_hscale_finite = norm; }
                        if (m_overflowed)
                        {
                            // abort formation: the subspace beyond this point
                            // is numerically meaningless, and completing it
                            // wastes operator applications
                            cur_krylov_dim = (i > 1) ? (i - 1) : 1;
                            CALL_AND_HANDLE(finalise_krylov_rep(cur_krylov_dim), "Failed to finalise krylov representation after overflow abort.");
                            return true;
                        }
                        cur_krylov_dim = i;
                        m_Hv(i - 1, i) = norm;
                        if (norm < breakdown_threshold())
                        {
                            // invariant subspace - continue in its complement if the
                            // caller asked for that, otherwise stop as before.  With
                            // deflation on, the restart direction would also have to be
                            // orthogonalised against vec[0..vindex-1], so leave that
                            // combination on the old behaviour.
                            bool restarted = false;
                            if (m_deflated_restart && !deflation && i < iend)
                            {
                                m_Hv(i - 1, i) = value_type(0);
                                CALL_AND_HANDLE(restarted = restart_from_fresh_direction(i, use_chunked), "Failed to restart the krylov iteration after a breakdown.");
                                if (!restarted){m_Hv(i - 1, i) = norm;}
                            }
                            iteration_completed_early = !restarted;
                        }
                        else if (use_chunked)
                        {
                            chunked_set_row_from_w(i, norm);
                        }
                        else
                        {
                            qi = m_w / norm;
                        }
                    }
                }
                CALL_AND_HANDLE(finalise_krylov_rep(cur_krylov_dim), "Failed to compute partial krylov subspace.  Failed when finalising the iteration.");
                return iteration_completed_early;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing the partial krylov subspace.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the partial krylov subspace.");
            }
        }

        const real_type &beta() const { return m_beta; }
        real_type hk1k() const { return std::real(m_Hv(m_cur_krylov_dim - 1, m_cur_krylov_dim)); }
        /*
         * Floor below which a freshly orthogonalised Krylov direction counts as a
         * breakdown (the Krylov space has become invariant).
         *
         * m_threshold is ABSOLUTE - the (m_hscale > 1) guard only ever scales it
         * up - which is right for the expmv path, whose operators are O(1).  The
         * subspace expansion's operator has no fixed scale (the projected two-site
         * energy variance shrinks as a bond converges, O(1e-7) here), and there the
         * quantity that has to be recognised as "numerically zero" is a round-off
         * residual proportional to the operator, not to one.  m_relative_threshold
         * supplies that scaled floor; 0 (the default) reproduces the old test
         * exactly.
         */
        real_type breakdown_threshold() const
        {
            const real_type absolute = m_threshold * (m_hscale > real_type(1) ? m_hscale : real_type(1));
            const real_type relative = m_relative_threshold * m_hscale;
            return absolute > relative ? absolute : relative;
        }

        real_type &threshold() { return m_threshold; }
        const real_type &threshold() const { return m_threshold; }
        real_type &relative_threshold() { return m_relative_threshold; }
        const real_type &relative_threshold() const { return m_relative_threshold; }
        bool &deflated_restart() { return m_deflated_restart; }
        const bool &deflated_restart() const { return m_deflated_restart; }
        const real_type &hscale() const { return m_hscale; }
        bool overflowed() const { return m_overflowed; }
        const real_type &overflow_scale() const { return m_hscale_finite; }
        const size_type &current_krylov_dim() const { return m_cur_krylov_dim; }
        const size_type &krylov_dim() const { return m_krylov_dim; }

        const matrix<value_type, backend_type> &Q() const { return m_Q; }
        matrix<value_type, backend_type> &Q() { return m_Q; }
        upper_hessenberg_matrix<const T, blas_backend> H() const { return upper_hessenberg_view(m_H, MATRIX_ORDERING::COLUMN_MAJOR); }
        upper_hessenberg_matrix<T, blas_backend> H() { return upper_hessenberg_view(m_H, MATRIX_ORDERING::COLUMN_MAJOR); }

    protected:
        void reset_krylov_subspace_dimension(size_type maxsize)
        {
            if (maxsize > m_max_dim)
            {
            } // print an info message telling the user that the krylov subspace will be reshaped resized"
            // resize the m_Q vector
            CALL_AND_HANDLE(m_Q.resize(m_krylov_dim, maxsize), "Failed to compute the krylov subspace.  Failed to resize the arnoldi vectors.");
            mark_buffers_scratch();
        }

    public:
        void finalise_krylov_rep(size_type cur_krylov_dim)
        {
            using std::real;
            // now we resize the upper hessenberg matrix and the arnoldi vectors to be the actual size used
            CALL_AND_HANDLE(m_Q.resize(cur_krylov_dim, m_Q.shape(1)), "Failed to compute the krylov subspace representation of mat acting on vec.  Failed to resize the arnoldi vectors matrix so that it is the correct shape.");
            CALL_AND_HANDLE(m_H.resize(cur_krylov_dim, cur_krylov_dim), "Failed to compute the krylov subspace representation of mat acting on vec.  Failed to resize the result matrix so that it is the correct shape.");
            m_H.fill_zeros();
            // and copy the working array into the upper hessenberg matrix in column major order
            for (size_type i = 0; i < cur_krylov_dim; ++i)
            {
                for (size_type j = 0; j <= i; ++j)
                {
                    m_H(i, j) = m_Hv(i, j);
                }
                if (i + 1 != cur_krylov_dim)
                {
                    m_H(i, i + 1) = m_Hv(i, i + 1);
                }
            }
            m_cur_krylov_dim = cur_krylov_dim;
        }

    public:
        // action of a matrix on a vector
        template <typename vec_type, typename mat_type, typename res_type>
        typename std::enable_if<is_dense_tensor<vec_type>::value && is_linalg_object<mat_type>::value, void>::type compute_action(const vec_type &vec, res_type &r, const mat_type &mat)
        {
            CALL_AND_RETHROW(r = mat * vec);
        }

        template <typename vtype, typename vec_type, typename mat_type, typename res_type>
        typename std::enable_if<is_number<vtype>::value && is_dense_tensor<vec_type>::value && is_linalg_object<mat_type>::value, void>::type compute_action(const vec_type &vec, res_type &r, const vtype &v, const mat_type &mat)
        {
            CALL_AND_RETHROW(r = v * mat * vec);
        }

        // action of a function on a vector
        template <typename vec_type, typename res_type, typename Func, typename... Args>
        typename std::enable_if<is_dense_tensor<vec_type>::value && !is_linalg_object<Func>::value, void>::type compute_action(const vec_type &vec, res_type &r, Func &&f, Args &&...args)
        {
            CALL_AND_RETHROW(f(vec, std::forward<Args>(args)..., r))
        }
    };

} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_SPARSE_ARNOLDI_ITERATION_HPP_//
