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
#include <utility>

#include "../../linalg_forward_decl.hpp"
#include "../../algebra/algebra.hpp"
#include <common/omp.hpp>
#include <linalg/backends/dispatch.hpp>

namespace linalg
{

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
        vector<value_type, backend_type> m_hov;
        matrix<value_type> m_H;  // the upper hessenberg matrix representing the operator in the krylov subspace.  Here this is stored in column major order
                                 // this matrix is only the size of the active krylov subspace
        matrix<value_type> m_Hv; // a buffer for storing the upper hessenberg matrix representation in the krylov subspac.  This buffer allows for the maximum
                                 // krylov subspace dimension to be stored.

        real_type m_threshold;
        // a breakdown threshold relative to the largest element of the Hessenberg matrix so far, used in place of m_threshold when nonzero
        real_type m_relative_threshold = 0;
        bool m_deflated_restart = false;
        mutable vector<value_type, blas_backend> m_restart_host;
        // device restart: the trial directions after the first and after the second pass, their overlaps, their Gram matrices
        matrix<value_type, backend_type> m_restart_w1, m_restart_w2;
        vector<value_type, backend_type> m_restart_c, m_restart_g, m_restart_ones;
        vector<value_type, blas_backend> m_restart_g_host;
        real_type m_hscale;
        bool m_overflowed = false;
        bool m_action_failed = false;
        real_type m_hscale_finite = 0;
        // |v|^2 of the vector the next partial_krylov_step starts from, when the caller has already read it back (see set_first_norm2)
        value_type m_first_norm2 = value_type(0);
        bool m_has_first_norm2 = false;
        static constexpr real_type overflow_threshold() { return real_type(1e100); }

        // two quantities useful for setting the error estimate
        real_type m_beta;

        size_type m_nthreads = 1;

        static constexpr bool chunked_blas1_available()
        {
#ifdef USE_OPENMP
            return std::is_same<backend_type, blas_backend>::value;
#else
            return false;
#endif
        }
        // shorter vectors are orthogonalised faster on one thread than a parallel region costs
        static constexpr size_type chunked_min_dim = 4096;
        bool chunked() const { return chunked_blas1_available() && m_nthreads > 1 && flat_dim() >= chunked_min_dim; }
        static constexpr bool on_device() { return !std::is_same<backend_type, blas_backend>::value; }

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

        // conj(x) . y 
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

        // host pointers to the rows of the basis, only used by the chunked passes of the blas backend
        value_type *row(size_type i) { return m_Q.read_write() + i * m_Q.shape(1); }
        const value_type *row(size_type i) const { return m_Q.read() + i * m_Q.shape(1); }
        size_type flat_dim() const { return m_Q.shape(1); }

        // classical_orthogonalise_w with every pass split over chunks of the vectors: each thread forms the overlaps and squared
        // norm of its chunk, one thread sums them, and each thread updates its own chunk.
        real_type chunked_orthogonalise_w(size_type i, real_type scale)
        {
            if constexpr (chunked_blas1_available())
            {
                using std::sqrt;
                using std::abs;
                const size_type n = flat_dim();
                const size_type nt = std::min(m_nthreads, n);
                const value_type *Q = m_Q.read();
                value_type *w = m_w.read_write();
                // the overlaps (i) and the squared norm (1) of each thread's chunk, and their sums
                std::vector<value_type> partial(nt * (i + 1)), h(i + 1);
                const real_type eta = real_type(1) / sqrt(real_type(2));
                real_type before(0), norm(0);
                bool again = true;
                for (size_type j = 0; j < i; ++j){m_Hv(i - 1, j) = value_type(0);}
                auto sum_partials = [&](size_type k0, size_type k1)
                {
                    for (size_type k = k0; k < k1; ++k)
                    {
                        h[k] = value_type(0);
                        for (size_type c = 0; c < nt; ++c){h[k] += partial[c * (i + 1) + k];}
                    }
                };

                blas_backend::scoped_single_thread blas_guard;
#pragma omp parallel num_threads(static_cast<int>(nt)) default(shared)
                {
                    const size_type nteam = static_cast<size_type>(omp_get_num_threads());
                    const size_type chunk = (n + nteam - 1) / nteam;
                    const size_type c = static_cast<size_type>(omp_get_thread_num());
                    const size_type s = std::min(n, c * chunk);
                    const size_type m = std::min(n, s + chunk) - s;
                    value_type *pc = partial.data() + c * (i + 1);
                    auto chunk_norm2 = [&]() { pc[i] = (m > 0 ? backend_algebra<blas_backend>::dot(true, static_cast<blas_int_type>(m), w + s, blas_int_type(1), w + s, blas_int_type(1)) : value_type(0)); };
                    if (m > 0 && scale != real_type(1)) { backend_algebra<blas_backend>::scal(static_cast<blas_int_type>(m), value_type(scale), w + s, blas_int_type(1)); }
                    chunk_norm2();
#pragma omp barrier
#pragma omp single
                    {
                        sum_partials(i, i + 1);
                        norm = std::sqrt(std::abs(std::real(h[i])));
                    }
                    for (size_type pass = 0; pass < 2 && again; ++pass)
                    {
                        for (size_type k = 0; k < i; ++k){pc[k] = value_type(0);}
                        dispatch<blas_backend>([&](auto ops){ if (m > 0){ops.gemv(blas_backend::op_h, m, i, value_type(1), Q + s, n, w + s, 1, value_type(0), pc, 1);} });
#pragma omp barrier
#pragma omp single
                        {
                            sum_partials(0, i);
                            for (size_type j = 0; j < i; ++j){m_Hv(i - 1, j) += h[j];}
                        }
                        dispatch<blas_backend>([&](auto ops){ if (m > 0){ops.gemv(blas_backend::op_n, m, i, value_type(-1), Q + s, n, h.data(), 1, value_type(1), w + s, 1);} });
                        chunk_norm2();
#pragma omp barrier
#pragma omp single
                        {
                            before = norm;
                            sum_partials(i, i + 1);
                            norm = std::sqrt(std::abs(std::real(h[i])));
                            again = (norm < eta * before);
                        }
                    }
                }
                track_overlaps(i);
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
            if constexpr (chunked_blas1_available()) { chunked_divided_copy(flat_dim(), m_w.read(), norm, row(i)); }
        }
        // beta = ||v||, q_0 = v / beta for a dense input vector v
        template <typename vec_type>
        void chunked_set_first_row(const vec_type &vec)
        {
            if constexpr (chunked_blas1_available())
            {
                using std::sqrt;
                const value_type *v = vec.read();
                m_beta = std::sqrt(std::real(chunked_conj_dot(flat_dim(), v, v)));
                chunked_divided_copy(flat_dim(), v, m_beta, row(0));
            }
        }

    public:
        // |v|^2 of the x.size() elements of x, computed (and read back) exactly as the first Krylov vector of a device iteration
        // is normalised.  Uses the overlap scratch, so it must not be called while a subspace is being built.
        template <typename vec_type>
        value_type squared_norm(const vec_type &x)
        {
            CALL_AND_HANDLE(return device_squared_norm(x.read(), x.size()), "Failed to compute the squared norm of a vector.");
        }

        // Hand the next partial_krylov_step |v|^2 for the vector it starts from (from squared_norm), so that it need not read it back
        // again.  The value is used by that call alone and only when it builds the first vector; the caller must not change v in
        // between.  Ignored on the blas backend.
        void set_first_norm2(value_type norm2)
        {
            m_first_norm2 = norm2;
            m_has_first_norm2 = true;
        }
        void clear_first_norm2() { m_has_first_norm2 = false; }

        // number of threads used for the chunked level-1 passes over the Krylov vectors (blas backend only)
        size_type nthreads() const { return m_nthreads; }
        void set_nthreads(size_type n) { m_nthreads = (n < 1 ? 1 : n); }

        // out = Q^T y over the chunks of the basis.  Returns false, without touching either vector, when the chunked passes are not used.
        template <typename Y, typename O>
        bool chunked_combine(const Y &yv, O &outv) const
        {
            if constexpr (chunked_blas1_available())
            {
                if (!chunked()) { return false; }
                const size_type n = flat_dim();
                const size_type k = m_Q.shape(0);
                const value_type *y = yv.read();
                value_type *out = outv.write();
                for_each_chunk(n, [&](size_type, size_type s, size_type m)
                               {
                                   for (size_type j = s; j < s + m; ++j) { out[j] = value_type(0.0); }
                                   for (size_type i = 0; i < k; ++i){ backend_algebra<blas_backend>::axpy(static_cast<blas_int_type>(m), y[i], row(i) + s, blas_int_type(1), out + s, blas_int_type(1));}
                               });
                return true;
            }
            else { return false; }
        }

    public:
        arnoldi_iteration() : m_max_krylov_dim(0), m_max_dim(0), m_krylov_dim(0), m_dim(0), m_threshold(1e-14), m_hscale(0), m_beta(0) {}
        arnoldi_iteration(size_type krylov_dim, size_type max_dim)
        try : m_max_krylov_dim(0), m_max_dim(0), m_threshold(1e-14), m_hscale(0), m_beta(0){resize(krylov_dim, max_dim);}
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
                if (krylov_dim > m_max_krylov_dim){m_max_krylov_dim = krylov_dim;}
                if (dim > m_max_dim){m_max_dim = dim;}

                m_krylov_dim = krylov_dim;
                m_dim = dim;

                CALL_AND_HANDLE(m_Q.resize(krylov_dim + 1, dim), "Failed to resize the arnoldi vectors.");
                CALL_AND_HANDLE(m_w.resize(dim), "Failed to resize the temporary arnoldi vector.");
                CALL_AND_HANDLE(m_hov.resize(2 * krylov_dim + 1), "Failed to resize the arnoldi overlap vector.");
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
                CALL_AND_HANDLE(m_hov.reallocate(2 * krylov_dim + 1), "Failed to reallocate the arnoldi overlap vector.");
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
                CALL_AND_HANDLE(m_hov.deallocate(), "Failed to deallocate the arnoldi overlap vector.");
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

        //make it so that krylov basis and eigenvalues are not transferred between host and device
        void mark_buffers_scratch() const
        {
            m_Q.set_scratch();
            m_w.set_scratch();
        }

        void reset_zeros()
        {
            mark_buffers_scratch();
            m_H.fill_zeros();
            m_Hv.fill_zeros();
            m_beta = 0.0;
            m_hscale = 0.0;
            m_overflowed = false;
            m_action_failed = false;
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
            // a squared norm handed over by set_first_norm2 is used by this call only, and only if it builds the first vector
            const bool have_first_norm2 = std::exchange(m_has_first_norm2, false) && istart == 0;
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
                        if (use_chunked){chunked_set_first_row(vec);}
                        else if constexpr (on_device()){CALL_AND_HANDLE(device_set_first_row(vec.read(), have_first_norm2 ? &m_first_norm2 : nullptr), "Failed to normalise the first krylov vector.");}
                        else
                        {
                            auto q0 = m_Q[0];
                            q0 = vec.reinterpret_shape(q0.size());
                            real_type fnorm = std::sqrt(std::real(dot_product(conj(q0), q0)));
                            m_beta = fnorm;
                            q0 = q0 / fnorm;
                        }
                    }
                    else
                    {
                        auto qp = m_Q[i - 1]; // get the previous vector

                        auto rqp = qp.reinterpret_shape(vec.shape()); // get this object shaped correctly for apply the operator defined by args

                        // now apply the operator defined by args that is potentially scaled
                        CALL_AND_HANDLE(checked_action(rqp, wp, std::forward<Args>(args)...), "Failed to compute the partial krylov subspace.  Failed to evaluate action on vector.");
                        real_type norm;
                        CALL_AND_HANDLE(norm = orthogonalise_w(i, scale, use_chunked, []() {}, false), "Failed to compute the partial krylov subspace.  Failed to orthogonalise the new vector against the krylov subspace.");
                        if (!std::isfinite(norm) || norm > overflow_threshold())
                        {
                            m_overflowed = true;
                        }
                        else if (norm > m_hscale_finite) { m_hscale_finite = norm; }
                        if (m_overflowed)
                        {
                            // exit if we hit an overflow - any additional work would be pointless
                            cur_krylov_dim = (i > 1) ? (i - 1) : 1;
                            CALL_AND_HANDLE(finalise_krylov_rep(cur_krylov_dim), "Failed to finalise krylov representation after overflow abort.");
                            return true;
                        }
                        cur_krylov_dim = i;
                        m_Hv(i - 1, i) = norm;
                        if (norm < breakdown_threshold())
                        {
                            // if we have hit breakdwon we will restart from a new search direction
                            bool restarted = false;
                            if (m_deflated_restart && i < iend && !below_breakdown_floor())
                            {
                                m_Hv(i - 1, i) = value_type(0);
                                CALL_AND_HANDLE(restarted = restart_from_fresh_direction(i, use_chunked), "Failed to restart the krylov iteration after a breakdown.");
                                if (!restarted){m_Hv(i - 1, i) = norm;}
                            }
                            iteration_completed_early = !restarted;
                        }
                        else if (use_chunked){chunked_set_row_from_w(i, norm);}
                        else{set_row_from_w(i, norm);}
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
        template <typename... Args>
        void checked_action(Args &&...args)
        {
            try{compute_action(std::forward<Args>(args)...);}
            catch (...)
            {
                m_action_failed = true;
                throw;
            }
        }

        // orthogonalise a vector w.r.t. all others
        template <typename Deflate>
        real_type orthogonalise_w(size_type i, real_type scale, bool use_chunked, Deflate &&deflate, bool deflation)
        {
            using std::sqrt;
            using std::abs;
            real_type norm;
            if constexpr (on_device())
            {
                if (!deflation){CALL_AND_RETHROW(return device_orthogonalise_w(i, true, scale));}
            }
            if (use_chunked && !deflation){norm = chunked_orthogonalise_w(i, scale);}
            else
            {
                if (scale != real_type(1)){m_w *= scale;}
                if (deflation){CALL_AND_HANDLE(deflate(), "Deflation step failed.");}
                // now we orthogonalise this vector against the current krylov subspace
                CALL_AND_HANDLE(norm = classical_orthogonalise_w(i), "Failed to compute the partial krylov subspace.  Failed to orthogonalise the new vector.");
            }
            return norm;
        }


        // Classical Gram-Schmidt against the first i basis vectors, with a second pass when the first removed most of the vector.
        // The overlaps are accumulated into row i - 1 of the Hessenberg matrix unless update_hessenberg is false.
        real_type classical_orthogonalise_w(size_type i, bool update_hessenberg = true)
        {
            if constexpr (!std::is_same<backend_type, blas_backend>::value){CALL_AND_RETHROW(return device_orthogonalise_w(i, update_hessenberg));}
            using std::sqrt;
            using std::abs;
            using dv = typename linalg::device_type<value_type, backend_type>::type;
            const size_type n = flat_dim();
            auto real_part = [](const dv &z) -> real_type
            {
                if constexpr (std::is_arithmetic<dv>::value){return real_type(z);}
                else{return real_type(z.real());}
            };
            auto wnorm = [&]() -> real_type { return sqrt(abs(real_part(dispatch<backend_type>([&](auto ops){ return ops.dot(true, n, m_w.read(), 1, m_w.read(), 1); })))); };

            real_type norm = wnorm();
            if (i == 0){return norm;}
            for (size_type j = 0; update_hessenberg && j < i; ++j){m_Hv(i - 1, j) = value_type(0);}
            const real_type eta = real_type(1) / sqrt(real_type(2));
            for (size_type pass = 0; pass < 2; ++pass)
            {
                const real_type before = norm;
                dispatch<backend_type>([&](auto ops)
                {
                    ops.gemv(backend_type::op_h, n, i, dv(1), m_Q.read(), n, m_w.read(), 1, dv(0), m_hov.read_write(), 1);
                    ops.gemv(backend_type::op_n, n, i, dv(-1), m_Q.read(), n, m_hov.read(), 1, dv(1), m_w.read_write(), 1);
                });
                if (update_hessenberg)
                {
                    const value_type *h = reinterpret_cast<const value_type *>(m_hov.read());
                    for (size_type j = 0; j < i; ++j){m_Hv(i - 1, j) += h[j];}
                }
                norm = wnorm();
                if (!(norm < eta * before)){break;}
            }
            if (update_hessenberg){track_overlaps(i);}
            return norm;
        }

        // the scale of the overlaps in row i - 1 of the Hessenberg matrix, and whether any overflowed
        void track_overlaps(size_type i)
        {
            for (size_type j = 0; j < i; ++j)
            {
                const real_type hij = std::abs(m_Hv(i - 1, j));
                if (!std::isfinite(hij) || hij > overflow_threshold()){m_overflowed = true;}
                else if (hij > m_hscale_finite) { m_hscale_finite = hij; }
                if (hij > m_hscale) { m_hscale = hij; }
            }
        }

        // The overlaps and norms written to m_hov, read on the host side of its mirrored buffer
        const value_type *host_hov() const { return reinterpret_cast<const value_type *>(m_hov.storage_buffer().read(compute_side::host)); }

        // The passes for a device, where every scalar read back is a stream synchronisation.  A device always makes both passes (w
        // enters scaled by scale), writes their overlaps and the squared norm of w after them to m_hov = [c_1, c_2, |w|^2] and
        // reads them back once.
        real_type device_orthogonalise_w(size_type i, bool update_hessenberg, real_type scale = real_type(1))
        {
            using std::sqrt;
            using std::abs;
            using dv = typename linalg::device_type<value_type, backend_type>::type;
            const size_type n = flat_dim();
            dispatch<backend_type>([&](auto ops)
            {
                dv *h = m_hov.write();
                if (i == 0){if (scale != real_type(1)){ops.scal(n, dv(scale), m_w.read_write(), 1);}}
                else
                {
                    ops.gemv(backend_type::op_h, n, i, dv(scale), m_Q.read(), n, m_w.read(), 1, dv(0), h, 1);
                    ops.gemv(backend_type::op_n, n, i, dv(-1), m_Q.read(), n, h, 1, dv(scale), m_w.read_write(), 1);
                    ops.gemv(backend_type::op_h, n, i, dv(1), m_Q.read(), n, m_w.read(), 1, dv(0), h + i, 1);
                    ops.gemv(backend_type::op_n, n, i, dv(-1), m_Q.read(), n, h + i, 1, dv(1), m_w.read_write(), 1);
                }
                ops.gemv(backend_type::op_h, n, 1, dv(1), m_w.read(), n, m_w.read(), 1, dv(0), h + 2 * i, 1);
            });
            const value_type *h;
            CALL_AND_HANDLE(h = host_hov(), "Failed to copy the arnoldi overlaps to the host.");
            if (update_hessenberg)
            {
                for (size_type j = 0; j < i; ++j){m_Hv(i - 1, j) = h[j] + h[i + j];}
                track_overlaps(i);
            }
            return sqrt(abs(std::real(h[2 * i])));
        }

        // |v|^2 for the n elements at v, by the same product device_set_first_row normalises with, in one read back
        template <typename P>
        value_type device_squared_norm(P v, size_type n)
        {
            using dv = typename linalg::device_type<value_type, backend_type>::type;
            dispatch<backend_type>([&](auto ops){ ops.gemv(backend_type::op_h, n, 1, dv(1), v, n, v, 1, dv(0), m_hov.write(), 1); });
            return host_hov()[0];
        }

        // beta = |v| and q_0 = v / beta for a device, with one read back, or none when |v|^2 was read back already
        template <typename P>
        void device_set_first_row(P v, const value_type *known_norm2 = nullptr)
        {
            using std::sqrt;
            using std::abs;
            using dv = typename linalg::device_type<value_type, backend_type>::type;
            const size_type n = flat_dim();
            const value_type norm2 = (known_norm2 != nullptr) ? *known_norm2 : device_squared_norm(v, n);
            m_beta = sqrt(abs(std::real(norm2)));
            dispatch<backend_type>([&](auto ops){ ops.vector_scalar_product(n, dv(real_type(1) / m_beta), v, 1, m_Q.read_write(), 1); });
        }

        // q_i = w / norm, in one kernel on a device
        void set_row_from_w(size_type i, real_type norm)
        {
            if constexpr (on_device())
            {
                using dv = typename linalg::device_type<value_type, backend_type>::type;
                const size_type n = flat_dim();
                dispatch<backend_type>([&](auto ops){ ops.vector_scalar_product(n, dv(real_type(1) / norm), m_w.read(), 1, m_Q.read_write() + i * n, 1); });
            }
            else
            {
                auto qi = m_Q[i];
                qi = m_w / norm;
            }
        }

        // The restart for a device.  The unit vectors are tried a batch at a time: every trial of a batch goes through both passes of
        // the orthogonalisation against the basis, one read back brings the norms of all of them after each pass, and the first
        // acceptable trial is taken, in the state (one pass or two) and at the index the one by one search would have stopped at.
        bool device_restart_from_fresh_direction(size_type i)
        {
            using std::sqrt;
            using std::abs;
            using dv = typename linalg::device_type<value_type, backend_type>::type;
            const size_type n = flat_dim();
            const real_type accept = real_type(0.5) / sqrt(real_type(n));
            const real_type eta = real_type(1) / sqrt(real_type(2));
            // a batch holds one trial more than the basis has vectors, within a fixed amount of scratch
            const size_type batch = std::min(i + 1, std::max(size_type(1), size_type(65536) / n));
            if (m_restart_ones.size() < batch)
            {
                CALL_AND_HANDLE(m_restart_ones.resize(batch), "Failed to resize the krylov restart scratch.");
                CALL_AND_HANDLE(m_restart_ones.fill_ones(), "Failed to fill the krylov restart scratch.");
            }
            auto qi = m_Q[i];
            for (size_type k0 = 0; k0 < n; k0 += batch)
            {
                const size_type m = std::min(batch, n - k0);
                CALL_AND_HANDLE(m_restart_w1.resize(m, n), "Failed to resize the krylov restart scratch.");
                CALL_AND_HANDLE(m_restart_w2.resize(m, n), "Failed to resize the krylov restart scratch.");
                CALL_AND_HANDLE(m_restart_c.resize(i * m), "Failed to resize the krylov restart scratch.");
                CALL_AND_HANDLE(m_restart_g.resize(2 * m * m), "Failed to resize the krylov restart scratch.");
                m_restart_w1.set_scratch();
                m_restart_w2.set_scratch();
                m_restart_c.set_scratch();
                m_restart_g.set_scratch();
                // row t of w1 is the unit vector k0 + t
                CALL_AND_HANDLE(m_restart_w1.fill_zeros(), "Failed to zero the krylov restart directions.");
                dispatch<backend_type>([&](auto ops)
                {
                    ops.axpy(m, dv(1), m_restart_ones.read(), 1, m_restart_w1.read_write() + k0, n + 1);
                    // first pass, and the squared norms it leaves on the diagonal of the Gram matrix
                    ops.gemm(backend_type::op_h, backend_type::op_n, i, m, n, dv(1), m_Q.read(), n, m_restart_w1.read(), n, dv(0), m_restart_c.write(), i);
                    ops.gemm(backend_type::op_n, backend_type::op_n, n, m, i, dv(-1), m_Q.read(), n, m_restart_c.read(), i, dv(1), m_restart_w1.read_write(), n);
                    ops.gemm(backend_type::op_h, backend_type::op_n, m, m, n, dv(1), m_restart_w1.read(), n, m_restart_w1.read(), n, dv(0), m_restart_g.read_write(), m);
                });
                // second pass
                CALL_AND_HANDLE(m_restart_w2 = m_restart_w1, "Failed to copy the krylov restart directions.");
                dispatch<backend_type>([&](auto ops)
                {
                    ops.gemm(backend_type::op_h, backend_type::op_n, i, m, n, dv(1), m_Q.read(), n, m_restart_w2.read(), n, dv(0), m_restart_c.write(), i);
                    ops.gemm(backend_type::op_n, backend_type::op_n, n, m, i, dv(-1), m_Q.read(), n, m_restart_c.read(), i, dv(1), m_restart_w2.read_write(), n);
                    ops.gemm(backend_type::op_h, backend_type::op_n, m, m, n, dv(1), m_restart_w2.read(), n, m_restart_w2.read(), n, dv(0), m_restart_g.read_write() + m * m, m);
                });
                CALL_AND_HANDLE(m_restart_g_host = m_restart_g, "Failed to copy the norms of the krylov restart directions to the host.");

                for (size_type t = 0; t < m; ++t)
                {
                    // a unit vector enters with norm one, so the second pass is taken when the first leaves less than eta
                    const real_type first = sqrt(abs(std::real(m_restart_g_host[t * m + t])));
                    const bool second = (first < eta);
                    const real_type norm = second ? sqrt(abs(std::real(m_restart_g_host[m * m + t * m + t]))) : first;
                    if (std::isfinite(norm) && norm > accept)
                    {
                        if (second){qi = m_restart_w2[t] / norm;}
                        else{qi = m_restart_w1[t] / norm;}
                        return true;
                    }
                }
            }
            return false;
        }

        //Continue an Arnoldi iteration in the event we hit breakdown 
        bool restart_from_fresh_direction(size_type i, bool use_chunked)
        {
            using std::sqrt;
            const size_type n = flat_dim();
            if (i == 0 || i >= n){return false;}
            if constexpr (!std::is_same<backend_type, blas_backend>::value){CALL_AND_RETHROW(return device_restart_from_fresh_direction(i));}
            if (m_restart_host.size() != n){CALL_AND_HANDLE(m_restart_host.resize(n), "Failed to resize the krylov restart staging buffer.");}
            CALL_AND_HANDLE(m_restart_host.fill_zeros(), "Failed to zero the krylov restart staging buffer.");
            const real_type accept = real_type(0.5) / sqrt(real_type(n));
            auto qi = m_Q[i];
            for (size_type k = 0; k < n; ++k)
            {
                m_restart_host[k] = value_type(1);
                CALL_AND_HANDLE(m_w = m_restart_host, "Failed to stage the krylov restart direction.");
                m_restart_host[k] = value_type(0);
                // the trial direction is no Krylov vector: orthogonalise it against the basis, leaving the Hessenberg matrix alone
                real_type norm;
                CALL_AND_HANDLE(norm = classical_orthogonalise_w(i, false), "Failed to orthogonalise the krylov restart direction.");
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
            m_has_first_norm2 = false;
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
                        if constexpr (on_device()){CALL_AND_HANDLE(device_set_first_row(vec[vindex].read()), "Failed to normalise the first krylov vector.");}
                        else
                        {
                            q0 = vec[vindex].reinterpret_shape(q0.size());
                            real_type fnorm = std::sqrt(std::real(dot_product(conj(q0), q0)));
                            m_beta = fnorm;
                            q0 = q0 / fnorm;
                        }

                        if (deflation){CALL_AND_HANDLE(deflation_step(q0, vec, vindex), "Deflation step failed.");}
                    }
                    else
                    {
                        auto qp = m_Q[i - 1]; // get the previous vector

                        auto rqp = qp.reinterpret_shape(vec.shape(1)); // get this object shaped correctly for apply the operator defined by args

                        // now apply the operator defined by args that is potentially scaled
                        CALL_AND_HANDLE(checked_action(rqp, wp, std::forward<Args>(args)...), "Failed to compute the partial krylov subspace.  Failed to evaluate action on vector.");
                        real_type norm;
                        CALL_AND_HANDLE(norm = orthogonalise_w(i, scale, use_chunked, [&]() { deflation_step(m_w, vec, vindex); }, deflation), "Failed to compute the partial krylov subspace.  Failed to orthogonalise the new vector against the krylov subspace.");
                        if (!std::isfinite(norm) || norm > overflow_threshold())
                        {
                            m_overflowed = true;
                        }
                        else if (norm > m_hscale_finite) { m_hscale_finite = norm; }
                        if (m_overflowed)
                        {
                            // exit on overflow
                            cur_krylov_dim = (i > 1) ? (i - 1) : 1;
                            CALL_AND_HANDLE(finalise_krylov_rep(cur_krylov_dim), "Failed to finalise krylov representation after overflow abort.");
                            return true;
                        }
                        cur_krylov_dim = i;
                        m_Hv(i - 1, i) = norm;
                        if (norm < breakdown_threshold())
                        {
                            // handle breakdown conditions
                            bool restarted = false;
                            if (m_deflated_restart && !deflation && i < iend && !below_breakdown_floor())
                            {
                                m_Hv(i - 1, i) = value_type(0);
                                CALL_AND_HANDLE(restarted = restart_from_fresh_direction(i, use_chunked), "Failed to restart the krylov iteration after a breakdown.");
                                if (!restarted){m_Hv(i - 1, i) = norm;}
                            }
                            iteration_completed_early = !restarted;
                        }
                        else if (use_chunked){chunked_set_row_from_w(i, norm);}
                        else{set_row_from_w(i, norm);}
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
        // element (i, j), i <= j + 1, of the Hessenberg matrix of the vectors built so far
        const value_type &h(size_type i, size_type j) const { return m_Hv(j, i); }
        real_type hk1k() const { return std::real(m_Hv(m_cur_krylov_dim - 1, m_cur_krylov_dim)); }
        // The breakdown criterion: absolute (for operators of order one or larger, relative to the largest overlap) unless a relative
        // threshold is set, which scales with the operator however small it is.  The smallest normal number keeps a zero operator a
        // breakdown.
        real_type breakdown_threshold() const
        {
            if (m_relative_threshold > real_type(0)){return std::max(m_relative_threshold * m_hscale_finite, std::numeric_limits<real_type>::min());}
            return m_threshold * (m_hscale > real_type(1) ? m_hscale : real_type(1));
        }
        // Every element of the Hessenberg matrix so far is below the breakdown threshold, which for a relative threshold means that
        // the operator is zero.  A fresh direction has no invariant subspace to find then: it breaks down at once too.
        bool below_breakdown_floor() const { return m_hscale_finite < breakdown_threshold(); }

        real_type &threshold() { return m_threshold; }
        const real_type &threshold() const { return m_threshold; }
        real_type &relative_threshold() { return m_relative_threshold; }
        const real_type &relative_threshold() const { return m_relative_threshold; }
        bool &deflated_restart() { return m_deflated_restart; }
        const bool &deflated_restart() const { return m_deflated_restart; }
        const real_type &hscale() const { return m_hscale; }
        bool overflowed() const { return m_overflowed; }

        // Whether the operator action raised while the subspace was built.  That is an error of the operator application and not
        // a breakdown of the iteration: a caller with a fallback for a numerically failed subspace has to propagate it.
        bool action_failed() const { return m_action_failed; }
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
            CALL_AND_HANDLE(m_Q.resize(m_krylov_dim + 1, maxsize), "Failed to compute the krylov subspace.  Failed to resize the arnoldi vectors.");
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
                for (size_type j = 0; j <= i; ++j){m_H(i, j) = m_Hv(i, j);}
                if (i + 1 != cur_krylov_dim){m_H(i, i + 1) = m_Hv(i, i + 1);}
            }
            m_cur_krylov_dim = cur_krylov_dim;
        }

    public:
        // action of a matrix on a vector
        template <typename vec_type, typename mat_type, typename res_type>
        typename std::enable_if<is_dense_tensor<vec_type>::value && is_linalg_object<mat_type>::value, void>::type compute_action(const vec_type &vec, res_type &r, const mat_type &mat){CALL_AND_RETHROW(r = mat * vec);}

        template <typename vtype, typename vec_type, typename mat_type, typename res_type>
        typename std::enable_if<is_number<vtype>::value && is_dense_tensor<vec_type>::value && is_linalg_object<mat_type>::value, void>::type compute_action(const vec_type &vec, res_type &r, const vtype &v, const mat_type &mat){CALL_AND_RETHROW(r = v * mat * vec);}

        // action of a function on a vector
        template <typename vec_type, typename res_type, typename Func, typename... Args>
        typename std::enable_if<is_dense_tensor<vec_type>::value && !is_linalg_object<Func>::value, void>::type compute_action(const vec_type &vec, res_type &r, Func &&f, Args &&...args){CALL_AND_RETHROW(f(vec, std::forward<Args>(args)..., r))}
    };

} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_SPARSE_ARNOLDI_ITERATION_HPP_//
