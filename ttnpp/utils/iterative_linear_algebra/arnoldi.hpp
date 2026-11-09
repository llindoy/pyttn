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

#ifndef PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_ARNOLDI_HPP_
#define PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_ARNOLDI_HPP_

#include <atomic>
#include <cstdio>
#include <limits>
#include <utility>
#include <algorithm>

#include <common/tmp_funcs.hpp>
#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <linalg/decompositions/sparse/arnoldi_iteration.hpp>
#include <linalg/decompositions/eigensolvers/eigensolver.hpp>
#include "hermitian_krylov_eigensolver.hpp"

namespace utils
{

    // Records a local eigensolve that used every restart without converging: warns on the first, reports the total at exit.
    inline void note_arnoldi_unconverged()
    {
        struct counter
        {
            std::atomic<unsigned long long> n{0};
            ~counter()
            {
                if (n.load() > 0){std::fprintf(stderr, "pyttn arnoldi: %llu local eigensolve(s) in this run ended unconverged after every restart.\n", n.load());}
            }
        };
        static counter events;
        if (events.n.fetch_add(1, std::memory_order_relaxed) == 0)
        {
            logging::warn("arnoldi: a local eigensolve used every restart without converging and kept its lowest residual ritz vector; increase krylov_dim or restarts.  The total is reported at exit.");
        }
    }

    template <typename T, typename backend = linalg::blas_backend>
    class arnoldi;

    enum eigenvalue_target
    {
        largest_magnitude = 0,
        smallest_real = 1,
        largest_real
    };

    template <typename T, typename backend>
    class arnoldi
    {
    public:
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;
        using complex_type = std::complex<real_type>;
        using backend_type = backend;
        using size_type = typename linalg::traits<backend_type>::size_type;

    protected:
        linalg::arnoldi_iteration<value_type, backend> m_arnoldi;

        // we construct the eigenvalues of the upper hessenberg matrix obtained from arnoldi on the gpu
        linalg::eigensolver<linalg::upper_hessenberg_matrix<value_type, linalg::blas_backend>> m_eigensolver;
        // the eigensolver of an operator declared Hermitian, which diagonalises the real tridiagonal part of the Hessenberg matrix
        hermitian_krylov_eigensolver<real_type> m_hermitian_eigensolver;
        bool m_hermitian = false;
        linalg::diagonal_matrix<complex_type, linalg::blas_backend> m_vals;

        linalg::matrix<complex_type, linalg::blas_backend> m_rvecs;
        linalg::matrix<complex_type, backend> m_rvecsd;
        linalg::matrix<complex_type, linalg::blas_backend> m_lvecs;
        // batched ritz vectors (device backends): their krylov coefficients on the host, their gram matrix on both sides
        linalg::matrix<complex_type, linalg::blas_backend> m_ritz_coeff;
        linalg::matrix<complex_type, backend> m_ritz_gramd;
        linalg::matrix<complex_type, linalg::blas_backend> m_ritz_gram;

        linalg::matrix<real_type> m_residues;
        linalg::vector<bool> m_converged;
        // the lowest residual ritz vector of an unconverged restarted solve
        linalg::vector<value_type, backend> m_xbest;

        size_type m_krylov_dim;
        size_type m_dim;
        size_type m_istride;
        size_type m_max_iter;
        size_type m_niters;
        size_type m_neigs;
        real_type m_eps;
        real_type m_rel_eps;

        eigenvalue_target m_mode;

        bool m_verbose;
        bool m_invert_mode;

    public:
        arnoldi() : m_arnoldi(), m_krylov_dim(0), m_dim(0), m_istride(1), m_max_iter(10), m_niters(0), m_neigs(0), m_eps(std::numeric_limits<real_type>::epsilon() * 1e3), m_rel_eps(0.0), m_mode(eigenvalue_target::largest_magnitude), m_verbose(false), m_invert_mode(false) {}
        arnoldi(size_type krylov_dim, size_type dim, real_type eps = std::numeric_limits<real_type>::epsilon() * 1e3) : m_arnoldi(), m_krylov_dim(krylov_dim), m_dim(dim), m_istride(1), m_max_iter(10), m_niters(0), m_neigs(0), m_eps(eps), m_rel_eps(0.0), m_mode(eigenvalue_target::largest_magnitude), m_verbose(false), m_invert_mode(false) { CALL_AND_HANDLE(resize(krylov_dim, dim), "Failed to construct krylov subspace integrator."); }
        arnoldi(const arnoldi &o) = default;
        arnoldi(arnoldi &&o) = default;

        arnoldi &operator=(const arnoldi &o) = default;
        arnoldi &operator=(arnoldi &&o) = default;

        void resize(size_type krylov_dim, size_type dim)
        {
            try
            {
                m_krylov_dim = krylov_dim;
                m_dim = dim;
                CALL_AND_HANDLE(m_arnoldi.resize(krylov_dim, dim), "Failed to resize arnoldi iteration engine.");
                CALL_AND_HANDLE(m_eigensolver.resize(krylov_dim, false), "Failed to resize upper_hessenberg_eigensolver.");

                CALL_AND_HANDLE(m_vals.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");

                CALL_AND_HANDLE(m_rvecs.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_rvecsd.resize(1, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_lvecs.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize krylov integrator.");
            }
        }

        void clear()
        {
            try
            {
                m_niters = 0;
                m_krylov_dim = 0;
                m_dim = 0;
                CALL_AND_HANDLE(m_arnoldi.clear(), "Failed to resize arnoldi iteration engine.");
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to resize upper_hessenberg_eigensolver.");
                m_xbest.clear();
                m_mode = eigenvalue_target::largest_magnitude;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize krylov integrator.");
            }
        }

        // whether the operator is Hermitian, which a change to true checks again on the next decomposition
        const bool &hermitian() const { return m_hermitian; }
        void set_hermitian(bool h)
        {
            if (h && !m_hermitian){m_hermitian_eigensolver.recheck();}
            m_hermitian = h;
        }
        const real_type &hermitian_tolerance() const { return m_hermitian_eigensolver.tolerance(); }
        real_type &hermitian_tolerance() { return m_hermitian_eigensolver.tolerance(); }

        // Whether the Hessenberg matrix of the last solve is Hermitian to within the hermitian tolerance.
        bool krylov_hermitian() const { return hermitian_krylov_eigensolver<real_type>::anti_hermitian_part(m_arnoldi, m_arnoldi.current_krylov_dim()) <= hermitian_tolerance(); }

        const bool &invert_mode() const { return m_invert_mode; }
        bool &invert_mode() { return m_invert_mode; }

        const bool &verbose() const { return m_verbose; }
        bool &verbose() { return m_verbose; }

        const eigenvalue_target &mode() const { return m_mode; }
        eigenvalue_target &mode() { return m_mode; }

        const size_type &stride() const { return m_istride; }
        size_type &stride() { return m_istride; }

        const real_type &error_tolerance() const { return m_eps; }
        real_type &error_tolerance() { return m_eps; }

        const real_type &tol() const { return m_eps; }
        real_type &tol() { return m_eps; }

        const real_type &breakdown_relative_threshold() const { return m_arnoldi.relative_threshold(); }
        real_type &breakdown_relative_threshold() { return m_arnoldi.relative_threshold(); }
        const bool &deflated_restart() const { return m_arnoldi.deflated_restart(); }
        bool &deflated_restart() { return m_arnoldi.deflated_restart(); }

        const real_type &rel_tol() const { return m_rel_eps; }
        real_type &rel_tol() { return m_rel_eps; }

        const size_type &krylov_dim() const { return m_krylov_dim; }
        const size_type &dim() const { return m_dim; }

        const linalg::matrix<real_type> &residues() const { return m_residues; }
        const real_type &residue(size_t i, size_t j) const
        {
            ASSERT(i < m_residues.size(0) && j < m_niters, "Index out of bounds.");
            return m_residues(i, j);
        }
        const size_type &niter() const { return m_niters; }
        const size_type &neigs() const { return m_neigs; }
        size_type &neigs() { return m_neigs; }

        size_type &max_iter() { return m_max_iter; }
        const size_type &max_iter() const { return m_max_iter; }

        template <typename vec_type, typename... Args>
        typename std::enable_if<linalg::is_same_backend<vec_type, linalg::vector<value_type, backend_type>>::value, size_t>::type
        operator()(vec_type &x, complex_type &E, size_type order_guess, size_type &order_used, size_type &niters_used, Args &&...args)
        {
            try
            {
                size_type neigs = 1;
                size_type size = x.size();

                if (m_neigs > 0)
                {
                    neigs = std::min(neigs, m_neigs);
                }
                m_neigs = neigs;

                size_type krylov_dim = std::min(m_krylov_dim, size);
                size_type istride = std::min(m_istride, krylov_dim);

                ASSERT(neigs <= m_krylov_dim, "Cannot compute more eigenvalues than the dimension of the krylov subspace.");
                if (neigs > size)
                {
                    neigs = size;
                }

                // construct the krylov subspace and store the final matrix element required for computing error estimates and matrix exponentials
                CALL_AND_HANDLE(m_arnoldi.resize(krylov_dim, size), "Failed to resize krylov subspace.");
                CALL_AND_HANDLE(m_arnoldi.reset_zeros(), "Failed to reset arnoldi iteration.");

                // compute the arnoldi iteration.
                real_type scalefactor = 1.0;

                E = value_type(0);
                CALL_AND_HANDLE(m_residues.resize(neigs, m_max_iter), "Failed to resize residues array.");
                m_residues.fill_zeros();
                CALL_AND_HANDLE(m_converged.resize(neigs), "Failed to resize converged array.");
                m_converged.fill_value(false);

                // now compute the eigenvalues in the arnoldi subspace
                CALL_AND_HANDLE(m_vals.resize(krylov_dim), "Failed to resize the working buffer.");

                bool all_converged = true;
                size_type max_iters = 0;

                size_type iter = 0;

                size_type eigenvalue_index = 0;
                bool do_restart = true;

                size_type iend_start = std::min(std::max(order_guess, size_type(2)), krylov_dim);

                size_type last_order = iend_start;
                real_type best_res = std::numeric_limits<real_type>::max();
                complex_type Ebest(0);
                for (iter = 0; iter < m_max_iter && do_restart; ++iter)
                {
                    size_type istart = 0;
                    size_type iend = krylov_dim;
                    bool keep_running = true;

                    for (iend = iend_start; iend < krylov_dim + istride && keep_running; iend += istride)
                    {
                        if (iend > krylov_dim)
                        {
                            iend = krylov_dim;
                            keep_running = false;
                        }
                        try
                        {
                            bool ended_early = false;

                            // perform partial arnoldi step
                            CALL_AND_HANDLE(ended_early = m_arnoldi.partial_krylov_step(x, scalefactor, istart, iend, std::forward<Args>(args)...), "Failed to construct the krylov subspace using a arnoldi iteration");

                            // a one dimensional problem (a node whose bonds are all one) is solved by its first step
                            if (iend > 1 || krylov_dim == 1)
                            {
                                if (ended_early){keep_running = false;}
                                CALL_AND_HANDLE(diagonalise(), "Failed to diagonalise the upper hessenberg matrix.");
                                size_type n = get_eig_index();
                                eigenvalue_index = n;

                                m_residues(0, iter) = m_arnoldi.hk1k() * std::abs(m_rvecs(m_vals.size() - 1, n));
                                if (m_verbose){std::cerr << 0 << " " << iter << " " << iend << " " << m_residues(0, iter) << " " << (m_invert_mode ? real_type(1.0) / m_vals(n, n) : m_vals(n, n)) << std::endl;}
                                last_order = iend;
                                if (m_residues(0, iter) < m_eps || m_residues(0, iter) < m_rel_eps * std::abs((m_invert_mode ? real_type(1.0) / m_vals(n, n) : m_vals(n, n))))
                                {
                                    do_restart = false;
                                    keep_running = false;
                                    m_converged(0) = true;
                                }
                            }

                            istart = iend + 1;
                            if (istart > krylov_dim){keep_running = false;}
                        }
                        catch (const std::exception &ex)
                        {
                            logging::error(ex.what());
                            RAISE_EXCEPTION("Error when attempting to compute eigenvalues.");
                        }
                    }

                    get_vecs_and_vals(E, x, eigenvalue_index);
                    if (do_restart)
                    {
                        // each restart starts from the last ritz vector, but an unconverged solve returns the lowest residual one
                        auto xv = x.reinterpret_shape(x.size());
                        const real_type res = m_residues(0, iter);
                        if (iter + 1 == m_max_iter)
                        {
                            if (best_res < res){CALL_AND_HANDLE(xv = m_xbest, "Failed to restore the best ritz vector."); E = Ebest;}
                        }
                        else if (res < best_res)
                        {
                            if (m_xbest.size() != size){CALL_AND_HANDLE(m_xbest.resize(size), "Failed to resize the best ritz vector.");}
                            CALL_AND_HANDLE(m_xbest = xv, "Failed to record the best ritz vector.");
                            best_res = res;
                            Ebest = E;
                        }
                    }
                    if (max_iters < iter){max_iters = iter;}
                    if (do_restart && iend_start > 2){iend_start = 2;}
                }
                if (!m_converged(0)){all_converged = false;}
                m_niters = max_iters + 1;
                order_used = m_converged(0) ? last_order : krylov_dim;
                niters_used = m_niters;

                return all_converged;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("performing krylov subspace integration");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform krylov subspace integration.");
            }
        }

        template <typename vec_type, typename... Args>
        typename std::enable_if<linalg::is_same_backend<vec_type, linalg::vector<value_type, backend_type>>::value, size_t>::type
        operator()(vec_type &x, complex_type &E, Args &&...args)
        {
            size_type order_used, niters_used;
            CALL_AND_RETHROW(return this->operator()(x, E, size_type(2), order_used, niters_used, std::forward<Args>(args)...));
        }

        template <typename vals_type, typename vecs_type, typename... Args>
        typename std::enable_if<linalg::is_same_backend<vals_type, linalg::vector<value_type, linalg::blas_backend>>::value && linalg::is_same_backend<vecs_type, linalg::vector<value_type, backend_type>>::value, size_t>::type
        operator()(vecs_type &x, vals_type &E, Args &&...args)
        {
            try
            {
                size_type neigs = x.shape(0);
                size_type size = x.size() / neigs;

                if (m_neigs > 0){neigs = std::min(neigs, m_neigs);}
                m_neigs = neigs;

                size_type krylov_dim = std::min(m_krylov_dim, size);
                size_type istride = std::min(m_istride, krylov_dim);

                ASSERT(neigs <= m_krylov_dim, "Cannot compute more eigenvalues than the dimension of the krylov subspace.");
                if (neigs > size){neigs = size;}
                if (E.size(0) != neigs){E.resize(neigs);}

                // construct the krylov subspace and store the final matrix element required for computing error estimates and matrix exponentials
                CALL_AND_HANDLE(m_arnoldi.resize(krylov_dim, size), "Failed to resize krylov subspace.");
                CALL_AND_HANDLE(m_arnoldi.reset_zeros(), "Failed to reset arnoldi iteration.");

                // compute the arnoldi iteration.
                real_type scalefactor = 1.0;

                CALL_AND_HANDLE(m_residues.resize(krylov_dim, m_max_iter), "Failed to resize residues array.");
                m_residues.fill_zeros();

                // now compute the eigenvalues in the arnoldi subspace
                CALL_AND_HANDLE(m_vals.resize(krylov_dim), "Failed to resize the working buffer.");

                size_type max_iters = 0;
                size_type iter = 0;

                size_type eigenvalues_evaluated = 0;
                std::vector<size_type> eigorder(krylov_dim);
                std::vector<std::pair<complex_type, size_type>> temp(krylov_dim);
                bool do_restart = true;

                for (iter = 0; iter < m_max_iter && do_restart; ++iter)
                {
                    size_type istart = 0;
                    size_type iend = krylov_dim;
                    bool keep_running = true;
                    size_type iend_start = std::min(neigs, krylov_dim);

                    for (iend = iend_start; iend < krylov_dim + istride && keep_running; iend += istride)
                    {
                        if (iend > krylov_dim)
                        {
                            iend = krylov_dim;
                            keep_running = false;
                        }
                        try
                        {
                            bool ended_early = false;

                            // perform partial arnoldi step
                            CALL_AND_HANDLE(ended_early = m_arnoldi.partial_krylov_step(x, 0, scalefactor, istart, iend, false, std::forward<Args>(args)...), "Failed to construct the krylov subspace using a arnoldi iteration");

                            // An overflowed krylov subspace exits
                            if (m_arnoldi.overflowed()){return 0;}

                            // a one dimensional problem (a node whose bonds are all one) is solved by its first step
                            if (iend > 1 || krylov_dim == 1)
                            {
                                if (ended_early){keep_running = false;}
                                CALL_AND_HANDLE(diagonalise(), "Failed to diagonalise the upper hessenberg matrix.");
                                eigenvalues_evaluated = eigenvalue_ordering(temp, eigorder);

                                // get the last eigenvalue index
                                size_type eigindex = eigorder[eigenvalues_evaluated - 1];

                                // and compute the associated residue
                                m_residues(eigindex, iter) = m_arnoldi.hk1k() * std::abs(m_rvecs(m_vals.size() - 1, eigindex));

                                if (m_residues(eigindex, iter) < m_eps || m_residues(eigindex, iter) < m_rel_eps * std::abs((m_invert_mode ? real_type(1.0) / m_vals(eigindex, eigindex) : m_vals(eigindex, eigindex))))
                                {
                                    do_restart = false;
                                    keep_running = false;
                                }
                            }
                            // the next partial step continues from the vectors built so far
                            istart = iend + 1;
                        }
                        catch (const std::exception &ex)
                        {
                            logging::error(ex.what());
                            RAISE_EXCEPTION("Error when attempting to compute eigenvalues.");
                        }
                    }

                    {
                        const size_type nritz = std::min(eigenvalues_evaluated, neigs);
                        if constexpr (!std::is_same<backend_type, linalg::blas_backend>::value && std::is_same<value_type, complex_type>::value)
                        {
                            CALL_AND_HANDLE(get_vecs_and_vals_batched(E, x, eigorder, nritz), "Failed to compute the ritz vectors.");
                        }
                        else
                        {
                            for (size_type i = 0; i < nritz; ++i)
                            {
                                auto xeig = x[i];
                                size_type eigenvalue_index = eigorder[i];
                                get_vecs_and_vals(E[i], xeig, eigenvalue_index);
                            }
                        }
                    }
                    if (max_iters < iter){max_iters = iter;}
                }
                m_niters = max_iters + 1;
                return eigenvalues_evaluated;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("performing krylov subspace integration");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform krylov subspace integration.");
            }
        }

    protected:
        // the eigendecomposition of the current Hessenberg matrix
        void diagonalise()
        {
            if (m_hermitian){CALL_AND_RETHROW(m_hermitian_eigensolver(m_arnoldi, m_arnoldi.current_krylov_dim(), m_vals, m_rvecs, m_lvecs));}
            else
            {
                auto H = m_arnoldi.H();
                m_eigensolver(H, m_vals, m_rvecs, m_lvecs, false);
            }
        }

        size_t get_eig_index()
        {
            size_type index = 0;
            real_type m_val = -1;
            if (m_mode == eigenvalue_target::largest_magnitude)
            {
                for (size_type i = 0; i < m_vals.size(0); ++i)
                {
                    if (std::abs(m_vals(i, i)) > m_val)
                    {
                        m_val = std::abs(m_vals(i, i));
                        index = i;
                    }
                }
            }
            else if (m_mode == eigenvalue_target::smallest_real)
            {
                for (size_type i = 0; i < m_vals.size(0); ++i)
                {
                    if (std::real(m_vals(i, i)) < m_val || i == 0)
                    {
                        m_val = std::real(m_vals(i, i));
                        index = i;
                    }
                }
            }
            else if (m_mode == eigenvalue_target::largest_real)
            {
                for (size_type i = 0; i < m_vals.size(0); ++i)
                {
                    if (std::real(m_vals(i, i)) > m_val || i == 0)
                    {
                        m_val = std::real(m_vals(i, i));
                        index = i;
                    }
                }
            }
            return index;
        }

        size_type eigenvalue_ordering(std::vector<std::pair<complex_type, size_type>> &eigs, std::vector<size_type> &inds) const
        {
            //only the eigenvalues of the current subspace are ordered: eigs may hold entries of an earlier, larger subspace
            const size_type nvals = m_vals.size(0);
            const auto last = eigs.begin() + nvals;
            for (size_type i = 0; i < nvals; ++i){eigs[i] = std::make_pair(m_vals(i, i), i);}

            if (m_mode == eigenvalue_target::largest_magnitude)
            {
                std::sort(eigs.begin(), last, [](const std::pair<complex_type, size_type> &a, const std::pair<complex_type, size_type> &b){ return std::abs(a.first) > std::abs(b.first); });
            }
            else if (m_mode == eigenvalue_target::smallest_real)
            {
                std::sort(eigs.begin(), last, [](const std::pair<complex_type, size_type> &a, const std::pair<complex_type, size_type> &b){ return std::real(a.first) < std::real(b.first); });
            }
            else if (m_mode == eigenvalue_target::largest_real)
            {
                std::sort(eigs.begin(), last, [](const std::pair<complex_type, size_type> &a, const std::pair<complex_type, size_type> &b){ return std::real(a.first) > std::real(b.first); });
            }

            for (size_type i = 0; i < nvals; ++i){inds[i] = eigs[i].second;}
            return m_vals.size(0);
        }

        template <typename E_type, typename vectype>
        void get_vecs_and_vals(E_type &E, vectype &x, size_t n)
        {
            try
            {
                // sort and scale eigenvalues, keeping the real part for a real eigenvalue type
                const complex_type En = m_invert_mode ? real_type(1.0) / m_vals(n, n) : m_vals(n, n);
                if constexpr (std::is_same<E_type, complex_type>::value){E = En;}
                else{E = std::real(En);}

                // sort eigenvectors in krylov subspace
                CALL_AND_HANDLE(m_lvecs = linalg::trans(m_rvecs), "Failed to store rvecs in temporary.");
                if (n >= m_lvecs.size(0))
                {
                    RAISE_EXCEPTION_STR("Eigenvector index " + std::to_string(n) + " is out of range for " + std::to_string(m_lvecs.size(0)) + "x" + std::to_string(m_lvecs.size(1)) + " ritz vectors (rvecs " + std::to_string(m_rvecs.size(0)) + "x" + std::to_string(m_rvecs.size(1)) + ", vals " + std::to_string(m_vals.size(0)) + ").");
                }

                // and transform to original space
                auto xm = x.reinterpret_shape(1, x.size());
                auto xv = x.reinterpret_shape(x.size());
                if constexpr (std::is_same<value_type, complex_type>::value)
                {
                    CALL_AND_HANDLE(m_rvecsd.resize(1, m_lvecs.size(1)), "Failed to resize rvecs array.");
                    m_rvecsd[0] = m_lvecs[n];
                    CALL_AND_HANDLE(xm = m_rvecsd * m_arnoldi.Q(), "Failed to compute eigenvectors.");
                }
                else
                {
                    // the ritz vector of a real eigenvalue of a real operator is real up to a phase, removed at its largest element
                    size_type imax = 0;
                    for (size_type k = 1; k < m_lvecs.size(1); ++k){if (std::abs(m_lvecs(n, k)) > std::abs(m_lvecs(n, imax))){imax = k;}}
                    const complex_type phase = std::abs(m_lvecs(n, imax)) > 0 ? std::conj(m_lvecs(n, imax)) / std::abs(m_lvecs(n, imax)) : complex_type(1);
                    linalg::matrix<value_type, linalg::blas_backend> r(1, m_lvecs.size(1));
                    for (size_type k = 0; k < m_lvecs.size(1); ++k){r(0, k) = std::real(m_lvecs(n, k) * phase);}
                    linalg::matrix<value_type, backend> rd(r);
                    CALL_AND_HANDLE(xm = rd * m_arnoldi.Q(), "Failed to compute eigenvectors.");
                }
                // the norm of a real ritz vector by the product that normalises the first krylov vector, which reads x where the
                // product above wrote it on a device
                real_type norm;
                if constexpr (std::is_same<value_type, complex_type>::value){norm = std::sqrt(std::real(linalg::dot_product(linalg::conj(xv), xv)));}
                else{norm = std::sqrt(std::abs(m_arnoldi.squared_norm(xv)));}
                x /= norm;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to sort eigenvalues and eigenvectors.");
            }
        }

        // The ritz vectors of the first nritz ordered eigenvalues together, for a device: one upload of their krylov coefficients,
        // one product with the basis and one read back of their norms, where get_vecs_and_vals pays an upload and a read back each.
        template <typename vals_type, typename vecs_type>
        void get_vecs_and_vals_batched(vals_type &E, vecs_type &x, const std::vector<size_type> &eigorder, size_type nritz)
        {
            if (nritz == 0){return;}
            using dv = typename linalg::device_type<value_type, backend_type>::type;
            const auto &Q = m_arnoldi.Q();
            const size_type kd = Q.shape(0);
            const size_type n = Q.shape(1);
            ASSERT(m_rvecs.shape(0) == kd && x.shape(1) == n && nritz <= x.shape(0), "The ritz vectors and the krylov subspace have inconsistent shapes.");

            CALL_AND_HANDLE(m_lvecs = linalg::trans(m_rvecs), "Failed to store rvecs in temporary.");
            CALL_AND_HANDLE(m_ritz_coeff.resize(nritz, kd), "Failed to resize the ritz coefficient array.");
            for (size_type i = 0; i < nritz; ++i)
            {
                const size_type ei = eigorder[i];
                E[i] = m_invert_mode ? real_type(1.0) / m_vals(ei, ei) : m_vals(ei, ei);
                for (size_type j = 0; j < kd; ++j){m_ritz_coeff(i, j) = m_lvecs(ei, j);}
            }
            CALL_AND_HANDLE(m_rvecsd.resize(nritz, kd), "Failed to resize the device ritz coefficient array.");
            CALL_AND_HANDLE(m_rvecsd = m_ritz_coeff, "Failed to copy the ritz coefficients to the device.");
            CALL_AND_HANDLE(m_ritz_gramd.resize(nritz, nritz), "Failed to resize the ritz gram matrix.");

            // x (nritz x n, row major) = coeff (nritz x kd) Q (kd x n), then the squared norms of its rows on the diagonal of x x^dagger
            linalg::dispatch<backend_type>([&](auto ops)
            {
                ops.gemm(backend_type::op_n, backend_type::op_n, n, nritz, kd, dv(1), Q.read(), n, m_rvecsd.read(), kd, dv(0), x.read_write(), n);
                ops.gemm(backend_type::op_h, backend_type::op_n, nritz, nritz, n, dv(1), x.read(), n, x.read(), n, dv(0), m_ritz_gramd.write(), nritz);
            });
            CALL_AND_HANDLE(m_ritz_gram = m_ritz_gramd, "Failed to copy the norms of the ritz vectors to the host.");
            for (size_type i = 0; i < nritz; ++i)
            {
                auto xi = x[i];
                xi /= std::sqrt(std::real(m_ritz_gram(i, i)));
            }
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("krylov_dim", m_krylov_dim)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dim", m_dim)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("istride", m_istride)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxiter", m_max_iter)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eps", m_eps)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("releps", m_rel_eps)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode", m_mode)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("verbose", m_verbose)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("invert", m_invert_mode)), "Failed to serialise arnoldi eigensolver.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            size_type krylov_dim, dim;
            CALL_AND_HANDLE(ar(cereal::make_nvp("krylov_dim", krylov_dim)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dim", dim)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("istride", m_istride)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxiter", m_max_iter)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eps", m_eps)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("releps", m_rel_eps)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode", m_mode)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("verbose", m_verbose)), "Failed to serialise arnoldi eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("invert", m_invert_mode)), "Failed to serialise arnoldi eigensolver.");            
            m_neigs = 0;
            m_niters = 0;
            resize(krylov_dim, dim);
        }
#endif

    };

}

#endif // PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_ARNOLDI_HPP_
