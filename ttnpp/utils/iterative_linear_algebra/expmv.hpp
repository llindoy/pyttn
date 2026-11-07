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

#ifndef PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_EXPMV_HPP_
#define PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_EXPMV_HPP_

#include <atomic>
#include <cstdio>
#include <limits>
#include <utility>
#include <algorithm>

#include <common/exception_handling.hpp>
#include <ttns_lib/ttn/ttn_nodes/capacity_policy.hpp>
#include <common/tmp_funcs.hpp>
#include <linalg/linalg.hpp>
#include <linalg/decompositions/sparse/arnoldi_iteration.hpp>
#include <linalg/decompositions/eigensolvers/eigensolver.hpp>
#include <linalg/decompositions/matrix_functions/matrix_exponential_pade.hpp>
#include "hermitian_krylov_eigensolver.hpp"

namespace utils
{

    // Records a sub-step sized from the operator norm because its error estimate never passed: warns on the first, reports the total at exit.
    inline void note_expmv_give_up()
    {
        struct counter
        {
            std::atomic<unsigned long long> n{0};
            ~counter()
            {
                if (n.load() > 0){std::fprintf(stderr, "pyttn expmv: %llu sub-step(s) in this run were sized from the operator norm because the error estimate never passed.\n", n.load());}
            }
        };
        static counter events;
        if (events.n.fetch_add(1, std::memory_order_relaxed) == 0)
        {
            logging::warn("expmv: the error estimate stayed above its round-off floor at every step size; taking a sub-step sized from the operator norm instead. The total is reported at exit.");
        }
    }

    enum class propagator_method
    {
        eigen_full,
        pade
    };

    template <typename T, typename backend = linalg::blas_backend, propagator_method method = propagator_method::eigen_full>
    class expmv_base;

    template <typename T, typename backend, propagator_method method>
    class expmv_base<std::complex<T>, backend, method>
    {
    public:
        using value_type = std::complex<T>;
        using real_type = T;
        using backend_type = backend;
        using size_type = typename linalg::traits<backend_type>::size_type;

    protected:
        linalg::arnoldi_iteration<value_type, backend> m_arnoldi;

        // we construct the eigenvalues of the upper hessenberg matrix obtained from arnoldi on the gpu
        linalg::eigensolver<linalg::upper_hessenberg_matrix<value_type, linalg::blas_backend>> m_eigensolver;
        // the eigensolver of an operator declared Hermitian, which diagonalises the real tridiagonal part of the Hessenberg matrix
        hermitian_krylov_eigensolver<real_type> m_hermitian_eigensolver;
        bool m_hermitian = false;
        linalg::diagonal_matrix<value_type, linalg::blas_backend> m_vals;
        linalg::diagonal_matrix<value_type, linalg::blas_backend> m_expmat;

        //pade arguments
        linalg::matrix<value_type, linalg::blas_backend> m_Hdense;
        linalg::pade_matrix_exponential<value_type, linalg::blas_backend> m_pade;

        std::vector<std::pair<value_type, size_type>> m_sorted_vals;
        std::vector<std::pair<value_type, size_type>> m_sorted_vals2;
        // the orders the last order search built
        std::vector<size_type> m_orders_tried;

        linalg::vector<value_type, linalg::blas_backend> m_e1;
        linalg::matrix<value_type, linalg::blas_backend> m_rvecs;
        linalg::matrix<value_type, linalg::blas_backend> m_rvecsd;
        linalg::matrix<value_type, linalg::blas_backend> m_lvecs;
        linalg::diagonal_matrix<value_type, linalg::blas_backend> m_vals_cache;
        linalg::matrix<value_type, linalg::blas_backend> m_rvecs_cache;
        linalg::matrix<value_type, linalg::blas_backend> m_lvecs_cache;
        linalg::vector<value_type, backend> m_vkry;
        linalg::vector<value_type, backend> m_vkry_prev;
        linalg::vector<value_type, backend> m_tempr;

        linalg::vector<value_type, linalg::blas_backend> m_temp1;
        linalg::vector<value_type, linalg::blas_backend> m_temp2;

        size_type m_krylov_dim;
        size_type m_dim;
        size_type m_cur_order;
        size_type m_istride;
        real_type m_eps;
        real_type m_gamma;
        real_type m_delta;

    public:
        expmv_base() : m_arnoldi(), m_krylov_dim(16), m_dim(0), m_cur_order(0), m_istride(1), m_eps(std::numeric_limits<real_type>::epsilon() * 1e3), m_gamma(0.9), m_delta(0.9) {}
        expmv_base(size_type krylov_dim, size_type dim, real_type eps = std::numeric_limits<real_type>::epsilon() * 1e3) : m_arnoldi(), m_krylov_dim(krylov_dim), m_dim(dim), m_cur_order(0), m_istride(1), m_eps(eps), m_gamma(0.9), m_delta(0.9) { CALL_AND_HANDLE(resize(krylov_dim, dim), "Failed to construct krylov subspace integrator."); }
        expmv_base(const expmv_base &o) = default;
        expmv_base(expmv_base &&o) = default;

        expmv_base &operator=(const expmv_base &o) = default;
        expmv_base &operator=(expmv_base &&o) = default;

        void resize(size_type krylov_dim, size_type dim)
        {
            try
            {
                m_krylov_dim = krylov_dim;
                m_dim = dim;
                CALL_AND_HANDLE(m_arnoldi.resize(krylov_dim, dim), "Failed to resize arnoldi iteration engine.");
                CALL_AND_HANDLE(m_eigensolver.resize(krylov_dim, false), "Failed to resize upper_hessenberg_eigensolver.");
                CALL_AND_HANDLE(m_e1.resize(krylov_dim), "Failed to resize the e1 vector.");

                CALL_AND_HANDLE(m_vals.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_expmat.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_sorted_vals.resize(krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_sorted_vals2.resize(krylov_dim), "Failed to resize the temp1 vector.");

                CALL_AND_HANDLE(m_rvecs.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_rvecsd.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_lvecs.resize(krylov_dim, krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_temp1.resize(krylov_dim), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_temp2.resize(krylov_dim), "Failed to resize the temp2 vector.");
                CALL_AND_HANDLE(m_tempr.resize(dim), "Failed to resize the temp2 vector.");
                m_e1.fill_zeros();
                m_e1(0) = 1;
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
                m_krylov_dim = 0;
                m_dim = 0;
                CALL_AND_HANDLE(m_arnoldi.clear(), "Failed to resize arnoldi iteration engine.");
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to resize upper_hessenberg_eigensolver.");
                CALL_AND_HANDLE(m_e1.clear(), "Failed to resize the e1 vector.");
                CALL_AND_HANDLE(m_temp1.clear(), "Failed to resize the temp1 vector.");
                CALL_AND_HANDLE(m_temp2.clear(), "Failed to resize the temp2 vector.");
                CALL_AND_HANDLE(m_tempr.clear(), "Failed to resize the temp2 vector.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize krylov integrator.");
            }
        }

        const size_type &stride() const { return m_istride; }
        size_type &stride() { return m_istride; }

        const real_type &error_tolerance() const { return m_eps; }
        real_type &error_tolerance() { return m_eps; }

        const size_type &krylov_dim() const { return m_krylov_dim; }
        const size_type &dim() const { return m_dim; }

        // accessors for the safety parameters
        const real_type &gamma() const { return m_gamma; }
        real_type &gamma() { return m_gamma; }
        const real_type &delta() const { return m_delta; }
        real_type &delta() { return m_delta; }

        const size_type &current_order() const { return m_cur_order; }

        // whether the operator is Hermitian, which a change to true checks again on the next decomposition
        const bool &hermitian() const { return m_hermitian; }
        void set_hermitian(bool h)
        {
            if (h && !m_hermitian){m_hermitian_eigensolver.recheck();}
            m_hermitian = h;
        }
        const real_type &hermitian_tolerance() const { return m_hermitian_eigensolver.tolerance(); }
        real_type &hermitian_tolerance() { return m_hermitian_eigensolver.tolerance(); }

        // threads for the chunked level-1 passes over the Krylov vectors (see arnoldi_iteration; blas backend only)
        size_type nthreads() const { return m_arnoldi.nthreads(); }
        void set_nthreads(size_type n) { m_arnoldi.set_nthreads(n); }

    protected:
        // the eigendecomposition of the current Hessenberg matrix
        void diagonalise()
        {
            if (m_hermitian){CALL_AND_RETHROW(m_hermitian_eigensolver(m_arnoldi, m_arnoldi.current_krylov_dim(), m_vals, m_rvecs, m_lvecs));}
            else
            {
                auto H = m_arnoldi.H();
                m_eigensolver(H, m_vals, m_rvecs, m_lvecs, true);
            }
        }

        void sort_vecs_and_vals(linalg::diagonal_matrix<value_type, backend_type> &vals, linalg::matrix<value_type, backend_type> &vecs, real_type scalefactor)
        {
            try
            {
                // sort and scale eigenvalues
                CALL_AND_HANDLE(m_vals.resize(m_sorted_vals2.size()), "Failed to resize vals array.");
                for (size_type i = 0; i < m_sorted_vals2.size(); ++i){m_vals[i] = std::get<0>(m_sorted_vals2[i]);}
                CALL_AND_HANDLE(vals = m_vals / scalefactor, "Failed to copy the eigenvalues.");

                // sort eigenvectors in krylov subspace
                CALL_AND_HANDLE(m_lvecs = linalg::trans(m_rvecs), "Failed to store rvecs in temporary.");
                for (size_type i = 0; i < m_sorted_vals2.size(); ++i){m_rvecs[i] = m_lvecs[std::get<1>(m_sorted_vals2[i])];}
                CALL_AND_HANDLE(m_rvecsd = m_rvecs, "Failed to copy rvecs to device.");

                // and transform to original space
                CALL_AND_HANDLE(vecs = m_rvecsd * m_arnoldi.Q(), "Failed to compute eigenvectors.");
                for (size_type i = 0; i < vecs.size(0); ++i)
                {
                    real_type norm = std::sqrt(std::real(linalg::dot_product(linalg::conj(vecs[i]), vecs[i])));
                    vecs[i] /= norm;
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to sort eigenvalues and eigenvectors.");
            }
        }

    protected:
        template <typename vec_type, typename... Args>
        void determine_order(vec_type &x, real_type dt, value_type coeff, real_type scale_factor, bool &nan_encountered, real_type &err_res, size_type order_guess, Args &&...args)
        {
            try
            {
                // now we determine the initial
                size_type size = x.size();
                size_type krylov_dim = std::min(m_krylov_dim, size);
                size_type istride = std::min(m_istride, krylov_dim);
                size_type order_start = std::min(std::max(order_guess, size_type(2)), krylov_dim);
                real_type emin = -1e10;
                size_t imin = 0;

                CALL_AND_HANDLE(m_arnoldi.reset_zeros(), "Failed to reset arnoldi iteration.");
                size_type istart = 0;
                nan_encountered = false;
                size_type iend;
                bool keep_running = true;

                if constexpr (method == propagator_method::pade)
                {
                    // Fully eigenvector-free order search
                    for (iend = order_start; iend < m_krylov_dim + istride && keep_running; iend += istride)
                    {
                        if (iend > krylov_dim)
                        {
                            iend = krylov_dim;
                            keep_running = false;
                        }
                        try
                        {
                            bool ended_early = false;
                            CALL_AND_HANDLE(ended_early = m_arnoldi.partial_krylov_step(x, scale_factor, istart, iend, std::forward<Args>(args)...), "Failed to construct the krylov subspace using a arnoldi iteration");
                            if (ended_early)
                            {
                                m_cur_order = m_arnoldi.current_krylov_dim();
                                err_res = 0;
                                if (iend == order_start && order_start > 2){m_cur_order = refine_order_downward_pade(dt, m_cur_order, istride, err_res);}
                                return;
                            }
                            using std::abs;
                            real_type hk1k = abs(m_arnoldi.hk1k());
                            real_type hscale = m_arnoldi.hscale() > real_type(1) ? m_arnoldi.hscale() : real_type(1);
                            err_res = hk1k * std::abs(dt);
                            if (hk1k < m_delta * m_eps * hscale || keep_running == false)
                            {
                                m_cur_order = iend;
                                if (iend == order_start && order_start > 2){m_cur_order = refine_order_downward_pade(dt, iend, istride, err_res);}
                                return;
                            }
                            istart = iend + 1;
                            if (istart > krylov_dim)
                            {
                                m_cur_order = krylov_dim;
                                keep_running = false;
                            }
                        }
                        catch (const non_hermitian_operator &){throw;}
                        catch (const std::exception &ex)
                        {
                            // only a numerical failure of the iteration falls back to the subspace built so far
                            if (m_arnoldi.action_failed())
                            {
                                logging::error(ex.what());
                                RAISE_EXCEPTION("The operator action failed while constructing the krylov subspace.");
                            }
                            nan_encountered = true;
                            m_cur_order = 0;
                            return;
                        }
                    }
                    m_cur_order = m_arnoldi.current_krylov_dim();
                }
                else
                {
                    const real_type adt = std::abs(dt);
                    const value_type gcoeff = coeff / scale_factor;
                    const real_type threshold = m_delta * m_eps;
                    // the full estimate over the leading one at the last order both were evaluated at, which scales the leading
                    // estimates of the orders after it
                    real_type ratio = 1;
                    m_orders_tried.clear();

                    for (iend = order_start; iend < m_krylov_dim + istride && keep_running; iend += istride)
                    {
                        if (iend > krylov_dim)
                        {
                            iend = krylov_dim;
                            keep_running = false;
                        }
                        real_type est = 0;
                        size_type k = 0;
                        bool full = false;
                        try
                        {
                            bool ended_early = false;
                            CALL_AND_HANDLE(ended_early = m_arnoldi.partial_krylov_step(x, scale_factor, istart, iend, std::forward<Args>(args)...), "Failed to construct the krylov subspace using a arnoldi iteration");
                            if (ended_early){keep_running = false;}
                            k = m_arnoldi.current_krylov_dim();
                            m_orders_tried.push_back(k);

                            // a breakdown leaves an invariant subspace, in which the step is exact whatever its size; the estimate, from a
                            // residual at the breakdown threshold, need not pass and at order one does not shrink with the step
                            if (ended_early && !m_arnoldi.overflowed())
                            {
                                diagonalise();
                                m_cur_order = k;
                                err_res = 0;
                                return;
                            }

                            // the leading estimate screens the order, which the full estimate then confirms, as it does wherever the search ends anyway
                            const real_type lead = leading_error_estimate(k, adt, gcoeff);
                            est = ratio * lead;
                            if (ended_early || !keep_running || k >= krylov_dim || est / adt < threshold)
                            {
                                full = true;
                                diagonalise();
                                err_res = local_error_estimate(adt, gcoeff);
                                est = err_res;
                                if (!ended_early && lead > real_type(0) && std::isfinite(err_res / lead)){ratio = err_res / lead;}
                                if (ended_early || !keep_running || err_res / adt < threshold)
                                {
                                    m_cur_order = k;
                                    // below the start the order has not been tried, above it only screened
                                    const size_type lower = iend == order_start ? size_type(2) : order_start;
                                    if (k > lower){m_cur_order = refine_order_downward(adt, gcoeff, k, lower, istride, std::min(ratio, real_type(1)), err_res);}
                                    return;
                                }
                            }
                        }
                        catch (const non_hermitian_operator &){throw;}
                        catch (const std::exception &ex)
                        {
                            // only a numerical failure of the iteration falls back to the subspace built so far
                            if (m_arnoldi.action_failed())
                            {
                                logging::error(ex.what());
                                RAISE_EXCEPTION("The operator action failed while constructing the krylov subspace.");
                            }
                            nan_encountered = true;
                            m_cur_order = 0;
                            return;
                        }

                        // only full estimates enter the stagnation test, as the leading one grows over the hump of a step too large for the order
                        if (full && (emin < 0 || est < emin))
                        {
                            emin = est;
                            imin = k;
                        }

                        // if the current error is much larger than the previous smallest error then we stop attempting to adapt the order at this stage and attemp
                        // to make the krylov subspace step with the previous smallest order
                        if (full && emin > 0 && est > emin * 1e5)
                        {
                            m_cur_order = imin;
                            m_arnoldi.finalise_krylov_rep(m_cur_order);
                            CALL_AND_HANDLE(diagonalise(), "Failed to diagonalise upper hessenberg matrix.");
                            CALL_AND_HANDLE(err_res = local_error_estimate(adt, gcoeff), "Failed to compute local error estimate.");
                            return;
                        }
                        istart = iend + 1;
                        if (istart > krylov_dim)
                        {
                            m_cur_order = krylov_dim;
                            keep_running = false;
                        }
                    }

                    // no order passed: take the one whose full estimate allows the largest step
                    real_type maxdt = 0;
                    size_type order = 0;
                    for (size_type k : m_orders_tried)
                    {
                        try
                        {
                            if (k != m_arnoldi.current_krylov_dim()){m_arnoldi.finalise_krylov_rep(k);}
                            diagonalise();
                            err_res = local_error_estimate(adt, gcoeff);
                        }
                        catch (const non_hermitian_operator &){throw;}
                        catch (const std::exception &)
                        {
                            nan_encountered = true;
                            m_cur_order = 0;
                            return;
                        }
                        const real_type pdt = std::abs(std::pow(m_eps / (err_res / adt), real_type(1.0 / k)) * adt);
                        if (pdt > maxdt)
                        {
                            maxdt = pdt;
                            order = k;
                        }
                    }
                    m_cur_order = order;
                    if (m_cur_order != 0 && m_cur_order != m_arnoldi.current_krylov_dim())
                    {
                        m_arnoldi.finalise_krylov_rep(m_cur_order);
                        CALL_AND_HANDLE(diagonalise(), "Failed to diagonalise upper hessenberg matrix.");
                        CALL_AND_HANDLE(err_res = local_error_estimate(adt, gcoeff), "Failed to compute local error estimate.");
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to determine order for exponential integrator.");
            }
        }

        template <typename vec_type>
        void integrate_step(vec_type &x, real_type dt, value_type coeff)
        {
            try
            {
                // resize the working arrays
                m_e1.resize(m_cur_order);
                m_temp1.resize(m_cur_order);
                m_temp2.resize(m_cur_order);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize working arrays.");
            }
            try
            {
                if constexpr (method == propagator_method::pade)
                {
                    // evaluate u = exp(dt*coeff*H)*e1 using pade
                    auto H = m_arnoldi.H();
                    CALL_AND_HANDLE(m_Hdense.resize(m_cur_order, m_cur_order), "Failed to resize dense Hessenberg buffer.");
                    CALL_AND_HANDLE(m_Hdense = trans(H), "Failed to copy Hessenberg matrix to dense buffer.");
                    linalg::matrix<value_type, linalg::blas_backend> Xexp;
                    CALL_AND_HANDLE(Xexp = m_pade(m_Hdense, dt * coeff), "Failed to evaluate Pade matrix exponential.");
                    for (size_type i = 0; i < m_cur_order; ++i){m_temp1(i) = m_arnoldi.beta() * Xexp(i, 0);}
                }
                else
                {
                    // now we compute the action of the exponential on our matrix
                    // evaluate u = exp(dt*coeff*H)*e1
                    m_expmat = elemental_exp(m_vals * dt * coeff);
                    m_lvecs = conj(m_lvecs);
                    m_temp1 = trans(m_lvecs) * m_e1;
                    m_temp2 = m_expmat * m_temp1;
                    m_temp1 = m_arnoldi.beta() * m_rvecs * m_temp2;
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing krylov subspace representation of the propagator.");
            }
            catch (const std::exception &ex){RAISE_EXCEPTION("Failed to compute krylov subspace representation of the propagator.");}
            try
            {
                // now we transform this vector to the device
                m_vkry = m_temp1;

                // and we construct our time evolved vector
                if (!m_arnoldi.chunked_combine(m_vkry, m_tempr)){m_tempr = trans(m_arnoldi.Q()) * m_vkry;}
                x.set_buffer(m_tempr);
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("applying propagator.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply propagator.");
            }
        }

        // Pade based eigenvector evaluatino fallback 
        template <typename vec_type>
        void integrate_step_pade(vec_type &x, real_type dt, value_type coeff)
        {
            try
            {
                m_temp1.resize(m_cur_order);
                auto H = m_arnoldi.H();     //column major order
                CALL_AND_HANDLE(m_Hdense.resize(m_cur_order, m_cur_order), "Failed to resize dense Hessenberg buffer.");

                CALL_AND_HANDLE(m_Hdense = trans(H), "Failed to copy Hessenberg matrix to dense buffer.");
                linalg::matrix<value_type, linalg::blas_backend> Xexp;
                CALL_AND_HANDLE(Xexp = m_pade(m_Hdense, dt * coeff), "Failed to evaluate Pade matrix exponential.");
                for (size_type i = 0; i < m_cur_order; ++i){m_temp1(i) = m_arnoldi.beta() * Xexp(i, 0);}
                m_vkry = m_temp1;
                if (!m_arnoldi.chunked_combine(m_vkry, m_tempr)){m_tempr = trans(m_arnoldi.Q()) * m_vkry;}
                x.set_buffer(m_tempr);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply Pade fallback propagator.");
            }
        }

        value_type phi1(value_type x)
        {
            value_type expfactor = value_type(1.0);

            // compute phi_1(tau E)
            if (abs(x) < real_type(1e-3))
            {
                value_type term = value_type(1.0);
                for (size_type j = 1; j < 50; ++j)
                {
                    term *= (x / static_cast<real_type>(j + 1));
                    expfactor += term;
                }
            }
            else{expfactor = (exp(x) - value_type(1.0)) / (x);}
            return expfactor;
        }

        // Lowers an order accepted by the Pade search while the residual criterion still passes.
        size_type refine_order_downward_pade(real_type dt, size_type accepted, size_type istride, real_type &err_res)
        {
            using std::abs;
            size_type k = accepted;
            while (k > 2)
            {
                size_type kt = k > istride + 2 ? k - istride : 2;
                m_arnoldi.finalise_krylov_rep(kt);
                real_type hk1k = abs(m_arnoldi.hk1k());
                real_type hscale = m_arnoldi.hscale() > real_type(1) ? m_arnoldi.hscale() : real_type(1);
                if (!(hk1k < m_delta * m_eps * hscale)){break;}
                k = kt;
                err_res = hk1k * std::abs(dt);
            }
            if (k != m_arnoldi.current_krylov_dim())
            {
                m_arnoldi.finalise_krylov_rep(k);
                err_res = std::abs(m_arnoldi.hk1k()) * std::abs(dt);
            }
            return k;
        }

        // Lowers an accepted order k towards lower while ratio times the leading estimate passes, then confirms the lowest such order
        // with the full estimate, stepping back up while that fails.  dt is |dt| and coeff is the coefficient of the scaled operator.
        size_type refine_order_downward(real_type dt, value_type coeff, size_type k, size_type lower, size_type istride, real_type ratio, real_type &err_res)
        {
            const real_type threshold = m_delta * m_eps;
            size_type cand = k;
            while (cand > lower)
            {
                const size_type kt = cand > lower + istride ? cand - istride : lower;
                if (!(ratio * leading_error_estimate(kt, dt, coeff) / dt < threshold)){break;}
                cand = kt;
            }
            if (cand == k){return k;}

            m_vals_cache = m_vals;
            m_rvecs_cache = m_rvecs;
            m_lvecs_cache = m_lvecs;
            for (; cand < k; cand += istride)
            {
                m_arnoldi.finalise_krylov_rep(cand);
                CALL_AND_HANDLE(diagonalise(), "Failed to diagonalise upper hessenberg matrix.");
                real_type ek;
                CALL_AND_HANDLE(ek = local_error_estimate(dt, coeff), "Failed to compute local error estimate.");
                if (ek / dt < threshold)
                {
                    err_res = ek;
                    return cand;
                }
            }
            m_arnoldi.finalise_krylov_rep(k);
            m_vals = m_vals_cache;
            m_rvecs = m_rvecs_cache;
            m_lvecs = m_lvecs_cache;
            return k;
        }

        // |k int_0^1 e^{zs} s^{k-1} ds|, which multiplies the leading term of the error estimate when the Hessenberg matrix is shifted by z / g.
        static real_type shifted_leading_factor(size_type k, value_type z)
        {
            using std::abs;
            const value_type ez = std::exp(z);
            value_type J;
            if (abs(z) >= real_type(k))
            {
                // J_j = (e^z - (j - 1) J_{j-1}) / z upwards from J_1 = (e^z - 1) / z, stable for |z| >= j
                J = (ez - value_type(1)) / z;
                for (size_type j = 2; j <= k; ++j){J = (ez - real_type(j - 1) * J) / z;}
            }
            else
            {
                // J_{j-1} = (e^z - z J_j) / (j - 1) downwards from J_K ~ e^z / (K - 1 + z), stable for |z| < j and converged 40 steps down
                const size_type K = k + 40;
                J = ez / (real_type(K - 1) + z);
                for (size_type j = K; j > k; --j){J = (ez - z * J) / real_type(j - 1);}
            }
            return real_type(k) * abs(J);
        }

        // The leading term of local_error_estimate at order k, beta |g|^k prod_{i<=k} h_{i+1,i} / k! with g = coeff dt, times the factor
        // of the mean of the diagonal of H_k, from the Hessenberg matrix alone.  It is exact as |g| times the spread of H_k goes to zero.
        real_type leading_error_estimate(size_type k, real_type dt, value_type coeff) const
        {
            using std::abs;
            const value_type g = coeff * dt;
            real_type lead = m_arnoldi.beta();
            value_type c(0);
            for (size_type i = 0; i < k; ++i)
            {
                lead *= abs(g) * abs(m_arnoldi.h(i + 1, i)) / real_type(i + 1);
                c += m_arnoldi.h(i, i);
            }
            return lead * shifted_leading_factor(k, g * c / real_type(k));
        }

        real_type local_error_estimate(real_type dt, value_type coeff)
        {
            try
            {
                real_type err = 0;
                value_type accum = value_type(0);
                value_type g = coeff * dt;

                for (size_type k = 0; k < m_vals.shape(0); ++k)
                {
                    value_type rekc = g * m_vals[k];
                    accum += m_rvecs(m_vals.size(0) - 1, k) * conj(m_lvecs(0, k)) * phi1(rekc);
                }
                err = m_arnoldi.beta() * abs(accum) * abs(g * m_arnoldi.hk1k());

                real_type ret = 0.0;
                if (m_arnoldi.hk1k() != 0){ret = err;}
                if (ret / dt < 1e-30){ret = 1e-30 * dt;}
                if (std::isnan(ret)){RAISE_NUMERIC("Nan encountered in calcaulation of local error estimate.");}
                return ret;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing local error estimate.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute local error estimate.");
            }
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("krylov_dim", m_krylov_dim)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dim", m_dim)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("istride", m_istride)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eps", m_eps)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("gamma", m_gamma)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("delta", m_delta)), "Failed to serialise arnoldi expmv.");

        }
        template <typename archive>
        void load(archive &ar)
        {
            size_type krylov_dim, dim;
            CALL_AND_HANDLE(ar(cereal::make_nvp("krylov_dim", krylov_dim)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dim", dim)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("istride", m_istride)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eps", m_eps)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("gamma", m_gamma)), "Failed to serialise arnoldi expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("delta", m_delta)), "Failed to serialise arnoldi expmv.");      
            m_cur_order = 0;
            resize(krylov_dim, dim);
        }
#endif

    };

    template <typename T, typename backend = linalg::blas_backend, bool adaptive = false, propagator_method method = propagator_method::eigen_full>
    class expmv;

    template <typename T, typename backend, propagator_method method>
    class expmv<std::complex<T>, backend, true, method> : public expmv_base<std::complex<T>, backend, method>
    {
    public:
        using value_type = std::complex<T>;
        using real_type = T;
        using backend_type = backend;
        using size_type = typename linalg::traits<backend_type>::size_type;
        using base_type = expmv_base<std::complex<T>, backend, method>;

    protected:
        size_type m_ndt_compat = 1;

    public:
        expmv() : base_type() {}
        expmv(size_type krylov_dim, size_type dim, real_type eps = std::numeric_limits<real_type>::epsilon() * 1e3) : base_type(krylov_dim, dim, eps) {}
        expmv(const expmv &o) = default;
        expmv(expmv &&o) = default;

        expmv &operator=(const expmv &o) = default;
        expmv &operator=(expmv &&o) = default;

        const size_type &nsteps() const { return m_ndt_compat; }
        size_type &nsteps() { return m_ndt_compat; }

    protected:
        linalg::vector<value_type, backend_type> m_xsave;

        static real_type round_step(real_type t)
        {
            using std::abs;
            if (!(abs(t) > real_type(0)) || !std::isfinite(t)){return t;}
            const real_type p = std::pow(real_type(10), std::floor(std::log10(abs(t))) - real_type(1));
            return std::copysign(std::ceil(abs(t) / p) * p, t);
        }

        template <typename vec_type>
        void save_state(const vec_type &x)
        {
            CALL_AND_HANDLE(ttns::capacity_policy::reserve(m_xsave, x.size()), "Failed to grow the state-preservation buffer.");
            CALL_AND_HANDLE(m_xsave.resize(x.size()), "Failed to resize the state-preservation buffer.");
            CALL_AND_HANDLE(linalg::copy_storage(m_xsave.storage(), x.storage(), x.size()), "Failed to preserve the pre-step state.");
        }

        template <typename vec_type>
        void restore_state(vec_type &x){CALL_AND_HANDLE(linalg::copy_storage(x.storage(), m_xsave.storage(), m_xsave.size()), "Failed to restore the pre-step state.");}

        static constexpr bool on_device() { return !std::is_same<backend_type, linalg::blas_backend>::value; }

        // Whether x is finite, from its squared norm, which is returned in norm2.  On a device the squared norm is computed exactly as
        // the next sub-step's first Krylov vector is normalised, so that sub-step can take it instead of reading it back again.
        template <typename vec_type>
        bool output_finite(vec_type &x, value_type &norm2)
        {
            if constexpr (on_device()){CALL_AND_HANDLE(norm2 = base_type::m_arnoldi.squared_norm(x), "Failed to compute the norm of the propagated vector.");}
            else
            {
                auto xv = x.reinterpret_shape(x.size());
                norm2 = linalg::dot_product(linalg::conj(xv), xv);
            }
            return std::isfinite(std::real(norm2)) && std::isfinite(std::imag(norm2));
        }

    public:

        template <typename vec_type, typename... Args>
        typename std::enable_if<linalg::is_same_backend<vec_type, linalg::vector<value_type, backend_type>>::value, size_type>::type
        operator()(vec_type &x, real_type dt, value_type coeff, size_type order_guess, size_type &order_used, size_type &dtsteps_used, Args &&...args)
        {
            order_used = 0;
            dtsteps_used = 0;
            try
            {
                size_type size = x.size();
                size_type krylov_dim = std::min(base_type::m_krylov_dim, size);

                // construct the krylov subspace and store the final matrix element required for computing error estimates and matrix exponentials
                CALL_AND_HANDLE(base_type::m_tempr.resize(x.size()), "Failed to resize the working buffer.");
                CALL_AND_HANDLE(base_type::m_arnoldi.resize(krylov_dim, size), "Failed to resize krylov subspace.");
                base_type::m_arnoldi.clear_first_norm2();

                if (dt == real_type(0)){return 0.0;}

                real_type dt_completed = 0;
                real_type dt_trial_next = 0;
                real_type dt_trial = dt;

                size_type nevals = 0;
                real_type err(0);
                size_type count = 0;

                size_type stab_retries = 0;
                real_type stab_scale = real_type(1);
                size_type this_guess = order_guess;

                // The smallest sub-step taken.  Below it the error estimate cannot be trusted (the rejection loop already
                // gives up there) and the Krylov space of the scaled operator degenerates, so no trial step goes below it.
                const real_type dt_floor = std::abs(dt) * real_type(1e-6);
                const size_type max_substeps = 10000;
                auto next_trial = [&](real_type t)
                {
                    if (!(std::abs(t) >= dt_floor)){t = std::copysign(dt_floor, dt);}
                    if (std::abs(t + dt_completed) > std::abs(dt)){t = dt - dt_completed;}
                    return t;
                };
                // The integration is complete once a step no longer moves the completed time or what remains is rounding.
                auto finished = [&](real_type before)
                {
                    return dt_completed == before || std::abs(dt - dt_completed) <= std::abs(dt) * real_type(16) * std::numeric_limits<real_type>::epsilon();
                };
                // |x|^2 read back by the last successful output_finite, while x has not changed since
                value_type x_norm2(0);
                bool x_norm2_known = false;

                while (dt_completed / dt < 1)
                {
                    // a step that needs this many sub-steps is not progressing: sub-steps sized from the operator norm can be far below the floor
                    if (count >= max_substeps){RAISE_NUMERIC("expmv: the step did not complete within the largest number of sub-steps.");}
                    real_type scale_factor = dt_trial * stab_scale;
                    bool nan_encountered;
                    real_type err_res;
                    // determine_order starts the subspace from x, so it can normalise with the |x|^2 read back after the last sub-step
                    if constexpr (on_device())
                    {
                        if (x_norm2_known){base_type::m_arnoldi.set_first_norm2(x_norm2);}
                    }
                    x_norm2_known = false;
                    CALL_AND_HANDLE(base_type::determine_order(x, dt_trial, coeff, scale_factor, nan_encountered, err_res, this_guess, std::forward<Args>(args)...), "Failed to determine order");
                    base_type::m_arnoldi.clear_first_norm2();
                    nevals += base_type::m_cur_order;
                    if (count == 0){order_used = base_type::m_cur_order;}
                    this_guess = 2;

                    if (nan_encountered || base_type::m_cur_order < 1)
                    {
                        if (base_type::m_arnoldi.overflowed())
                        {

                            if (++stab_retries > 2){RAISE_NUMERIC("Krylov iteration unstable after rescaling.");}
                            const real_type hmax = base_type::m_arnoldi.overflow_scale();
                            real_type factor = (hmax > real_type(1)) ? (real_type(1) / hmax) : real_type(1e-6);
                            if (factor > real_type(0.1)){factor = real_type(0.1);}
                            stab_scale *= factor;
                            ++count;
                            continue;
                        }

                        base_type::m_cur_order = base_type::m_arnoldi.current_krylov_dim();
                        if (base_type::m_cur_order < 1)
                        {
                            if (++stab_retries > 2){RAISE_NUMERIC("Krylov sub-step failed: invalid subspace.");}
                            stab_scale *= real_type(1e-3);
                            ++count;
                            continue;
                        }
                        save_state(x);
                        CALL_AND_HANDLE(base_type::integrate_step_pade(x, dt_trial, coeff / scale_factor), "Failed to perform the Pade fallback integration step.");
                        if (!output_finite(x, x_norm2))
                        {
                            restore_state(x);
                            if (++stab_retries > 2){RAISE_NUMERIC("Krylov sub-step lead to infinity that could not be stabilised.");}
                            stab_scale *= real_type(1e-3);
                            ++count;
                            continue;
                        }
                        x_norm2_known = true;
                        const real_type before = dt_completed;
                        dt_completed += dt_trial;
                        ++count;
                        if (finished(before)){break;}
                        dt_trial = next_trial(dt_trial);
                        continue;
                    }

                    err = err_res / std::abs(dt_trial);
                    ASSERT(base_type::m_cur_order >= 1, "The iend value obtained is not allowed.");

                    bool estimator_unreliable = !std::isfinite(err);
                    // a remainder below the floor is taken as it is, whatever its estimate
                    const bool below_floor = std::abs(dt_trial) < dt_floor;
                    const real_type hnorm = std::abs(coeff) * base_type::m_arnoldi.overflow_scale() / std::abs(scale_factor);
                    // the estimate scales with |x| and cannot go below the round-off of the Hessenberg evaluation, so that counts as converged
                    const real_type accept = std::max(base_type::m_eps, real_type(16) * std::numeric_limits<real_type>::epsilon() * hnorm * base_type::m_arnoldi.beta());
                    // below this step the bound (|H| dt)^k / k! on the error is under accept, with |H| <= 2 hnorm and k! >= (k / e)^k, so a larger estimate is noise
                    const real_type order = real_type(base_type::m_cur_order);
                    const real_type dt_resolved = real_type(0.5) * (order / std::exp(real_type(1))) * std::pow(accept / (hnorm * base_type::m_arnoldi.beta()), real_type(1) / order) / hnorm;
                    const real_type dt_give_up = std::min(std::abs(dt_trial), dt_resolved);
                    size_type reject_iters = 0;
                    while (!estimator_unreliable && err >= base_type::m_delta * accept)
                    {
                        if (++reject_iters > 40 || std::abs(dt_trial) <= dt_give_up || std::abs(dt_trial) < dt_floor)
                        {
                            estimator_unreliable = true;
                            break;
                        }
                        dt_trial_next = base_type::m_gamma * std::pow(accept / err, real_type(1.0) / real_type(base_type::m_cur_order)) * (dt_trial);
                        if (!std::isfinite(dt_trial_next) || std::abs(dt_trial_next) < 0.1 * std::abs(dt_trial)){dt_trial_next = 0.1 * dt_trial;}
                        if (std::abs(dt_trial_next) > 10 * std::abs(dt_trial)){dt_trial_next = 10 * dt_trial;}
                        dt_trial = round_step(dt_trial_next);

                        CALL_AND_HANDLE(err_res = base_type::local_error_estimate(std::abs(dt_trial), coeff / scale_factor), "Failed to compute local error estimate.");
                        err = err_res / std::abs(dt_trial);
                        if (!std::isfinite(err))
                        {
                            estimator_unreliable = true;
                            break;
                        }
                    }

                    save_state(x);
                    if (estimator_unreliable)
                    {
                        // the estimate says nothing, so take a step the subspace resolves whatever the estimate, not the entry step: that
                        // one stays unitary in the Krylov space, so its error would show in neither norm nor energy
                        if (!below_floor){note_expmv_give_up();}
                        // a zero step would end the integration short of dt as if it were complete
                        if (!(dt_give_up > real_type(0))){RAISE_NUMERIC("expmv: the error estimate never passed and the operator norm resolves no sub-step.");}
                        dt_trial = std::copysign(dt_give_up, dt_trial);
                        CALL_AND_HANDLE(base_type::integrate_step_pade(x, dt_trial, coeff / scale_factor), "Failed to perform the Pade fallback integration step.");
                    }
                    else{CALL_AND_HANDLE(base_type::integrate_step(x, dt_trial, coeff / scale_factor), "Failed to perform the integration step.");}
                    if (!output_finite(x, x_norm2))
                    {
                        restore_state(x);
                        if (++stab_retries > 2){RAISE_NUMERIC("Krylov sub-step lead to infinity that could not be stabilised.");}
                        stab_scale *= real_type(1e-3);
                        ++count;
                        continue;
                    }
                    x_norm2_known = true;
                    const real_type before = dt_completed;
                    dt_completed += dt_trial;
                    ++count;
                    if (finished(before)){break;}

                    // next trial step from the accepted step's error rate.  An unreliable estimate says nothing about the
                    // step size, so the next one is the resolved step, which also regrows a step that had collapsed.
                    if (estimator_unreliable){dt_trial = std::copysign(dt_resolved, dt_trial);}
                    else
                    {
                        dt_trial_next = base_type::m_gamma * std::pow(accept / (err > real_type(0) ? err : accept), real_type(1.0) / real_type(base_type::m_cur_order)) * (dt_trial);
                        if (!std::isfinite(dt_trial_next) || std::abs(dt_trial_next) < 0.1 * std::abs(dt_trial)){dt_trial_next = 0.1 * dt_trial;}
                        if (std::abs(dt_trial_next) > 10 * std::abs(dt_trial)){dt_trial_next = 10 * dt_trial;}
                        dt_trial = round_step(dt_trial_next);
                    }
                    dt_trial = next_trial(dt_trial);
                }
                dtsteps_used = count;
                return nevals;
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
        typename std::enable_if<linalg::is_same_backend<vec_type, linalg::vector<value_type, backend_type>>::value, size_type>::type
        operator()(vec_type &x, real_type dt, value_type coeff, Args &&...args)
        {
            size_type order_used, dtsteps_used;
            CALL_AND_RETHROW(return this->operator()(x, dt, coeff, size_type(2), order_used, dtsteps_used, std::forward<Args>(args)...));
        }
#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
        }
#endif

    };

    template <typename T, typename backend, propagator_method method>
    class expmv<std::complex<T>, backend, false, method> : public expmv_base<std::complex<T>, backend, method>
    {
    public:
        using value_type = std::complex<T>;
        using real_type = T;
        using backend_type = backend;
        using size_type = typename linalg::traits<backend_type>::size_type;

        using base_type = expmv_base<std::complex<T>, backend, method>;

        size_type m_ndt;

    public:
        expmv() : base_type(), m_ndt(1) {}
        expmv(size_type krylov_dim, size_type dim, size_type ndt = 1) : base_type(krylov_dim, dim), m_ndt(ndt) {}
        expmv(const expmv &o) = default;
        expmv(expmv &&o) = default;

        expmv &operator=(const expmv &o) = default;
        expmv &operator=(expmv &&o) = default;

        const size_type &nsteps() const { return m_ndt; }
        size_type &nsteps() { return m_ndt; }

        template <typename vec_type, typename... Args>
        typename std::enable_if<linalg::is_same_backend<vec_type, linalg::vector<value_type, backend_type>>::value, size_type>::type
        operator()(vec_type &x, real_type dt, value_type coeff, Args &&...args)
        {
            try
            {
                size_type size = x.size();
                size_type krylov_dim = std::min(base_type::m_krylov_dim, size);

                // construct the krylov subspace and store the final matrix element required for computing error estimates and matrix exponentials
                CALL_AND_HANDLE(base_type::m_tempr.resize(x.size()), "Failed to resize the working buffer.");
                CALL_AND_HANDLE(base_type::m_arnoldi.resize(krylov_dim, size), "Failed to resize krylov subspace.");

                if (std::abs(dt * coeff) == real_type(0.0))
                {
                    return 0;
                }

                size_type nevals = 0;
                real_type dt_trial = dt / m_ndt;
                for (size_t i = 0; i < m_ndt; ++i)
                {
                    real_type scale_factor = dt_trial;
                    bool nan_encountered;
                    real_type err_res;
                    CALL_AND_HANDLE(base_type::determine_order(x, dt_trial, coeff, scale_factor, nan_encountered, err_res, size_type(2), std::forward<Args>(args)...), "Failed to determine order");

                    ASSERT(!nan_encountered, "Cannot recover from nan.");

                    nevals += base_type::m_cur_order;

                    ASSERT(base_type::m_cur_order >= 1, "The iend value obtained is not allowed.");

                    CALL_AND_HANDLE(base_type::integrate_step(x, dt_trial, coeff / scale_factor), "Failed to perform the integration step.");
                }
                return nevals;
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

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
        }
#endif
    };
}

#endif // PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_EXPMV_HPP_
