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

#include <limits>
#include <utility>
#include <algorithm>

#include <common/exception_handling.hpp>
#include <common/tmp_funcs.hpp>
#include <linalg/linalg.hpp>
#include <linalg/decompositions/sparse/arnoldi_iteration.hpp>
#include <linalg/decompositions/eigensolvers/eigensolver.hpp>
#include <linalg/decompositions/matrix_functions/matrix_exponential_pade.hpp>

namespace utils
{

    // Selects how expmv computes the small (krylov_dim x krylov_dim)
    // projected-operator exponential:
    //  - eigen_full (default): full eigendecomposition (hseqr+trevc, right
    //    and left eigenvectors) every candidate Krylov order - the original
    //    behaviour, unchanged.
    //  - pade: a fully eigenvector-free order-search (based only on the
    //    cheap Arnoldi breakdown magnitude hk1k(), no eigendecomposition at
    //    all) plus a scaling-and-squaring Pade matrix exponential
    //    (pade_matrix_exponential) for the final propagation, once the
    //    order is fixed.  Immune to the biorthogonal-eigenvector-division
    //    fragility that makes near-defective/near-degenerate small
    //    Hessenberg matrices dangerous for hseqr+trevc (see
    //    eigensolver_upper_hessenberg.hpp), and - being pure dense
    //    matrix products plus one linear solve, no iterative/data-
    //    dependent control flow - is a natural fit for batching many
    //    independent small propagator evaluations concurrently.
    // Opt-in only: existing callers (expmv<T,backend,adaptive>, with the
    // template parameter defaulted) are unaffected.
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
        linalg::diagonal_matrix<value_type, linalg::blas_backend> m_vals;
        linalg::diagonal_matrix<value_type, linalg::blas_backend> m_expmat;

        // only used when method==pade - a dense copy of the (already
        // operator-shifted) small Hessenberg matrix, and the eigenvector-
        // free scaling-and-squaring exponential utility itself.
        linalg::matrix<value_type, linalg::blas_backend> m_Hdense;
        linalg::pade_matrix_exponential<value_type, linalg::blas_backend> m_pade;

        std::vector<std::pair<value_type, size_type>> m_sorted_vals;
        std::vector<std::pair<value_type, size_type>> m_sorted_vals2;

        linalg::vector<value_type, linalg::blas_backend> m_e1;
        linalg::matrix<value_type, linalg::blas_backend> m_rvecs;
        linalg::matrix<value_type, linalg::blas_backend> m_rvecsd;
        linalg::matrix<value_type, linalg::blas_backend> m_lvecs;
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

    protected:
        void sort_vecs_and_vals(linalg::diagonal_matrix<value_type, backend_type> &vals, linalg::matrix<value_type, backend_type> &vecs, real_type scalefactor)
        {
            try
            {
                // sort and scale eigenvalues
                CALL_AND_HANDLE(m_vals.resize(m_sorted_vals2.size()), "Failed to resize vals array.");
                for (size_type i = 0; i < m_sorted_vals2.size(); ++i)
                {
                    m_vals[i] = std::get<0>(m_sorted_vals2[i]);
                }
                CALL_AND_HANDLE(vals = m_vals / scalefactor, "Failed to copy the eigenvalues.");

                // sort eigenvectors in krylov subspace
                CALL_AND_HANDLE(m_lvecs = linalg::adjoint(m_rvecs), "Failed to store rvecs in temporary.");
                for (size_type i = 0; i < m_sorted_vals2.size(); ++i)
                {
                    m_rvecs[i] = m_lvecs[std::get<1>(m_sorted_vals2[i])];
                }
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
        void determine_order(vec_type &x, real_type dt, value_type coeff, real_type scale_factor, bool &nan_encountered, real_type &err_res, Args &&...args)
        {
            try
            {
                // now we determine the initial
                size_type size = x.size();
                size_type krylov_dim = std::min(m_krylov_dim, size);
                size_type istride = std::min(m_istride, krylov_dim);
                size_type order_start = 2;
                real_type emin = -1e10;
                size_t imin = 0;

                CALL_AND_HANDLE(m_arnoldi.reset_zeros(), "Failed to reset arnoldi iteration.");
                size_type istart = 0;
                nan_encountered = false;
                size_type iend;
                bool keep_running = true;

                if constexpr (method == propagator_method::pade)
                {
                    // Fully eigenvector-free order search: grow the Krylov
                    // subspace until the Arnoldi breakdown magnitude
                    // (hk1k(), already tracked with no eigendecomposition
                    // at all) drops below a tolerance relative to the
                    // operator's own scale - a standard, cheap Krylov
                    // truncation indicator.  Only integrate_step() touches
                    // the projected Hessenberg matrix, via the
                    // eigenvector-free Pade utility.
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
                                return;
                            }
                            using std::abs;
                            real_type hk1k = abs(m_arnoldi.hk1k());
                            real_type hscale = m_arnoldi.hscale() > real_type(1) ? m_arnoldi.hscale() : real_type(1);
                            err_res = hk1k * std::abs(dt);
                            if (hk1k < m_delta * m_eps * hscale || keep_running == false)
                            {
                                m_cur_order = iend;
                                return;
                            }
                            istart = iend + 1;
                            if (istart > krylov_dim)
                            {
                                m_cur_order = krylov_dim;
                                keep_running = false;
                            }
                        }
                        catch (const std::exception &ex)
                        {
                            nan_encountered = true;
                            m_cur_order = 0;
                            return;
                        }
                    }
                    m_cur_order = m_arnoldi.current_krylov_dim();
                }
                else
                {
                    std::vector<std::pair<real_type, size_type>> mdtres(m_krylov_dim);
                    size_type counter = 0;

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
                                keep_running = false;
                            }
                            auto H = m_arnoldi.H();
                            m_eigensolver(H, m_vals, m_rvecs, m_lvecs, true);
                            err_res = local_error_estimate(std::abs(dt), coeff / scale_factor);
                            if (ended_early)
                            {
                                m_cur_order = m_arnoldi.current_krylov_dim();
                                return;
                            }
                            mdtres[counter] = std::make_pair(std::abs(std::pow(m_eps / (err_res / std::abs(dt)), real_type(1.0 / m_arnoldi.current_krylov_dim())) * (std::abs(dt))), m_arnoldi.current_krylov_dim());
                            ++counter;
                        }
                        catch (const std::exception &ex)
                        {
                            nan_encountered = true;
                            m_cur_order = 0;
                            return;
                        }

                        if (!nan_encountered)
                        {
                            if (err_res / std::abs(dt) < m_delta * m_eps || keep_running == false)
                            {
                                m_cur_order = iend;
                                return;
                            }
                            if (emin < 0 || err_res < emin)
                            {
                                emin = err_res;
                                imin = m_arnoldi.current_krylov_dim();
                            }

                            // if the current error is much larger than the previous smallest error then we stop attempting to adapt the order at this stage and attemp
                            // to make the krylov subspace step with the previous smallest order
                            if (emin > 0 && err_res > emin * 1e5)
                            {
                                m_cur_order = imin;
                                m_arnoldi.finalise_krylov_rep(m_cur_order);
                                auto H2 = m_arnoldi.H();
                                CALL_AND_HANDLE(m_eigensolver(H2, m_vals, m_rvecs, m_lvecs, true), "Failed to diagonalise upper hessenberg matrix.");
                                CALL_AND_HANDLE(err_res = local_error_estimate(std::abs(dt), coeff / scale_factor), "Failed to compute local error estimate.");
                                return;
                            }
                            istart = iend + 1;
                            if (istart > krylov_dim)
                            {
                                m_cur_order = krylov_dim;
                                keep_running = false;
                            }
                        }
                    }
                    real_type maxdt = 0;
                    size_type order = 0;
                    for (size_type i = 0; i < counter; ++i)
                    {
                        if (std::abs(std::get<0>(mdtres[i])) > maxdt)
                        {
                            maxdt = std::abs(std::get<0>(mdtres[i]));
                            order = std::get<1>(mdtres[i]);
                        }
                    }
                    m_cur_order = order;

                    // the eigendecomposition/error estimate must correspond to
                    // the order actually used by integrate_step; the previous
                    // imin != iend condition could skip this re-finalisation
                    // when the selected order differed from the built subspace
                    if (m_cur_order != m_arnoldi.current_krylov_dim())
                    {
                        m_arnoldi.finalise_krylov_rep(m_cur_order);
                        auto H2 = m_arnoldi.H();
                        CALL_AND_HANDLE(m_eigensolver(H2, m_vals, m_rvecs, m_lvecs, true), "Failed to diagonalise upper hessenberg matrix.");
                        CALL_AND_HANDLE(err_res = local_error_estimate(std::abs(dt), coeff / scale_factor), "Failed to compute local error estimate.");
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
                    // evaluate u = exp(dt*coeff*H)*e1 without ever forming
                    // an eigendecomposition of H - exp(dt*coeff*H)*e1 is
                    // just the first column of the dense matrix
                    // exponential, since e1 is the first standard basis
                    // vector.
                    // NOTE: H() returns a COLUMN_MAJOR-flagged view; copying
                    // it directly into a plain (row-major) dense matrix
                    // silently transposes it (LAPACK-based consumers like
                    // m_eigensolver take the view/its buffer directly and
                    // handle the column-major layout internally, but a
                    // naive `m_Hdense = H` copy does not) - trans(H) here
                    // corrects for that, confirmed empirically against a
                    // hand-derived Arnoldi projection identity.
                    auto H = m_arnoldi.H();
                    CALL_AND_HANDLE(m_Hdense.resize(m_cur_order, m_cur_order), "Failed to resize dense Hessenberg buffer.");
                    CALL_AND_HANDLE(m_Hdense = trans(H), "Failed to copy Hessenberg matrix to dense buffer.");
                    linalg::matrix<value_type, linalg::blas_backend> Xexp;
                    CALL_AND_HANDLE(Xexp = m_pade(m_Hdense, dt * coeff), "Failed to evaluate Pade matrix exponential.");
                    for (size_type i = 0; i < m_cur_order; ++i)
                    {
                        m_temp1(i) = m_arnoldi.beta() * Xexp(i, 0);
                    }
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
            catch (const std::exception &ex)
            {
                RAISE_EXCEPTION("Failed to compute krylov subspace representation of the propagator.");
            }
            try
            {
                // now we transform this vector to the device
                m_vkry = m_temp1;

                // and we construct our time evolved vector
                m_tempr = trans(m_arnoldi.Q()) * m_vkry;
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

        // Eigenvector-free propagation of the current Krylov representation
        // via the dense Pade matrix exponential.  Runtime fallback for steps
        // whose Hessenberg is too ill-conditioned for the hseqr+trevc
        // eigen route (near-defective non-Hermitian operators, e.g. HEOM
        // generators): exp(dt*coeff*H)*e1 is the first column of the dense
        // exponential, no eigendecomposition involved.
        template <typename vec_type>
        void integrate_step_pade(vec_type &x, real_type dt, value_type coeff)
        {
            try
            {
                m_temp1.resize(m_cur_order);
                auto H = m_arnoldi.H();
                CALL_AND_HANDLE(m_Hdense.resize(m_cur_order, m_cur_order), "Failed to resize dense Hessenberg buffer.");
                // H() is a COLUMN_MAJOR-flagged view; trans corrects the
                // silent transpose a naive dense copy would introduce (see
                // the note in the pade-method integrate_step)
                CALL_AND_HANDLE(m_Hdense = trans(H), "Failed to copy Hessenberg matrix to dense buffer.");
                linalg::matrix<value_type, linalg::blas_backend> Xexp;
                CALL_AND_HANDLE(Xexp = m_pade(m_Hdense, dt * coeff), "Failed to evaluate Pade matrix exponential.");
                for (size_type i = 0; i < m_cur_order; ++i)
                {
                    m_temp1(i) = m_arnoldi.beta() * Xexp(i, 0);
                }
                m_vkry = m_temp1;
                m_tempr = trans(m_arnoldi.Q()) * m_vkry;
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
            else
            {
                expfactor = (exp(x) - value_type(1.0)) / (x);
            }
            return expfactor;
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
                if (m_arnoldi.hk1k() != 0)
                {
                    ret = err;
                }
                if (ret / dt < 1e-30)
                {
                    ret = 1e-30 * dt;
                }
                if (std::isnan(ret))
                {
                    RAISE_NUMERIC("Nan encountered in calcaulation of local error estimate.");
                }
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
        // API-compatibility with the fixed-substep specialisation: the
        // adaptive variant chooses its own sub-steps, so this value is
        // stored but never used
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
        // pre-step state preservation so every failure path can restore x
        // instead of propagating a poisoned vector
        linalg::vector<value_type, backend_type> m_xsave;

        // EXPOKIT-style rounding of the trial step to two significant digits
        static real_type round_step(real_type t)
        {
            using std::abs;
            if (!(abs(t) > real_type(0)) || !std::isfinite(t))
            {
                return t;
            }
            const real_type p = std::pow(real_type(10), std::floor(std::log10(abs(t))) - real_type(1));
            return std::copysign(std::ceil(abs(t) / p) * p, t);
        }

        // shape-agnostic (the single-set engine passes a rank-2 matrix view,
        // the multiset engine a flat vector): operate on raw buffers /
        // rank-1 reinterpretations throughout
        template <typename vec_type>
        void save_state(const vec_type &x)
        {
            CALL_AND_HANDLE(m_xsave.resize(x.size()), "Failed to resize the state-preservation buffer.");
            CALL_AND_HANDLE(linalg::backend_algebra<backend_type>::copy(x.buffer(), x.size(), m_xsave.buffer()), "Failed to preserve the pre-step state.");
        }

        template <typename vec_type>
        void restore_state(vec_type &x)
        {
            CALL_AND_HANDLE(linalg::backend_algebra<backend_type>::copy(m_xsave.buffer(), m_xsave.size(), x.buffer()), "Failed to restore the pre-step state.");
        }

        template <typename vec_type>
        bool output_finite(vec_type &x)
        {
            auto xv = x.reinterpret_shape(x.size());
            value_type d = linalg::dot_product(linalg::conj(xv), xv);
            return std::isfinite(std::real(d)) && std::isfinite(std::imag(d));
        }

    public:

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

                if (dt == real_type(0))
                {
                    return 0.0;
                }

                real_type dt_completed = 0;
                real_type dt_trial_next = 0;
                real_type dt_trial = dt;

                size_type nevals = 0;
                real_type err(0);
                size_type count = 0;
                // representation-stability retries (formation overflow or a
                // non-finite propagated state).  dt is NEVER changed on
                // these paths - only the operator REPRESENTATION scale,
                // which the g = dt*coeff/scale algebra compensates exactly.
                size_type stab_retries = 0;
                real_type stab_scale = real_type(1);
                while (dt_completed / dt < 1)
                {
                    real_type scale_factor = dt_trial * stab_scale;
                    bool nan_encountered;
                    real_type err_res;
                    CALL_AND_HANDLE(base_type::determine_order(x, dt_trial, coeff, scale_factor, nan_encountered, err_res, std::forward<Args>(args)...), "Failed to determine order");
                    nevals += base_type::m_cur_order;

                    if (nan_encountered || base_type::m_cur_order < 1)
                    {
                        if (base_type::m_arnoldi.overflowed())
                        {
                            // formation overflow: choose a stabilising
                            // representation rescale from the largest FINITE
                            // Hessenberg magnitude observed and retry at the
                            // SAME dt (Hessenberg entries scale linearly
                            // with the representation scale, so one directed
                            // rescale suffices in the common case)
                            if (++stab_retries > 2)
                            {
                                RAISE_NUMERIC("Krylov formation failed to stabilise after representation rescaling.");
                            }
                            const real_type hmax = base_type::m_arnoldi.overflow_scale();
                            real_type factor = (hmax > real_type(1)) ? (real_type(1) / hmax) : real_type(1e-6);
                            if (factor > real_type(0.1))
                            {
                                factor = real_type(0.1);
                            }
                            stab_scale *= factor;
                            ++count;
                            continue;
                        }
                        // eigensolver/estimator failure on a FINITE
                        // subspace: the eigen route is untrustworthy here
                        // (near-defective non-normal Hessenberg), so
                        // propagate this sub-step with the eigenvector-free
                        // Pade exponential of the subspace we have
                        base_type::m_cur_order = base_type::m_arnoldi.current_krylov_dim();
                        if (base_type::m_cur_order < 1)
                        {
                            if (++stab_retries > 2)
                            {
                                RAISE_NUMERIC("Krylov sub-step failed: no usable subspace could be formed.");
                            }
                            stab_scale *= real_type(1e-3);
                            ++count;
                            continue;
                        }
                        save_state(x);
                        CALL_AND_HANDLE(base_type::integrate_step_pade(x, dt_trial, coeff / scale_factor), "Failed to perform the Pade fallback integration step.");
                        if (!output_finite(x))
                        {
                            restore_state(x);
                            if (++stab_retries > 2)
                            {
                                RAISE_NUMERIC("Krylov sub-step produced a non-finite state that could not be stabilised.");
                            }
                            stab_scale *= real_type(1e-3);
                            ++count;
                            continue;
                        }
                        dt_completed += dt_trial;
                        if (std::abs(dt_trial + dt_completed) > std::abs(dt))
                        {
                            dt_trial = dt - dt_completed;
                        }
                        ++count;
                        continue;
                    }

                    err = err_res / std::abs(dt_trial);
                    ASSERT(base_type::m_cur_order >= 1, "The iend value obtained is not allowed.");

                    // EXPOKIT-style rejection loop: the Krylov subspace is
                    // dt-independent, so rejected steps are RESCORED on the
                    // existing subspace at the refined dt (no rebuild).  The
                    // loop monitors that refinement genuinely reduces the
                    // error rate: a rate that fails to respond to dt is the
                    // signature of an ill-conditioned biorthogonal error
                    // estimate (near-defective non-Hermitian Hessenberg), in
                    // which case we bail out to the eigenvector-free Pade
                    // propagation at the entry step rather than chasing the
                    // broken estimate down to denormal step sizes.
                    bool estimator_unreliable = !std::isfinite(err);
                    const real_type dt_entry = dt_trial;
                    real_type err_prev = err;
                    size_type reject_iters = 0;
                    size_type non_improving = 0;
                    while (!estimator_unreliable && err >= base_type::m_delta * base_type::m_eps)
                    {
                        if (++reject_iters > 10 || std::abs(dt_trial) < std::abs(dt) * real_type(1e-6))
                        {
                            estimator_unreliable = true;
                            break;
                        }
                        dt_trial_next = base_type::m_gamma * std::pow(base_type::m_eps / err, real_type(1.0) / real_type(base_type::m_cur_order)) * (dt_trial);
                        if (!std::isfinite(dt_trial_next) || std::abs(dt_trial_next) < 0.1 * std::abs(dt_trial))
                        {
                            dt_trial_next = 0.1 * dt_trial;
                        }
                        if (std::abs(dt_trial_next) > 10 * std::abs(dt_trial))
                        {
                            dt_trial_next = 10 * dt_trial;
                        }
                        dt_trial = round_step(dt_trial_next);

                        CALL_AND_HANDLE(err_res = base_type::local_error_estimate(std::abs(dt_trial), coeff / scale_factor), "Failed to compute local error estimate.");
                        err = err_res / std::abs(dt_trial);
                        if (!std::isfinite(err))
                        {
                            estimator_unreliable = true;
                            break;
                        }
                        // refinement must genuinely reduce the error rate
                        if (err >= real_type(0.9) * err_prev)
                        {
                            if (++non_improving >= 2)
                            {
                                estimator_unreliable = true;
                                break;
                            }
                        }
                        else
                        {
                            non_improving = 0;
                        }
                        err_prev = err;
                    }

                    save_state(x);
                    if (estimator_unreliable)
                    {
                        dt_trial = dt_entry;
                        CALL_AND_HANDLE(base_type::integrate_step_pade(x, dt_trial, coeff / scale_factor), "Failed to perform the Pade fallback integration step.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(base_type::integrate_step(x, dt_trial, coeff / scale_factor), "Failed to perform the integration step.");
                    }
                    if (!output_finite(x))
                    {
                        restore_state(x);
                        if (++stab_retries > 2)
                        {
                            RAISE_NUMERIC("Krylov sub-step produced a non-finite state that could not be stabilised.");
                        }
                        stab_scale *= real_type(1e-3);
                        ++count;
                        continue;
                    }
                    dt_completed += dt_trial;

                    // next trial step from the accepted step's error rate
                    dt_trial_next = base_type::m_gamma * std::pow(base_type::m_eps / (err > real_type(0) ? err : base_type::m_eps), real_type(1.0) / real_type(base_type::m_cur_order)) * (dt_trial);
                    if (!std::isfinite(dt_trial_next) || std::abs(dt_trial_next) < 0.1 * std::abs(dt_trial))
                    {
                        dt_trial_next = 0.1 * dt_trial;
                    }
                    if (std::abs(dt_trial_next) > 10 * std::abs(dt_trial))
                    {
                        dt_trial_next = 10 * dt_trial;
                    }
                    dt_trial = round_step(dt_trial_next);
                    if (std::abs(dt_trial + dt_completed) > std::abs(dt))
                    {
                        dt_trial = dt - dt_completed;
                    }
                    ++count;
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
                    CALL_AND_HANDLE(base_type::determine_order(x, dt_trial, coeff, scale_factor, nan_encountered, err_res, std::forward<Args>(args)...), "Failed to determine order");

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
