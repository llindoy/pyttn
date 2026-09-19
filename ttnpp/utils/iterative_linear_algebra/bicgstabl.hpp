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

#ifndef PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_BICGSTABL_HPP_
#define PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_BICGSTABL_HPP_

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

#include "preconditioners/preconditioners.hpp"

/**
 *  This file contains the functions required to solve a sparse system of linear
 * systems using the BiCGSTAB(l) algorithm. These functions act on the
 * underlying arrays of the tensors rather than on the Tensor objects themselves
 */

namespace utils
{

    template <typename T,
              template <typename, typename> class PCtype = preconditioner::identity,
              typename backend = linalg::blas_backend>
    class bicgstabl
    {
        using backend_type = backend;
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;

    protected:
        static_assert(std::is_base_of<preconditioner::preconditioner<T, backend>,
                                      PCtype<T, backend>>::value,
                      "Invalid preconditioner");
        PCtype<T, backend> _pc;

        size_t _L;
        size_t _N;
        linalg::matrix<T, backend> _u;
        linalg::matrix<T, backend> _r;
        linalg::vector<T, backend> _rtilde;

        linalg::vector<T> _gamma;
        linalg::vector<T> _gammap;
        linalg::vector<T> _gammapp;

        linalg::vector<T> _sigma;
        linalg::matrix<T> _tau;

        linalg::vector<real_type> m_residues;

        // the best iterate seen, returned when the solve does not converge, and the iterate at the start of
        // the outer iteration, for the stall test
        linalg::vector<T, backend> _xbest;
        linalg::vector<T, backend> _xprev;
        bool _rtilde_set = false;
        std::uint64_t _shadow_seed = 0x5eedULL;

        // relative residual tolerance: converged when ||b - A x|| <= tol ||b||
        real_type _tol = std::numeric_limits<real_type>::epsilon() * 1e3;
        size_t _max_iter = 20;
        // stop after this many consecutive outer iterations with
        // ||x_new - x|| <= stagnation_factor * eps * ||x||, the residual itself being no guide
        size_t _stagnation_iters = 3;
        real_type _stagnation_factor = 100;
        // how many times a solve may restart from a fresh shadow residual after a BiCG breakdown
        size_t _max_restarts = 5;

    public:
        bicgstabl() {}
        bicgstabl(size_t L, size_t N) { resize(L, N); }

        template <typename... Args>
        bicgstabl(size_t L, size_t N, Args &&...args)
            : _pc(std::forward<Args>(args)...)
        {
            resize(L, N);
        }

        bicgstabl(const bicgstabl &o) = default;
        bicgstabl(bicgstabl &&o) = default;

        bicgstabl &operator=(const bicgstabl &o) = default;
        bicgstabl &operator=(bicgstabl &&o) = default;

        template <typename... Args>
        void initialise_preconditioner(Args &&...args)
        {
            CALL_AND_RETHROW(_pc.initialise(std::forward<Args>(args)...));
        }

        const real_type &tol() const { return _tol; }
        real_type &tol() { return _tol; }

        const size_t &max_iter() const { return _max_iter; }
        size_t &max_iter() { return _max_iter; }

        const size_t &niter() const { return m_residues.size(); }

        const size_t &stagnation_iters() const { return _stagnation_iters; }
        size_t &stagnation_iters() { return _stagnation_iters; }
        const real_type &stagnation_factor() const { return _stagnation_factor; }
        real_type &stagnation_factor() { return _stagnation_factor; }
        // reseeding changes the shadow residual on the next solve
        void shadow_seed(std::uint64_t seed) { _shadow_seed = seed; _rtilde_set = false; }
        const size_t &max_restarts() const { return _max_restarts; }
        size_t &max_restarts() { return _max_restarts; }

        const linalg::vector<real_type> &residues() const { return m_residues; }
        const real_type &residue(size_t i) const
        {
            ASSERT(i < m_residues.size(), "Index out of bounds.");
            return m_residues[i];
        }

        void resize(size_t L, size_t N)
        {
            try
            {
                _L = L;
                _N = N;
                _u.resize(L + 1, N);
                _r.resize(L + 1, N);
                _rtilde.resize(N);
                _rtilde_set = false;

                _gamma.resize(L + 1);
                _gammap.resize(L + 1);
                _gammapp.resize(L + 1);
                _sigma.resize(L + 1);
                _tau.resize(L, L);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize bicgstab(l) engine.");
            }
        }

        void clear()
        {
            _L = 0;
            _N = 0;
            m_residues.clear();
            _u.clear();
            _r.clear();
            _rtilde.clear();
            _rtilde_set = false;
            _xbest.clear();
            _xprev.clear();
            _pc.clear();

            _gamma.clear();
            _gammap.clear();
            _gammapp.clear();
            _sigma.clear();
            _tau.clear();
        }

    public:
        // Solve A x = b to a RELATIVE residual ||b - A x|| <= tol ||b||, returning whether it
        // converged and otherwise leaving the best finite iterate in x.
        //
        // Beyond the textbook BiCGSTAB(l) (Sleijpen and Fokkema) this tests convergence after every
        // BiCG step, confirms it against the true residual b - A x, stops on a stagnated residual
        // rather than running to max_iter, uses a fixed seeded random shadow residual rather than
        // r_0, and scales every breakdown test to the norms of the vectors involved.
        template <typename vec_type, typename... Args>
        bool operator()(vec_type &x, const vec_type &b, Args &&...args)
        {
            try
            {
                ASSERT(b.size() == x.size(), "Failed to allocate vector.");
                if (_rtilde.size() != b.size())
                {
                    CALL_AND_HANDLE(this->resize(this->_L, x.size()), "Failed to resize bicgstabl object.");
                }
                if (m_residues.size() != _max_iter){m_residues.resize(_max_iter);}
                if (_xbest.size() != x.size()){CALL_AND_HANDLE(_xbest.resize(x.size()), "Failed to resize the best iterate buffer.");}
                if (_xprev.size() != x.size()){CALL_AND_HANDLE(_xprev.resize(x.size()), "Failed to resize the previous iterate buffer.");}

                const real_type eps = std::numeric_limits<real_type>::epsilon();
                const size_t L = _L;
                auto norm_of = [](const auto &v) -> real_type { return std::sqrt(std::abs(std::real(linalg::dot_product(linalg::conj(v), v)))); };

                real_type bnrm = norm_of(b);
                if (bnrm == 0){bnrm = 1.0;}
                const real_type thresh = _tol * bnrm;
                // a coefficient this small relative to the vectors it came from is round-off, not signal
                const real_type bd = real_type(100) * eps;

                // the preconditioned true residual of the current x, into _r[0]
                auto true_residual = [&]()
                {
                    auto a2p = _r[0].reinterpret_shape(x.shape());
                    CALL_AND_HANDLE(compute_action(x, a2p, std::forward<Args>(args)...), "Failed to evaluate the action on the iterate.");
                    CALL_AND_HANDLE(a2p = b - a2p, "Failed to compute the residual.");
                    CALL_AND_HANDLE(_pc.apply(a2p), "Failed to apply preconditioner.");
                };
                true_residual();

                // the shadow residual: a fixed random direction, the same for every call of a given size
                if (!_rtilde_set)
                {
                    std::uint64_t seed = _shadow_seed;
                    linalg::random_engine<backend> rng(seed);
                    CALL_AND_HANDLE(rng.fill_normal(_rtilde), "Failed to draw the shadow residual.");
                    const real_type rtnrm = norm_of(_rtilde);
                    if (rtnrm > real_type(0)){_rtilde *= (real_type(1.0) / rtnrm);}
                    _rtilde_set = true;
                }

                _u.fill_zeros();
                T rho = 1.0, alpha = 0.0, omega = 1.0;

                size_t iter = 0;
                size_t nres = 0;
                bool broken_down = false;
                bool converged = false;
                real_type rnorm = norm_of(_r[0]);
                real_type best = rnorm;
                CALL_AND_HANDLE(_xbest = x, "Failed to record the best iterate.");
                size_t stalled = 0;

                auto record_best = [&]()
                {
                    if (std::isfinite(rnorm) && rnorm < best)
                    {
                        best = rnorm;
                        CALL_AND_HANDLE(_xbest = x, "Failed to record the best iterate.");
                    }
                };
                // a tentative convergence holds only if the true residual agrees; otherwise the iteration
                // continues from the true residual
                auto confirm = [&]() -> bool
                {
                    true_residual();
                    rnorm = norm_of(_r[0]);
                    record_best();
                    return rnorm <= thresh;
                };
                // BiCG breakdown is a property of the shadow residual, not of the system, so restart
                // with a fresh random one; returns false once the restart budget is spent.
                size_t restarts = 0;
                auto restart = [&]() -> bool
                {
                    if (restarts >= _max_restarts || !std::isfinite(norm_of(x))){return false;}
                    ++restarts;
                    true_residual();
                    std::uint64_t seed = _shadow_seed + 7919ULL * restarts;
                    linalg::random_engine<backend> rng(seed);
                    CALL_AND_HANDLE(rng.fill_normal(_rtilde), "Failed to draw the shadow residual.");
                    const real_type rtnrm = norm_of(_rtilde);
                    if (rtnrm > real_type(0)){_rtilde *= (real_type(1.0) / rtnrm);}
                    _rtilde_set = false;   // the next solve draws its own shadow again
                    _u.fill_zeros();
                    rho = T(1.0); alpha = T(0.0); omega = T(1.0);
                    rnorm = norm_of(_r[0]);
                    record_best();
                    return true;
                };
                auto finish = [&](bool ok) -> bool
                {
                    m_residues.resize(nres);
                    if (!ok || !std::isfinite(rnorm)){CALL_AND_HANDLE(x = _xbest, "Failed to restore the best iterate.");}
                    return ok;
                };

                if (rnorm <= thresh){return finish(true);}

                while (iter < _max_iter && !broken_down && !converged)
                {
                    if (!std::isfinite(rnorm)){break;}
                    m_residues[nres++] = rnorm;
                    CALL_AND_HANDLE(_xprev = x, "Failed to record the iterate.");
                    rho = -omega * rho;

                    // the BiCG part of the iteration
                    bool restarted = false;
                    for (size_t j = 0; j < L; ++j)
                    {
                        T rho1 = linalg::dot_product(linalg::conj(_rtilde), _r[j]);
                        // beta divides by the previous rho: its vanishing (r orthogonal to rtilde) is the
                        // BiCG breakdown, and dividing by an exact zero would make x nan
                        if (std::abs(rho) <= bd * norm_of(_r[j]))
                        {
                            if (restart()){restarted = true; break;}
                            logging::warn("bicgstab(l): the BiCG coefficient rho vanished and the restart budget is spent; stopping with the best iterate.");
                            broken_down = true;
                            break;
                        }
                        T beta = alpha * rho1 / rho;
                        rho = rho1;

                        for (size_t i = 0; i <= j; ++i){_u[i] = _r[i] - beta * _u[i];}

                        auto ruj = _u[j].reinterpret_shape(x.shape());
                        auto rujp = _u[j + 1].reinterpret_shape(x.shape());
                        CALL_AND_HANDLE(compute_action(ruj, rujp, std::forward<Args>(args)...), "Failed to evaluate the action on the search direction.");
                        CALL_AND_HANDLE(_pc.apply(rujp), "Failed to apply preconditioner.");

                        T temp = linalg::dot_product(linalg::conj(_rtilde), _u[j + 1]);
                        if (std::abs(temp) <= bd * norm_of(_u[j + 1]))
                        {
                            if (restart()){restarted = true; break;}
                            logging::warn("bicgstab(l): the search direction is orthogonal to the shadow residual and the restart budget is spent; stopping with the best iterate.");
                            broken_down = true;
                            break;
                        }
                        alpha = rho / temp;

                        for (size_t i = 0; i <= j; ++i){_r[i] -= alpha * _u[i + 1];}

                        auto rrj = _r[j].reinterpret_shape(x.shape());
                        auto rrjp = _r[j + 1].reinterpret_shape(x.shape());
                        CALL_AND_HANDLE(compute_action(rrj, rrjp, std::forward<Args>(args)...), "Failed to evaluate the action on the residual.");
                        CALL_AND_HANDLE(_pc.apply(rrjp), "Failed to apply preconditioner.");

                        x += alpha * _u[0];

                        // x and r_0 are consistent here, so convergence can be declared mid-cycle
                        rnorm = norm_of(_r[0]);
                        record_best();
                        if (rnorm <= thresh && confirm()){converged = true; break;}
                    }
                    if (broken_down || converged){break;}
                    if (restarted){++iter; continue;}

                    // the minimal residual part of the iteration
                    bool residual_collapsed = false;
                    for (size_t j = 1; j <= L; ++j)
                    {
                        for (size_t i = 1; i < j; ++i)
                        {
                            T tv = linalg::dot_product(linalg::conj(_r[i]), _r[j]) / _sigma[i];
                            _tau(j - 1, i - 1) = tv;
                            _r[j] -= tv * _r[i];
                        }
                        _sigma[j] = linalg::dot_product(linalg::conj(_r[j]), _r[j]);
                        // a residual this small relative to the right hand side is zero: A r_{j-1} vanished
                        if (std::abs(_sigma[j]) <= (bd * bnrm) * (bd * bnrm)){residual_collapsed = true; break;}
                        _gammap[j] = linalg::dot_product(linalg::conj(_r[j]), _r[0]) / _sigma[j];
                    }
                    if (residual_collapsed)
                    {
                        // the polynomial part cannot be formed; the true residual decides
                        converged = confirm();
                        if (!converged){broken_down = true;}
                        break;
                    }

                    _gamma[L] = _gammap[L];
                    omega = _gamma[L];
                    for (size_t j = L - 1; j >= 1; --j)
                    {
                        _gamma[j] = _gammap[j];
                        for (size_t i = j + 1; i <= L; ++i){_gamma[j] -= _tau(i - 1, j - 1) * _gamma[i];}
                    }
                    for (size_t j = 1; j < L; ++j)
                    {
                        _gammapp[j] = _gamma[j + 1];
                        for (size_t i = j + 1; i < L; ++i){_gammapp[j] += _tau(i - 1, j - 1) * _gamma[i + 1];}
                    }

                    x += _gamma[1] * _r[0];
                    _r[0] -= _gammap[L] * _r[L];
                    _u[0] -= _gamma[L] * _u[L];
                    for (size_t j = 1; j < L; ++j)
                    {
                        _u[0] -= _gamma[j] * _u[j];
                        x += _gammapp[j] * _r[j];
                        _r[0] -= _gammap[j] * _r[j];
                    }
                    ++iter;

                    rnorm = norm_of(_r[0]);
                    record_best();
                    if (rnorm <= thresh){converged = confirm(); if (converged){break;}}
                    // the stall test: the whole outer iteration moved x by less than round-off
                    CALL_AND_HANDLE(_xprev -= x, "Failed to form the iterate update.");
                    const real_type dx = norm_of(_xprev), xn = norm_of(x);
                    if (dx <= _stagnation_factor * eps * xn){++stalled;} else {stalled = 0;}
                    if (stalled >= _stagnation_iters)
                    {
                        // one last look at the true residual, which may be better than the recursion says
                        if (confirm()){converged = true;}
                        break;
                    }
                }
                return finish(converged);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to solve linear system of equations using bicgstab(l) algorithm.");
            }
        }

    protected:
        // action of a matrix on a vector
        template <typename vec_type, typename mat_type, typename res_type>
        typename std::enable_if<linalg::is_dense_tensor<vec_type>::value &&
                                    linalg::is_linalg_object<mat_type>::value,
                                void>::type
        compute_action(const vec_type &vec, res_type &r, const mat_type &mat)
        {
            CALL_AND_RETHROW(r = mat * vec);
        }

        template <typename vtype, typename vec_type, typename mat_type,
                  typename res_type>
        typename std::enable_if<linalg::is_number<vtype>::value &&
                                    linalg::is_dense_tensor<vec_type>::value &&
                                    linalg::is_linalg_object<mat_type>::value,
                                void>::type
        compute_action(const vec_type &vec, res_type &r, const vtype &v,
                       const mat_type &mat)
        {
            CALL_AND_RETHROW(r = v * mat * vec);
        }

        // action of a function on a vector
        template <typename vec_type, typename res_type, typename Func,
                  typename... Args>
        typename std::enable_if<linalg::is_dense_tensor<vec_type>::value &&
                                    !linalg::is_linalg_object<Func>::value,
                                void>::type
        compute_action(const vec_type &vec, res_type &r, Func &&f, Args &&...args)
        {
            CALL_AND_RETHROW(f(vec, std::forward<Args>(args)..., r))
        }
    };

} // namespace utils

#endif // PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_BICGSTABL_HPP_
