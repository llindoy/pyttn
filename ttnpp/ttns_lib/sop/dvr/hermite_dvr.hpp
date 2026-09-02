/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

#ifndef PYTTN_TTNS_LIB_SOP_DVR_HERMITE_DVR_HPP_
#define PYTTN_TTNS_LIB_SOP_DVR_HERMITE_DVR_HPP_

#include <cmath>

#include "dvr_basis.hpp"
#include <utils/orthopol.hpp>

namespace ttns
{
    namespace dvr
    {

        // The harmonic oscillator (Gauss-Hermite) DVR of an unbounded coordinate.
        // The FBR is the set of the lowest N harmonic oscillator eigenfunctions
        template <typename T>
        class hermite_dvr : public dvr_basis<T>
        {
        public:
            using base_type = dvr_basis<T>;

        protected:
            T m_q0;
            T m_scale;

            void compute()
            {
                try
                {
                    size_t N = this->m_grid.size();

                    utils::orthopol<T> poly;
                    CALL_AND_HANDLE(utils::hermite_polynomial(poly, N), "Failed to construct the Hermite polynomial recurrence.");

                    // Golub-Welsch.
                    linalg::symmetric_tridiagonal_matrix<T> J(N, N);
                    for (size_t i = 0; i < N; ++i)
                    {
                        J(i, i) = poly.alpha(i);
                        if (i + 1 < N)
                        {
                            J(i, i + 1) = poly.beta(i);
                        }
                    }

                    linalg::eigensolver<linalg::symmetric_tridiagonal_matrix<T>> solver(N);
                    linalg::vector<T> vals(N);
                    linalg::matrix<T> vecs(N, N);
                    CALL_AND_HANDLE(solver(J, vals, vecs), "Failed to evaluate the Gauss-Hermite nodes and weights.");

                    // the integral of the exp(-t^2) weight function
                    T logp0 = 0.5 * std::log(M_PI);

                    linalg::matrix<T> U(N, N);
                    for (size_t i = 0; i < N; ++i)
                    {
                        T t = vals(i);
                        this->m_grid(i) = m_q0 + t / m_scale;

                        this->m_weights(i) = std::exp(logp0 + 2.0 * std::log(std::abs(vecs(0, i))) + t * t - std::log(m_scale));

                        T sign = (vecs(0, i) < T(0)) ? T(-1) : T(1);
                        for (size_t n = 0; n < N; ++n)
                        {
                            U(n, i) = sign * vecs(n, i);
                        }
                    }

                    // the FBR derivative matrices, d1 = lambda (a - adag)/sqrt(2) and
                    // d2 = lambda^2 (a - adag)^2/2
                    linalg::matrix<T> d1(N, N);
                    d1.fill_zeros();
                    for (size_t i = 0; i + 1 < N; ++i)
                    {
                        d1(i, i + 1) = std::sqrt((i + 1.0) / 2.0) * m_scale;
                        d1(i + 1, i) = -std::sqrt((i + 1.0) / 2.0) * m_scale;
                    }

                    linalg::matrix<T> d2(N, N);
                    d2.fill_zeros();
                    for (size_t i = 0; i < N; ++i)
                    {
                        d2(i, i) = -(2.0 * i + 1.0) / 2.0 * (m_scale * m_scale);
                    }
                    for (size_t i = 0; i + 2 < N; ++i)
                    {
                        T v = 0.5 * std::sqrt((i + 1.0) * (i + 2.0)) * (m_scale * m_scale);
                        d2(i, i + 2) = v;
                        d2(i + 2, i) = v;
                    }

                    CALL_AND_HANDLE(this->fbr_to_dvr(U, d1, this->m_d1), "Failed to form the hermite DVR first derivative matrix.");
                    CALL_AND_HANDLE(this->fbr_to_dvr(U, d2, this->m_d2), "Failed to form the hermite DVR second derivative matrix.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct hermite dvr basis.");
                }
            }

        public:
            hermite_dvr() : base_type(), m_q0(0), m_scale(1) {}

            hermite_dvr(size_t N, T q0 = T(0), T scale = T(1)) : base_type(), m_q0(q0), m_scale(scale)
            {
                ASSERT(N >= 2, "Failed to construct hermite dvr basis.  A hermite DVR requires at least two points.");
                ASSERT(scale > 0, "Failed to construct hermite dvr basis.  The hermite DVR scale must be positive.");
                CALL_AND_RETHROW(this->allocate(N));
                CALL_AND_RETHROW(compute());
            }

            hermite_dvr(const hermite_dvr &o) = default;
            hermite_dvr(hermite_dvr &&o) = default;

            hermite_dvr &operator=(const hermite_dvr &o) = default;
            hermite_dvr &operator=(hermite_dvr &&o) = default;

            static hermite_dvr from_mass_frequency(size_t N, T mass, T omega, T q0 = T(0))
            {
                ASSERT(mass > 0 && omega > 0, "Failed to construct hermite dvr basis.  The mass and frequency must be positive.");
                CALL_AND_RETHROW(return hermite_dvr(N, q0, std::sqrt(mass * omega)));
            }

            std::string kind() const { return std::string("hermite"); }

            // The centre of the reference oscillator.
            const T &q0() const { return m_q0; }
            // The inverse length parameter of the reference oscillator.
            const T &scale() const { return m_scale; }

#ifdef CEREAL_LIBRARY_FOUND
        public:
            template <typename archive>
            void save(archive &ar) const
            {
                size_t N = this->m_grid.size();
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to serialise hermite_dvr.  Failed to serialise the number of points.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("q0", m_q0)), "Failed to serialise hermite_dvr.  Failed to serialise the centre.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("scale", m_scale)), "Failed to serialise hermite_dvr.  Failed to serialise the scale.");
            }

            template <typename archive>
            void load(archive &ar)
            {
                size_t N = 0;
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to deserialise hermite_dvr.  Failed to deserialise the number of points.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("q0", m_q0)), "Failed to deserialise hermite_dvr.  Failed to deserialise the centre.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("scale", m_scale)), "Failed to deserialise hermite_dvr.  Failed to deserialise the scale.");
                if (N != 0)
                {
                    CALL_AND_RETHROW(this->allocate(N));
                    CALL_AND_RETHROW(compute());
                }
            }
#endif
        }; // class hermite_dvr

    } // namespace dvr
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_DVR_HERMITE_DVR_HPP_
