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

#ifndef PYTTN_TTNS_LIB_SOP_DVR_LEGENDRE_DVR_HPP_
#define PYTTN_TTNS_LIB_SOP_DVR_LEGENDRE_DVR_HPP_

#include <cmath>

#include "dvr_basis.hpp"
#include <utils/orthopol.hpp>

namespace ttns
{
    namespace dvr
    {

        // The Gauss-Legendre DVR of a coordinate confined to [-1, 1].
        // The FBR is the set of normalised Legendre polynomialc
        template <typename T>
        class legendre_dvr : public dvr_basis<T>
        {
        public:
            using base_type = dvr_basis<T>;

        protected:
            void compute()
            {
                try
                {
                    size_t N = this->m_grid.size();

                    utils::orthopol<T> poly;
                    CALL_AND_HANDLE(utils::legendre_polynomial(poly, N), "Failed to construct the Legendre polynomial recurrence.");

                    // Golub-Welsch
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
                    CALL_AND_HANDLE(solver(J, vals, vecs), "Failed to evaluate the Gauss-Legendre nodes and weights.");

                    // the integral of the unit weight function over [-1, 1]
                    T p0 = 2.0;

                    linalg::matrix<T> U(N, N);
                    for (size_t i = 0; i < N; ++i)
                    {
                        this->m_grid(i) = vals(i);
                        this->m_weights(i) = p0 * vecs(0, i) * vecs(0, i);
                        T sign = (vecs(0, i) < T(0)) ? T(-1) : T(1);
                        for (size_t l = 0; l < N; ++l)
                        {
                            U(l, i) = sign * vecs(l, i);
                        }
                    }

                    linalg::matrix<T> d1(N, N);
                    d1.fill_zeros();
                    for (size_t l = 0; l < N; ++l)
                    {
                        for (size_t m = l + 1; m < N; ++m)
                        {
                            if ((m - l) % 2 == 1)
                            {
                                d1(l, m) = std::sqrt((2.0 * l + 1.0) * (2.0 * m + 1.0));
                            }
                        }
                    }

                    linalg::matrix<T> d2;
                    CALL_AND_HANDLE(this->multiply(d1, d1, d2), "Failed to form the legendre FBR second derivative matrix.");

                    CALL_AND_HANDLE(this->fbr_to_dvr(U, d1, this->m_d1), "Failed to form the legendre DVR first derivative matrix.");
                    CALL_AND_HANDLE(this->fbr_to_dvr(U, d2, this->m_d2), "Failed to form the legendre DVR second derivative matrix.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct legendre dvr basis.");
                }
            }

        public:
            legendre_dvr() : base_type() {}

            legendre_dvr(size_t N) : base_type()
            {
                ASSERT(N >= 1, "Failed to construct legendre dvr basis.  A legendre DVR requires at least one point.");
                CALL_AND_RETHROW(this->allocate(N));
                CALL_AND_RETHROW(compute());
            }

            legendre_dvr(const legendre_dvr &o) = default;
            legendre_dvr(legendre_dvr &&o) = default;

            legendre_dvr &operator=(const legendre_dvr &o) = default;
            legendre_dvr &operator=(legendre_dvr &&o) = default;

            std::string kind() const { return std::string("legendre"); }

#ifdef CEREAL_LIBRARY_FOUND
        public:
            template <typename archive>
            void save(archive &ar) const
            {
                size_t N = this->m_grid.size();
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to serialise legendre_dvr.  Failed to serialise the number of points.");
            }

            template <typename archive>
            void load(archive &ar)
            {
                size_t N = 0;
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to deserialise legendre_dvr.  Failed to deserialise the number of points.");
                if (N != 0)
                {
                    CALL_AND_RETHROW(this->allocate(N));
                    CALL_AND_RETHROW(compute());
                }
            }
#endif
        }; // class legendre_dvr

    } // namespace dvr
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_DVR_LEGENDRE_DVR_HPP_
