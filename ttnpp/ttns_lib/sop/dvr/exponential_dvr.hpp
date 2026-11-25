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

#ifndef PYTTN_TTNS_LIB_SOP_DVR_EXPONENTIAL_DVR_HPP_
#define PYTTN_TTNS_LIB_SOP_DVR_EXPONENTIAL_DVR_HPP_

#include <cmath>

#include "dvr_basis.hpp"

namespace ttns
{
    namespace dvr
    {

        // The periodic (exponential) DVR of an angular coordinate on [origin, origin + L).
        template <typename T>
        class exponential_dvr : public dvr_basis<T>
        {
        public:
            using base_type = dvr_basis<T>;

        protected:
            T m_length;
            T m_origin;

            void compute()
            {
                try
                {
                    size_t N = this->m_grid.size();

                    for (size_t j = 0; j < N; ++j)
                    {
                        this->m_grid(j) = m_origin + j * m_length / N;
                        this->m_weights(j) = m_length / N;
                    }

                    for (size_t j = 0; j < N; ++j)
                    {
                        for (size_t k = 0; k < N; ++k)
                        {
                            if (j == k)
                            {
                                this->m_d1(j, k) = 0.0;
                                this->m_d2(j, k) = -(M_PI * M_PI / (3.0 * m_length * m_length)) * (T(N) * T(N) - 1.0);
                            }
                            else
                            {
                                T d = T(j) - T(k);
                                T sign = ((j + k) % 2 == 0) ? 1.0 : -1.0;
                                T s = std::sin(M_PI * d / N);
                                T c = std::cos(M_PI * d / N);
                                this->m_d1(j, k) = (M_PI / m_length) * sign / s;
                                this->m_d2(j, k) = -(2.0 * M_PI * M_PI / (m_length * m_length)) * sign * c / (s * s);
                            }
                        }
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct exponential dvr basis.");
                }
            }

        public:
            exponential_dvr() : base_type(), m_length(2.0 * M_PI), m_origin(0) {}

            exponential_dvr(size_t N, T length = T(2.0 * M_PI), T origin = T(0)) : base_type(), m_length(length), m_origin(origin)
            {
                ASSERT(N >= 3 && N % 2 == 1, "Failed to construct exponential dvr basis.  An exponential DVR requires an odd number of points >= 3.");
                ASSERT(length > 0, "Failed to construct exponential dvr basis.  The period must be positive.");
                CALL_AND_RETHROW(this->allocate(N));
                CALL_AND_RETHROW(compute());
            }

            exponential_dvr(const exponential_dvr &o) = default;
            exponential_dvr(exponential_dvr &&o) = default;

            exponential_dvr &operator=(const exponential_dvr &o) = default;
            exponential_dvr &operator=(exponential_dvr &&o) = default;

            std::string kind() const { return std::string("exponential"); }

            // The period of the coordinate.
            const T &length() const { return m_length; }
            // The lower end of the period.
            const T &origin() const { return m_origin; }

#ifdef CEREAL_LIBRARY_FOUND
        public:
            template <typename archive>
            void save(archive &ar) const
            {
                size_t N = this->m_grid.size();
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to serialise exponential_dvr.  Failed to serialise the number of points.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("length", m_length)), "Failed to serialise exponential_dvr.  Failed to serialise the period.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("origin", m_origin)), "Failed to serialise exponential_dvr.  Failed to serialise the origin.");
            }

            template <typename archive>
            void load(archive &ar)
            {
                size_t N = 0;
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to deserialise exponential_dvr.  Failed to deserialise the number of points.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("length", m_length)), "Failed to deserialise exponential_dvr.  Failed to deserialise the period.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("origin", m_origin)), "Failed to deserialise exponential_dvr.  Failed to deserialise the origin.");
                if (N != 0)
                {
                    CALL_AND_RETHROW(this->allocate(N));
                    CALL_AND_RETHROW(compute());
                }
            }
#endif
        }; // class exponential_dvr

    } // namespace dvr
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_DVR_EXPONENTIAL_DVR_HPP_
