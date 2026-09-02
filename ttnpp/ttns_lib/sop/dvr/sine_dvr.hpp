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

#ifndef PYTTN_TTNS_LIB_SOP_DVR_SINE_DVR_HPP_
#define PYTTN_TTNS_LIB_SOP_DVR_SINE_DVR_HPP_

#include <cmath>

#include "dvr_basis.hpp"

namespace ttns
{
    namespace dvr
    {

        // The particle-in-a-box (sine) DVR of a coordinate confined to [a, b].
        template <typename T>
        class sine_dvr : public dvr_basis<T>
        {
        public:
            using base_type = dvr_basis<T>;

        protected:
            T m_a;
            T m_b;

            void compute()
            {
                try
                {
                    size_t N = this->m_grid.size();
                    T length = m_b - m_a;

                    for (size_t i = 1; i <= N; ++i)
                    {
                        this->m_grid(i - 1) = m_a + i * length / (N + 1.0);
                        this->m_weights(i - 1) = length / (N + 1.0);
                    }

                    linalg::matrix<T> U(N, N);
                    T unorm = std::sqrt(2.0 / (N + 1.0));
                    for (size_t n = 1; n <= N; ++n)
                    {
                        for (size_t m = 1; m <= N; ++m)
                        {
                            U(n - 1, m - 1) = unorm * std::sin(T(n) * T(m) * M_PI / (N + 1.0));
                        }
                    }

                    linalg::matrix<T> d1(N, N);
                    d1.fill_zeros();
                    for (size_t n = 1; n <= N; ++n)
                    {
                        for (size_t m = 1; m <= N; ++m)
                        {
                            if ((n + m) % 2 == 1)
                            {
                                T denom = T(n) * T(n) - T(m) * T(m);
                                d1(n - 1, m - 1) = (4.0 * T(n) * T(m)) / (length * denom);
                            }
                        }
                    }

                    linalg::matrix<T> d2(N, N);
                    d2.fill_zeros();
                    for (size_t n = 1; n <= N; ++n)
                    {
                        T k = T(n) * M_PI / length;
                        d2(n - 1, n - 1) = -(k * k);
                    }

                    CALL_AND_HANDLE(this->fbr_to_dvr(U, d1, this->m_d1), "Failed to form the sine DVR first derivative matrix.");
                    CALL_AND_HANDLE(this->fbr_to_dvr(U, d2, this->m_d2), "Failed to form the sine DVR second derivative matrix.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct sine dvr basis.");
                }
            }

        public:
            sine_dvr() : base_type(), m_a(0), m_b(1) {}

            sine_dvr(size_t N, T a, T b) : base_type(), m_a(a), m_b(b)
            {
                ASSERT(N >= 1, "Failed to construct sine dvr basis.  A sine DVR requires at least one point.");
                ASSERT(b > a, "Failed to construct sine dvr basis.  The sine DVR requires b > a.");
                CALL_AND_RETHROW(this->allocate(N));
                CALL_AND_RETHROW(compute());
            }

            sine_dvr(const sine_dvr &o) = default;
            sine_dvr(sine_dvr &&o) = default;

            sine_dvr &operator=(const sine_dvr &o) = default;
            sine_dvr &operator=(sine_dvr &&o) = default;

            std::string kind() const { return std::string("sine"); }

            // The lower end of the box.
            const T &a() const { return m_a; }
            // The upper end of the box.
            const T &b() const { return m_b; }

#ifdef CEREAL_LIBRARY_FOUND
        public:
            template <typename archive>
            void save(archive &ar) const
            {
                size_t N = this->m_grid.size();
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to serialise sine_dvr.  Failed to serialise the number of points.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("a", m_a)), "Failed to serialise sine_dvr.  Failed to serialise the lower bound.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("b", m_b)), "Failed to serialise sine_dvr.  Failed to serialise the upper bound.");
            }

            template <typename archive>
            void load(archive &ar)
            {
                size_t N = 0;
                CALL_AND_HANDLE(ar(cereal::make_nvp("npoints", N)), "Failed to deserialise sine_dvr.  Failed to deserialise the number of points.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("a", m_a)), "Failed to deserialise sine_dvr.  Failed to deserialise the lower bound.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("b", m_b)), "Failed to deserialise sine_dvr.  Failed to deserialise the upper bound.");
                if (N != 0)
                {
                    CALL_AND_RETHROW(this->allocate(N));
                    CALL_AND_RETHROW(compute());
                }
            }
#endif
        }; // class sine_dvr

    } // namespace dvr
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_DVR_SINE_DVR_HPP_
