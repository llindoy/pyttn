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

#ifndef PYTTN_TTNS_LIB_TTN_MS_TTN_MATRIX_HPP_
#define PYTTN_TTNS_LIB_TTN_MS_TTN_MATRIX_HPP_

#include "ttn.hpp"
#include "ms_ttn.hpp"

#include <string>
#include <vector>

namespace ttns
{

    // An nset x nset matrix of independent ttn<T,backend> objects sharing a common topology 
    template <typename T, typename backend = linalg::blas_backend>
    class ms_ttn_matrix
    {
    public:
        using ttn_type = ttn<T, backend>;
        using ms_ttn_type = ms_ttn<T, backend>;
        using size_type = std::size_t;

        ms_ttn_matrix() : m_nset(0) {}

        template <typename INTEGER, typename Alloc>
        ms_ttn_matrix(size_type nset, const ntree<INTEGER, Alloc> &topology)
            : m_nset(nset), m_topology(topology), m_data(nset * nset, ttn_type(topology))
        {
        }

        ms_ttn_matrix(size_type nset, const std::string &topology)
            : m_nset(nset), m_topology(topology), m_data(nset * nset, ttn_type(topology))
        {
        }

        size_type nset() const { return m_nset; }
        size_type size() const { return m_data.size(); }
        const ntree<size_type> &topology() const { return m_topology; }

        ttn_type &operator()(size_type i, size_type j)
        {
            ASSERT(i < m_nset && j < m_nset, "Failed to access ms_ttn_matrix element.  Index out of bounds.");
            return m_data[i * m_nset + j];
        }
        const ttn_type &operator()(size_type i, size_type j) const
        {
            ASSERT(i < m_nset && j < m_nset, "Failed to access ms_ttn_matrix element.  Index out of bounds.");
            return m_data[i * m_nset + j];
        }

        // Extract row i as a ms_ttn.
        ms_ttn_type row(size_type i) const
        {
            ASSERT(m_nset > 0, "Failed to extract row from ms_ttn_matrix.  The matrix is empty.");
            ASSERT(i < m_nset, "Failed to extract row from ms_ttn_matrix.  Index out of bounds.");
            ms_ttn_type out(m_nset, m_topology);
            for (size_type j = 0; j < m_nset; ++j)
            {
                out.set_slice(j, (*this)(i, j));
            }
            return out;
        }

        // Extract column j as a ms_ttn.
        ms_ttn_type column(size_type j) const
        {
            ASSERT(m_nset > 0, "Failed to extract column from ms_ttn_matrix.  The matrix is empty.");
            ASSERT(j < m_nset, "Failed to extract column from ms_ttn_matrix.  Index out of bounds.");
            ms_ttn_type out(m_nset, m_topology);
            for (size_type i = 0; i < m_nset; ++i)
            {
                out.set_slice(i, (*this)(i, j));
            }
            return out;
        }

        // Flatten the full nset x nset matrix into a single ms_ttn with nset*nset slices, row-major (slice index = i*nset + j)
        ms_ttn_type flatten() const
        {
            ASSERT(m_nset > 0, "Failed to flatten ms_ttn_matrix.  The matrix is empty.");
            ms_ttn_type out(m_nset * m_nset, m_topology);
            for (size_type i = 0; i < m_nset; ++i)
            {
                for (size_type j = 0; j < m_nset; ++j)
                {
                    out.set_slice(i * m_nset + j, (*this)(i, j));
                }
            }
            return out;
        }

    protected:
        size_type m_nset;
        ntree<size_type> m_topology;
        std::vector<ttn_type> m_data;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_MS_TTN_MATRIX_HPP_
