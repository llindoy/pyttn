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

#ifndef PYTTN_TTNS_LIB_OPERATORS_DENSE_SECTION_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_DENSE_SECTION_HPP_

#include <type_traits>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{

    //class representing the dense section of a nodes ttno representation.
    //The coefficients are stored as a purely numeric core W[r_1..r_k, w] flattened
    //row-major into a (prod child_ranks) x width matrix, where r_1..r_k index the
    //child operator grid and w indexes the output (mean field) width.
    template <typename T, typename backend = linalg::blas_backend>
    class dense_section
    {
    public:
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;
        using matrix_type = linalg::matrix<T, backend>;

        dense_section() {}
        dense_section(const dense_section &o) = default;
        dense_section(dense_section &&o) = default;
        dense_section &operator=(const dense_section &o) = default;
        dense_section &operator=(dense_section &&o) = default;
        ~dense_section() {}

        void clear()
        {
            m_coefficients.clear();
            m_child_ranks.clear();
            m_mf_width = 0;
        }

        /// Number of output indices the section contributes to the node's term list.
        size_t width() const { return m_coefficients.size() == 0 ? 0 : m_coefficients.shape(1); }

        /// Number of rows of the child operator grid, i.e. prod(child_ranks()).
        size_t nrows() const { return m_coefficients.size() == 0 ? 0 : m_coefficients.shape(0); }

        bool empty() const { return width() == 0; }

        /// Number of dense mean field indices this node exposes to its parent.
        size_t mf_width() const { return m_mf_width; }
        void set_mf_width(size_t w) { m_mf_width = w; }

        /// Per child mode, how many single particle operators the grid spans.
        const std::vector<size_t> &child_ranks() const { return m_child_ranks; }

        /// The (prod child_ranks) x width block of combination weights.
        const matrix_type &coefficients() const { return m_coefficients; }
        matrix_type &coefficients() { return m_coefficients; }

        /// Install an already evaluated coefficient block.
        void set(const matrix_type &coefficients, const std::vector<size_t> &child_ranks)
        {
            size_t expected_rows = grid_size(child_ranks);
            ASSERT(coefficients.shape(0) == expected_rows, "Failed to set dense section.  Row dimension is not the product of child_dense_dims.");
            m_coefficients = coefficients;
            m_child_ranks = child_ranks;
        }

        static inline size_t grid_size(const std::vector<size_t> &child_ranks)
        {
            size_t ret = 1;
            for (auto d : child_ranks){ret *= d;}
            return ret;
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize_fields(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense", m_coefficients)), "Failed to serialise operator node payload.  Error when serialising the dense section.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense_child_dims", m_child_ranks)), "Failed to serialise operator node payload.  Error when serialising the dense section's child dims.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense_mf_width", m_mf_width)), "Failed to serialise operator node payload.  Error when serialising the dense section's mean field width.");
        }

        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_RETHROW(serialize_fields(ar));
        }
#endif

    protected:
        // The (prod m_child_ranks) x width block of combination weights.
        matrix_type m_coefficients;
        // Per child mode, the number of single particle operators the grid spans.
        std::vector<size_t> m_child_ranks;
        // Number of dense mean field indices exposed to the parent.
        size_t m_mf_width = 0;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_DENSE_SECTION_HPP_
