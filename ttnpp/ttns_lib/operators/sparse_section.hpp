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

#ifndef PYTTN_TTNS_LIB_OPERATORS_SPARSE_SECTION_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_SPARSE_SECTION_HPP_

#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

#include "operator_contraction_info.hpp"

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{
    //sparse section of a nodes sum-of-product operator
    template <typename T>
    class sparse_section
    {
    public:
        using term_type = operator_contraction_info<T>;
        using real_type = typename linalg::get_real_type<T>::type;
        using container_type = std::vector<term_type>;
        using iterator = typename container_type::iterator;
        using const_iterator = typename container_type::const_iterator;
        using size_type = size_t;

        sparse_section() {}
        sparse_section(const sparse_section &o) = default;
        sparse_section(sparse_section &&o) = default;
        sparse_section &operator=(const sparse_section &o) = default;
        sparse_section &operator=(sparse_section &&o) = default;
        ~sparse_section() {}

        void clear()
        {
            m_terms.clear();
        }

        void set_terms(const container_type &o)
        {
            m_terms.clear();
            m_terms.resize(o.size());
            for (size_t i = 0; i < o.size(); ++i){m_terms[i] = o[i];}
        }

        size_t nterms() const { return m_terms.size(); }
        bool empty() const { return m_terms.empty(); }

        const term_type &term(size_t i) const
        {
            ASSERT(i < m_terms.size(), "Index out of bounds.");
            return m_terms[i];
        }
        term_type &term(size_t i)
        {
            ASSERT(i < m_terms.size(), "Index out of bounds.");
            return m_terms[i];
        }

        const term_type &operator[](size_t i) const { return term(i); }
        term_type &operator[](size_t i) { return term(i); }

        T coeff_at(size_t i) const { return term(i).coeff(); }
        bool is_identity_spf_at(size_t i) const { return term(i).is_identity_spf(); }
        bool is_identity_mf_at(size_t i) const { return term(i).is_identity_mf(); }
        bool is_time_dependent_at(size_t i) const { return term(i).is_time_dependent(); }

        /// True if any term carries a time dependent coefficient expression.
        bool is_time_dependent() const
        {
            for (const auto &t : m_terms)
            {
                if (t.is_time_dependent()){return true;}
            }
            return false;
        }

        /// Re-evaluate every term's coefficient expressions at time t.
        void update_coefficients(real_type t, bool force_update)
        {
            for (size_t i = 0; i < m_terms.size(); ++i){m_terms[i].update_coefficients(t, force_update);}
        }

        /// The total number of primitive single particle operator factors held here.
        size_t nnz() const
        {
            size_t ret = 0;
            for (const auto &t : m_terms){ret += t.nspf_terms();}
            return ret;
        }

        const container_type &terms() const { return m_terms; }
        container_type &terms() { return m_terms; }

        iterator begin() { return m_terms.begin(); }
        iterator end() { return m_terms.end(); }
        const_iterator begin() const { return m_terms.begin(); }
        const_iterator end() const { return m_terms.end(); }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize_fields(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("terms", m_terms)), "Failed to serialise operator node payload.  Error when serialising the terms.");
        }

        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_RETHROW(serialize_fields(ar));
        }
#endif

    protected:
        std::vector<term_type> m_terms;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_SPARSE_SECTION_HPP_
