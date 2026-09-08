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

#include <array>
#include <map>
#include <set>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

#include "operator_contraction_info.hpp"
#include "term_partition.hpp"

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
            clear_pattern_index();
        }

        void set_terms(const container_type &o)
        {
            m_terms.clear();
            m_terms.resize(o.size());
            for (size_t i = 0; i < o.size(); ++i){m_terms[i] = o[i];}
            build_pattern_index();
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

        /// Whether pattern has been built since last clear/construction
        bool has_pattern_index() const { return m_pattern_index_built; }

        /// spf-side pattern groups
        const std::vector<pattern_group> &pattern_groups() const { return m_pattern_groups; }

        /// mf-side pattern groups
        const std::vector<pattern_group> &mf_pattern_groups() const { return m_mf_pattern_groups; }

        /// {ind, i} pairs whose spf_indexing()[i] is the empty pattern (e.g. identity)
        const std::vector<std::array<size_type, 2>> &identity_spf_members() const { return m_identity_spf_members; }

        /// {ind, it} pairs whose mf_indexing()[it].sibling_indices() is empty (e.g. identity)
        const std::vector<std::array<size_type, 2>> &identity_mf_members() const { return m_identity_mf_members; }

        /// Rebuild the pattern indexing using the current terms
        void build_pattern_index()
        {
            m_pattern_groups.clear();
            m_identity_spf_members.clear();
            m_mf_pattern_groups.clear();
            m_identity_mf_members.clear();

            std::map<std::vector<size_type>, size_type> spf_lookup;
            std::map<size_type, std::map<std::vector<size_type>, size_type>> mf_lookup;

            for (size_type ind = 0; ind < m_terms.size(); ++ind)
            {
                const auto &t = m_terms[ind];

                if (t.is_identity_spf())
                {
                    for (size_type i = 0; i < t.spf_coeff().size(); ++i){m_identity_spf_members.push_back({{ind, i}});}
                }

                //setup spf term patterns
                for (size_type i = 0; i < (t.is_identity_spf() ? size_type(0) : t.nspf_terms()); ++i)
                {
                    const auto &subterm = t.spf_indexing()[i];
                    if (subterm.empty())
                    {
                        m_identity_spf_members.push_back({{ind, i}});
                        continue;
                    }
                    std::vector<size_type> modes;
                    modes.reserve(subterm.size());
                    for (const auto &mc : subterm){modes.push_back(mc[0]);}

                    size_type gid;
                    auto it = spf_lookup.find(modes);
                    if (it == spf_lookup.end())
                    {
                        gid = m_pattern_groups.size();
                        pattern_group pg;
                        pg.modes = modes;
                        m_pattern_groups.push_back(std::move(pg));
                        spf_lookup.emplace(std::move(modes), gid);
                    }
                    else{gid = it->second;}

                    auto &group = m_pattern_groups[gid];
                    group.members.push_back({{ind, i}});
                    for (const auto &mc : subterm){group.term_index.push_back(mc[1]);}
                }

                //set up mf term patterns
                for (size_type it2 = 0; it2 < t.nmf_terms(); ++it2)
                {
                    const auto &mfi = t.mf_indexing()[it2];
                    const auto &sib = mfi.sibling_indices();
                    if (sib.empty())
                    {
                        m_identity_mf_members.push_back({{ind, it2}});
                        continue;
                    }
                    std::vector<size_type> modes;
                    modes.reserve(sib.size());
                    for (const auto &mc : sib){modes.push_back(mc[0]);}
                    size_type parent = mfi.parent_index();

                    auto &parent_map = mf_lookup[parent];
                    size_type gid;
                    auto pit = parent_map.find(modes);
                    if (pit == parent_map.end())
                    {
                        gid = m_mf_pattern_groups.size();
                        pattern_group pg;
                        pg.modes = modes;
                        pg.parent_index = parent;
                        m_mf_pattern_groups.push_back(std::move(pg));
                        parent_map.emplace(std::move(modes), gid);
                    }
                    else{gid = pit->second;}

                    auto &group = m_mf_pattern_groups[gid];
                    group.members.push_back({{ind, it2}});
                    for (const auto &mc : sib){group.term_index.push_back(mc[1]);}
                }
            }

            m_pattern_index_built = true;
        }

        // chunk the sets of spf patterns into batches of a maximum size
        term_partition partition(size_type batch_size) const
        {
            return partition_groups(m_pattern_groups, m_identity_spf_members.size(), batch_size);
        }

        // chunk the sets of mf patterns into batches of a maximum size
        term_partition mf_partition(size_type batch_size) const
        {
            return partition_groups(m_mf_pattern_groups, m_identity_mf_members.size(), batch_size);
        }

        std::vector<term_incidence_entry> term_incidence() const
        {
            std::vector<term_incidence_entry> result(m_terms.size());
            for (size_type ind = 0; ind < m_terms.size(); ++ind)
            {
                const auto &t = m_terms[ind];
                auto &entry = result[ind];

                std::set<size_type> parents;
                for (size_type it2 = 0; it2 < t.nmf_terms(); ++it2){parents.insert(t.mf_indexing()[it2].parent_index());}
                entry.parent_indices.assign(parents.begin(), parents.end());

                std::set<std::array<size_type, 2>> terms;
                for (size_type i = 0; i < t.nspf_terms(); ++i)
                {
                    for (const auto &mc : t.spf_indexing()[i]){terms.insert(mc);}
                }
                entry.child_terms.assign(terms.begin(), terms.end());
            }
            return result;
        }

    protected:
        void clear_pattern_index()
        {
            m_pattern_groups.clear();
            m_identity_spf_members.clear();
            m_mf_pattern_groups.clear();
            m_identity_mf_members.clear();
            m_pattern_index_built = false;
        }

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
            if (archive::is_loading::value)
            {
                build_pattern_index();
            }
        }
#endif

    protected:
        std::vector<term_type> m_terms;

        bool m_pattern_index_built = false;
        std::vector<pattern_group> m_pattern_groups;
        std::vector<std::array<size_type, 2>> m_identity_spf_members;
        std::vector<pattern_group> m_mf_pattern_groups;
        std::vector<std::array<size_type, 2>> m_identity_mf_members;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_SPARSE_SECTION_HPP_
