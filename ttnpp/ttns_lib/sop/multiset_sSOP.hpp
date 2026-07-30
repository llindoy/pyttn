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

#ifndef PYTTN_TTNS_LIB_SOP_MULTISET_SSOP_HPP_
#define PYTTN_TTNS_LIB_SOP_MULTISET_SSOP_HPP_

#include "sSOP.hpp"

#include <map>
#include <tuple>
#include <vector>
#include <string>

namespace ttns
{

    template <typename T>
    class multiset_sSOP;
    template <typename T>
    std::ostream &operator<<(std::ostream &os, const multiset_sSOP<T> &op);

    // symbolic (uncompiled) analogue of multiset_SOP<T> - a sparse nset x nset matrix of sSOP<T>
    // blocks sharing a common "remaining modes" universe. Mirrors multiset_SOP<T>'s structure and
    // API exactly (see multiset_SOP.hpp), but wraps the uncompiled sSOP<T> rather than the compact
    // compiled SOP<T>.
    template <typename T>
    class multiset_sSOP
    {
    public:
        using container_type = std::map<std::pair<size_t, size_t>, sSOP<T>>;

        using iterator = typename container_type::iterator;
        using const_iterator = typename container_type::const_iterator;

    protected:
        container_type m_terms;
        size_t m_nset;
        size_t m_nmodes;
        std::string m_label;

    public:
        multiset_sSOP() : m_nset(1), m_nmodes(0) {}
        multiset_sSOP(size_t nset, size_t nmodes) : m_nset(nset), m_nmodes(nmodes) {}
        multiset_sSOP(size_t nset, size_t nmodes, const std::string &label) : m_nset(nset), m_nmodes(nmodes), m_label(label) {}

        multiset_sSOP(const multiset_sSOP &o) = default;
        multiset_sSOP(multiset_sSOP &&o) = default;

        multiset_sSOP &operator=(const multiset_sSOP &o) = default;
        multiset_sSOP &operator=(multiset_sSOP &&o) = default;

        void resize(size_t nset, size_t nmodes)
        {
            for (auto &it : m_terms)
            {
                it.second.clear();
            }
            m_terms.clear();
            m_nset = nset;
            m_nmodes = nmodes;
        }
        void clear()
        {
            for (auto &it : m_terms)
            {
                it.second.clear();
            }
            m_terms.clear();
            m_label.clear();
        }

        friend std::ostream &operator<< <T>(std::ostream &os, const multiset_sSOP<T> &op);

        size_t nset() const { return m_nset; }
        size_t nterms() const { return m_terms.size(); }
        size_t nmodes() const { return m_nmodes; }

        const std::string &label() const { return m_label; }
        std::string &label() { return m_label; }

        sSOP<T> &operator()(size_t i, size_t j)
        {
            ASSERT(i < m_nset && j < m_nset, "Failed to access sSOP.  Index out of bounds.");
            std::pair<size_t, size_t> key = std::make_pair(i, j);

            auto iter = m_terms.find(key);
            if (iter == m_terms.end())
            {
                iter = m_terms.insert({key, sSOP<T>()}).first;
            }
            return iter->second;
        }

        const sSOP<T> &operator()(size_t i, size_t j) const
        {
            ASSERT(i < m_nset && j < m_nset, "Failed to access sSOP.  Index out of bounds.");
            std::pair<size_t, size_t> key = std::make_pair(i, j);
            auto iter = m_terms.find(key);
            ASSERT(iter != m_terms.end(), "Failed to access term.  No such term has been bound.");
            return iter->second;
        }

        void set(size_t i, size_t j, const sSOP<T> &sop)
        {
            ASSERT(i < m_nset && j < m_nset, "Failed to access sSOP.  Index out of bounds.");
            std::pair<size_t, size_t> key = std::make_pair(i, j);

            auto iter = m_terms.find(key);
            if (iter == m_terms.end())
            {
                iter = m_terms.insert({key, sSOP<T>()}).first;
            }
            iter->second = sop;
        }

        iterator begin() { return iterator(m_terms.begin()); }
        iterator end() { return iterator(m_terms.end()); }
        const_iterator begin() const { return const_iterator(m_terms.begin()); }
        const_iterator end() const { return const_iterator(m_terms.end()); }

#ifdef CEREAL_LIBRARY_FOUND
        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("terms", m_terms)), "Failed to serialise multiset sSOP.  Failed to serialise terms.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset", m_nset)), "Failed to serialise multiset sSOP.  Failed to serialise nset.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nmodes", m_nmodes)), "Failed to serialise multiset sSOP.  Failed to serialise modes.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("label", m_label)), "Failed to serialise multiset sSOP.  Failed to serialise label.");
        }
#endif
    };

    template <typename T>
    std::ostream &operator<<(std::ostream &os, const ttns::multiset_sSOP<T> &op)
    {
        for (const auto &o : op)
        {
            os << "set index: " << std::get<0>(o.first) << " " << std::get<1>(o.first) << std::endl;
            os << o.second << std::endl;
        }
        return os;
    }
}

#endif // PYTTN_TTNS_LIB_SOP_MULTISET_SSOP_HPP_
