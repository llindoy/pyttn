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

    template <typename T>
    class multiset_sSOP
    {
    public:
        using container_type = std::map<std::pair<size_t, size_t>, sSOP<T>>;

        using iterator = typename container_type::iterator;
        using const_iterator = typename container_type::const_iterator;

    protected:
        container_type m_terms;
        sSOP<T> m_set_identity;
        bool m_has_set_identity = false;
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
            m_set_identity.clear();
            m_has_set_identity = false;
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

        sSOP<T> &set_identity_component()
        {
            m_has_set_identity = true;
            return m_set_identity;
        }

        const sSOP<T> &set_identity_component() const
        {
            ASSERT(m_has_set_identity, "Failed to access set-identity component.  No such component has been bound.");
            return m_set_identity;
        }

        bool has_set_identity() const { return m_has_set_identity; }

        // multiset merging: block-wise addition plus set-identity component
        // accumulation.  Identity-only objects (as produced by
        // set_identity() * <single-set expression>) carry no blocks and merge
        // into a container of any nset.
        template <typename U>
        multiset_sSOP &operator+=(const multiset_sSOP<U> &o)
        {
            if (o.nterms() > 0)
            {
                ASSERT(o.nset() == m_nset, "Failed to add multiset sSOP objects.  nset mismatch.");
                for (const auto &kv : o)
                {
                    CALL_AND_HANDLE((*this)(kv.first.first, kv.first.second) += kv.second,
                                    "Failed to merge multiset sSOP block.");
                }
            }
            if (o.has_set_identity())
            {
                CALL_AND_HANDLE(set_identity_component() += o.set_identity_component(),
                                "Failed to merge multiset sSOP set-identity components.");
            }
            return *this;
        }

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
            CALL_AND_HANDLE(ar(cereal::make_nvp("set_identity", m_set_identity)), "Failed to serialise multiset sSOP.  Failed to serialise the set-identity component.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("has_set_identity", m_has_set_identity)), "Failed to serialise multiset sSOP.  Failed to serialise the set-identity flag.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset", m_nset)), "Failed to serialise multiset sSOP.  Failed to serialise nset.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nmodes", m_nmodes)), "Failed to serialise multiset sSOP.  Failed to serialise modes.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("label", m_label)), "Failed to serialise multiset sSOP.  Failed to serialise label.");
        }
#endif
    };

    template <typename U>
    class SOP;
    template <typename U>
    class multiset_SOP;

    class set_identity
    {
    public:
        set_identity() {}

    private:
        template <typename U, typename X>
        static multiset_sSOP<U> promote(const X &x)
        {
            multiset_sSOP<U> r;
            r.set_identity_component() += x;
            return r;
        }

    public:
        friend multiset_sSOP<double> operator*(const set_identity &, const sOP &o) { return promote<double>(o); }
        friend multiset_sSOP<double> operator*(const sOP &o, const set_identity &) { return promote<double>(o); }
        friend multiset_sSOP<double> operator*(const set_identity &, const sPOP &o) { return promote<double>(o); }
        friend multiset_sSOP<double> operator*(const sPOP &o, const set_identity &) { return promote<double>(o); }
        friend multiset_sSOP<double> operator*(const set_identity &, const double &o) { return promote<double>(o); }
        friend multiset_sSOP<double> operator*(const double &o, const set_identity &) { return promote<double>(o); }
        friend multiset_sSOP<std::complex<double>> operator*(const set_identity &, const std::complex<double> &o) { return promote<std::complex<double>>(o); }
        friend multiset_sSOP<std::complex<double>> operator*(const std::complex<double> &o, const set_identity &) { return promote<std::complex<double>>(o); }
        template <typename U>
        friend multiset_sSOP<U> operator*(const set_identity &, const sNBO<U> &o) { return promote<U>(o); }
        template <typename U>
        friend multiset_sSOP<U> operator*(const sNBO<U> &o, const set_identity &) { return promote<U>(o); }
        template <typename U>
        friend multiset_sSOP<U> operator*(const set_identity &, const sSOP<U> &o) { return promote<U>(o); }
        template <typename U>
        friend multiset_sSOP<U> operator*(const sSOP<U> &o, const set_identity &) { return promote<U>(o); }
        template <typename U>
        friend multiset_sSOP<U> operator*(const set_identity &, const literal::coeff<U> &o) { return promote<U>(o); }
        template <typename U>
        friend multiset_sSOP<U> operator*(const literal::coeff<U> &o, const set_identity &) { return promote<U>(o); }

        template <typename U>
        friend multiset_SOP<U> operator*(const set_identity &, const SOP<U> &o)
        {
            multiset_SOP<U> r(1, o.nmodes());
            r.set_identity_component() += o;
            return r;
        }
        template <typename U>
        friend multiset_SOP<U> operator*(const SOP<U> &o, const set_identity &)
        {
            multiset_SOP<U> r(1, o.nmodes());
            r.set_identity_component() += o;
            return r;
        }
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
