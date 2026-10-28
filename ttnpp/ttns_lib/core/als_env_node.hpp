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

#ifndef PYTTN_TTNS_LIB_CORE_ALS_ENV_NODE_HPP_
#define PYTTN_TTNS_LIB_CORE_ALS_ENV_NODE_HPP_

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <vector>

#include "sop_env_node.hpp"
#include "contraction_plans.hpp"
#include "../ttn/tree/tree.hpp"

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{
    // the plans of one ALS term: its environment updates and environment tensor
    template <typename T, typename backend>
    using als_plan_storage = plan_storage<T, backend, plan_kind::spf, plan_kind::mf, plan_kind::action>;

    template <typename T, typename backend>
    class als_env_node_data
    {
    public:
        using backend_type = backend;
        using size_type = typename linalg::traits<backend_type>::size_type;

        als_env_node_data() {}
        als_env_node_data(const als_env_node_data &o) = default;
        als_env_node_data(als_env_node_data &&o) = default;
        als_env_node_data &operator=(const als_env_node_data &o) = default;
        als_env_node_data &operator=(als_env_node_data &&o) = default;

        void resize(size_type nterms) { m_terms.resize(nterms); }
        size_type size() const { return m_terms.size(); }

        const sop_env_node_data<T, backend> &operator[](size_type i) const { return m_terms[i]; }
        sop_env_node_data<T, backend> &operator[](size_type i) { return m_terms[i]; }

        void initialise_root()
        {
            for (auto &blk : m_terms)
            {
                blk.initialise_root();
            }
        }

        void clear() { m_terms.clear(); }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("terms", m_terms)), "Failed to serialise ALS environment node object.");
        }
#endif

    protected:
        std::vector<sop_env_node_data<T, backend>> m_terms;
    };

    namespace node_data_traits
    {
        template <typename T, typename be>
        struct assignment_traits<als_env_node_data<T, be>, als_env_node_data<T, be>>
        {
            using is_applicable = std::true_type;
            inline void operator()(als_env_node_data<T, be> &o, const als_env_node_data<T, be> &i) { o = i; }
        };

        template <typename T, typename be>
        struct clear_traits<als_env_node_data<T, be>>
        {
            void operator()(als_env_node_data<T, be> &t) { CALL_AND_RETHROW(t.clear()); }
        };
    } // namespace node_data_traits

    template <typename T, typename B>
    class als_env_slice
    {
        using obj_type = typename tree_base<als_env_node_data<T, B>>::node_type &;

    public:
        als_env_slice() = delete;
        als_env_slice(obj_type o, size_t term) : m_obj(o), m_term(term) {}

        sop_env_node_data<T, B> &operator()() const { return m_obj()[m_term]; }

        als_env_slice parent() const { return als_env_slice(m_obj.parent(), m_term); }
        als_env_slice operator[](size_t i) const { return als_env_slice(m_obj[i], m_term); }

        size_t size() const { return m_obj.size(); }
        bool is_root() const { return m_obj.is_root(); }
        bool is_leaf() const { return m_obj.is_leaf(); }
        size_t id() const { return m_obj.id(); }
        size_t child_id() const { return m_obj.child_id(); }

    protected:
        obj_type m_obj;
        size_t m_term;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_ALS_ENV_NODE_HPP_
