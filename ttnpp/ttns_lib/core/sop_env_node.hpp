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

#ifndef PYTTN_TTNS_LIB_CORE_SOP_ENV_NODE_HPP_
#define PYTTN_TTNS_LIB_CORE_SOP_ENV_NODE_HPP_

#include <common/exception_handling.hpp>
#include <array>

#include <linalg/linalg.hpp>

#include "observable_node.hpp"
#include "../ttn/tree/tree_node.hpp"

namespace ttns
{

    template <typename T, typename B>
    class sop_env_node_data
    {
    public:
        using backend_type = B;
        using size_type = typename linalg::traits<backend_type>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        sop_env_node_data() {}
        sop_env_node_data(const sop_env_node_data &o) = default;
        sop_env_node_data(sop_env_node_data &&o) = default;

        ~sop_env_node_data() {}

        sop_env_node_data &operator=(const sop_env_node_data &o) = default;
        sop_env_node_data &operator=(sop_env_node_data &&o) = default;

        template <typename hnode>
        void initialise(const sttn_node_data<T, backend_type> &h, const hnode &a)
        {
            if (h.nterms() > m_spf.size())
            {
                CALL_AND_HANDLE(resize(h.nterms()), "Failed to resize matrix element container.");
            }
            /*
             * The initial reserve follows the node's allocation policy.
             *
             * hrank_reserve() is the node's max_hrank when it is fully allocated -
             * so this reserves maxhrank(true) squared, bit-identically to what it
             * has always done - and the node's CURRENTLY occupied rank when it is
             * lazily allocated, which is the whole point: an adaptive run starting
             * at chi = 4 in a chi = 256 capacity tree should not pay 256 squared
             * per environment block from its first step.
             *
             * The ceiling is the logical maximum either way, so the geometric
             * growth in observable_node_data::resize_matrices never overshoots what
             * a fully allocated node would have reserved up front.
             */
            const size_type reserve = a().hrank_reserve() * a().hrank_reserve();
            const size_type ceiling = a.maxhrank(true) * a.maxhrank(true);
            CALL_AND_HANDLE(set_reserve_ceiling(ceiling), "Failed to set the reserve ceiling of the mel tensors.");
            CALL_AND_HANDLE(reallocate_matrices(reserve), "Failed to reallocate mel tensors.");
            CALL_AND_HANDLE(resize_matrices(a.maxhrank(), a.maxhrank()), "Failed to reallocate mel tensors.");
        }

        void store_identity()
        {
            m_spf.store_identity();
            m_mf.store_identity();
        }

        template <typename be>
        typename std::enable_if<not std::is_same<be, backend_type>::value, sop_env_node_data &>::type operator=(const sop_env_node_data<T, be> &o)
        {
            try
            {
                m_spf = o.spf_data();
                m_mf = o.mf_data();
                return *this;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to copy assign operator term.");
            }
        }

        void resize_matrices(size_type n, size_type m)
        {
            CALL_AND_RETHROW(m_spf.resize_matrices(n, m));
            CALL_AND_RETHROW(m_mf.resize_matrices(n, m));
        }

        void reallocate_matrices(size_type capacity)
        {
            CALL_AND_RETHROW(m_spf.reallocate_matrices(capacity));
            CALL_AND_RETHROW(m_mf.reallocate_matrices(capacity));
        }

        // The largest matrix either block will ever be asked to hold - the ceiling
        // the geometric growth in resize_matrices clamps to.  See
        // observable_node_data::m_reserve_ceiling.
        void set_reserve_ceiling(size_type c)
        {
            CALL_AND_RETHROW(m_spf.set_reserve_ceiling(c));
            CALL_AND_RETHROW(m_mf.set_reserve_ceiling(c));
        }

        void initialise_root()
        {
            if (has_identity())
            {
                auto &id = m_mf.id();
                linalg::matrix<T, linalg::blas_backend> ch(id.size(0), id.size(1));
                for (size_type i = 0; i < id.size(0); ++i)
                {
                    for (size_type j = 0; j < id.size(1); ++j)
                    {
                        ch(i, j) = (i == j ? T(1.0) : T(0.0));
                    }
                }
                id = ch;
            }
        }

        void resize(size_type r)
        {
            m_spf.resize(r);
            m_mf.resize(r);
        }

    public:
        void clear()
        {
            try
            {
                m_spf.clear();
                m_mf.clear();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear observable node object.");
            }
        }

        size_type size() const { return m_spf.size(); }

        /*
         * The two operator sections' index ranges within the CONCATENATED term
         * index space this block is indexed by: [0, dense_width) names the dense
         * section's outputs and [dense_width, nterms) the sparse terms.
         *
         * The split is a property of the OPERATOR node, not of this one - this
         * class stores one spf/mf matrix per concatenated index and keeps no
         * width of its own (deliberately: a cached copy would be one more thing
         * to keep in step across load, resize and multiset payload sharing) - so
         * the operator node data is passed in.  sttn_node_data carries the same
         * two accessors without an argument.
         */
        template <typename cinftype>
        static std::array<size_type, 2> dense_range(const cinftype &h) { return {{size_type(0), size_type(h.dense_width())}}; }

        template <typename cinftype>
        static std::array<size_type, 2> sparse_range(const cinftype &h) { return {{size_type(h.dense_width()), size_type(h.nterms())}}; }

        const linalg::matrix<T, B> &spf(size_type i) const { return m_spf[i]; }
        linalg::matrix<T, B> &spf(size_type i) { return m_spf[i]; }

        const linalg::matrix<T, B> &mf(size_type i) const { return m_mf[i]; }
        linalg::matrix<T, B> &mf(size_type i) { return m_mf[i]; }

        const linalg::matrix<T, B> &spf_id() const { return m_spf.id(); }
        linalg::matrix<T, B> &spf_id() { return m_spf.id(); }

        const linalg::matrix<T, B> &mf_id() const { return m_mf.id(); }
        linalg::matrix<T, B> &mf_id() { return m_mf.id(); }

        const observable_node_data<T, B> &spf_data() const { return m_spf; }
        observable_node_data<T, B> &spf_data() { return m_spf; }
        const observable_node_data<T, B> &mf_data() const { return m_mf; }
        observable_node_data<T, B> &mf_data() { return m_mf; }

        bool has_identity() const { return m_spf.has_identity(); }
#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("spf", m_spf)), "Failed to serialise observable node object.  Error when serialising the terms.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mf", m_mf)), "Failed to serialise observable node object.  Error when serialising the terms.");
        }
#endif

    protected:
        observable_node_data<T, B> m_spf;
        observable_node_data<T, B> m_mf;
    };

    namespace node_data_traits
    {
        // assignment traits for the tensor and matrix objects
        template <typename T, typename U, typename be1, typename be2>
        struct assignment_traits<sop_env_node_data<T, be1>, sop_env_node_data<U, be2>>
        {
            using is_applicable = std::is_convertible<U, T>;

            inline void operator()(sop_env_node_data<T, be1> &o, const sop_env_node_data<U, be2> &i) { CALL_AND_RETHROW(o = i); }
        };

        template <typename T, typename be>
        struct clear_traits<sop_env_node_data<T, be>>
        {
            void operator()(sop_env_node_data<T, be> &t) { CALL_AND_RETHROW(t.clear()); }
        };

    } // namespace node_data_traits

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_SOP_ENV_NODE_HPP_
