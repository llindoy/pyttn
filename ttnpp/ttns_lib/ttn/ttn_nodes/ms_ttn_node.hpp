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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODES_MS_TTN_NODE_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODES_MS_TTN_NODE_HPP_

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include "../tree/tree.hpp"
#include "../tree/tree_node.hpp"
#include "../tree/ntree.hpp"

#include <vector>
#include <stdexcept>

#include "ttn_node.hpp"

namespace ttns
{
    template <typename T, typename backend>
    using multiset_node_data = std::vector<ttn_node_data<T, backend>>;

    template <typename T, typename backend>
    std::ostream &operator<<(std::ostream &os, const multiset_node_data<T, backend> &t)
    {
        for (size_t i = 0; i < t.size(); ++i){os << "set index: " << i << std::endl << t[i] << std::endl;}
        return os;
    }

}

#include "node_traits/ttn_node_traits.hpp"
#include "node_traits/ms_ttn_node_traits.hpp"
#include "node_traits/tensor_node_traits.hpp"

#include "../orthogonality/decomposition_engine.hpp"
#include "../orthogonality/root_to_leaf_decomposition.hpp"
#include "../orthogonality/leaf_to_root_decomposition.hpp"

namespace ttns
{

    template <typename T, typename backend>
    class tree_node<tree_base<multiset_node_data<T, backend>>> : public tree_node_base<tree_base<multiset_node_data<T, backend>>>
    {
        static_assert(std::is_base_of<linalg::backend_base, backend>::value, "The second template argument to the ttn_node object must be a valid backend.");

    public:
        using matrix_type = linalg::matrix<T, backend>;
        using value_type = multiset_node_data<T, backend>;
        using tree_type = tree_base<value_type>;
        using base_type = tree_node_base<tree_type>;
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using node_type = tree_node<tree_base<value_type>>;
        using self_type = node_type;
        using hrank_type = std::vector<size_type>;

        using bond_matrix_type = std::vector<matrix_type>;
        using population_matrix_type = std::vector<linalg::diagonal_matrix<real_type, backend>>;
        using node_helper = ttn_node_helper<multiset_node_data, T, backend>;

        using engine_type = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>;

        class orthogonality_type
        {
        public:
            using r2l_core = orthogonality::root_to_leaf_decomposition_engine<T, backend>;
            orthogonality_type() {}
            orthogonality_type(const orthogonality_type &o) = default;
            orthogonality_type(orthogonality_type &&o) = default;

            orthogonality_type &operator=(const orthogonality_type &o) = default;
            orthogonality_type &operator=(orthogonality_type &&o) = default;

            bool is_initialised() const { return m_initialised; }


            template <typename tree>
            void init(tree &nodes)
            {
                clear();
                query_sizes(nodes);
                const bool use_capacity = nodes.allocate_full();

                size_type nset = nodes.nset();

                if (m_nthreads < 1){m_nthreads = 1;}
                if (m_nthreads > nset){m_nthreads = nset;}

                m_workspace.resize(nset);
                m_U.resize(nset);
                m_R.resize(nset);
                m_S.resize(nset);
                m_ortho_engine.resize(m_nthreads);

                for (size_type i = 0; i < nset; ++i)
                {
                    m_workspace[i].reallocate(m_maxcapacity[i]);
                    m_U[i].reallocate(m_maxcapacity[i]);
                    m_U[i].resize(1, m_maxsize[i]);

                    for (const auto &a : nodes)
                    {
                        CALL_AND_HANDLE(r2l_core::resize_r_matrix(a()[i], m_R[i], use_capacity), "Failed to resize elements of the r tensor.");
                        m_S[i].resize(m_R[i].shape(0), m_R[i].shape(1));
                    }
                }

                for (size_type i = 0; i < m_nthreads; ++i)
                {
                    try{m_ortho_engine[i].template resize<r2l_core>(nodes, m_U, m_R, use_capacity);}
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to resize the decomposition engine object.");
                    }
                    m_ortho_engine[i].minimum_truncated_bond() = m_min_bond;
                }
                m_initialised = true;
            }
            void resize_data(const self_type &a)
            {
                ASSERT(a().size() == m_U.size(), "Cannot resize data for multiset orthogonality type.");
                for (size_type i = 0; i < m_U.size(); ++i)
                {
                    if (!a()[i].allocate_full())
                    {
                        const size_type need = a()[i].shape(0) * a()[i].shape(1);
                        grow_workspace(m_U[i], need, a()[i].growth_factor());
                        grow_workspace(m_workspace[i], need, a()[i].growth_factor());
                    }
                    m_U[i].resize(a()[i].shape(0), a()[i].shape(1));
                    m_workspace[i].resize(a()[i].shape(0), a()[i].shape(1));
                }
            }

            static void grow_workspace(matrix_type &m, size_type need, double growth_factor)
            {
                if (m.capacity() < need)
                {
                    const size_type target = static_cast<size_type>(capacity_policy::grow_target(static_cast<std::size_t>(m.capacity()), static_cast<std::size_t>(need), 0, growth_factor));
                    CALL_AND_HANDLE(m.reallocate(target), "Failed to grow an orthogonality workspace matrix.");
                }
            }

            void clear()
            {
                for (size_type i = 0; i < m_ortho_engine.size(); ++i){m_ortho_engine[i].clear();}
                m_ortho_engine.clear();

                for (size_type i = 0; i < m_U.size(); ++i)
                {
                    m_U[i].clear();
                    m_R[i].clear();
                    m_S[i].clear();
                    m_workspace[i].clear();
                }
                m_U.clear();
                m_R.clear();
                m_S.clear();
                m_workspace.clear();

                m_maxcapacity.clear();
                m_maxsize.clear();

                m_most_recent_node = 0;
                m_initialised = false;
            }

            template <typename tree>
            void query_sizes(tree &nodes)
            {
                size_type nset = nodes.nset();
                m_maxsize.resize(nset);
                m_maxcapacity.resize(nset);

                for (size_type i = 0; i < nset; ++i)
                {
                    std::array<size_type, 3> sizes{{0, 0, 0}};
                    for (const auto &a : nodes){ttn_node_data<T, backend>::query_node_sizes(a()[i], sizes, a.is_leaf());}
                    m_maxsize[i] = sizes[0];
                    m_maxcapacity[i] = (sizes[1] > sizes[2] ? sizes[1] : sizes[2]);
                }
            }

            orthogonality::truncation_mode &truncation_mode() { return m_truncation_mode; }
            const orthogonality::truncation_mode &truncation_mode() const { return m_truncation_mode; }
            // unit G-svd: how the sweep's site decompositions are factorised
            orthogonality::decomposition_mode &decomposition_mode() { return m_decomposition_mode; }
            const orthogonality::decomposition_mode &decomposition_mode() const { return m_decomposition_mode; }

            // The narrowest bond a truncation may leave, kept here because init() rebuilds the engines
            size_type minimum_truncated_bond() const { return m_min_bond; }
            void set_minimum_truncated_bond(size_type n)
            {
                m_min_bond = (n < 1 ? 1 : n);
                for (auto &eng : m_ortho_engine){eng.minimum_truncated_bond() = m_min_bond;}
            }

            size_type nthreads() const { return m_nthreads; }
            size_type &nthreads()
            {
                m_initialised = false;
                return m_nthreads;
            }

            bool parallelise() const { return m_nthreads > 1; }

            size_type most_recent_node() const { return m_most_recent_node; }
            size_type &most_recent_node() { return m_most_recent_node; }

            population_matrix_type &population_matrix() { return m_S; }
            std::vector<matrix_type> &bond_matrix() { return m_R; }
            std::vector<engine_type> &eng() { return m_ortho_engine; }
            std::vector<matrix_type> &work() { return m_workspace; }
            std::vector<matrix_type> &R() { return m_R; }
            std::vector<matrix_type> &U() { return m_U; }
            population_matrix_type &S() { return m_S; }

            const population_matrix_type &population_matrix() const { return m_S; }
            const std::vector<matrix_type> &bond_matrix() const { return m_R; }
            const std::vector<engine_type> &eng() const { return m_ortho_engine; }
            const std::vector<matrix_type> &work() const { return m_workspace; }
            const std::vector<matrix_type> &R() const { return m_R; }
            const std::vector<matrix_type> &U() const { return m_U; }
            const population_matrix_type &S() const { return m_S; }

            linalg::diagonal_matrix<real_type, backend> &population_matrix(size_type i) { return m_S[i]; }
            matrix_type &bond_matrix(size_type i) { return m_R[i]; }
            engine_type &eng(size_type i)
            {
                ASSERT(i < m_nthreads, "Cannot access engine object index out of bounds.");
                return m_ortho_engine[i];
            }
            matrix_type &work(size_type i) { return m_workspace[i]; }
            matrix_type &R(size_type i) { return m_R[i]; }
            matrix_type &U(size_type i) { return m_U[i]; }
            linalg::diagonal_matrix<real_type, backend> &S(size_type i) { return m_S[i]; }

            const linalg::diagonal_matrix<real_type, backend> &population_matrix(size_type i) const { return m_S[i]; }
            const matrix_type &bond_matrix(size_type i) const { return m_R[i]; }
            const engine_type &eng(size_type i) const
            {
                ASSERT(i < m_nthreads, "Cannot access engine object index out of bounds.");
                return m_ortho_engine[i];
            }
            const matrix_type &work(size_type i) const { return m_workspace[i]; }
            const matrix_type &R(size_type i) const { return m_R[i]; }
            const matrix_type &U(size_type i) const { return m_U[i]; }
            const linalg::diagonal_matrix<real_type, backend> &S(size_type i) const { return m_S[i]; }

        protected:
            std::vector<engine_type> m_ortho_engine;
            std::vector<matrix_type> m_U;
            std::vector<matrix_type> m_R;
            population_matrix_type m_S;
            std::vector<matrix_type> m_workspace;
            std::vector<size_type> m_maxsize;
            std::vector<size_type> m_maxcapacity;
            size_type m_most_recent_node = 0;
            size_type m_nthreads = 1;
            bool m_initialised = false;

            orthogonality::truncation_mode m_truncation_mode = orthogonality::truncation_mode::singular_values_truncation;
            orthogonality::decomposition_mode m_decomposition_mode = orthogonality::decomposition_mode::qr_first;
            size_type m_min_bond = 2;
        };

    protected:
        using base_type::m_children;
        using base_type::m_data;
        using base_type::m_parent;

    public:
        friend class tree<value_type>;
        friend class tree_base<value_type>;
        friend ms_ttn<T, backend>;
        template <template <typename, typename> class nt, typename U, typename be>
        friend class ttn_base;

        mutable linalg::residency::preference m_preference = linalg::residency::preference::none;

    public:
        std::ostream &output_bond_dimensions(std::ostream &os, size_type ind)
        {
            os << "(" << hrank(ind);
            for (size_t i = 0; i < this->size(); ++i){this->operator[](i).output_bond_dimensions(os, ind);}
            os << ")";
            return os;
        }

    public:
        tree_node() : base_type() {}

        void zero(){for (size_type i = 0; i < m_data.size(); ++i){m_data[i].fill_zeros();}}

        size_type maxsize() const
        {
            size_type ms = 0;
            for (size_type i = 0; i < m_data.size(); ++i){if (m_data[i].size() > ms){ms = m_data[i].size();}}
            return ms;
        }
        size_type maxcapacity() const
        {
            size_type ms = 0;
            for (size_type i = 0; i < m_data.size(); ++i){if (m_data[i].capacity() > ms){ms = m_data[i].capacity();}}
            return ms;
        }
        size_type maxhrank(bool use_capacity = false) const
        {
            size_type ms = 0;
            for (size_type i = 0; i < m_data.size(); ++i){if (m_data[i].hrank(use_capacity) > ms){ms = m_data[i].hrank(use_capacity);}}
            return ms;
        }

        void get_hrank(std::vector<size_type> &res) const
        {
            res.resize(m_data.size());
            for (size_t i = 0; i < m_data.size(); ++i){res[i] = m_data[i].hrank();}
        }

        void get_max_hrank(std::vector<size_type> &res) const
        {
            res.resize(m_data.size());
            for (size_t i = 0; i < m_data.size(); ++i){res[i] = m_data[i].max_hrank();}
        }
        size_type hrank(size_type i) const { return m_data[i].hrank(); }
        size_type nmodes() const { return m_data[0].nmodes(); }
        size_type dimen(size_type i) const { return m_data[i].dimen(); }
        size_type nset() const { return m_data.size(); }
        size_type dim(size_type i, size_type n) const { return m_data[i].dim(n); }
        size_type max_dim(size_type n) const
        {
            size_t mdim = 0;
            for (size_t i = 0; i < nset(); ++i)
            {
                size_t dim = m_data[i].max_dim(n);
                if (dim > mdim){mdim = dim;}
            }
            return mdim;
        }
        const std::vector<size_type> &dims(size_type i) const { return m_data[i].dims(); }
        size_type nbonds() const { return this->size() + (this->is_root() ? 0 : 1); }

        // the  Hilbert-space dimension spanned by the subtree rooted at this node        
        size_type true_dim(size_type i) const { return m_data[i].true_dim(); }

        // the Hilbert-space dimension of everything *outside* the subtree rooted at this node
        size_type complement_true_dim(size_type i) const { return m_data[i].complement_true_dim(); }

        // whether this node is frozen
        bool is_frozen() const { return !m_data.empty() && m_data[0].is_frozen(); }

        // whether this node is itself not frozen but its parent is.
        bool parent_bond_frozen() const{return !this->is_root() && !this->is_frozen() && this->parent().is_frozen();}

        void compute_true_dim()
        {
            if (this->is_leaf())
            {
                for (size_type i = 0; i < m_data.size(); ++i){m_data[i].set_true_dim(m_data[i].dim(0));}
            }
            else
            {
                for (size_type i = 0; i < m_data.size(); ++i)
                {
                    size_type td = 1;
                    for (size_type c = 0; c < this->size(); ++c){td = ttn_node_data<T, backend>::saturating_dimension_product(td, this->operator[](c).true_dim(i));}
                    m_data[i].set_true_dim(td);
                }
            }
        }

        void compute_complement_true_dim()
        {
            if (this->is_root())
            {
                for (size_type i = 0; i < m_data.size(); ++i){m_data[i].set_complement_true_dim(1);}
                return;
            }
            const auto &p = this->parent();
            for (size_type i = 0; i < m_data.size(); ++i)
            {
                size_type cd = p.complement_true_dim(i);
                for (size_type c = 0; c < p.size(); ++c)
                {
                    if (c != this->child_id()){cd = ttn_node_data<T, backend>::saturating_dimension_product(cd, p[c].true_dim(i));}
                }
                m_data[i].set_complement_true_dim(cd);
            }
        }
        bool compute_bottom_up_frozen() const
        {
            bool children_frozen = true;
            for (size_type c = 0; c < this->size(); ++c)
            {
                if (!this->operator[](c).is_frozen())
                {
                    children_frozen = false;
                    break;
                }
            }
            bool all_sets_saturated = true;
            for (size_type i = 0; i < m_data.size(); ++i)
            {
                if (m_data[i].hrank() < m_data[i].true_dim())
                {
                    all_sets_saturated = false;
                    break;
                }
            }
            return !this->is_root() && all_sets_saturated && children_frozen;
        }

        void update_bottom_up_frozen_state()
        {
            bool frozen = compute_bottom_up_frozen();
            for (size_type i = 0; i < m_data.size(); ++i){m_data[i].set_frozen(frozen);}
        }

        // re-evaluate whether this node is currently frozen 
        void update_frozen_state()
        {
            bool bottom_up = compute_bottom_up_frozen();

            bool top_down = false;
            if ((this->is_root() || this->parent().is_frozen()) && this->size() > 0)
            {
                size_type unfrozen_count = 0;
                size_type unfrozen_index = 0;
                for (size_type c = 0; c < this->size(); ++c)
                {
                    if (!this->operator[](c).is_frozen())
                    {
                        ++unfrozen_count;
                        unfrozen_index = c;
                    }
                }
                if (unfrozen_count == 1)
                {
                    const auto &q = this->operator[](unfrozen_index);
                    bool all_sets_ok = true;
                    for (size_type i = 0; i < q.nset(); ++i)
                    {
                        if (q.hrank(i) < q.complement_true_dim(i))
                        {
                            all_sets_ok = false;
                            break;
                        }
                    }
                    top_down = all_sets_ok;
                }
            }

            bool frozen = bottom_up || top_down;
            for (size_type i = 0; i < m_data.size(); ++i){m_data[i].set_frozen(frozen);}
        }

        size_type buffer_maxcapacity() const
        {
            size_t bs = 0;
            for (size_t i = 0; i < nset(); ++i){bs += m_data[i].capacity();}
            return bs;
        }

        bool allocate_full() const
        {
            for (size_type i = 0; i < nset(); ++i){if (!m_data[i].allocate_full()){return false;}}
            return true;
        }
        double growth_factor() const { return m_data.empty() ? capacity_policy{}.growth_factor : m_data[0].growth_factor(); }
        void set_growth_factor(double f){for (size_type i = 0; i < nset(); ++i){m_data[i].set_growth_factor(f);}}


        size_type total_capacity() const
        {
            size_type bs = 0;
            for (size_type i = 0; i < nset(); ++i){bs += m_data[i].capacity();}
            return bs;
        }
        size_type total_max_capacity() const
        {
            size_type bs = 0;
            for (size_type i = 0; i < nset(); ++i){bs += m_data[i].logical_capacity();}
            return bs;
        }

        size_t buffer_size() const
        {
            size_t bs = 0;
            for (size_t i = 0; i < nset(); ++i){bs += m_data[i].size();}
            return bs;
        }

        const value_type &operator()() const { return m_data; }
        value_type &operator()() { return m_data; }

        const ttn_node_data<T, backend> &operator()(size_type i) const { return m_data[i]; }
        ttn_node_data<T, backend> &operator()(size_type i) { return m_data[i]; }

        const ttn_node_data<T, backend> &dataview(size_type i) const { return m_data[i]; }
        ttn_node_data<T, backend> &dataview(size_type i) { return m_data[i]; }

#ifdef CEREAL_LIBRARY_FOUND
        friend class serialisation_node_save_wrapper<node_type, size_type>;
        friend class serialisation_node_load_wrapper<node_type, size_type>;

    public:
        template <typename archive>
        void serialize(archive &ar){CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn_node object.  Error when serialising the base object.");}
#endif

    public:
        template <typename U, typename be>
        bool can_fit_node(const multiset_node_data<U, be> &o) const
        {
            if (o.size() != nset()){return false;}
            for (size_type i = 0; i < nset(); ++i){if (!m_data[i].can_fit_node(o[i])){return false;}}
            return true;
        }

    public:
        real_type norm() const
        {
            real_type _norm = 0;
            for (size_type i = 0; i < this->nset(); ++i)
            {
                auto vec = m_data[i].as_rank_1();
                _norm += std::real(linalg::dot_product(linalg::conj(vec), vec));
            }
            return std::sqrt(_norm);
        }

        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, self_type &>::type operator*=(const U &u)
        {
            for (size_type i = 0; i < this->nset(); ++i){m_data[i].as_matrix() *= u;}
            return *this;
        }

        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, self_type &>::type operator/=(const U &u)
        {
            for (size_type i = 0; i < this->nset(); ++i){m_data[i].as_matrix() /= u;}
            return *this;
        }

    public:
        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<Itype, Atype>> &tree_iter, const ntree_node<ntree<Itype, Atype>> &capacity_iter, size_type ndims, size_type nset = 1, bool purification = false, bool allocate_full = true)
        {
            m_data.resize(nset);
            for (size_type i = 0; i < nset; ++i){m_data[i].setup_data_from_topology_node(tree_iter, capacity_iter, ndims, purification, allocate_full);}
        }

        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<std::vector<Itype>, Atype>> &tree_iter, const ntree_node<ntree<std::vector<Itype>, Atype>> &capacity_iter, size_type ndims, size_type nset = 1, bool purification = false, bool allocate_full = true)
        {
            ASSERT(tree_iter.value().size() == nset, "Cannot setup data from topology node the nset variable has not been set correctly.");
            m_data.resize(nset);
            for (size_type i = 0; i < nset; ++i){m_data[i].setup_data_from_topology_node(tree_iter, capacity_iter, ndims, i, purification, allocate_full);}
        }

    public:
        static constexpr bool residency_backend()
        {
#ifdef PYTTN_BUILD_CUDA
            return std::is_same<backend, linalg::cuda_backend>::value;
#else
            return false;
#endif
        }

        void set_preference(linalg::residency::preference p) const
        {
            if constexpr (residency_backend()){m_preference = p;}
        }

        linalg::residency::preference residency_preference() const{return m_preference;}

    public:
    
        void set_node_identity(){for (auto &data : m_data){data.set_identity();}}
        void set_node_identity(size_type i) { m_data[i].set_identity(); }
        void set_interior_identity_random(size_type i, linalg::random_engine<backend> &rng)
        {
            ASSERT(!this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data[i].set_node_state(0, rng, true);
        }
        void set_node_random(linalg::random_engine<backend> &rng){for (size_type i = 0; i < this->nset(); ++i){m_data[i].set_random(rng);}}
        void set_node_random(size_type i, linalg::random_engine<backend> &rng) { rng.fill_random(m_data[i]); }

        void set_leaf_node_state(size_type sind, size_type i, linalg::random_engine<backend> &rng, bool random_unoccupied_initialisation = false)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data[sind].set_node_state(i, rng, random_unoccupied_initialisation);
        }

        template <typename U, typename be>
        void set_leaf_node_vector(size_type sind, const linalg::vector<U, be> &psi0, linalg::random_engine<backend> &rng)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data[sind].set_node_vector(psi0, rng);
        }

        void set_leaf_purification(size_type sind, linalg::random_engine<backend> &rng)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data[sind].set_node_purification(rng);
        }

        void conj(){for (size_t i = 0; i < this->nset(); ++i){this->m_data[i].conj();}}

    public:
        // Functions for handling subsections of the movement of the orthogonality centre up or down
        void decompose_down(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::decompose_down(*this, orth, mode, *s, tol, nchi, save_svd)); } else { CALL_AND_RETHROW(node_helper::decompose_down(*this, orth, mode, tol, nchi, save_svd)); } }
        void decompose_down(orthogonality_type &orth, size_type mode, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_down(*this, orth, mode, selection, tol, nchi, save_svd)); }
        void decompose_up(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::decompose_up(*this, orth, *s, tol, nchi, save_svd)); } else { CALL_AND_RETHROW(node_helper::decompose_up(*this, orth, tol, nchi, save_svd)); } }
        void decompose_up(orthogonality_type &orth, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_up(*this, orth, selection, tol, nchi, save_svd)); }
        void decompose_down_and_apply_to_node(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::decompose_down_and_apply_to_node(*this, orth, mode, *s, tol, nchi, save_svd)); } else { CALL_AND_RETHROW(node_helper::decompose_down_and_apply_to_node(*this, orth, mode, tol, nchi, save_svd)); } }
        void decompose_down_and_apply_to_node(orthogonality_type &orth, size_type mode, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_down_and_apply_to_node(*this, orth, mode, selection, tol, nchi, save_svd)); }
        void decompose_up_and_apply_to_node(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::decompose_up_and_apply_to_node(*this, orth, *s, tol, nchi, save_svd)); } else { CALL_AND_RETHROW(node_helper::decompose_up_and_apply_to_node(*this, orth, tol, nchi, save_svd)); } }
        void decompose_up_and_apply_to_node(orthogonality_type &orth, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_up_and_apply_to_node(*this, orth, selection, tol, nchi, save_svd)); }

        // Function for applying results of orthogonality decomposition to a node
        void apply_to_node(orthogonality_type &orth) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::apply_to_node(*this, orth, *s)); } else { CALL_AND_RETHROW(node_helper::apply_to_node(*this, orth)); } }
        void apply_to_node(orthogonality_type &orth, const multiset_action_selection &selection) { CALL_AND_RETHROW(node_helper::apply_to_node(*this, orth, selection)); }

        // Functions for applying bond matrix.  Here we implement four functions that allow for us to apply bond matrices above this node
        // either to this node or its parent, or apply bond matrices below this node either to this node or its child
        void apply_bond_matrix_to_parent(orthogonality_type &orth) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_parent(*this, orth, *s)); } else { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_parent(*this, orth)); } }
        void apply_bond_matrix_to_parent(orthogonality_type &orth, const multiset_action_selection &selection) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_parent(*this, orth, selection)); }
        void apply_bond_matrix_from_parent(orthogonality_type &orth) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_parent(*this, orth, *s)); } else { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_parent(*this, orth)); } }
        void apply_bond_matrix_from_parent(orthogonality_type &orth, const multiset_action_selection &selection) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_parent(*this, orth, selection)); }
        void apply_bond_matrix_to_child(orthogonality_type &orth, size_type mode) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_child(*this, orth, mode, *s)); } else { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_child(*this, orth, mode)); } }
        void apply_bond_matrix_to_child(orthogonality_type &orth, size_type mode, const multiset_action_selection &selection) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_child(*this, orth, mode, selection)); }
        void apply_bond_matrix_from_child(orthogonality_type &orth, size_type mode) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_child(*this, orth, mode, *s)); } else { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_child(*this, orth, mode)); } }
        void apply_bond_matrix_from_child(orthogonality_type &orth, size_type mode, const multiset_action_selection &selection) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_child(*this, orth, mode, selection)); }

        // Functions for handling the movement of the orthogonality centre up or down
        void shift_orthogonality_down(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::shift_orthogonality_down(*this, orth, mode, *s, tol, nchi, save_svd)); } else { CALL_AND_RETHROW(node_helper::shift_orthogonality_down(*this, orth, mode, tol, nchi, save_svd)); } }
        void shift_orthogonality_down(orthogonality_type &orth, size_type mode, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::shift_orthogonality_down(*this, orth, mode, selection, tol, nchi, save_svd)); }
        void shift_orthogonality_up(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { const auto *s = m_data.empty() ? nullptr : m_data[0].active_selection(); if (s) { CALL_AND_RETHROW(node_helper::shift_orthogonality_up(*this, orth, *s, tol, nchi, save_svd)); } else { CALL_AND_RETHROW(node_helper::shift_orthogonality_up(*this, orth, tol, nchi, save_svd)); } }
        void shift_orthogonality_up(orthogonality_type &orth, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::shift_orthogonality_up(*this, orth, selection, tol, nchi, save_svd)); }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_MS_TTN_NODE_HPP_//
