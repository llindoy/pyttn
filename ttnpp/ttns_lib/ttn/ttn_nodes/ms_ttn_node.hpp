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

        using orthogonality_type = node_orthogonality<T, backend, true>;
        using bond_matrix_type = typename orthogonality_type::bond_matrix_type;
        using population_matrix_type = typename orthogonality_type::population_matrix_type;
        using node_helper = ttn_node_helper<multiset_node_data, T, backend>;

        using engine_type = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>;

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

        //the side this node's work runs on, or none if no side has been assigned
        mutable std::optional<linalg::compute_side> m_compute_side;
        //the measured size (largest set) up to which a decomposition of this device node is done on the host, if measured
        mutable std::optional<std::size_t> m_host_decomposition_upto;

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

        void zero(){m_data.elements().fill_zeros();}

        // close the gaps left in the node's buffer by sets that have shrunk (see multiset_node_data)
        void compact() { CALL_AND_RETHROW(m_data.compact()); }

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

        bool allocate_full() const { return m_data.allocate_full(); }
        double growth_factor() const { return m_data.empty() ? capacity_policy{}.growth_factor : m_data[0].growth_factor(); }
        void set_growth_factor(double f){for (size_type i = 0; i < nset(); ++i){m_data[i].set_growth_factor(f);}}


        size_type total_capacity() const { return m_data.buffer_capacity(); }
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
            m_data.elements() *= u;
            return *this;
        }

        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, self_type &>::type operator/=(const U &u)
        {
            m_data.elements() /= u;
            return *this;
        }

    public:
        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<Itype, Atype>> &tree_iter, const ntree_node<ntree<Itype, Atype>> &capacity_iter, size_type ndims, size_type nset = 1, bool purification = false, bool allocate_full = false)
        {
            // each set is sized on its own and the node then makes one allocation for all of them
            std::vector<ttn_node_data<T, backend>> sets(nset);
            for (size_type i = 0; i < nset; ++i){sets[i].setup_data_from_topology_node(tree_iter, capacity_iter, ndims, purification, allocate_full);}
            CALL_AND_RETHROW(m_data.assign(sets));
        }

        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<std::vector<Itype>, Atype>> &tree_iter, const ntree_node<ntree<std::vector<Itype>, Atype>> &capacity_iter, size_type ndims, size_type nset = 1, bool purification = false, bool allocate_full = false)
        {
            ASSERT(tree_iter.value().size() == nset, "Cannot setup data from topology node the nset variable has not been set correctly.");
            std::vector<ttn_node_data<T, backend>> sets(nset);
            for (size_type i = 0; i < nset; ++i){sets[i].setup_data_from_topology_node(tree_iter, capacity_iter, ndims, i, purification, allocate_full);}
            CALL_AND_RETHROW(m_data.assign(sets));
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

        void set_compute_side(std::optional<linalg::compute_side> side) const
        {
            if constexpr (residency_backend()){m_compute_side = side;}
        }

        std::optional<linalg::compute_side> compute_side() const{return m_compute_side;}

        void set_host_decomposition_upto(std::optional<std::size_t> n) const
        {
            if constexpr (residency_backend()){m_host_decomposition_upto = n;}
        }
        std::optional<std::size_t> host_decomposition_upto() const{return m_host_decomposition_upto;}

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
        real_type set_leaf_node_vector(size_type sind, const linalg::vector<U, be> &psi0, linalg::random_engine<backend> &rng)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            return this->m_data[sind].set_node_vector(psi0, rng);
        }

        template <typename U>
        void scale_set(size_type sind, const U &u){m_data[sind].as_matrix() *= u;}

        void set_leaf_purification(size_type sind, linalg::random_engine<backend> &rng)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data[sind].set_node_purification(rng);
        }

        void conj()
        {
            auto v = m_data.elements();
            v = linalg::conj(v);
        }

    public:
        // Functions for handling subsections of the movement of the orthogonality centre up or down
        void decompose_down(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_down(*this, orth, mode, tol, nchi, save_svd, m_data.active_selection())); }
        void decompose_up(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_up(*this, orth, tol, nchi, save_svd, m_data.active_selection())); }
        void decompose_down_and_apply_to_node(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false, orthogonality::spectrum needs = orthogonality::spectrum::values) { CALL_AND_RETHROW(node_helper::decompose_down_and_apply_to_node(*this, orth, mode, tol, nchi, save_svd, needs, m_data.active_selection())); }
        void decompose_up_and_apply_to_node(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false, orthogonality::spectrum needs = orthogonality::spectrum::values) { CALL_AND_RETHROW(node_helper::decompose_up_and_apply_to_node(*this, orth, tol, nchi, save_svd, needs, m_data.active_selection())); }

        // Function for applying results of orthogonality decomposition to a node
        void apply_to_node(orthogonality_type &orth) { CALL_AND_RETHROW(node_helper::apply_to_node(*this, orth, m_data.active_selection())); }

        // Functions for applying bond matrix.  Here we implement four functions that allow for us to apply bond matrices above this node
        // either to this node or its parent, or apply bond matrices below this node either to this node or its child
        void apply_bond_matrix_to_parent(orthogonality_type &orth) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_parent(*this, orth, m_data.active_selection())); }
        void apply_bond_matrix_from_parent(orthogonality_type &orth) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_parent(*this, orth, m_data.active_selection())); }
        void apply_bond_matrix_to_child(orthogonality_type &orth, size_type mode) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_child(*this, orth, mode, m_data.active_selection())); }
        void apply_bond_matrix_from_child(orthogonality_type &orth, size_type mode) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_child(*this, orth, mode, m_data.active_selection())); }

        // Functions for handling the movement of the orthogonality centre up or down
        void shift_orthogonality_down(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::shift_orthogonality_down(*this, orth, mode, tol, nchi, save_svd, m_data.active_selection())); }
        void shift_orthogonality_up(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::shift_orthogonality_up(*this, orth, tol, nchi, save_svd, m_data.active_selection())); }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_MS_TTN_NODE_HPP_//
