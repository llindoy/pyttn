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

#ifndef PYTTN_TTNS_LIB_TTN_MS_TTN_HPP_
#define PYTTN_TTNS_LIB_TTN_MS_TTN_HPP_

#include <random>
#include <common/tmp_funcs.hpp>
#include <common/exception_handling.hpp>

#include "ttn_nodes/ms_ttn_node.hpp"
#include "ttn_nodes/ttn_node.hpp"
#include "multiset_helpers/multiset_flat_layout.hpp"
#include "multiset_helpers/multiset_action_selection.hpp"
#include "multiset_helpers/multiset_execution_context.hpp"

#include "ttnbase.hpp"
#include "ttn.hpp"
#include "ttnTraits.hpp"

namespace ttns
{
    template <typename T, typename backend>
    class ms_ttn;

    template <typename T, typename backend>
    std::vector<typename linalg::get_real_type<T>::type> multiset_set_weights(const ms_ttn<T, backend> &state);

    template <typename T, typename backend>
    class msttnExpression;

    template <typename T, typename backend>
    using ms_ttn_node = typename tree<multiset_node_data<T, backend>>::node_type;

    template <typename T, typename backend = linalg::blas_backend>
    class ms_ttn : public ttn_base<multiset_node_data, T, backend>
    {
    public:
        using base_type = ttn_base<multiset_node_data, T, backend>;
        using real_type = typename base_type::real_type;
        using matrix_type = typename base_type::matrix_type;

        using value_type = typename base_type::value_type;
        using reference = typename base_type::reference;
        using const_reference = typename base_type::const_reference;
        using size_type = typename linalg::traits<backend>::size_type;

        using node_reference = typename base_type::node_reference;
        using const_node_reference = typename base_type::const_node_reference;

        using tree_type = typename base_type::tree_type;
        using tree_reference = typename base_type::tree_reference;
        using const_tree_reference = typename base_type::const_tree_reference;

        using node_type = typename base_type::node_type;
        using ancestor_index = typename base_type::ancestor_index;

        using bond_matrix_type = typename node_type::bond_matrix_type;

        using slice_type = multiset_ttn_slice<T, backend, false>;
        using const_slice_type = multiset_ttn_slice<T, backend, true>;
        static constexpr std::string_view class_info{"msttn:"};

        template <typename U, typename be>
        friend class ttn;

    private:
        std::shared_ptr<multiset_execution_context> m_execution_context;

        void rebind_execution_context()
        {
            if (!m_execution_context) m_execution_context = std::make_shared<multiset_execution_context>();
            for (auto &node : m_nodes)
            {
                for (auto &data : node()) data.bind_execution_context(m_execution_context);
            }
        }

        // provide access to base class operators
        using base_type::m_hrengine;
        using base_type::m_nleaves;
        using base_type::m_nodes;
        using base_type::m_rengine;
        using base_type::rng;

        using base_type::m_dim_sizes;
        using base_type::m_has_orthogonality_centre;
        using base_type::m_leaf_indices;
        using base_type::m_orthog;

    public:
        using base_type::size;

        std::vector<real_type> set_weights() const
        {
            return multiset_set_weights(*this);
        }

    public:
        ms_ttn() : base_type(), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }

        ms_ttn(const ms_ttn &other)
        try : base_type(other), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct Multiset_TTN object.");
        }

        template <typename U, typename = typename std::enable_if<not std::is_same<T, U>::value, void>::type>
        ms_ttn(const ms_ttn<U, backend> &other)
        try : base_type(other), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct Multiset_TTN object.");
        }

        template <typename INTEGER, typename Alloc>
        ms_ttn(size_type nset, const ntree<INTEGER, Alloc> &topology, bool collapse_bond_matrices=true, bool purification = false, bool allocate_full = true)
        try : base_type(topology, nset, collapse_bond_matrices, purification, false, allocate_full), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct Multiset_TTN object.");
        }

        template <typename INTEGER, typename Alloc>
        ms_ttn(size_type nset, const ntree<INTEGER, Alloc> &topology, const ntree<INTEGER, Alloc> &capacity, bool collapse_bond_matrices=true, bool purification = false, bool allocate_full = true)
        try : base_type(topology, capacity, nset, collapse_bond_matrices, purification, false, allocate_full), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct Multiset_TTN object.");
        }

        ms_ttn(size_type nset, const std::string &_topology, bool collapse_bond_matrices=true, bool purification = false, bool allocate_full = true)
        try : base_type(_topology, nset, collapse_bond_matrices, purification, false, allocate_full), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct Multiset_TTN object.");
        }

        ms_ttn(size_type nset, const std::string &_topology, const std::string &_capacity, bool collapse_bond_matrices=true, bool purification = false, bool allocate_full = true)
        try : base_type(_topology, _capacity, nset, collapse_bond_matrices, purification, false, allocate_full), m_execution_context(std::make_shared<multiset_execution_context>()) { rebind_execution_context(); }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct Multiset_TTN object.");
        }

    public:
        ms_ttn &operator=(const ms_ttn &other)
        {
            if (this != &other)
            {
                CALL_AND_RETHROW(base_type::operator=(other));
                m_execution_context = std::make_shared<multiset_execution_context>();
                rebind_execution_context();
            }
            return *this;
        }

        ms_ttn(ms_ttn &&other) noexcept : base_type(std::move(other)), m_execution_context(std::move(other.m_execution_context))
        {
            rebind_execution_context();
            other.m_execution_context = std::make_shared<multiset_execution_context>();
            other.rebind_execution_context();
        }

        ms_ttn &operator=(ms_ttn &&other) noexcept
        {
            if (this != &other)
            {
                base_type::operator=(std::move(other));
                m_execution_context = std::move(other.m_execution_context);
                rebind_execution_context();
                other.m_execution_context = std::make_shared<multiset_execution_context>();
                other.rebind_execution_context();
            }
            return *this;
        }

        std::shared_ptr<multiset_execution_context> execution_context() const { return m_execution_context; }
        void clear_execution_context() const noexcept { if (m_execution_context) m_execution_context->clear(); }
        void invalidate_execution_context() const noexcept { if (m_execution_context) m_execution_context->invalidate(); }
        void begin_execution_selection(const multiset_flat_layout &layout, const multiset_action_selection &selection, size_type id = 0)
        {
            ASSERT(this->has_orthogonality_centre(), "Cannot bind a multiset selection without an orthogonality centre.");
            rebind_execution_context();
            m_execution_context->begin(layout, selection, this->generation(), this->orthogonality_centre(), id);
        }
        multiset_execution_context::scope scoped_execution_selection(const multiset_flat_layout &layout, const multiset_action_selection &selection, size_type id = 0)
        {
            begin_execution_selection(layout, selection, id);
            return multiset_execution_context::scope(m_execution_context);
        }
        const multiset_action_selection *active_selection() const
        {
            if (m_execution_context && this->has_orthogonality_centre())
                m_execution_context->set_current_position(this->generation(), this->orthogonality_centre());
            return m_execution_context && m_execution_context->valid(this->generation(), this->has_orthogonality_centre() ? this->orthogonality_centre() : multiset_step_selection::invalid_index) ? &m_execution_context->selection : nullptr;
        }

        void force_set_orthogonality_centre(size_t index)
        {
            base_type::force_set_orthogonality_centre(index);
            if (m_execution_context) m_execution_context->set_current_position(this->generation(), this->orthogonality_centre());
        }

        void shift_orthogonality_centre(size_t bond_index, real_type tol = real_type(0), size_type nchi = 0)
        {
            base_type::shift_orthogonality_centre(bond_index, tol, nchi);
            if (m_execution_context) m_execution_context->set_current_position(this->generation(), this->orthogonality_centre());
        }

        template <typename INTEGER, typename Alloc>
        void resize(const ntree<INTEGER, Alloc> &topology, size_type nset = 1, bool collapse_bond_matrices = true, bool purification = false, bool ttndo = false, bool allocate_full = true)
        {
            base_type::resize(topology, nset, collapse_bond_matrices, purification, ttndo, allocate_full);
            m_execution_context = std::make_shared<multiset_execution_context>();
            rebind_execution_context();
        }

        template <typename INTEGER, typename Alloc>
        void resize(const ntree<INTEGER, Alloc> &topology, const ntree<INTEGER, Alloc> &capacity, size_type nset = 1, bool collapse_bond_matrices = true, bool purification = false, bool ttndo = false, bool allocate_full = true)
        {
            base_type::resize(topology, capacity, nset, collapse_bond_matrices, purification, ttndo, allocate_full);
            m_execution_context = std::make_shared<multiset_execution_context>();
            rebind_execution_context();
        }

        void resize(const std::string &topology, size_type nset = 1, bool collapse_bond_matrices = true, bool purification = false, bool ttndo = false, bool allocate_full = true)
        {
            base_type::resize(topology, nset, collapse_bond_matrices, purification, ttndo, allocate_full);
            m_execution_context = std::make_shared<multiset_execution_context>();
            rebind_execution_context();
        }

        void resize(const std::string &topology, const std::string &capacity, size_type nset = 1, bool collapse_bond_matrices = true, bool purification = false, bool ttndo = false, bool allocate_full = true)
        {
            base_type::resize(topology, capacity, nset, collapse_bond_matrices, purification, ttndo, allocate_full);
            m_execution_context = std::make_shared<multiset_execution_context>();
            rebind_execution_context();
        }

        void force_set_orthogonality_centre(const std::list<size_type> &index)
        {
            base_type::force_set_orthogonality_centre(index);
            if (m_execution_context && this->has_orthogonality_centre()) m_execution_context->set_current_position(this->generation(), this->orthogonality_centre());
        }
        template <typename U, typename be>
        ms_ttn &operator=(const ms_ttn<U, be> &other) { CALL_AND_RETHROW(return base_type::operator=(other)); }

        // assign ms_ttn from a (lazy) msttnExpression 
        ms_ttn &operator=(const msttnExpression<T, backend> &expr);

        template <typename U, typename be>
        ms_ttn &assign_set(size_type set, const ttn<U, be> &other)
        {
            ASSERT(set < this->nset(), "Cannot set ms_ttn set, index out of bounds.");
            ASSERT(has_same_structure(*this, other), "The input hiearchical tucker tensors do not both have the same topology as the matrix_element object.");
            for (size_type id = 0; id < this->size(); ++id)
            {
                // the set tensor is written on the side its node has been placed on
                linalg::residency::current_side_scope<backend> _side(m_nodes[id].residency_preference());
                m_nodes[id]()[set] = other[id]();
            }
            this->mark_modified();
            return *this;
        }

    public:
        template <typename U, typename be>
        void set_slice(size_type sind, const ttn<U, be> &o)
        {
            ASSERT(has_same_structure(o, *this), "Cannot assign ms_ttn slice unless it has the correct structure.");
            ASSERT(o.mode_dimensions() == this->mode_dimensions(), "Cannot assign ms_ttn slice if the dimensions are not the same.");

            bool all_fit = true;
            // first check to see if the current structure can fit the assigned structure.  If it can then we don't have any problems
            for (auto z : common::zip(*this, o))
            {
                if (!std::get<0>(z)()[sind].can_fit_node(std::get<1>(z)()))
                {
                    all_fit = false;
                }
            }

            for (size_type id = 0; id < this->size(); ++id)
            {
                linalg::residency::current_side_scope<backend> _side(m_nodes[id].residency_preference());
                CALL_AND_HANDLE(m_nodes[id]()[sind] = o[id](), "Failed when assigning slice index.");
            }
            if (!all_fit)
            {
                this->reset_orthogonality();
            }

            if (this->has_orthogonality_centre())
            {
                if (!(o.has_orthogonality_centre() && o.orthogonality_centre() == this->orthogonality_centre()))
                {
                    this->reset_orthogonality_centre();
                }
            }
            this->mark_modified();
        }

        template <typename U, typename be, bool C2>
        void set_slice(size_type sind, const multiset_ttn_slice<U, be, C2> &o)
        {
            ASSERT(has_same_structure(o.obj(), *this), "Cannot assign ms_ttn slice unless it has the correct structure.");
            ASSERT(o.obj().mode_dimensions() == this->mode_dimensions(), "Cannot assign ms_ttn slice if the dimensions are not the same.");

            bool all_fit = true;
            // first check to see if the current structure can fit the assigned structure.  If it can then we don't have any problems
            for (auto z : common::zip(*this, o.obj()))
            {
                if (!std::get<0>(z)()[sind].can_fit_node(std::get<1>(z)()[o.slice_index()]))
                {
                    all_fit = false;
                }
            }

            for (size_type id = 0; id < this->size(); ++id)
            {
                linalg::residency::current_side_scope<backend> _side(m_nodes[id].residency_preference());
                CALL_AND_HANDLE(m_nodes[id]()[sind] = o.obj()[id]()[o.slice_index()], "Failed when assigning slice index.");
            }
            if (!all_fit)
            {
                this->reset_orthogonality();
            }

            if (this->has_orthogonality_centre())
            {
                if (!(o.obj().has_orthogonality_centre() && o.obj().orthogonality_centre() == this->orthogonality_centre()))
                {
                    this->reset_orthogonality_centre();
                }
            }
            this->mark_modified();
        }

        template <typename int_type>
        void set_state(size_type sind, const std::vector<int_type> &si, bool randomise_internal = true) { invalidate_execution_context(); CALL_AND_RETHROW(this->_set_state(si, sind, randomise_internal, randomise_internal)); }

        template <typename U, typename be>
        void set_product(size_type sind, const std::vector<linalg::vector<U, be>> &ps, bool randomise_internal = true) { invalidate_execution_context(); CALL_AND_RETHROW(this->_set_product(ps, sind, randomise_internal)); }

        template <typename Rvec>
        void sample_product_state(size_type sind, std::vector<size_t> &state, const std::vector<Rvec> &relval, bool randomise_internal = true) { CALL_AND_RETHROW(this->_sample_product_state(state, relval, sind, randomise_internal)); }

        template <typename U, typename int_type>
        void set_state(const std::vector<U> &coeff, const std::vector<std::vector<int_type>> &si, bool random_unoccupied_initialisation = false, bool randomise_internal = true)
        {
            ASSERT(coeff.size() == si.size() && coeff.size() == this->nset(), "Cannot set ttnbase to specified state.  Input arrays are not the correct size.");

            for (size_type set_index = 0; set_index < this->nset(); ++set_index)
            {
                ASSERT(si[set_index].size() == this->nmodes(), "Cannot set ttnbase to specified state.  The state does not have the required numbers of modes.");

                for (size_type i = 0; i < this->nmodes(); ++i)
                {
                    ASSERT(static_cast<size_type>(si[set_index][i]) < m_dim_sizes[i], "Cannot set state, state index out of bounds.");
                }
            }

            // now zero the state
            this->zero();

            for (size_type set_index = 0; set_index < this->nset(); ++set_index)
            {
                // set each of the states
                this->initialise_logical_tensors_product_state(set_index, randomise_internal);

                for (size_type i = 0; i < this->nmodes(); ++i)
                {
                    CALL_AND_HANDLE(m_nodes[m_leaf_indices[i]].set_leaf_node_state(set_index, si[set_index][i], m_rengine, random_unoccupied_initialisation), "Failed to set state.");
                }

                // and scale them by the coeff array
                m_nodes[0]()[set_index] *= T(coeff[set_index]);
            }

            // now enforce that the orthogonality centre is at the root
            this->force_set_orthogonality_centre(0);
        }

        template <typename V, typename U, typename be>
        void set_product(const std::vector<U> &coeff, const std::vector<std::vector<linalg::vector<V, be>>> &ps, bool randomise_internal = true)
        {
            ASSERT(coeff.size() == ps.size() && coeff.size() == this->nset(), "Cannot set ttnbase to specified state.  Input arrays are not the correct size.");

            for (size_type set_index = 0; set_index < this->nset(); ++set_index)
            {
                ASSERT(ps[set_index].size() == this->nmodes(), "Cannot set ttnbase to specified state.  The state does not have the required numbers of modes.");
            }

            // now zero the state
            this->zero();

            for (size_type set_index = 0; set_index < this->nset(); ++set_index)
            {
                // set each of the states
                this->initialise_logical_tensors_product_state(set_index, randomise_internal);

                for (size_type i = 0; i < this->nmodes(); ++i)
                {
                    m_nodes[m_leaf_indices[i]].set_leaf_node_vector(set_index, ps[set_index][i], m_rengine);
                }

                // and scale them by the coeff array
                m_nodes[0]()[set_index] *= coeff[set_index];
            }

            // now enforce that the orthogonality centre is at the root
            this->force_set_orthogonality_centre(0);
        }

        void set_purification(bool randomise_internal = true)
        {
            ASSERT(this->is_purification(), "Set state requires a purification state.");
            this->zero();
            size_type ns = static_cast<size_type>(std::sqrt(this->nset()));
            ASSERT(ns * ns == this->nset(), "Cannot set purification state.  The set dimension is not a perfect square and therefore cannot represent composite system, ancilla states.");

            // now set up the purification state.
            for (size_type i = 0; i < ns; ++i)
            {
                size_type j = (i + 1) % ns;
                size_type set_index = i * ns + j;

                // set each of the states
                this->initialise_logical_tensors_product_state(set_index, randomise_internal);

                for (size_type mode = 0; mode < this->nmodes(); ++mode)
                {
                    m_nodes[m_leaf_indices[mode]].set_leaf_purification(set_index, m_rengine);
                }

                // and scale them by the coeff array
                m_nodes[0]()[set_index] *= 1.0 / std::sqrt(ns);
            }
        }

    public:
        slice_type slice(size_type i)
        {
            ASSERT(i < this->nset(), "Cannot access ms_ttn slice index out of bounds.");
            return slice_type(*this, i);
        }
        const_slice_type slice(size_type i) const
        {
            ASSERT(i < this->nset(), "Cannot access ms_ttn slice index out of bounds.");
            return const_slice_type(*this, i);
        }

    public:
        size_type nthreads() const { return m_orthog.nthreads(); }
        size_type &nthreads() { return m_orthog.nthreads(); }
        void set_nthreads(size_t nthreads) const{const_cast<typename ms_ttn<T, backend>::orthogonality_type &>(m_orthog).nthreads() = nthreads;}

        size_type maximum_bond_dimension() const
        {
            size_type mbd = 0;
            for (const auto &n : m_nodes)
            {
                if (n.maxhrank() > mbd)
                {
                    mbd = n.maxhrank();
                }
            }
            return mbd;
        }

        std::vector<size_type> maximum_bond_dimension_per_set() const
        {
            size_type ns = this->nset();
            std::vector<size_type> mbd(ns, 0);
            for (const auto &n : m_nodes)
            {
                for (size_type alpha = 0; alpha < ns; ++alpha)
                {
                    size_type hr = n.hrank(alpha);
                    if (hr > mbd[alpha])
                    {
                        mbd[alpha] = hr;
                    }
                }
            }
            return mbd;
        }

        real_type bond_entropy(size_t /*bond_index*/)
        {
            /*
                    try
                    {
                        if(!m_orthog.is_initialised()){m_orthog.init(*this, m_maxsize, m_maxcapacity);}

                        ASSERT(this->has_orthogonality_centre(), "The orthogonality centre must be specified in order to allow for it to be shifted.");
                        ASSERT(bond_index < m_nodes[m_orthogonality_centre].nbonds(), "Failed to shift orthogonality centre along bond.  Bond index out of bounds.");

                        bool bond_shifted = false;
                        //if we aren't at the root node - then we first check whether the bond_index is 0 in which case we should shift the
                        if(!m_nodes[m_orthogonality_centre].is_root())
                        {
                            //if the bond index is zero then we shift the orthogonality centre up the tree
                            if(bond_index == 0)
                            {
                                //perform the svd of this node
                                CALL_AND_HANDLE(l2r_core::evaluate(m_ortho_engine, m_nodes[m_orthogonality_centre]), "Failed to evaluate the leaf_to_root_decomposition for a given node.");
                                bond_shifted = true;
                            }
                            else
                            {
                                --bond_index;
                            }
                        }
                        if(!bond_shifted)
                        {
                            //evaluate the root to leaf decomposition provided we aren't at the leaf node and update the mean field hamiltonian
                            CALL_AND_HANDLE(r2l_core::evaluate(m_ortho_engine, m_nodes[m_orthogonality_centre], m_U, bond_index), "Failed to compute the root to leaf decomposition for a node.");
                        }

                        real_type be = 0.0;
                        for(size_type i = 0; i < m_orthog.eng().Shost().size(); ++i)
                        {
                            real_type si = m_orthog.eng().Shost()(i, i);
                            be += si*si*std::log(si*si);
                        }
                        return be;
                    }
                    catch(const std::exception& ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to shift orthogonality centre.");
                    }
                    */
        }

        real_type compute_maximum_bond_entropy()
        {
            /*
                    try
                    {
                        //first we ensure that the ttn is orthogonalised to the root node
                        CALL_AND_HANDLE(this->orthogonalise(), "Failed to orthogonalise ttn object.");

                        //now we perform an euler tour of the tree structure and truncate each bond on our first pass through ultimately shifting the orthogonality centre to the root of the tree.
                        if(!m_euler_tour_initialised)
                        {
                            traversal_path::initialise_euler_tour(*this, m_euler_tour);
                        }

                        m_maximum_bond_entropy = 0;

                        m_euler_tour.reset_visits();
                        //now perform the euler tour
                        for(size_type id : m_euler_tour)
                        {
                            size_type times_visited = m_euler_tour.times_visited(id);
                            m_euler_tour.visit(id);

                            const auto& A = m_nodes[id];
                            //now provided this isn't the first time we've traversed the node we will need to apply a root to leaf node decomposition to
                            //it so that we can propagate factors down the tree structure to its children.
                            if(!m_euler_tour.last_visit(id))
                            {
                                //get the index of the child we will be performing the decomposition for
                                size_type mode = times_visited;

                                //if we aren't at the leaf node we shift the orthogonality centre down the correct node
                                if(!A.is_leaf())
                                {
                                    ASSERT(id == m_orthogonality_centre, "Something went wrong when performing euler tour.");
                                    this->shift_orthogonality_centre(mode + (id == 0 ? 0 : 1), 0.0, 0, false, true);
                                }
                            }
                            //if it is our final time accessing the node we shift the orthogonality centre back up the tree
                            else
                            {
                                if(!A.is_root())
                                {
                                    ASSERT(id == m_orthogonality_centre, "Something went wrong when performing euler tour final.");
                                    this->shift_orthogonality_centre(0, 0.0, 0, false, true);
                                }
                            }
                        }
                        m_euler_tour.reset_visits();
                        return m_maximum_bond_entropy;
                    }
                    catch(const std::exception& ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to truncate ttn object.");
                    }
            */
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
            m_execution_context = std::make_shared<multiset_execution_context>();
            rebind_execution_context();
        }
#endif

    public:
        template <typename bType>
        static void flatten(const std::vector<bType> &buf, linalg::vector<T, backend> &res)
        {
            size_t size = 0;
            for (size_t i = 0; i < buf.size(); ++i)
            {
                size += buf[i].size();
            }
            res.resize(size);
            size_t iskip = 0;
            for (size_t i = 0; i < buf.size(); ++i)
            {
                linalg::backend_algebra<backend>::copy(buf[i].buffer(), buf[i].size(), res.buffer() + iskip);
                iskip += buf[i].size();
            }
        }

        template <typename bType>
        static void flatten(const std::vector<bType> &buf, linalg::reinterpreted_tensor<T, 1, backend> &res)
        {
            size_t size = 0;
            for (size_t i = 0; i < buf.size(); ++i)
            {
                size += buf[i].size();
            }
            ASSERT(res.size() == size, "Cannot flatten array invalid size.");
            size_t iskip = 0;
            for (size_t i = 0; i < buf.size(); ++i)
            {
                linalg::backend_algebra<backend>::copy(buf[i].buffer(), buf[i].size(), res.buffer() + iskip);
                iskip += buf[i].size();
            }
        }

        template <typename ftype, typename bType>
        static void unpack(const ftype &res, std::vector<bType> &buf)
        {
            size_t size = 0;
            for (size_t i = 0; i < buf.size(); ++i)
            {
                size += buf[i].size();
            }
            ASSERT(res.size() == size, "Failed to unpack flattened array into multiset type.  Incompatibles sizes.");

            size_t iskip = 0;
            for (size_t i = 0; i < buf.size(); ++i)
            {
                linalg::backend_algebra<backend>::copy(res.buffer() + iskip, buf[i].size(), buf[i].buffer());
                iskip += buf[i].size();
            }
        }
    };

    template <typename T, typename backend>
    std::ostream &operator<<(std::ostream &os, const ms_ttn<T, backend> &t)
    {
        os << "dims: [";
        for (size_t i = 0; i < t.nmodes(); ++i)
        {
            os << t.dim(i) << (i + 1 != t.nmodes() ? ", " : "]");
        }
        os << std::endl
           << static_cast<const tree<multiset_node_data<T, backend>> &>(t);
        return os;
    }

    template <typename T, typename backend>
    using multiset_httensor = ms_ttn<T, backend>;

    template <typename T, typename backend>
    class ttn_traits<ms_ttn<T, backend>>
    {
    public:
        using value_type = T;
        using backend_type = backend;
        using ref = ms_ttn<T, backend> &;
        using const_ref = const ms_ttn<T, backend> &;
        static constexpr bool is_resizeable() { return true; }
    };

} // namespace ttns

#include "multiset_ttn_slice.hpp"

#endif // PYTTN_TTNS_LIB_TTN_MS_TTN_HPP_//
