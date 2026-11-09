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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_BASE_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_BASE_HPP_

#include <random>
#include <map>
#include <vector>
#include <optional>

#include <linalg/utils/genrandom.hpp>
#include <linalg/backends/compute_scope.hpp>

#include <common/tmp_funcs.hpp>
#include <common/exception_handling.hpp>

#include "ttn_nodes/ms_ttn_node.hpp"
#include "ttn_nodes/ttn_node.hpp"
#include "placement_profile.hpp"

#include "tree/ntree_builder.hpp"

#include "sweeping/sweeping_path.hpp"
#include "orthogonality/decomposition_engine.hpp"
#include "orthogonality/root_to_leaf_decomposition.hpp"
#include "orthogonality/leaf_to_root_decomposition.hpp"

namespace ttns
{

    template <typename T, typename backend, bool CONST>
    class multiset_ttn_slice;

    template <typename size_type>
    struct level_pair_comp
    {
        bool operator()(const std::pair<size_type, size_type> &lhs, const std::pair<size_type, size_type> &rhs) const
        {
            if (lhs.second == rhs.second){return lhs.first > rhs.first;}
            return lhs.second > rhs.second;
        }
    };

    template <template <typename, typename> class node_class, typename T, typename backend = linalg::blas_backend>
    class ttn_base : public tree<node_class<T, backend>>
    {
    public:
        static_assert(linalg::is_number<T>::value, "The first template argument to the ttn object must be a valid number type.");
        static_assert(linalg::is_valid_backend<backend>::value, "The second template argument to the ttn object must be a valid backend.");

        using real_type = typename linalg::get_real_type<T>::type;

        using matrix_type = linalg::matrix<T, backend>;
        using base_type = tree<node_class<T, backend>>;

        using reference = typename base_type::reference;
        using const_reference = typename base_type::const_reference;
        using size_type = typename linalg::traits<backend>::size_type;

        using node_reference = typename base_type::node_reference;
        using const_node_reference = typename base_type::const_node_reference;

        using tree_type = typename base_type::tree_type;
        using tree_reference = typename base_type::tree_reference;
        using const_tree_reference = typename base_type::const_tree_reference;

        using node_type = typename base_type::node_type;
        using bond_matrix_type = typename node_type::bond_matrix_type;
        using population_matrix_type = typename node_type::population_matrix_type;
        using orthogonality_type = typename node_type::orthogonality_type;
        using value_type = typename node_type::value_type;

        using hrank_info = std::map<std::pair<size_t, size_t>, typename node_type::hrank_type>;

        using ancestor_index = std::set<std::pair<size_type, size_type>, level_pair_comp<size_type>>;

        template <template <typename, typename> class nc, typename U, typename be>
        friend class ttn_base;
        friend ttn<T, backend>;
        friend ms_ttn<T, backend>;

    private:
        // provide access to base class operators
        using base_type::m_nleaves;
        using base_type::m_nodes;

        std::vector<size_type> m_dim_sizes;
        std::vector<size_type> m_dim_sizes_lhd;
        std::vector<size_type> m_leaf_indices;

        orthogonality_type m_orthog;

        size_type m_orthogonality_centre = 0;
        bool m_has_orthogonality_centre = false;

        size_type m_highest_active_node = 0;
        size_type m_generation = 0;
        bool m_track_generation = true;

        size_type m_nset = 1;
        size_type m_nset_lhd = 1;

        real_type m_maximum_bond_entropy = 0;

        sweeping::traversal_path m_euler_tour;
        bool m_euler_tour_initialised = false;

        linalg::random_engine<linalg::blas_backend> m_hrengine;
        linalg::random_engine<backend> m_rengine;

        bool m_purification = false;

        bool m_ttndo = false;

        std::optional<size_type> m_gpu_threshold;   // unset takes the calibrated default
        size_type m_gpu_return_threshold = size_type(1) << 14;
        std::shared_ptr<const placement_profile> m_placement_profile;   // measured placement, used while no threshold is set

    public:
        const orthogonality_type &orthogonality_engine() const { return m_orthog; }
        orthogonality_type &orthogonality_engine() { return m_orthog; }

        size_type minimum_truncated_bond() const { return m_orthog.minimum_truncated_bond(); }
        void set_minimum_truncated_bond(size_type n) { m_orthog.set_minimum_truncated_bond(n); }

    public:
        using base_type::size;

        template <typename U, typename be>
        void copy_mode_structure(const ttn_base<node_class, U, be> &other)
        {
            m_dim_sizes = other.mode_dimensions();
            m_dim_sizes_lhd = other.mode_dimensions_lhd();
            m_leaf_indices = other.leaf_indices();
            m_nset = other.m_nset;
            m_nset_lhd = other.m_nset_lhd;       
            
            if (other.m_euler_tour_initialised)
            {
                m_euler_tour = other.m_euler_tour;
                m_euler_tour_initialised = other.m_euler_tour_initialised;
            }

        }

    public:
        ttn_base() : base_type(), m_dim_sizes(), m_orthog() {}

        ttn_base(const ttn_base &other) : ttn_base()
        {
            CALL_AND_RETHROW(_assign_ttn(other));
        }

        template <typename U, typename = typename std::enable_if<not std::is_same<T, U>::value, void>::type>
        ttn_base(const ttn_base<node_class, U, backend> &other) : ttn_base()
        {
            CALL_AND_RETHROW(_assign_ttn(other));
        }

        // construct from a state held on another backend (host <-> device)
        template <typename U, typename be, typename = typename std::enable_if<not std::is_same<be, backend>::value, void>::type>
        ttn_base(const ttn_base<node_class, U, be> &other) : ttn_base()
        {
            CALL_AND_RETHROW(_assign_ttn(other));
        }

        template <typename INTEGER, typename Alloc>
        ttn_base(const ntree<INTEGER, Alloc> &topology, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false) : m_nset(nset), m_purification(purification), m_ttndo(ttndo)
        {
            CALL_AND_HANDLE(construct_topology(topology, nset, collapse_bond_matrices, allocate_full), "Failed to construct the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        template <typename INTEGER, typename Alloc>
        ttn_base(const ntree<INTEGER, Alloc> &topology, const ntree<INTEGER, Alloc> &capacity, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false) : m_nset(nset), m_purification(purification), m_ttndo(ttndo)
        {
            CALL_AND_HANDLE(construct_topology(topology, capacity, nset, collapse_bond_matrices, allocate_full), "Failed to construct the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        ttn_base(const std::string &_topology, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false) : m_nset(nset), m_purification(purification), m_ttndo(ttndo)
        {
            ntree<size_type> topology(_topology);
            CALL_AND_HANDLE(construct_topology(topology, nset, collapse_bond_matrices, allocate_full), "Failed to construct the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        ttn_base(const std::string &_topology, const std::string &_capacity, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false) : m_nset(nset), m_purification(purification), m_ttndo(ttndo)
        {
            ntree<size_type> topology(_topology);
            ntree<size_type> capacity(_capacity);
            CALL_AND_HANDLE(construct_topology(topology, capacity, nset, collapse_bond_matrices, allocate_full), "Failed to construct the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

    protected:
        template <typename U, typename be>
        void copy_node_from(size_type id, const ttn_base<node_class, U, be> &other)
        {
            using node_assignment = node_data_traits::assignment_traits<node_class<T, backend>, node_class<U, be>>;
            static_assert(node_assignment::is_applicable::value, "Failed to copy ttn object.  The assignment operator is not applicable with the input type.");
            node_assignment assign;

            linalg::side_scope<backend> _side(other[id].compute_side());
            CALL_AND_HANDLE(assign(m_nodes[id](), other[id]()), "Failed when assigning node data.");
            if constexpr (residency_backend()){m_nodes[id].set_compute_side(other[id].compute_side());}
        }

        template <typename U, typename be>
        void _assign_ttn(const ttn_base<node_class, U, be> &other)
        {
            copy_residency_policy(other);
            m_placement_profile = other.get_placement_profile();

            // first we check whether the current ttn object is capable of fitting the other one.  If it is then we don't need to attempt a reallocation at all
            if (has_same_structure(*this, other) && other.mode_dimensions() == this->mode_dimensions() && this->nset() == other.nset() && this->is_purification() == other.is_purification() && this->is_ttndo() == other.is_ttndo())
            {
                bool all_fit = true;
                // first check to see if the current structure can fit the assigned structure.  If it can then we don't have any problems
                for (auto z : common::zip(m_nodes, other)){if (!std::get<0>(z).can_fit_node(std::get<1>(z)())){all_fit = false;}}

                for (size_type id = 0; id < other.size(); ++id){CALL_AND_RETHROW(copy_node_from(id, other));}
                if (!all_fit){reset_orthogonality();}

                m_hrengine = other.m_hrengine;
                copy_random_engine(m_rengine, other.m_rengine);

                m_purification = other.is_purification();
                m_ttndo = other.is_ttndo();
                m_orthogonality_centre = other.m_orthogonality_centre;
                m_has_orthogonality_centre = other.m_has_orthogonality_centre;
                m_highest_active_node = other.m_highest_active_node;

                if (other.m_euler_tour_initialised)
                {
                    m_euler_tour = other.m_euler_tour;
                    m_euler_tour_initialised = other.m_euler_tour_initialised;
                }
            }

            // otherwise we reassign
            else
            {
                clear();
                CALL_AND_RETHROW(base_type::construct_topology(other));
                for (size_type id = 0; id < other.size(); ++id){CALL_AND_RETHROW(copy_node_from(id, other));}
                m_dim_sizes = other.mode_dimensions();
                m_dim_sizes_lhd = other.mode_dimensions_lhd();
                m_leaf_indices = other.leaf_indices();
                m_nset = other.m_nset;
                m_nset_lhd = other.m_nset_lhd;

                m_orthog.clear();
                m_hrengine = other.m_hrengine;
                copy_random_engine(m_rengine, other.m_rengine);

                m_purification = other.is_purification();
                m_ttndo = other.is_ttndo();
                m_orthogonality_centre = other.m_orthogonality_centre;
                m_has_orthogonality_centre = other.m_has_orthogonality_centre;
                m_highest_active_node = other.m_highest_active_node;

                m_euler_tour = other.m_euler_tour;
                m_euler_tour_initialised = other.m_euler_tour_initialised;
            }
            mark_modified();
        }

    public:
        void reset_orthogonality() { m_orthog.clear(); }

        void reset_orthogonality_centre()
        {
            m_orthogonality_centre = 0;
            m_has_orthogonality_centre = false;
            m_highest_active_node = 0;
        }

    public:
        size_type generation() const noexcept { return m_generation; }
        void mark_modified()
        {
            if (m_track_generation){++m_generation;}
        }
        void force_mark_modified() { ++m_generation; }
        void pause_generation_tracking() { m_track_generation = false; }
        void resume_generation_tracking() { m_track_generation = true; }

    public:
        static constexpr bool residency_backend()
        {
#ifdef PYTTN_BUILD_CUDA
            return std::is_same<backend, linalg::cuda_backend>::value;
#else
            return false;
#endif
        }

        size_type gpu_threshold() const
        {
            if constexpr (!residency_backend()){return 0;}
            else{return m_gpu_threshold ? *m_gpu_threshold : static_cast<size_type>(linalg::placement_costs().default_gpu_threshold);}
        }
        void gpu_threshold(std::optional<size_type> v)
        {
            // a backend with a single memory space has no placement to set, and its states move to the device unset
            if constexpr (!residency_backend()){return;}
            m_gpu_threshold = v;
            if (v && *v != 0 && m_gpu_return_threshold > *v){m_gpu_return_threshold = *v;}
        }
        const std::optional<size_type> &explicit_gpu_threshold() const { return m_gpu_threshold; }

        size_type gpu_return_threshold() const { return m_gpu_return_threshold; }
        void gpu_return_threshold(size_type v)
        {
            ASSERT(gpu_only() || v <= gpu_threshold(), "Failed to set the residency return threshold.  It must not exceed the device threshold.");
            m_gpu_return_threshold = v;
        }

        bool gpu_only() const { return measured_placement() == nullptr && gpu_threshold() == 0; }

        // The measured placement of a profiled workload (see placement_profile), used by a state that has not set a threshold
        void set_placement_profile(std::shared_ptr<const placement_profile> p) { m_placement_profile = std::move(p); }
        const std::shared_ptr<const placement_profile> &get_placement_profile() const { return m_placement_profile; }
        const placement_profile *measured_placement() const
        {
            if (m_gpu_threshold || !m_placement_profile || m_placement_profile->device_from.size() != this->size()){return nullptr;}
            return m_placement_profile.get();
        }

        size_type return_threshold() const { return std::min(m_gpu_return_threshold, gpu_threshold()); }

        // set both thresholds as another state holds them: a threshold that is unset there stays unset here
        void residency_policy(std::optional<size_type> threshold, size_type return_threshold)
        {
            // a state on a backend with a single memory space has no placement policy to take
            if constexpr (!residency_backend()){return;}
            m_gpu_threshold = threshold;
            m_gpu_return_threshold = return_threshold;
        }

        template <typename other_type>
        void copy_residency_policy(const other_type &o){residency_policy(o.explicit_gpu_threshold(), o.gpu_return_threshold());}

        // The number of tensor elements of a node.  
        size_type node_element_count(size_type id) const
        {
            const auto &data = m_nodes[id]();
            if constexpr (std::is_same<node_class<T, backend>, multiset_node_data<T, backend>>::value)
            {
                size_type n = 0;
                for (const auto &d : data)
                {
                    if (d.size() > n){n = d.size();}
                }
                return n;
            }
            else{return data.size();}
        }

        // The number of tensor elements a node is placed by under the default threshold: all of its sets together when every bond
        // of the node is at capacity (its work is then the fixed size work batched over its sets), and its largest set while a bond
        // can still grow (its work then includes the expansions, which run set by set)
        size_type node_default_elements(size_type id) const
        {
            const auto &node = m_nodes[id];
            size_type total = 0;
            for (size_type s = 0; s < node.nset(); ++s)
            {
                const auto &d = node.dataview(s);
                if (d.hrank() < d.max_hrank()){return node_element_count(id);}
                for (size_type m = 0; m < d.nmodes(); ++m){if (d.dim(m) < d.max_dim(m)){return node_element_count(id);}}
                total += d.size();
            }
            return total;
        }

        // The side a node with n tensor elements runs on, given the side it was on before.  None when the policy is off.
        std::optional<linalg::compute_side> side_for_count(size_type n, std::optional<linalg::compute_side> prior) const
        {
            if constexpr (residency_backend())
            {
                const size_type threshold = gpu_threshold();
                if (threshold == 0){return std::nullopt;}
                if (n >= threshold){return linalg::compute_side::device;}
                if (n < return_threshold()){return linalg::compute_side::host;}
                if (prior.has_value()){return prior;}
                return linalg::compute_side::device;
            }
            else
            {
                (void)n;
                (void)prior;
                return std::nullopt;
            }
        }

        // Place node id: by the measured placement if there is one, else by its largest set against an explicit threshold, or by
        // node_default_elements against the default one
        void stamp_node(size_type id) const
        {
            if constexpr (residency_backend())
            {
                const auto &node = m_nodes[id];
                if (const auto *p = measured_placement())
                {
                    node.set_compute_side(node_element_count(id) >= p->device_from[id] ? linalg::compute_side::device : linalg::compute_side::host);
                    node.set_host_decomposition_upto(p->host_decomposition_upto[id]);
                    return;
                }
                node.set_compute_side(side_for_count(m_gpu_threshold ? node_element_count(id) : node_default_elements(id), node.compute_side()));
                node.set_host_decomposition_upto(std::nullopt);
            }
            else{(void)id;}
        }

        void apply_residency_policy() const
        {
            if constexpr (residency_backend())
            {
                for (size_type id = 0; id < this->size(); ++id){stamp_node(id);}
            }
        }

        // The side the work on node id runs on.  None when the policy is off, otherwise the node must have been assigned a side.
        std::optional<linalg::compute_side> node_side(size_type id) const
        {
            if constexpr (residency_backend()){return node_side(m_nodes[id]);}
            else
            {
                (void)id;
                return std::nullopt;
            }
        }

        std::optional<linalg::compute_side> node_side(const node_type &node) const
        {
            if constexpr (residency_backend())
            {
                if (gpu_only()){return std::nullopt;}

                const auto side = node.compute_side();
                ASSERT(side.has_value(), "The active node has not been assigned a compute side.");
                return side;
            }
            else
            {
                (void)node;
                return std::nullopt;
            }
        }

        // The side of whichever of this node and the matching node of other is larger
        template <typename other_type>
        std::optional<linalg::compute_side> pair_side(size_type id, const other_type &other) const
        {
            if constexpr (residency_backend())
            {
                if (gpu_only()){return std::nullopt;}
                if (other.node_element_count(id) > node_element_count(id)){return other.node_side(id);}
                return node_side(id);
            }
            else
            {
                (void)id;
                (void)other;
                return std::nullopt;
            }
        }

        // The number of nodes that are on the device
        size_type device_resident_nodes() const
        {
            if constexpr (residency_backend())
            {
                // outside the heterogeneous policy every node is on the device
                if (gpu_only()){return this->size();}
                size_type count = 0;
                for (size_type id = 0; id < this->size(); ++id){if (m_nodes[id].compute_side() == linalg::compute_side::device){++count;}}
                return count;
            }
            else{return 0;}
        }

        // The number of parent/child nodes on a different backend
        size_type number_boundary_edges() const
        {
            if constexpr (residency_backend())
            {
                size_type count = 0;
                for (size_type id = 1; id < this->size(); ++id)
                {
                    const size_type parent = m_nodes[id].parent().id();
                    if (m_nodes[id].compute_side() != m_nodes[parent].compute_side()){++count;}
                }
                return count;
            }
            else{return 0;}
        }

        // The side stored on node id, without checking that one has been assigned
        std::optional<linalg::compute_side> stored_node_side(size_type id) const
        {
            if constexpr (residency_backend()){return m_nodes[id].compute_side();}
            else
            {
                (void)id;
                return std::nullopt;
            }
        }

    public:
        ttn_base &operator=(const ttn_base &other)
        {
            _assign_ttn(other);
            return *this;
        }

        template <typename U, typename be, typename = typename std::enable_if<not std::is_same<T, U>::value or not std::is_same<be, backend>::value, void>::type>
        ttn_base &operator=(const ttn_base<node_class, U, be> &other)
        {
            _assign_ttn(other);
            return *this;
        }

        template <typename INTEGER, typename Alloc>
        void resize(const ntree<INTEGER, Alloc> &topology, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false)
        {
            CALL_AND_HANDLE(clear(), "Failed to resize ttn object.  Failed to clear currently allocated data.");
            m_purification = purification;
            m_ttndo = ttndo;
            CALL_AND_HANDLE(construct_topology(topology, nset, collapse_bond_matrices, allocate_full), "Failed to resize the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        template <typename INTEGER, typename Alloc>
        void resize(const ntree<INTEGER, Alloc> &topology, const ntree<INTEGER, Alloc> &capacity, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false)
        {
            CALL_AND_HANDLE(clear(), "Failed to resize ttn object.  Failed to clear currently allocated data.");
            m_purification = purification;
            m_ttndo = ttndo;
            CALL_AND_HANDLE(construct_topology(topology, capacity, nset, collapse_bond_matrices, allocate_full), "Failed to resize the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        void resize(const std::string &_topology, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false)
        {
            ntree<size_type> topology(_topology);
            CALL_AND_HANDLE(resize(topology, nset, collapse_bond_matrices, purification, ttndo, allocate_full), "Failed to resize the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        void resize(const std::string &_topology, const std::string &_capacity, size_type nset = 1, bool collapse_bond_matrices=true, bool purification = false, bool ttndo = false, bool allocate_full = false)
        {
            ntree<size_type> topology(_topology);
            ntree<size_type> capacity(_capacity);
            CALL_AND_HANDLE(resize(topology, capacity, nset, collapse_bond_matrices, purification, ttndo, allocate_full), "Failed to resize the ttn object.  Failed to allocate tree structure from topology ntree.");
        }

        std::mt19937 &rng() { return m_hrengine.rng(); }
        const std::mt19937 &rng() const { return m_hrengine.rng(); }

        linalg::random_engine<backend> &random_engine() { return m_rengine; }
        const linalg::random_engine<backend> &random_engine() const { return m_rengine; }

        linalg::random_engine<linalg::blas_backend> &random_engine_host() { return m_hrengine; }
        const linalg::random_engine<linalg::blas_backend> &random_engine_host() const { return m_hrengine; }

        template <typename sseq>
        void set_seed(sseq &seed)
        {
            m_hrengine.set_seed(seed);
            m_rengine.set_seed(seed);
        }

        void random()
        {
#ifdef TRACE_LOG
            logging::trace("initialising ttn with random entries.");
#endif
            try
            {
                if (!m_orthog.is_initialised()){m_orthog.init(*this);}

                for (auto &n : reverse(m_nodes))
                {
                    n.set_node_random(m_rengine);
                    if (!n.is_root())
                    {
                        CALL_AND_HANDLE(n.shift_orthogonality_up(m_orthog), "Failed to shift orthogonality up.");
                    }
                }
                m_orthogonality_centre = 0;
                m_has_orthogonality_centre = true;
                mark_modified();
                normalise();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise random tensors.");
            }
        }

        void zero()
        {
#ifdef TRACE_LOG
            logging::trace("initialising ttn with zero entries.");
#endif
            for (auto &ch : reverse(m_nodes)){ch.zero();}
            m_has_orthogonality_centre = false;
            mark_modified();
        }

    protected:
        template <typename int_type>
        void _set_state(const std::vector<int_type> &si, size_type set_index = 0, bool use_purification_info = false, bool random_unoccupied_initialisation = true, bool randomise_internal = true)
        {
#ifdef TRACE_LOG
            logging::trace("setting ttn to state."); 
#endif
            // if we aren't using the set_state_purification function or we don't have a purification then we just set as usual
            if (!use_purification_info || !m_purification)
            {
                ASSERT(set_index < this->nset(), "Cannot set ttnbase to specified state.  Set index out of bounds.");
                ASSERT(si.size() == this->nmodes(), "Cannot set ttnbase to specified state.  The state does not have the required numbers of modes.");

                for (size_type i = 0; i < this->nmodes(); ++i){ASSERT(static_cast<size_type>(si[i]) < m_dim_sizes[i], "Cannot set state, state index out of bounds.");}

                // now zero the state
                this->zero();
                this->initialise_logical_tensors_product_state(set_index, randomise_internal);

                for (size_type i = 0; i < this->nmodes(); ++i){CALL_AND_HANDLE(m_nodes[m_leaf_indices[i]].set_leaf_node_state(set_index, si[i], m_rengine, random_unoccupied_initialisation), "Failed to set state.");}
            }
            // otherwise we need to do a strided set the correct degrees of freedom and ensure that when we trace over the ancilla we receive the state we aimed
            // to set
            else
            {
                ASSERT(set_index < this->nset(), "Cannot set ttnbase to specified state.  Set index out of bounds.");
                ASSERT(si.size() == this->nmodes(), "Cannot set ttnbase to specified state.  The state does not have the required numbers of modes.");

                for (size_type i = 0; i < this->nmodes(); ++i){ASSERT(static_cast<size_type>(si[i]) < m_dim_sizes_lhd[i], "Cannot set state, state index out of bounds.");}

                // now zero the state
                this->zero();
                this->initialise_logical_tensors_product_state(set_index, randomise_internal);

                for (size_type i = 0; i < this->nmodes(); ++i){CALL_AND_HANDLE(m_nodes[m_leaf_indices[i]].set_leaf_node_state(set_index, si[i] * (m_dim_sizes_lhd[i]), m_rengine, random_unoccupied_initialisation), "Failed to set state.");}
            }

            // now enforce that the orthogonality centre is at the root
            this->force_set_orthogonality_centre(0);
        }

        template <typename U, typename be>
        void _set_product(const std::vector<linalg::vector<U, be>> &ps, size_type set_index = 0, bool randomise_internal = true)
        {
#ifdef TRACE_LOG
            logging::trace("setting ttn to product state."); 
#endif
            ASSERT(set_index < this->nset(), "Cannot set ttnbase to specified state.  Set index out of bounds.");
            ASSERT(ps.size() == this->nmodes(), "Cannot set ttn to specified state.  The state does not have the required numbers of modes.");

            for (size_type i = 0; i < this->nmodes(); ++i){ASSERT(ps[i].size() == m_dim_sizes[i], "Cannot set state as product state the product array is the wrong size.");}

            // now zero the state
            this->zero();
            this->initialise_logical_tensors_product_state(set_index, randomise_internal);

            m_has_orthogonality_centre = false;
            // the leaves are set to the normalised vectors, and the product of their norms is carried on the root
            real_type scale(1);
            for (size_type i = 0; i < this->nmodes(); ++i){scale *= m_nodes[m_leaf_indices[i]].set_leaf_node_vector(set_index, ps[i], m_rengine);}
            m_nodes[0].scale_set(set_index, scale);
            this->orthogonalise();
        }

        template <typename Rvec>
        void _sample_product_state(std::vector<size_t> &state, const std::vector<Rvec> &relval, size_type set_index = 0, bool randomise_internal = true)
        {
#ifdef TRACE_LOG
            logging::trace("sampling ttn state from product distribution."); 
#endif
            ASSERT(set_index < this->nset(), "Cannot set ttnbase to specified state.  Set index out of bounds.");
            ASSERT(relval.size() == this->nmodes(), "Cannot set ttn to specified state.  The state does not have the required numbers of modes.");
            state.resize(this->nmodes());

            for (size_type i = 0; i < this->nmodes(); ++i){ASSERT(relval[i].size() == m_dim_sizes[i], "Cannot set state as product state the product array is the wrong size.");}

            // now zero the state
            this->zero();
            this->initialise_logical_tensors_product_state(set_index, randomise_internal);

            m_has_orthogonality_centre = false;
            for (size_type i = 0; i < this->nmodes(); ++i)
            {
                std::discrete_distribution<std::size_t> d{relval[i].begin(), relval[i].end()};
                size_type ind = d(m_hrengine.rng());
                state[i] = ind;
                CALL_AND_HANDLE(m_nodes[m_leaf_indices[i]].set_leaf_node_state(set_index, ind, m_rengine), "Failed to set state.");
            }

            // now enforce that the orthogonality centre is at the root
            this->force_set_orthogonality_centre(0);
        }

        void _set_purification(size_type set_index = 0, bool randomise_internal = true)
        {
#ifdef TRACE_LOG
            logging::trace("setting ttn to purification state"); 
#endif
            // now zero the state
            this->zero();
            this->initialise_logical_tensors_product_state(set_index, randomise_internal);

            for (size_type i = 0; i < this->nmodes(); ++i){CALL_AND_HANDLE(m_nodes[m_leaf_indices[i]].set_leaf_purification(set_index, m_rengine), "Failed to set state.");}

            // now enforce that the orthogonality centre is at the root
            this->force_set_orthogonality_centre(0);
        }

    protected:
        void initialise_logical_tensors_product_state(size_type set_index = 0, bool randomise_internal = true)
        {
#ifdef TRACE_LOG
            logging::trace("initialising internal tensors of ttn for product state initialisation.");
#endif
            for (auto &c : m_nodes)
            {
                if (c.is_leaf()){}
                // if its an interior node fill it with the identity matrix
                else
                {
                    if (!randomise_internal){CALL_AND_HANDLE(c.set_node_identity(set_index), "Failed to set interior nodes to identity.");}
                    else{CALL_AND_HANDLE(c.set_interior_identity_random(set_index, m_rengine), "Failed to set interior nodes to identity.");}
                }
            }
        }

    public:
        const bond_matrix_type &active_bond_matrix() const { return m_orthog.bond_matrix(); }
        bond_matrix_type &active_bond_matrix() { return m_orthog.bond_matrix(); }

        const population_matrix_type &active_population_matrix() const { return m_orthog.population_matrix(); }
        population_matrix_type &active_population_matrix() { return m_orthog.population_matrix(); }

    public:
        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing ttn.");
#endif
            try
            {
                CALL_AND_RETHROW(base_type::clear());
                m_orthog.clear();
                m_orthogonality_centre = 0;
                m_has_orthogonality_centre = false;
                m_highest_active_node = 0;
                m_nset = 0;
                m_purification = false;

                m_euler_tour.clear();
                m_euler_tour_initialised = false;
                mark_modified();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear ttn object.");
            }
        }

        sweeping::traversal_path &euler_tour()
        {
            ASSERT(m_euler_tour_initialised, "Failed to access euler tour it has not been initialised.");
            return m_euler_tour;
        }

        const sweeping::traversal_path &euler_tour() const
        {
            ASSERT(m_euler_tour_initialised, "Failed to access euler tour it has not been initialised.");
            return m_euler_tour;
        }
        bool euler_tour_initialised() const { return m_euler_tour_initialised; }

        const std::vector<size_type> &mode_dimensions() const { return m_dim_sizes; }
        const std::vector<size_type> &mode_dimensions_lhd() const { return m_dim_sizes_lhd; }
        size_type dim(size_type i) const { return m_dim_sizes[i]; }
        size_type nmodes() const noexcept { return m_dim_sizes.size(); }
        size_type ntensors() const noexcept { return m_nodes.size(); }
        size_type nset() const noexcept { return m_nset; }
        bool is_purification() const noexcept { return m_purification; }
        bool is_ttndo() const noexcept { return m_ttndo; }
        size_type orthogonality_centre() const noexcept { return m_orthogonality_centre; }
        // the value the last compute_maximum_bond_entropy() returned, or 0 after a truncate()
        real_type maximum_bond_entropy() const noexcept { return m_maximum_bond_entropy; }

        size_type nelems() const
        {
            if (m_dim_sizes.size() == 0){return 0;}
            size_type nelems = 1;
            for (size_type i = 0; i < m_dim_sizes.size(); ++i){nelems *= m_dim_sizes[i];}
            return nelems * m_nset;
        }

        bool is_orthogonalised() const{return m_has_orthogonality_centre;}

        bool is_orthogonalised_at_root() const { return m_has_orthogonality_centre && m_orthogonality_centre == 0; }

        bool has_orthogonality_centre() const { return m_has_orthogonality_centre; }

        void setup_orthogonality(){if (!m_orthog.is_initialised()){m_orthog.init(*this);}}

        void bond_dimensions(hrank_info &binfo) const
        {
            for (const auto &a : m_nodes)
            {
                if (!a.is_root()){a.get_hrank(binfo[std::make_pair(a.id(), a.parent().id())]);}
            }
        }

        // Whether we allocate all nodes at capacity at start
        bool allocate_full() const
        {
            for (const auto &a : m_nodes){if (!a.allocate_full()){return false;}}
            return true;
        }

        // How quickly we grow buffers on reallocations
        double growth_factor() const
        {
            if (m_nodes.size() == 0){return capacity_policy{}.growth_factor;}
            return m_nodes[0].growth_factor();
        }

        void set_growth_factor(double f)
        {
            ASSERT(f >= 1.0, "Failed to set the growth factor of a ttn object.  The growth factor must be at least 1.");
            for (auto &a : m_nodes){a.set_growth_factor(f);}
        }

        // The total number of elements allocated
        size_type total_capacity() const
        {
            size_type res = 0;
            for (const auto &a : m_nodes){res += a.total_capacity();}
            return res;
        }

        size_type total_max_capacity() const
        {
            size_type res = 0;
            for (const auto &a : m_nodes){res += a.total_max_capacity();}
            return res;
        }

        void bond_capacities(hrank_info &binfo) const
        {
            for (const auto &a : m_nodes)
            {
                if (!a.is_root()){a.get_max_hrank(binfo[std::make_pair(a.id(), a.parent().id())]);}
            }
        }

        // depth-first search for the first unfrozen node
        bool find_unfrozen_node(size_type id, size_type &result) const
        {
            if (!m_nodes[id].is_frozen())
            {
                result = id;
                return true;
            }
            for (size_type i = 0; i < m_nodes[id].size(); ++i)
            {
                if (find_unfrozen_node(m_nodes[id][i].id(), result)){return true;}
            }
            return false;
        }

    public:
        // recompute the highest-unfrozen-node id from scratch via a DFS 
        size_type compute_highest_unfrozen_node_id() const
        {
            size_type result = 0;
            if (!find_unfrozen_node(0, result)){return 0;}
            return result;
        }

        // the node where the orthogonality centre must live
        size_type highest_unfrozen_node_id() const { return m_highest_active_node; }

        // called exactly when a node transitions from active to frozen
        void set_highest_active_node(size_type id) { m_highest_active_node = id; }

    public:
        void force_set_orthogonality_centre(size_t index)
        {
#ifdef TRACE_LOG
            logging::trace(std::string("force setting orthogonality centre of ttn to node: ")+std::to_string(index));
#endif
            ASSERT(index < m_nodes.size(), "Failed to set orthogonality centre. Index out of bounds.");
            m_orthogonality_centre = index;
            m_has_orthogonality_centre = true;
        }

        void force_set_orthogonality_centre(const std::list<size_type> &index)
        {
#ifdef TRACE_LOG
            logging::trace("force setting orthogonality centre of ttn to node by index.");
#endif
            size_type id;
            CALL_AND_HANDLE(id = this->id_at(index), "Failed to set orthogonality centre.   Failed to find the specified node by index.");
            m_orthogonality_centre = id;
            m_has_orthogonality_centre = true;
        }

        void shift_orthogonality_centre(size_t bond_index, real_type tol = real_type(0), size_type nchi = 0)
        {
            try
            {
#ifdef TRACE_LOG
                logging::trace(std::string("shifting orthogonality centre of tree along bond: " ) + std::to_string(bond_index) + std::string( " of the current orthogonality centre: ") + std::to_string(m_orthogonality_centre));
#endif
                if (!m_orthog.is_initialised()){m_orthog.init(*this);}

                ASSERT(this->has_orthogonality_centre(), "The orthogonality centre must be specified in order to allow for it to be shifted.");

                ASSERT(bond_index < m_nodes[m_orthogonality_centre].nbonds(), "Failed to shift orthogonality centre along bond.  Bond index out of bounds.");

                // the decomposition below is the update of the current orthogonality
                // centre, so it runs on the side that node has been placed on
                linalg::side_scope<backend> _side(m_nodes[m_orthogonality_centre].compute_side());

                bool bond_shifted = false;

                // if we aren't at the root node - then we first check whether the bond_index is 0 in which case we should shift the
                if (!m_nodes[m_orthogonality_centre].is_root())
                {
                    // if the bond index is zero then we shift the orthogonality centre up the tree
                    if (bond_index == 0)
                    {
                        // perform the svd of this node
                        CALL_AND_HANDLE(m_nodes[m_orthogonality_centre].shift_orthogonality_up(m_orthog, tol, nchi), "Failed to shift orthogonality up.");
                        bond_shifted = true;

                        // if we are shifting the node up then we set that the current node is orthogonalised
                        m_orthogonality_centre = m_nodes[m_orthogonality_centre].parent_pointer()->id();
                    }
                    else{--bond_index;}
                }
                if (!bond_shifted)
                {
                    CALL_AND_HANDLE(m_nodes[m_orthogonality_centre].shift_orthogonality_down(m_orthog, bond_index, tol, nchi), "Failed to shift orthogonality down.");
                    m_orthogonality_centre = m_nodes[m_orthogonality_centre].child_pointer(bond_index)->id();
                }
                mark_modified();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to shift orthogonality centre.");
            }
        }

        void set_orthogonality_centre(size_type index, real_type tol = real_type(0), size_type nchi = 0)
        {
            try
            {
#ifdef TRACE_LOG
                logging::trace(std::string("setting orthogonality centre of ttn to node: " ) + std::to_string(index));
#endif
                ASSERT(index < m_nodes.size(), "Failed to set orthogonality centre. Index out of bounds.");

                if (!m_orthog.is_initialised()){m_orthog.init(*this);}

                if (!this->has_orthogonality_centre()){CALL_AND_HANDLE(this->_orthogonalise(), "Failed to orthogonalise non-orthogonal TTN object.");}
                CALL_AND_HANDLE(this->_set_orthogonality_centre(index, tol, nchi), "Failed to handle TTN with orthogonality centre.  Failed to shift node to index.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to set orthogonality centre for ttn.");
            }
        }

        void set_orthogonality_centre(const std::list<size_type> &index, real_type tol = real_type(0), size_type nchi = 0)
        {
#ifdef TRACE_LOG
                logging::trace(std::string("setting orthogonality centre of ttn by node index." ) );
#endif
            size_type id;
            CALL_AND_HANDLE(id = this->id_at(index), "Failed to set orthogonality centre.   Failed to find the specified node by index.");
            CALL_AND_RETHROW(this->set_orthogonality_centre(id, tol, nchi));
        }

        // takes a generic TTN and shifts the orthogonality centre to the root node
        void orthogonalise(bool force = false)
        {
#ifdef TRACE_LOG
            logging::trace("orthogonalising ttn.");
#endif
            try
            {
                if (!m_orthog.is_initialised()){m_orthog.init(*this);}
                if (this->has_orthogonality_centre() && !force){CALL_AND_HANDLE(this->_set_orthogonality_centre(this->highest_unfrozen_node_id()), "Failed to handle TTN with orthogonality centre.  Failed to shift node to the frozen boundary.");}
                else{CALL_AND_HANDLE(this->_orthogonalise(), "Failed to orthogonalise non-orthogonal TTN object.");}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to orthogonalise general ttn.");
            }
        }

        // The von Neumann entropy -sum_i p_i ln p_i, p_i = s_i^2 / sum_j s_j^2, of the singular values s_i of the state across bond
        // bond_index of the orthogonality centre: 0 its parent bond and 1, 2, ... its children, or 0, 1, ... the children of the root.  The
        // singular values of every set of a multiset bond are taken together.  The state is unchanged.
        real_type bond_entropy(size_type bond_index)
        {
            try
            {
                ASSERT(m_has_orthogonality_centre, "The bond entropy is evaluated at the orthogonality centre, which this ttn does not have.");
                if (!m_orthog.is_initialised()){m_orthog.init(*this);}
                auto &A = m_nodes[m_orthogonality_centre];
                const size_type up = A.is_root() ? 0 : 1;
                ASSERT(bond_index < A.size() + up, "Bond index out of bounds.");
                if (bond_index < up){CALL_AND_RETHROW(A.decompose_up(m_orthog));}
                else{CALL_AND_RETHROW(A.decompose_down(m_orthog, bond_index - up));}

                std::vector<real_type> s2;
                real_type total = 0;
                for (size_type i = 0; i < A.nset(); ++i)
                {
                    linalg::diagonal_matrix<real_type> S;
                    CALL_AND_HANDLE(S = m_orthog.S(i), "Failed to copy the singular values of the bond to the host.");
                    for (size_type k = 0; k < S.shape(0); ++k){s2.push_back(S(k, k) * S(k, k)); total += s2.back();}
                }
                real_type e = 0;
                for (real_type x : s2){if (x > 0){e -= (x / total) * std::log(x / total);}}
                return e;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the bond entropy.");
            }
        }

        // The largest bond entropy over every bond, which maximum_bond_entropy() then returns.  A copy of the state moves its
        // orthogonality centre to every node, so the state is unchanged.
        real_type compute_maximum_bond_entropy()
        {
            try
            {
                ttn_base B(*this);
                CALL_AND_HANDLE(B.orthogonalise(), "Failed to orthogonalise a copy of the ttn.");
                sweeping::traversal_path::initialise_euler_tour(B, B.m_euler_tour);
                std::vector<bool> done(B.size(), false);
                real_type e = 0;
                for (size_type id : B.m_euler_tour)
                {
                    if (done[id] || B.m_nodes[id].is_root()){continue;}
                    done[id] = true;
                    CALL_AND_HANDLE(B.set_orthogonality_centre(id), "Failed to move the orthogonality centre of the copy.");
                    e = std::max(e, B.bond_entropy(0));
                }
                m_maximum_bond_entropy = e;
                return e;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the maximum bond entropy.");
            }
        }

        real_type truncate(real_type tol = real_type(0), size_type nchi = 0, bool include_frozen = false)
        {
#ifdef TRACE_LOG
            logging::trace("truncating ttn.");
#endif
            try
            {
                if (!m_orthog.is_initialised()){m_orthog.init(*this);}
                if (!m_euler_tour_initialised){ sweeping::traversal_path::initialise_euler_tour(*this, m_euler_tour);}

                m_maximum_bond_entropy = 0.0;  

                m_euler_tour.reset_visits();
                for (size_type id : m_euler_tour)
                {
                    m_euler_tour.visit(id);
                    // skip frozen nodes unless explicitly asked to include them
                    if (!include_frozen && m_nodes[id].is_frozen()){continue;}
                    CALL_AND_HANDLE(this->set_orthogonality_centre(id, tol, nchi), "Failed to shift orthogonality centre while truncating.");
                }
                m_euler_tour.reset_visits();

                if (include_frozen)
                {
                    // if a frozen node has been truncated we need to unfreeze it
                    refresh_frozen_state();
                    m_highest_active_node = compute_highest_unfrozen_node_id();
                }

                // make sure the node is not on the frozen nodes
                CALL_AND_HANDLE(this->orthogonalise(), "Failed to re-orthogonalise ttn object after truncation.");

                return m_maximum_bond_entropy;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to truncate ttn object.");
            }
        }

        // Grow every bond of this network up to the bond dimensions a tree of target bond dimensions
        // gives rise to, adding unoccupied orthonormal functions that leave the state it holds unchanged.
        template <typename INTEGER, typename Alloc>
        void pad_to(const ntree<INTEGER, Alloc> &topology, bool collapse_bond_matrices = true)
        {
            CALL_AND_RETHROW(pad_to(topology, topology, collapse_bond_matrices));
        }

        template <typename INTEGER, typename Alloc>
        void pad_to(const ntree<INTEGER, Alloc> &topology, const ntree<INTEGER, Alloc> &capacity, bool collapse_bond_matrices = true)
        {
            ttn_base<node_class, T, backend> reference(topology, capacity, m_nset_lhd, collapse_bond_matrices, m_purification, m_ttndo, false);
            std::vector<size_type> target;
            CALL_AND_RETHROW(target = _pad_target(reference));
            CALL_AND_RETHROW(_pad_to(target));
        }

        // Grow every bond of this network up to the bond dimensions another network of the same
        // structure holds, adding unoccupied orthonormal functions that leave this state unchanged.
        template <template <typename, typename> class nc>
        void pad_to(const ttn_base<nc, T, backend> &other)
        {
            std::vector<size_type> target;
            CALL_AND_RETHROW(target = _pad_target(other));
            CALL_AND_RETHROW(_pad_to(target));
        }

        // Grow every bond up to chi, or to its capacity where that is smaller
        void pad_to_bond_dimension(size_type chi)
        {
            std::vector<size_type> target(m_nodes.size(), 0);
            for (size_type i = 0; i < m_nodes.size(); ++i)
            {
                for (size_type s = 0; s < m_nodes[i].nset(); ++s){target[i] = std::max(target[i], std::min(chi, m_nodes[i].dataview(s).max_hrank()));}
            }
            CALL_AND_RETHROW(_pad_to(target));
        }

    protected:
        // The per-node target bond dimension read off a reference network of the same structure.
        template <template <typename, typename> class nc>
        std::vector<size_type> _pad_target(const ttn_base<nc, T, backend> &reference) const
        {
            ASSERT(reference.ntensors() == m_nodes.size() && reference.nmodes() == m_dim_sizes.size(), "A ttn object can only be padded against a reference of the same tree structure.");
            for (size_type i = 0; i < m_dim_sizes.size(); ++i)
            {
                ASSERT(reference.dim(i) == m_dim_sizes[i], "A ttn object can only be padded against a reference with the same tree structure and local dimensions.");
            }
            std::vector<size_type> target(m_nodes.size(), 0);
            for (size_type i = 0; i < m_nodes.size(); ++i)
            {
                ASSERT(reference[i].size() == m_nodes[i].size() && reference[i].dataview(0).nmodes() == m_nodes[i].dataview(0).nmodes(), "A ttn object can only be padded against a reference of the same tree structure.");
                size_type h = 0;
                for (size_type s = 0; s < reference[i].nset(); ++s)
                {
                    if (reference[i].dataview(s).hrank() > h){h = reference[i].dataview(s).hrank();}
                }
                target[i] = h;
            }
            return target;
        }

        // Grow each node's bond to its parent to the target, the new functions of a child being an
        // orthonormal complement of the ones it already holds and the parent's new slices zero.
        void _pad_to(const std::vector<size_type> &target)
        {
            bool grows = false;
            for (size_type i = 0; i < m_nodes.size() && !grows; ++i)
            {
                if (m_nodes[i].is_root()){continue;}
                for (size_type s = 0; s < m_nodes[i].nset(); ++s)
                {
                    if (m_nodes[i].dataview(s).hrank() < target[i]){grows = true;}
                }
            }
            if (!grows){return;}

            // every non-root node must be an isometry towards the root for its orthonormal complement to be one
            if (!(m_has_orthogonality_centre && m_orthogonality_centre == 0))
            {
                for (auto &n : m_nodes)
                {
                    for (size_type s = 0; s < n.nset(); ++s){n.dataview(s).set_frozen(false);}
                }
                m_highest_active_node = 0;
                CALL_AND_HANDLE(this->orthogonalise(true), "Failed to move the orthogonality centre to the root before padding.");
                ASSERT(m_has_orthogonality_centre && m_orthogonality_centre == 0, "Failed to move the orthogonality centre to the root before padding.");
            }

            matrix_type temp, pad_Q, pad_v, pad_w, pad_p;
            for (auto &n : reverse(m_nodes))
            {
                linalg::side_scope<backend> _side(n.compute_side());
                for (size_type s = 0; s < n.nset(); ++s)
                {
                    auto &d = n.dataview(s);
                    // the children have already been padded, so their hranks are this node's mode dimensions
                    for (size_type m = 0; m < n.size(); ++m)
                    {
                        size_type tc = n[m].dataview(s).hrank();
                        if (tc > d.dim(m)){CALL_AND_HANDLE(d.expand_bond(m, tc - d.dim(m), temp), "Failed to zero pad a node along the bond to one of its children.");}
                    }
                    if (n.is_root()){continue;}
                    size_type t = target[n.id()];
                    if (t > d.dimen()){t = d.dimen();}
                    size_type h = d.hrank();
                    if (t <= h){continue;}
                    CALL_AND_HANDLE(d.expand_bond(d.nmodes(), t - h, temp), "Failed to grow the bond between a node and its parent.");
                    CALL_AND_HANDLE(orthogonality::complete_isometry_columns(d.as_matrix(), d.dimen(), t, h, pad_Q, pad_v, pad_w, pad_p), "Failed to complete the new bond functions to an orthonormal set.");
                }
            }

            // the padded tensors are larger than the orthogonality workspace was sized for
            reset_orthogonality();
            refresh_true_dims_and_frozen_state();
            CALL_AND_HANDLE(this->orthogonalise(), "Failed to place the orthogonality centre after padding.");
            mark_modified();
        }

    public:
        real_type normalise()
        {
#ifdef TRACE_LOG
            logging::trace("normalising ttn.");
#endif
            try
            {
                if (!this->has_orthogonality_centre()){CALL_AND_HANDLE(this->orthogonalise(), "Failed to orthogonalise ttn object.");}

                // now that we have normalised the ttn object we can normalise it by simply acting with the root node
                real_type norm = m_nodes[m_orthogonality_centre].norm();

                ASSERT(std::abs(norm) != 0, "Cannot normalise matrix.  Norm is zero.");

                m_nodes[m_orthogonality_centre] /= norm;
                this->force_set_orthogonality_centre(m_orthogonality_centre);
                mark_modified();

                return norm;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to normalise ttn object.");
            }
        }

        void conj()
        {
#ifdef TRACE_LOG
            logging::trace("conjugating ttn.");
#endif
            try
            {
                for (auto &a : m_nodes){CALL_AND_RETHROW(a.conj());}
                mark_modified();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to conjugate ttn object.");
            }
        }

        real_type norm() const
        {
#ifdef TRACE_LOG
            logging::trace("computing norm of ttn.");
#endif
            real_type norm = 0;
            try
            {
                if (this->has_orthogonality_centre()){norm = m_nodes[m_orthogonality_centre].norm();}
                else{RAISE_EXCEPTION("Norm has not yet been implemented for non-orthogonalised TTNs.");}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to normalise ttn object.");
            }
            return norm;
        }

    public:
        // scalar inplace multiplication and division
        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, ttn_base &>::type operator*=(const U &u)
        {
#ifdef TRACE_LOG
            logging::trace("performing inplace scalar multiplication of ttn."); 
#endif
            if (this->has_orthogonality_centre()){m_nodes[m_orthogonality_centre] *= u;}
            else{m_nodes[0] *= u;}
            mark_modified();
            return *this;
        }

        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, ttn_base &>::type operator/=(const U &u)
        {
#ifdef TRACE_LOG
            logging::trace("performing inplace scalar division of ttn."); 
#endif
            if (this->has_orthogonality_centre()){m_nodes[m_orthogonality_centre] /= u;}
            else{m_nodes[0]().as_matrix() /= u;}
            mark_modified();
            return *this;
        }

    public:
        size_type get_leaf_index(size_type lid) const
        {
            ASSERT(lid < m_nleaves, "Invalid leaf index.");
            return m_leaf_indices[lid];
        }

        const std::vector<size_type> &leaf_indices() const { return m_leaf_indices; }

        // mapping to tilde index if this is a ttndo
        size_type ttndo_tilde_index(size_type standard_leaf_index) const
        {
            ASSERT(m_ttndo, "Cannot map standard leaf index to tilde leaf index.  This ttn is not a ttndo.");
            size_type n = m_nleaves / 2;
            ASSERT(standard_leaf_index < n, "Cannot map standard leaf index to tilde leaf index.  Index is not a standard-branch leaf.");
            return standard_leaf_index + n;
        }

        const value_type &site_tensor(size_type lid) const
        {
            ASSERT(lid < m_nleaves, "Invalid leaf index.");
            return m_nodes[m_leaf_indices[lid]]();
        }

        value_type &site_tensor(size_type lid)
        {
            ASSERT(lid < m_nleaves, "Invalid leaf index.");
            size_type index = m_leaf_indices[lid];
            if (m_has_orthogonality_centre && m_orthogonality_centre != index){m_has_orthogonality_centre = false;}
            mark_modified();
            return m_nodes[index]();
        }

        node_reference operator[](size_type i)
        {
            if (m_has_orthogonality_centre){m_has_orthogonality_centre = (i == m_orthogonality_centre);}
            mark_modified();
            return m_nodes[i];
        }

        const_node_reference operator[](size_type i) const{return m_nodes[i];}

        const ttn_node_data<T, backend> &node_slice(size_type i, size_type set) const
        {
            ASSERT(i < m_nodes.size() && set < m_nset, "Failed to access node data indices out of bounds.");
            if (m_has_orthogonality_centre){m_has_orthogonality_centre = (i == m_orthogonality_centre);}
            return m_nodes[i](set);
        }

        ttn_node_data<T, backend> &node_slice(size_type i, size_type set)
        {
            ASSERT(i < m_nodes.size() && set < m_nset, "Failed to access node data indices out of bounds.");
            if (m_has_orthogonality_centre){m_has_orthogonality_centre = (i == m_orthogonality_centre);}
            mark_modified();
            return m_nodes[i](set);
        }


        using base_type::at;

        node_reference at(size_type i)
        {
            mark_modified();
            return base_type::at(i);
        }

        node_reference at(const std::vector<size_type> &inds)
        {
            mark_modified();
            return base_type::at(inds);
        }

        node_reference at(const std::list<size_type> &tree_index)
        {
            mark_modified();
            return base_type::at(tree_index);
        }

        // gets the path connecting two leaf nodes and additionally returns the node associated with the root of the subtree that contains these two leaves
        size_t leaf_path(size_t li, size_t lj, std::list<size_type> &path)
        {
            ASSERT(li < m_nleaves && lj < m_nleaves, "Invalid leaf index.");
#ifdef TRACE_LOG
            logging::trace(std::string("constructing traversal path from leaf index: ") + std::to_string(li)+std::string(" to leaf index: ") + std::to_string(lj));
#endif
            // for the trivial case of the same leaf node the root is the current node and the path is empty
            if (li == lj){return li;}
            CALL_AND_HANDLE(return this->path(m_leaf_indices[li], m_leaf_indices[lj], path), "Failed to determine path connecting two leaf nodes.");
        }

    public:
        // a function for obtaining the traversal path from node i to node j.  This also returns the index of the smallest subtree containing the entire path
        size_t path(size_t ind_i, size_t ind_j, std::list<size_type> &path)
        {
#ifdef TRACE_LOG
            logging::trace(std::string("constructing traversal path from node: ") + std::to_string(ind_i)+std::string(" to node: ") + std::to_string(ind_j));
#endif

            ASSERT(ind_i < m_nodes.size() && ind_j < m_nodes.size(), "Failed to find path between nodes.  Index out of bounds.");
            path.clear();
            size_t root = ind_i;
            if (ind_i != ind_j)
            {
                const std::list<size_type> &index_i = m_nodes[ind_i].index();
                const std::list<size_type> &index_j = m_nodes[ind_j].index();
                std::list<size_type> root_ind;

                auto it = index_i.begin();
                auto jt = index_j.begin();
                size_type counter = 0;
                bool continue_iter = true;

                for (; it != index_i.end() && jt != index_j.end() && continue_iter; ++it, ++jt)
                {
                    if (*it == *jt)
                    {
                        ++counter;
                        root_ind.push_back((*it));
                    }
                    else{continue_iter = false;}
                }
                if (!continue_iter && jt != index_j.begin()){--jt;}

                size_type ncommon = counter;
                size_type n_to_remove = index_i.size() - ncommon;
                root = this->id_at(root_ind);

                // move back to the index of the first common node
                for (size_type i = 0; i < n_to_remove; ++i){path.push_back(0);}

                for (; jt != index_j.end(); ++jt)
                {
                    if (jt == index_j.begin()){path.push_back((*jt));}
                    else{path.push_back((*jt) + 1);}
                }
            }
            return root;
        }

        void ancestor_indexing(const size_type &ind, ancestor_index &inds) const
        {
            ASSERT(ind < this->ntensors(), "Cannot construct ancestor indexing for node.  Index out of bounds.");
            size_type curr_ind = ind;
            while (!m_nodes[curr_ind].is_root())
            {
                // inserting the element into the set sorted by level index.
                inds.insert(std::make_pair(curr_ind, m_nodes[curr_ind].level()));
                curr_ind = m_nodes[curr_ind].parent().id();
            }
            inds.insert(std::make_pair(curr_ind, m_nodes[curr_ind].level()));
        }

        void ancestor_indexing_leaf(const size_type &li, ancestor_index &inds) const
        {
            ASSERT(li < m_nleaves, "Leaf index out of bounds.");
            ancestor_indexing(m_leaf_indices[li], inds);
        }

        void ancestor_indexing_leaf(const std::vector<size_type> &linds, ancestor_index &inds) const
        {
            for (size_type li : linds){CALL_AND_RETHROW(ancestor_indexing_leaf(li, inds));}
        }

        void ancestor_indexing(const std::vector<size_type> &linds, ancestor_index &inds) const
        {
            for (size_type li : linds){CALL_AND_RETHROW(ancestor_indexing(li, inds));}
        }
        
        void initialise_euler_tour()
        {
            if(m_euler_tour_initialised){m_euler_tour.clear();}
            sweeping::traversal_path::initialise_euler_tour(*this, m_euler_tour);
            m_euler_tour_initialised = true;
        }
    protected:
        // Whether every set of a node is an isometry from its parent bond, to rounding.
        template <typename N>
        static bool is_isometry(const N &a)
        {
            for (size_type i = 0; i < a.nset(); ++i)
            {
                linalg::matrix<T, linalg::blas_backend> M(a.dataview(i).as_matrix()), G;
                CALL_AND_HANDLE(G = linalg::adjoint(M) * M, "Failed to form the Gram matrix of a node.");
                for (size_type r = 0; r < G.shape(0); ++r)
                {
                    for (size_type c = 0; c < G.shape(1); ++c){if (std::abs(G(r, c) - T(r == c ? 1 : 0)) > real_type(1e-10)){return false;}}
                }
            }
            return true;
        }

        void _orthogonalise()
        {
#ifdef TRACE_LOG
            logging::trace("performing leaf to root decomposition to orthogonalise ttn.");
#endif
            try
            {
                using common::rzip;
                for (auto &a : reverse(m_nodes))
                {
                    // this walk is not inside a node update scope, so each node's
                    // decomposition runs on the side that node has been placed on.
                    // A node with no side (a pure device run) runs on the device, and blas opens no scope.
                    linalg::side_scope<backend> _side(a.compute_side());
                    m_orthog.resize_data(a);
                    // a frozen node is decomposed only when it is not an isometry, as after an operator acted on it
                    if (!a.is_root() && ((!a.is_frozen() && !a.parent().is_frozen()) || !is_isometry(a))){CALL_AND_HANDLE(a.shift_orthogonality_up(m_orthog), "Failed to shift orthogonality up.");}
                }
                // the pass leaves the gauge centre at the root, so it is recorded there and then shifted down to the frozen boundary, which is a no-op whenever the root is itself unfrozen
                this->force_set_orthogonality_centre(0);
                size_type target = this->highest_unfrozen_node_id();
                if (target != 0){CALL_AND_HANDLE(this->_set_orthogonality_centre(target), "Failed to shift the orthogonality centre to the frozen boundary.");}
                mark_modified();
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("Orthogonalising the TTN object.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to orthogonalise the TTN object.");
            }
        }

        void _set_orthogonality_centre(size_type index, real_type tol = real_type(0), size_type nchi = 0)
        {
#ifdef TRACE_LOG
            logging::trace(std::string("shifting orthogonality centre of tree to node: " ) + std::to_string(index));
#endif
            try
            {
                if (m_orthogonality_centre == index){return;}

                std::list<size_type> traversal_path;
                this->path(m_orthogonality_centre, index, traversal_path);

                for (const size_type &i : traversal_path){CALL_AND_HANDLE(this->shift_orthogonality_centre(i, tol, nchi), "Failed when shifting orthogonality centre.");}

                ASSERT(m_orthogonality_centre == index, "Error: shifting completed but orthogonality centre found in an incorrect location");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to transfer orthogonality centre to index.");
            }
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
#ifdef TRACE_LOG
            logging::trace("saving ttn.");
#endif
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset", m_nset)), "Failed to serialise ttn object.  Failed to serialise its set dimension.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_dimensions", m_dim_sizes)), "Failed to serialise ttn object.  Failed to serialise its mode_dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_dimensions_lhd", m_dim_sizes_lhd)), "Failed to serialise ttn object.  Failed to serialise its mode_dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("leaf_indices", m_leaf_indices)), "Failed to serialise ttn object.  Failed to serialise its leaf_indices.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("orthogonality_centre", m_orthogonality_centre)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("has_orthogonality_centre", m_has_orthogonality_centre)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset_lhd", m_nset_lhd)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("purification", m_purification)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("ttndo", m_ttndo)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
        }

        template <typename archive>
        void load(archive &ar) 
        {
#ifdef TRACE_LOG
            logging::trace("loading ttn.");
#endif
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn object.  Error when serialising the base object.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset", m_nset)), "Failed to serialise ttn object.  Failed to serialise its set dimension.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_dimensions", m_dim_sizes)), "Failed to serialise ttn object.  Failed to serialise its mode_dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_dimensions_lhd", m_dim_sizes_lhd)), "Failed to serialise ttn object.  Failed to serialise its mode_dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("leaf_indices", m_leaf_indices)), "Failed to serialise ttn object.  Failed to serialise its leaf_indices.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("orthogonality_centre", m_orthogonality_centre)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("has_orthogonality_centre", m_has_orthogonality_centre)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset_lhd", m_nset_lhd)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("purification", m_purification)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("ttndo", m_ttndo)), "Failed to seriesalise ttn object. Failed to serialise orthogonality centre.");
            initialise_euler_tour();
            refresh_true_dims_and_frozen_state();
            mark_modified();
        }
#endif

    protected:
        template <typename INTEGER, typename Alloc>
        void construct_topology(const ntree<INTEGER, Alloc> &_tree, bool collapse_bond_matrices = true, bool allocate_full = false)
        {
            CALL_AND_RETHROW(construct_topology(_tree, _tree, size_type(1), collapse_bond_matrices, allocate_full));
        }

        template <typename INTEGER, typename Alloc>
        void construct_topology(const ntree<INTEGER, Alloc> &_tree, size_type nset = 1, bool collapse_bond_matrices = true, bool allocate_full = false)
        {
            CALL_AND_RETHROW(construct_topology(_tree, _tree, nset, collapse_bond_matrices, allocate_full));
        }

        template <typename INTEGER, typename Alloc>
        void construct_topology(const ntree<INTEGER, Alloc> &__tree, const ntree<INTEGER, Alloc> &_capacity, size_type nset = 1, bool collapse_bond_matrices = true, bool allocate_full = false)
        {
            logging::trace("constructing ttn from topology tree.");

            ntree<INTEGER, Alloc> _tree(__tree);
            ntree<INTEGER, Alloc> capacity(_capacity);

            ntree_builder<INTEGER>::sanitise_tree(_tree, collapse_bond_matrices);
            ntree_builder<INTEGER>::sanitise_tree(capacity, collapse_bond_matrices);

            typename ntree<INTEGER, Alloc>::iterator capacity_iter = capacity.begin();
            for (typename ntree<INTEGER, Alloc>::iterator tree_iter = _tree.begin(); tree_iter != _tree.end(); ++tree_iter, ++capacity_iter)
            {
                if(tree_iter->value() > capacity_iter->value())
                {
                    tree_iter->value() = capacity_iter->value();
                }
            }
            ntree_builder<INTEGER>::sanitise_tree(_tree, collapse_bond_matrices);
            ntree_builder<INTEGER>::sanitise_tree(capacity, collapse_bond_matrices);

            ASSERT(__tree.size() > 2, "Failed to build ttn from topology tree.  The input topology must contain at least 3 elements.  If it contains fewer than 3 elements then this is just a vector and we won't want to use the full TTN structure.");
            ASSERT(_tree.size() == capacity.size(), "Failed to construct ttn topology with capacity.");

            m_nset = nset;
            m_nset_lhd = nset;
            if (m_purification)
            {
                m_nset = nset * nset;
                m_nset_lhd = nset;
            }

            // otherwise if the topology tree contains more than 2 more elements we will attempt to interpret it as a (hierarchical) tucker tensor
            // and solve the problem in this space.
            m_nleaves = _tree.nleaves();

            m_dim_sizes.resize(m_nleaves);
            m_dim_sizes_lhd.resize(m_nleaves);

            m_leaf_indices.resize(m_nleaves);
            // resize the m_nodes array to the correct size
            size_type required_size = _tree.size() - _tree.nleaves();
            if (m_nodes.size() != required_size)
            {
                m_nodes.resize(required_size);
            }

            // now we can begin building the tree
            size_type count = 0;
            size_type leaf_counter = 0;
            auto this_it = m_nodes.begin();
           capacity_iter = capacity.begin();
            for (typename ntree<INTEGER, Alloc>::iterator tree_iter = _tree.begin(); tree_iter != _tree.end(); ++tree_iter, ++capacity_iter)
            {
                ASSERT(capacity_iter != capacity.end(), "The capacity and tree iter objects are not the same size.");
                ASSERT(tree_iter->value() <= capacity_iter->value(), "Failed to construct ttn object.  The capacity is less than the size.");

                ASSERT(tree_iter->is_leaf() == capacity_iter->is_leaf(), "The capacity and topology trees do not have the same structure.");
                // we skip the leaves of the tree object as those are used to specify the topology
                // of the layer above but themselves do not correspond to a node of the mlmctdh topology
                if (!tree_iter->is_leaf())
                {
                    if (tree_iter->size() == 1)
                    {
                        if (tree_iter->operator[](0).is_leaf())
                        {
                            this_it->set_leaf_index(leaf_counter);
                            m_leaf_indices[leaf_counter] = count;
                        }
                        else{this_it->set_leaf_index(m_nleaves);}
                    }
                    else{this_it->set_leaf_index(m_nleaves);}

                    // now we determine the number of children of tree_iter that are not leaves
                    // if the node has a child which is a leaf that must be its only child
                    // as otherwise this size_tree does not represent a valid topology
                    size_type nchildren = 0;
                    size_type _nleaves = 0;

                    for (auto child_it = tree_iter->begin(); child_it != tree_iter->end(); ++child_it)
                    {
                        if (!child_it->is_leaf()){++nchildren;}
                        else{++_nleaves;}
                    }

                    if (nchildren == 0){ASSERT(_nleaves == 1, "If this is an exterior node we can only handle a single leaf.");}
                    else
                    {
                        ASSERT(nchildren > 1, "Cannot handle a pure bond matrix in the ttn.");
                        ASSERT(_nleaves == 0, "If this is an interior node we cannot handle any external degrees of freedom.");
                    }

                    size_type ncapacity_children = 0;
                    size_type capacity_nleaves = 0;
                    for (auto child_it = capacity_iter->begin(); child_it != capacity_iter->end(); ++child_it)
                    {
                        if (!child_it->is_leaf()){++ncapacity_children;}
                        else{++capacity_nleaves;}
                    }
                    ASSERT(ncapacity_children == nchildren && capacity_nleaves == _nleaves, "The capacity and topology trees do not have the same structure.");

                    // now we can allocate the children array associated with this node
                    this_it->m_children.resize(nchildren);
                    this_it->m_id = count;
                    this_it->m_level = tree_iter->level();

                    CALL_AND_HANDLE(this_it->setup_data_from_topology_node(*tree_iter, *capacity_iter, nchildren + _nleaves, nset, m_purification, allocate_full), "Failed to set up data from topology.");

                    // now we set up the children pointers
                    size_type index3 = 1;

                    for (size_type child_index = 0; child_index < nchildren; ++child_index)
                    {
                        this_it->m_children[child_index] = &(*(this_it + index3));
                        this_it->m_children[child_index]->m_child_id = child_index;
                        (this_it + index3)->m_parent = &(*this_it);
                        (this_it + index3)->m_index = this_it->m_index;
                        (this_it + index3)->m_index.push_back(child_index);
                        index3 += tree_iter->operator[](child_index).subtree_size() - tree_iter->operator[](child_index).nleaves();
                    }

                    ++count;
                    ++this_it;
                }
                // if we are at a leaf node then we need to store the number of functions associated with this dimension
                else
                {
                    m_dim_sizes_lhd[leaf_counter] = tree_iter->value();
                    m_dim_sizes[leaf_counter] = tree_iter->value();

                    // if this is a purification then we need to double the local hilbert space dimension
                    if (m_purification){m_dim_sizes[leaf_counter] *= tree_iter->value();}
                    ++leaf_counter;
                }
            }

            // always initialise the euler tour
            sweeping::traversal_path::initialise_euler_tour(*this, m_euler_tour);
            m_euler_tour_initialised = true;

            refresh_true_dims_and_frozen_state();
        }

    public:
        // recompute the subtree Hilbert-space dimensions 
        void refresh_true_dims_and_frozen_state()
        {
            for (auto &n : reverse(m_nodes)){n.compute_true_dim();}
            for (auto &n : m_nodes){n.compute_complement_true_dim();}
            refresh_frozen_state();

            m_highest_active_node = compute_highest_unfrozen_node_id();
        }

        void refresh_true_dims_and_unfreeze()
        {
            for (auto &n : reverse(m_nodes)){n.compute_true_dim();}
            for (auto &n : m_nodes){n.compute_complement_true_dim();}
            for (auto &n : m_nodes)
            {
                for (size_type s = 0; s < n.nset(); ++s){n.dataview(s).set_frozen(false);}
            }
            m_highest_active_node = 0;
        }

        // set a node to be frozen
        void refresh_frozen_state()
        {
            for (auto &n : reverse(m_nodes)){n.update_frozen_state();}
            for (auto &n : m_nodes){n.update_frozen_state();}
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_BASE_HPP_//
