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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_VARIANCE_SUBSPACE_EXPANSION_ENGINE_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_VARIANCE_SUBSPACE_EXPANSION_ENGINE_HPP_

#include <random>

#include <utils/iterative_linear_algebra/arnoldi.hpp>
#include "two_site_energy_variations.hpp"
#include "subspace_expansion.hpp"
#include "multiset_subspace_expansion.hpp"
#include "../../ttn/node_policy.hpp"
#include "../sweeping_forward_decl.hpp"
#include "../environment/sum_of_product_operator_env.hpp"
#include "../../core/capacity_basis.hpp"

namespace ttns
{

    // The expansion of a multiset state is decided and applied set by set (ms_subspace_expansion); that of a single set state on
    // the whole node (subspace_expansion).
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class variance_subspace_expansion<T, backend, ttn_class, sop_environment>
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using environment_type = sop_environment<T, backend, ttn_class>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_type = typename environment_type::environment_type;

        using ttn_type = ttn_class<T, backend>;
        using hnode = typename ttn_type::node_type;
        static constexpr bool has_selection = node_policy<ttn_type>::has_selection;
        using expander_type = std::conditional_t<has_selection, ms_subspace_expansion<T, backend>, subspace_expansion<T, backend>>;

        using bond_matrix_type = typename ttn_type::bond_matrix_type;
        using population_matrix_type = typename ttn_type::population_matrix_type;

        using mat_type = linalg::matrix<T, backend>;

        using dmat_type = linalg::diagonal_matrix<real_type, backend>;

        using buffer_type = typename environment_type::buffer_type;

        using eigensolver_type = utils::arnoldi<T, backend>;
        static constexpr std::string_view class_info{"subspace:"};

        struct parameter_list
        {
            parameter_list() : krylov_dim(4), neigenvalues(2) {}
            parameter_list(size_type kdim) : krylov_dim(kdim), neigenvalues(2) {}
            parameter_list(size_type kdim, size_type neig) : krylov_dim(kdim), neigenvalues(neig) {}
            parameter_list(const parameter_list &o) = default;
            parameter_list(parameter_list &&o) = default;
            parameter_list &operator=(const parameter_list &o) = default;
            parameter_list &operator=(parameter_list &&o) = default;

            size_type krylov_dim;
            size_type neigenvalues;
        };

    protected:
        expander_type m_ss_expand;
        // the krylov subspace engine
        eigensolver_type m_eigensolver;
        real_type m_subspace_weighting_factor = real_type(1.0);

        // See subspace_expansion::m_sizing_full and tdvp_engine::m_reserved_capacity.
        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

    public:
        variance_subspace_expansion() : m_ss_expand() {}
        variance_subspace_expansion(const ttn_type &A, const env_type &ham, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2) : m_ss_expand()
        {
            CALL_AND_HANDLE(initialise(A, ham, eigensolver_krylov_dim, neigenvalues), "Failed to construct variance_subspace_expansion.");
        }
        variance_subspace_expansion(const variance_subspace_expansion &o) = default;
        variance_subspace_expansion(variance_subspace_expansion &&o) = default;

        variance_subspace_expansion &operator=(const variance_subspace_expansion &o) = default;
        variance_subspace_expansion &operator=(variance_subspace_expansion &&o) = default;

        void set_sizing_full(bool full)
        {
            m_sizing_full = full;
            m_ss_expand.set_sizing_full(full);
        }

        void initialise(const ttn_type &A, const env_type &ham, size_type eigensolver_krylov_dim = 12, size_type neigenvalues = 6)
        {
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the projector_splitting_intgrator.");

                // ensure that the eigensolver krylov dimension is large enough given the number of request eigenvalues
                if (eigensolver_krylov_dim < 2 * neigenvalues)
                {
                    eigensolver_krylov_dim = 2 * neigenvalues;
                }

                size_type maxcapacity = 0;
                for (const auto &a : A)
                {
                    size_type capacity;
                    if constexpr (has_selection){capacity = capacity_basis::buffer_capacity(a, m_sizing_full);}
                    else{capacity = capacity_basis::node_capacity(a, m_sizing_full);}
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }
                CALL_AND_HANDLE(m_eigensolver.resize(eigensolver_krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;
                m_ss_expand.set_sizing_full(m_sizing_full);
                m_ss_expand.initialise(A, ham, neigenvalues);
                m_eigensolver.mode() = utils::eigenvalue_target::largest_magnitude;
                configure_expansion_krylov(m_eigensolver);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the projector_spliting_engine object.");
            }
        }

        void initialise(const ttn_type &A, const env_type &ham, const parameter_list &o) { CALL_AND_RETHROW(initialise(A, ham, o.krylov_dim, o.neigenvalues)); }
        void initialise(const ttn_type &A, const env_type &ham, parameter_list &&o) { CALL_AND_RETHROW(initialise(A, ham, o.krylov_dim, o.neigenvalues)); }

        void grow_to_fit(const capacity_info &s)
        {
            const size_type maxcapacity = has_selection ? s.buffer_maxcapacity : s.maxcapacity;
            if (maxcapacity > m_reserved_capacity)
            {
                m_reserved_capacity = maxcapacity;
                CALL_AND_HANDLE(m_eigensolver.resize(m_eigensolver.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
            }
            CALL_AND_HANDLE(m_ss_expand.grow_to_fit(s), "Failed to grow the subspace expansion engine's buffers to fit the state.");
        }

        void clear()
        {
            try
            {
                CALL_AND_HANDLE(m_ss_expand.clear(), "Failed to clear subspace expansion object.");
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to clear the krylov subspace engine.");
                m_eigensolver.mode() = utils::eigenvalue_target::largest_magnitude;
                configure_expansion_krylov(m_eigensolver);
                // a multiset engine keeps the capacity, which set_revival_neigenvalues reads
                if constexpr (!has_selection){m_reserved_capacity = 0;}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

        void set_expansion_nthreads(size_type nthreads)
        {
            m_ss_expand.set_expansion_nthreads(nthreads);
            if constexpr (has_selection){m_ss_expand.set_worker_eigensolver(m_eigensolver);}
        }

        bool &eval_but_dont_apply() { return m_ss_expand.eval_but_dont_apply(); }
        const bool &eval_but_dont_apply() const { return m_ss_expand.eval_but_dont_apply(); }

        bool &only_apply_when_no_unoccupied() { return m_ss_expand.only_apply_when_no_unoccupied(); }
        const bool &only_apply_when_no_unoccupied() const { return m_ss_expand.only_apply_when_no_unoccupied(); }

        bool &energy_variance_expansion_enabled() { return m_ss_expand.energy_variance_expansion_enabled(); }
        const bool &energy_variance_expansion_enabled() const { return m_ss_expand.energy_variance_expansion_enabled(); }

        bool &adaptive_spawn_rank() { return m_ss_expand.adaptive_spawn_rank(); }
        const bool &adaptive_spawn_rank() const { return m_ss_expand.adaptive_spawn_rank(); }

        size_type &max_spawn_growth_rounds() { return m_ss_expand.max_spawn_growth_rounds(); }
        const size_type &max_spawn_growth_rounds() const { return m_ss_expand.max_spawn_growth_rounds(); }

        size_type &max_spawn_krylov_dim() { return m_ss_expand.max_spawn_krylov_dim(); }
        const size_type &max_spawn_krylov_dim() const { return m_ss_expand.max_spawn_krylov_dim(); }

        real_type &spawning_threshold() { return m_ss_expand.spawning_threshold(); }
        const real_type &spawning_threshold() const { return m_ss_expand.spawning_threshold(); }

        real_type &unoccupied_threshold() { return m_ss_expand.unoccupied_threshold(); }
        const real_type &unoccupied_threshold() const { return m_ss_expand.unoccupied_threshold(); }

        size_type &minimum_unoccupied() { return m_ss_expand.minimum_unoccupied(); }
        const size_type &minimum_unoccupied() const { return m_ss_expand.minimum_unoccupied(); }

        const size_type &neigenvalues() const { return m_ss_expand.neigenvalues(); }

        // the eigenpair budget of the first expansion of a set after it is revived (multiset only)
        template <bool sets = has_selection, typename = std::enable_if_t<sets>>
        void set_revival_neigenvalues(size_type k)
        {
            m_ss_expand.revival_neigenvalues() = k;
            if (k > 0 && 2 * k > m_eigensolver.krylov_dim() && m_reserved_capacity > 0)
            {
                CALL_AND_HANDLE(m_eigensolver.resize(2 * k, m_reserved_capacity), "Failed to enlarge the krylov subspace engine for revival expansion.");
                m_eigensolver.mode() = utils::eigenvalue_target::largest_magnitude;
                configure_expansion_krylov(m_eigensolver);
                m_ss_expand.set_worker_eigensolver(m_eigensolver);
            }
        }
        template <bool sets = has_selection, typename = std::enable_if_t<sets>>
        const size_type &revival_neigenvalues() const { return m_ss_expand.revival_neigenvalues(); }
        template <bool sets = has_selection, typename = std::enable_if_t<sets>>
        void set_revived_sets(const std::vector<std::uint8_t> &mask) { m_ss_expand.set_revived_mask(mask); }
        template <bool sets = has_selection, typename = std::enable_if_t<sets>>
        void clear_revived_sets() { m_ss_expand.clear_revived_mask(); }
        // restricts the upward expansion to the sets with a nonzero entry (nullptr: all sets)
        template <bool sets = has_selection, typename = std::enable_if_t<sets>>
        void set_up_expansion_set_mask(const std::vector<char> *mask) { m_ss_expand.set_up_expansion_set_mask(mask); }

        const eigensolver_type &subspace_eigensolver() const { return m_eigensolver; }
        eigensolver_type &subspace_eigensolver() { return m_eigensolver; }

        real_type &subspace_eigensolver_tol() { return m_eigensolver.error_tolerance(); }
        const real_type &subspace_eigensolver_tol() const { return m_eigensolver.error_tolerance(); }

        real_type &subspace_eigensolver_reltol() { return m_eigensolver.rel_tol(); }
        const real_type &subspace_eigensolver_reltol() const { return m_eigensolver.rel_tol(); }

        size_type &maximum_bond_dimension() { return m_ss_expand.maximum_bond_dimension(); }
        const size_type &maximum_bond_dimension() const { return m_ss_expand.maximum_bond_dimension(); }

        const real_type &subspace_weighting_factor() const { return m_subspace_weighting_factor; }
        real_type &subspace_weighting_factor() { return m_subspace_weighting_factor; }

        orthogonality::truncation_mode &truncation_mode() { return m_ss_expand.truncation_mode(); }
        const orthogonality::truncation_mode &truncation_mode() const { return m_ss_expand.truncation_mode(); }

        const expander_type &subspace_expander() const { return m_ss_expand; }

        // whether the operator padding adds a state to a bond the two site variance cannot spawn on (single set states, on by default)
        template <bool sets = has_selection, typename = std::enable_if_t<!sets>>
        bool &operator_padding() { return m_ss_expand.operator_padding(); }
        template <bool sets = has_selection, typename = std::enable_if_t<!sets>>
        const bool &operator_padding() const { return m_ss_expand.operator_padding(); }

    public:
        // perform the subspace expansion as we are moving down a tree.  This requires us to evaluate the optimal functions to add
        // into A2.  For A1 they will be overwriten by the r matrix in the next step so we just
        // here the A1 and A2 tensors must be left and right orthogonal respectively with the non-orthogonal component stored in r
        bool subspace_expansion_down(hnode &A1, hnode &A2, bond_matrix_type &r, population_matrix_type &S, env_node_type &h, const env_type &op, environment_type &env, linalg::random_engine<backend> &rng, bool root_bond = false)
        {
            try
            {
                return m_ss_expand.down(A1, A2, r, S, h, op, rng, m_eigensolver, env.buffer(), m_subspace_weighting_factor, root_bond);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform the subspace expansion when traversing down the tree.");
            }
        }

        // here the A1 and A2 tensors must be left and right orthogonal respectively with the non-orthogonal component stored in r
        bool subspace_expansion_up(hnode &A1, hnode &A2, bond_matrix_type &r, population_matrix_type &S, env_node_type &h, const env_type &op, environment_type &env, linalg::random_engine<backend> &rng)
        {
            try
            {
                return m_ss_expand.up(A1, A2, r, S, h, op, rng, m_eigensolver, env.buffer(), m_subspace_weighting_factor);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform the subspace expansion when traversing up the tree.");
            }
        }

    public:
        const size_type &Nonesite() const { return m_ss_expand.Nonesite(); }
        const size_type &Ntwosite() const { return m_ss_expand.Ntwosite(); }
        template <bool sets = has_selection, typename = std::enable_if_t<!sets>>
        const size_type &Npadding() const { return m_ss_expand.Npadding(); }


#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive& ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("ssexpander", m_ss_expand)), "Failed to serialise variance subspace expansions engine.  Failed to serialise subspace expander.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("weighting", m_subspace_weighting_factor)), "Failed to serialise variance subspace expansion engine.  Failed to serialise weighting factor.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("subspace_eigensolver", m_eigensolver)), "Failed to serialise variance subspace expansion engine.  Failed to serialise eigensolver.");
        }

        template <typename archive>
        void load(archive& ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("ssexpander", m_ss_expand)), "Failed to serialise variance subspace expansions engine.  Failed to serialise subspace expander.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("weighting", m_subspace_weighting_factor)), "Failed to serialise variance subspace expansion engine.  Failed to serialise weighting factor.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("subspace_eigensolver", m_eigensolver)), "Failed to serialise variance subspace expansion engine.  Failed to serialise eigensolver.");       
        }
#endif

    }; // class variance_subspace_expansion
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_VARIANCE_SUBSPACE_EXPANSION_ENGINE_HPP_//
