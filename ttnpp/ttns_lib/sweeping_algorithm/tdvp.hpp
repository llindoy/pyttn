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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_TDVP_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_TDVP_HPP_

#include "sweeping_algorithm.hpp"

#include "environment/sum_of_product_operator_env.hpp"
#include "update/tdvp_engine.hpp"
#include "subspace_expansion/variance_subspace_expansion_engine.hpp"
#include "subspace_expansion/variance_subspace_expansion_engine_full_two_site.hpp"
#include "subspace_expansion/variance_subspace_expansion_engine_multiset.hpp"

namespace ttns
{

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _one_site_tdvp : public sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, single_site>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, single_site>;

        using update_type = typename base_type::update_type;
        using subspace_type = typename base_type::subspace_type;
        using environment_type = typename base_type::environment_type;

        using update_params = typename update_type::parameter_list;
        using subspace_params = typename subspace_type::parameter_list;
        using environment_params = typename environment_type::parameter_list;

        using size_type = typename base_type::size_type;
        using real_type = typename base_type::real_type;

        using ttn_type = ttn_class<T, backend>;
        using env_container_type = typename base_type::env_container_type;
        using env_node_type = typename base_type::env_node_type;
        using env_data_type = typename base_type::env_data_type;
        using env_type = typename base_type::env_type;

    public:
        _one_site_tdvp() : base_type() {}
        _one_site_tdvp(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {}, set_var_nthreads) 
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");     
        }

        _one_site_tdvp(const _one_site_tdvp &o) = default;
        _one_site_tdvp(_one_site_tdvp &&o) = default;

        _one_site_tdvp &operator=(const _one_site_tdvp &o) = default;
        _one_site_tdvp &operator=(_one_site_tdvp &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {}, set_var_nthreads));
        }
    };

    template <typename T, typename backend>
    using one_site_tdvp = _one_site_tdvp<T, backend, ttn>;

    template <typename T, typename backend>
    using multiset_one_site_tdvp = _one_site_tdvp<T, backend, ms_ttn>;

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _adaptive_one_site_tdvp : public sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, variance_subspace_expansion>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, variance_subspace_expansion>;

        using update_type = typename base_type::update_type;
        using subspace_type = typename base_type::subspace_type;
        using environment_type = typename base_type::environment_type;

        using update_params = typename update_type::parameter_list;
        using subspace_params = typename subspace_type::parameter_list;
        using environment_params = typename environment_type::parameter_list;

        using size_type = typename base_type::size_type;
        using real_type = typename base_type::real_type;

        using ttn_type = ttn_class<T, backend>;
        using env_container_type = typename base_type::env_container_type;
        using env_node_type = typename base_type::env_node_type;
        using env_data_type = typename base_type::env_data_type;
        using env_type = typename base_type::env_type;

    public:
        _adaptive_one_site_tdvp() : base_type() {}
        _adaptive_one_site_tdvp(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads) 
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _adaptive_one_site_tdvp(const _adaptive_one_site_tdvp &o) = default;
        _adaptive_one_site_tdvp(_adaptive_one_site_tdvp &&o) = default;

        _adaptive_one_site_tdvp &operator=(const _adaptive_one_site_tdvp &o) = default;
        _adaptive_one_site_tdvp &operator=(_adaptive_one_site_tdvp &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads));
        }

        template <typename... Args>
        bool operator()(Args &&...args)
        {
            // for the time evolution scheme we set the subspace weighting factor to be equal to the timestep through the partial step dt/2
            this->subspace_weighting_factor() = this->dt() / 2.0;
            CALL_AND_RETHROW(return static_cast<base_type *>(this)->operator()(std::forward<Args>(args)...));
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site dmrg object..");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site dmrg object..");
        }
#endif

    };

    template <typename T, typename backend>
    using adaptive_one_site_tdvp = _adaptive_one_site_tdvp<T, backend, ttn>;

    template <typename T, typename backend>
    using multiset_adaptive_one_site_tdvp = _adaptive_one_site_tdvp<T, backend, ms_ttn>;

    // Diagonal-only variant (ignores cross-set Hamiltonian coupling in the expansion metric) -
    // otherwise identical to _adaptive_one_site_tdvp, just using variance_subspace_expansion_diagonal.
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _adaptive_one_site_tdvp_diagonal : public sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, variance_subspace_expansion_diagonal>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, variance_subspace_expansion_diagonal>;

        using update_type = typename base_type::update_type;
        using subspace_type = typename base_type::subspace_type;
        using environment_type = typename base_type::environment_type;

        using update_params = typename update_type::parameter_list;
        using subspace_params = typename subspace_type::parameter_list;
        using environment_params = typename environment_type::parameter_list;

        using size_type = typename base_type::size_type;
        using real_type = typename base_type::real_type;

        using ttn_type = ttn_class<T, backend>;
        using env_container_type = typename base_type::env_container_type;
        using env_node_type = typename base_type::env_node_type;
        using env_data_type = typename base_type::env_data_type;
        using env_type = typename base_type::env_type;

    public:
        _adaptive_one_site_tdvp_diagonal() : base_type() {}
        _adaptive_one_site_tdvp_diagonal(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _adaptive_one_site_tdvp_diagonal(const _adaptive_one_site_tdvp_diagonal &o) = default;
        _adaptive_one_site_tdvp_diagonal(_adaptive_one_site_tdvp_diagonal &&o) = default;

        _adaptive_one_site_tdvp_diagonal &operator=(const _adaptive_one_site_tdvp_diagonal &o) = default;
        _adaptive_one_site_tdvp_diagonal &operator=(_adaptive_one_site_tdvp_diagonal &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads));
        }

        template <typename... Args>
        bool operator()(Args &&...args)
        {
            // for the time evolution scheme we set the subspace weighting factor to be equal to the timestep through the partial step dt/2
            this->subspace_weighting_factor() = this->dt() / 2.0;
            CALL_AND_RETHROW(return static_cast<base_type *>(this)->operator()(std::forward<Args>(args)...));
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site dmrg object..");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site dmrg object..");
        }
#endif

    };

    template <typename T, typename backend>
    using multiset_adaptive_diagonal_one_site_tdvp = _adaptive_one_site_tdvp_diagonal<T, backend, ms_ttn>;

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _subspace_two_site_cost_tdvp : public sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, variance_subspace_expansion_full_two_site>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, tdvp_engine, sop_environment, variance_subspace_expansion_full_two_site>;

        using update_type = typename base_type::update_type;
        using subspace_type = typename base_type::subspace_type;
        using environment_type = typename base_type::environment_type;

        using update_params = typename update_type::parameter_list;
        using subspace_params = typename subspace_type::parameter_list;
        using environment_params = typename environment_type::parameter_list;

        using size_type = typename base_type::size_type;
        using real_type = typename base_type::real_type;

        using ttn_type = ttn_class<T, backend>;
        using env_container_type = typename base_type::env_container_type;
        using env_node_type = typename base_type::env_node_type;
        using env_data_type = typename base_type::env_data_type;
        using env_type = typename base_type::env_type;

    public:
        _subspace_two_site_cost_tdvp() : base_type() {}
        _subspace_two_site_cost_tdvp(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {}, set_var_nthreads)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _subspace_two_site_cost_tdvp(const _subspace_two_site_cost_tdvp &o) = default;
        _subspace_two_site_cost_tdvp(_subspace_two_site_cost_tdvp &&o) = default;

        _subspace_two_site_cost_tdvp &operator=(const _subspace_two_site_cost_tdvp &o) = default;
        _subspace_two_site_cost_tdvp &operator=(_subspace_two_site_cost_tdvp &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type nstep = 1, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, nstep}, {opsum_nthreads}, {}, set_var_nthreads));
        }

        template <typename... Args>
        bool operator()(Args &&...args)
        {
            // for the time evolution scheme we set the subspace weighting factor to be equal to the timestep through the partial step dt/2
            this->subspace_weighting_factor() = this->dt() / 2.0;
            CALL_AND_RETHROW(return static_cast<base_type *>(this)->operator()(std::forward<Args>(args)...));
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site dmrg object..");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site dmrg object..");
        }
#endif

    };

    template <typename T, typename backend>
    using subspace_two_site_cost_tdvp = _subspace_two_site_cost_tdvp<T, backend, ttn>;

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_TDVP_HPP_
