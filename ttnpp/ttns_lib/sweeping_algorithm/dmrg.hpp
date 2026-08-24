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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_DMRG_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_DMRG_HPP_

#include "sweeping_algorithm.hpp"

#include "environment/sum_of_product_operator_env.hpp"
#include "update/gso_engine.hpp"
#include "subspace_expansion/variance_subspace_expansion_engine.hpp"
#include "subspace_expansion/variance_subspace_expansion_engine_multiset.hpp"

namespace ttns
{

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _one_site_dmrg : public sweeping_algorithm<T, backend, ttn_class, gso_engine, sop_environment, single_site>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, gso_engine, sop_environment, single_site>;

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
        _one_site_dmrg() : base_type() {}
        _one_site_dmrg(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, 1}, {opsum_nthreads}, {}, set_var_nthreads) 
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _one_site_dmrg(const _one_site_dmrg &o) = default;
        _one_site_dmrg(_one_site_dmrg &&o) = default;

        _one_site_dmrg &operator=(const _one_site_dmrg &o) = default;
        _one_site_dmrg &operator=(_one_site_dmrg &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, 1}, {opsum_nthreads}, {}, set_var_nthreads));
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
    using one_site_dmrg = _one_site_dmrg<T, backend, ttn>;

    template <typename T, typename backend>
    using multiset_one_site_dmrg = _one_site_dmrg<T, backend, ms_ttn>;

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _adaptive_one_site_dmrg : public sweeping_algorithm<T, backend, ttn_class, gso_engine, sop_environment, variance_subspace_expansion>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, gso_engine, sop_environment, variance_subspace_expansion>;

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
        _adaptive_one_site_dmrg() : base_type() {}
        _adaptive_one_site_dmrg(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, 1}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads) 
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _adaptive_one_site_dmrg(const _adaptive_one_site_dmrg &o) = default;
        _adaptive_one_site_dmrg(_adaptive_one_site_dmrg &&o) = default;

        _adaptive_one_site_dmrg &operator=(const _adaptive_one_site_dmrg &o) = default;
        _adaptive_one_site_dmrg &operator=(_adaptive_one_site_dmrg &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, 1}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads));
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
    using adaptive_one_site_dmrg = _adaptive_one_site_dmrg<T, backend, ttn>;

    template <typename T, typename backend>
    using multiset_adaptive_one_site_dmrg = _adaptive_one_site_dmrg<T, backend, ms_ttn>;

    // Diagonal-only variant (ignores cross-set Hamiltonian coupling in the expansion metric) -
    // otherwise identical to _adaptive_one_site_dmrg, just using variance_subspace_expansion_diagonal.
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _adaptive_one_site_dmrg_diagonal : public sweeping_algorithm<T, backend, ttn_class, gso_engine, sop_environment, variance_subspace_expansion_diagonal>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, gso_engine, sop_environment, variance_subspace_expansion_diagonal>;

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
        _adaptive_one_site_dmrg_diagonal() : base_type() {}
        _adaptive_one_site_dmrg_diagonal(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1) : base_type(A, ham, {krylov_dim, 1}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _adaptive_one_site_dmrg_diagonal(const _adaptive_one_site_dmrg_diagonal &o) = default;
        _adaptive_one_site_dmrg_diagonal(_adaptive_one_site_dmrg_diagonal &&o) = default;

        _adaptive_one_site_dmrg_diagonal &operator=(const _adaptive_one_site_dmrg_diagonal &o) = default;
        _adaptive_one_site_dmrg_diagonal &operator=(_adaptive_one_site_dmrg_diagonal &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, 1}, {opsum_nthreads}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads));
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
    using multiset_adaptive_diagonal_one_site_dmrg = _adaptive_one_site_dmrg_diagonal<T, backend, ms_ttn>;

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_DMRG_HPP_
