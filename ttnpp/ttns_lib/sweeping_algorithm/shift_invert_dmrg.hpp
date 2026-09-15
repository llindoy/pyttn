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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SHIFT_INVERT_DMRG_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SHIFT_INVERT_DMRG_HPP_

#include "sweeping_algorithm.hpp"
#include "environment/sum_of_product_operator_env.hpp"
#include "update/shift_invert_gso_engine.hpp"
#include "subspace_expansion/variance_subspace_expansion_engine.hpp"

#include <optional>

namespace ttns
{

    /*
     * A one-site DMRG-style sweeping algorithm whose local update is a shift-invert Arnoldi solve (see shift_invert_gso_engine)
     */
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _one_site_shift_invert_dmrg : public sweeping_algorithm<T, backend, ttn_class, shift_invert_gso_engine, sop_environment, single_site>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, shift_invert_gso_engine, sop_environment, single_site>;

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
        _one_site_shift_invert_dmrg() : base_type() {}
        _one_site_shift_invert_dmrg(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1, std::optional<bool> allocate_full = std::nullopt, size_type term_batch_size = 1) : base_type(A, ham, {krylov_dim, 1}, {opsum_nthreads, allocate_full, term_batch_size}, {}, set_var_nthreads)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _one_site_shift_invert_dmrg(const _one_site_shift_invert_dmrg &o) = default;
        _one_site_shift_invert_dmrg(_one_site_shift_invert_dmrg &&o) = default;

        _one_site_shift_invert_dmrg &operator=(const _one_site_shift_invert_dmrg &o) = default;
        _one_site_shift_invert_dmrg &operator=(_one_site_shift_invert_dmrg &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1, std::optional<bool> allocate_full = std::nullopt, size_type term_batch_size = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, 1}, {opsum_nthreads, allocate_full, term_batch_size}, {}, set_var_nthreads));
        }

        // Unit G-svd: the shift-invert local solves (an unpreconditioned BiCGSTAB on
        // the nearly singular H_eff + shift) proved fragile under the round-off/phase
        // gauge of the QR-first site decomposition (adaptive TFIM, cuda, seed 1: repeated
        // non-finite iterates, wrong eigenvalue), so this sweep pins the state it sweeps
        // to the whole-matrix gesvd and leaves the QR-first default to every other
        // algorithm.
        bool operator()(ttn_type &A, env_type &op, bool update_environment = false)
        {
            A.orthogonality_engine().decomposition_mode() = orthogonality::decomposition_mode::gesvd;
            CALL_AND_RETHROW(return base_type::operator()(A, op, update_environment));
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site shift invert dmrg object.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise one site shift invert dmrg object.");
        }
#endif
    };

    template <typename T, typename backend>
    using one_site_shift_invert_dmrg = _one_site_shift_invert_dmrg<T, backend, ttn>;

    template <typename T, typename backend>
    using multiset_one_site_shift_invert_dmrg = _one_site_shift_invert_dmrg<T, backend, ms_ttn>;

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _adaptive_one_site_shift_invert_dmrg : public sweeping_algorithm<T, backend, ttn_class, shift_invert_gso_engine, sop_environment, variance_subspace_expansion>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, shift_invert_gso_engine, sop_environment, variance_subspace_expansion>;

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
        _adaptive_one_site_shift_invert_dmrg() : base_type() {}
        _adaptive_one_site_shift_invert_dmrg(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1, std::optional<bool> allocate_full = std::nullopt, size_type term_batch_size = 1) : base_type(A, ham, {krylov_dim, 1}, {opsum_nthreads, allocate_full, term_batch_size}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
        }

        _adaptive_one_site_shift_invert_dmrg(const _adaptive_one_site_shift_invert_dmrg &o) = default;
        _adaptive_one_site_shift_invert_dmrg(_adaptive_one_site_shift_invert_dmrg &&o) = default;

        _adaptive_one_site_shift_invert_dmrg &operator=(const _adaptive_one_site_shift_invert_dmrg &o) = default;
        _adaptive_one_site_shift_invert_dmrg &operator=(_adaptive_one_site_shift_invert_dmrg &&o) = default;

        void initialise(const ttn_type &A, const env_type &ham, size_type krylov_dim = 16, size_type eigensolver_krylov_dim = 4, size_type neigenvalues = 2, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1, std::optional<bool> allocate_full = std::nullopt, size_type term_batch_size = 1)
        {
            ASSERT(opsum_nthreads == 1 || set_var_nthreads == 1, "Parallelism over both Hamiltonian sum and set variables is currently not supported.");
            CALL_AND_RETHROW(base_type::initialise(A, ham, {krylov_dim, 1}, {opsum_nthreads, allocate_full, term_batch_size}, {eigensolver_krylov_dim, neigenvalues}, set_var_nthreads));
        }

        // Unit G-svd: the shift-invert local solves (an unpreconditioned BiCGSTAB on
        // the nearly singular H_eff + shift) proved fragile under the round-off/phase
        // gauge of the QR-first site decomposition (adaptive TFIM, cuda, seed 1: repeated
        // non-finite iterates, wrong eigenvalue), so this sweep pins the state it sweeps
        // to the whole-matrix gesvd and leaves the QR-first default to every other
        // algorithm.
        bool operator()(ttn_type &A, env_type &op, bool update_environment = false)
        {
            A.orthogonality_engine().decomposition_mode() = orthogonality::decomposition_mode::gesvd;
            CALL_AND_RETHROW(return base_type::operator()(A, op, update_environment));
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise adaptive one site shift invert dmrg object.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise adaptive one site shift invert dmrg object.");
        }
#endif
    };

    template <typename T, typename backend>
    using adaptive_one_site_shift_invert_dmrg = _adaptive_one_site_shift_invert_dmrg<T, backend, ttn>;

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SHIFT_INVERT_DMRG_HPP_
