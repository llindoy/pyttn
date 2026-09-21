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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ALS_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ALS_HPP_

#include "sweeping_algorithm.hpp"

#include "environment/als_env.hpp"
#include "update/als_engine.hpp"

#include <optional>

namespace ttns
{

    //  ALS algorithm interface    
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class _als : public sweeping_algorithm<T, backend, ttn_class, als_engine, als_environment, single_site>
    {
    public:
        using base_type = sweeping_algorithm<T, backend, ttn_class, als_engine, als_environment, single_site>;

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
        _als() : base_type() { base_type::freeze_saturated_nodes() = false; }
        _als(const ttn_type &A, const env_type &target, real_type damping = 1.0, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1, std::optional<bool> allocate_full = std::nullopt, size_type term_batch_size = 1) : base_type(A, target, {damping}, {opsum_nthreads, allocate_full, term_batch_size}, {}, set_var_nthreads) { base_type::freeze_saturated_nodes() = false; }

        _als(const _als &o) = default;
        _als(_als &&o) = default;

        _als &operator=(const _als &o) = default;
        _als &operator=(_als &&o) = default;

        void initialise(const ttn_type &A, const env_type &target, real_type damping = 1.0, size_type opsum_nthreads = 1, size_type set_var_nthreads = 1, std::optional<bool> allocate_full = std::nullopt, size_type term_batch_size = 1)
        {
            CALL_AND_RETHROW(base_type::initialise(A, target, {damping}, {opsum_nthreads, allocate_full, term_batch_size}, {}, set_var_nthreads));
            base_type::freeze_saturated_nodes() = false;
        }

        real_type &damping() { return update_type::damping(); }
        const real_type &damping() const { return update_type::damping(); }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise als object.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise als object.");
        }
#endif
    };

    template <typename T, typename backend>
    using als = _als<T, backend, ttn>;

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ALS_HPP_
