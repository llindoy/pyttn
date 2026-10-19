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

#ifndef PYTTN_TTNS_LIB_CORE_PREPARE_INPUTS_HPP_
#define PYTTN_TTNS_LIB_CORE_PREPARE_INPUTS_HPP_

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

// The bodies of a parallel loop share its inputs: the site tensor, the environment matrices and the site operators.  A read of
// a buffer that is not valid on the side the loop runs on allocates and copies it, which concurrent bodies reading the same
// buffer race on.  The code dispatching a loop brings its inputs to the active side first, so the reads in the bodies never
// change a shared buffer.
namespace ttns
{
    template <typename T, typename B>
    class observable_node_data;
    template <typename T, typename B>
    class sop_env_node_data;
    template <typename T, typename B>
    class ms_sop_env_node_data;

    namespace prepare_detail
    {
        template <typename X, typename = void>
        struct has_prepare_read : std::false_type {};
        template <typename X>
        struct has_prepare_read<X, std::void_t<decltype(std::declval<const X &>().prepare_read(linalg::compute_side::host))>> : std::true_type {};

        template <typename X, typename = void>
        struct has_storage : std::false_type {};
        template <typename X>
        struct has_storage<X, std::void_t<decltype(std::declval<const X &>().storage().prepare_read(linalg::compute_side::host))>> : std::true_type {};

        template <typename X, typename = void>
        struct has_as_matrix : std::false_type {};
        template <typename X>
        struct has_as_matrix<X, std::void_t<decltype(std::declval<const X &>().as_matrix())>> : std::true_type {};

        template <typename X, typename = void>
        struct has_elements : std::false_type {};
        template <typename X>
        struct has_elements<X, std::void_t<decltype(std::declval<const X &>().elements())>> : std::true_type {};

        template <typename X>
        struct is_std_vector : std::false_type {};
        template <typename X, typename A>
        struct is_std_vector<std::vector<X, A>> : std::true_type {};

        template <typename X>
        inline constexpr bool always_false = false;
    }

    template <typename T, typename B>
    void prepare_input(const observable_node_data<T, B> &x, linalg::compute_side side);
    template <typename T, typename B>
    void prepare_input(const sop_env_node_data<T, B> &x, linalg::compute_side side);
    template <typename T, typename B>
    void prepare_input(const ms_sop_env_node_data<T, B> &x, linalg::compute_side side);

    // A tensor, a view, a sparse matrix, a site operator, a node of a state, or a vector of them
    template <typename X>
    void prepare_input(const X &x, linalg::compute_side side)
    {
        if constexpr (prepare_detail::has_prepare_read<X>::value){CALL_AND_RETHROW(x.prepare_read(side));}
        else if constexpr (prepare_detail::has_storage<X>::value){CALL_AND_RETHROW(x.storage().prepare_read(side));}
        else if constexpr (prepare_detail::has_as_matrix<X>::value){CALL_AND_RETHROW(prepare_input(x.as_matrix(), side));}
        else if constexpr (prepare_detail::has_elements<X>::value){CALL_AND_RETHROW(prepare_input(x.elements(), side));}
        else if constexpr (prepare_detail::is_std_vector<X>::value){for (const auto &y : x){CALL_AND_RETHROW(prepare_input(y, side));}}
        else{static_assert(prepare_detail::always_false<X>, "prepare_input: no buffers to prepare in this type.");}
    }

    template <typename T, typename B>
    void prepare_input(const observable_node_data<T, B> &x, linalg::compute_side side)
    {
        for (std::size_t i = 0; i < x.size(); ++i){CALL_AND_RETHROW(prepare_input(x[i], side));}
        if (x.has_identity()){CALL_AND_RETHROW(prepare_input(x.id(), side));}
    }

    template <typename T, typename B>
    void prepare_input(const sop_env_node_data<T, B> &x, linalg::compute_side side)
    {
        CALL_AND_RETHROW(prepare_input(x.spf_data(), side));
        CALL_AND_RETHROW(prepare_input(x.mf_data(), side));
    }

    template <typename T, typename B>
    void prepare_input(const ms_sop_env_node_data<T, B> &x, linalg::compute_side side)
    {
        for (const auto &row : x.data()){for (const auto &block : row){CALL_AND_RETHROW(prepare_input(block, side));}}
    }

    // Whether a loop over nworkers workers on backend runs its bodies concurrently with buffers that have two sides
    template <typename backend>
    constexpr bool may_race(std::size_t nworkers) noexcept
    {
        if constexpr (std::is_same_v<backend, linalg::blas_backend>){(void)nworkers; return false;}
        else{return nworkers > 1;}
    }

    // Bring the inputs of a parallel loop over nworkers workers to the side it runs on, before it starts
    template <typename backend, typename... Args>
    void prepare_inputs(std::size_t nworkers, const Args &...args)
    {
        if (!may_race<backend>(nworkers)){return;}
        const linalg::compute_side side = linalg::computeScope::active_compute_side();
        (prepare_input(args, side), ...);
    }

    // The environment matrices of an environment node and of its children: everything the actions at the node read, the
    // single particle operators of its children that its own single particle operator is built from, and the mean field
    // operator and the single particle operators of the siblings that the mean field operator of one of its children is.
    template <typename backend, typename envnode>
    void prepare_environment(std::size_t nworkers, const envnode &h)
    {
        if (!may_race<backend>(nworkers)){return;}
        const linalg::compute_side side = linalg::computeScope::active_compute_side();
        CALL_AND_RETHROW(prepare_input(h(), side));
        for (std::size_t c = 0; c < h.size(); ++c){CALL_AND_RETHROW(prepare_input(h[c](), side));}
    }
}

#endif // PYTTN_TTNS_LIB_CORE_PREPARE_INPUTS_HPP_
