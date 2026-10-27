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

namespace ttns
{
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

    template <typename X>
    void prepare_input(const X &x, linalg::compute_side side)
    {
        if constexpr (prepare_detail::has_prepare_read<X>::value){CALL_AND_RETHROW(x.prepare_read(side));}
        else if constexpr (prepare_detail::has_storage<X>::value){CALL_AND_RETHROW(x.storage().prepare_read(side));}
        else if constexpr (prepare_detail::has_elements<X>::value){CALL_AND_RETHROW(prepare_input(x.elements(), side));}
        else if constexpr (prepare_detail::is_std_vector<X>::value){for (const auto &y : x){CALL_AND_RETHROW(prepare_input(y, side));}}
        else{static_assert(prepare_detail::always_false<X>, "prepare_input: no buffers to prepare in this type.");}
    }

    // If a multi backend loop can lead to race conditions (due to memory preparation)
    template <typename backend>
    constexpr bool may_race(std::size_t nworkers) noexcept { return !std::is_same_v<backend, linalg::blas_backend> && nworkers > 1; }

    // Move inputs in a list to the correct backend before launching the loop.
    template <typename backend, typename... Args>
    void prepare_inputs(std::size_t nworkers, const Args &...args)
    {
        if (!may_race<backend>(nworkers)){return;}
        const linalg::compute_side side = linalg::computeScope::active_compute_side();
        (prepare_input(args, side), ...);
    }
}

#endif // PYTTN_TTNS_LIB_CORE_PREPARE_INPUTS_HPP_
