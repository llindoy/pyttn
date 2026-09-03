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

#ifndef PYTTN_LINALG_BACKENDS_RESIDENCY_TYPES_HPP_
#define PYTTN_LINALG_BACKENDS_RESIDENCY_TYPES_HPP_

#include "../linalg_forward_decl.hpp"

#include <cstddef>
#include <cstdint>

/*
 * The BACKEND INDEPENDENT half of the residency machinery.
 *
 * The registry itself (residency.cuh) is a cuda header: it holds cuda streams,
 * pinned host mirrors and cudaMemcpyAsync calls, and can only be compiled by
 * nvcc.  But two kinds of code outside the cuda backend have to talk about
 * residency:
 *
 *   - the tensor storage layer, which must carry an allocation's dispatch
 *     preference across a reallocation, and which is compiled for every
 *     backend from the same header;
 *   - the sweeping algorithms, whose residency policy is a property of the
 *     algorithm (and so lives in a header compiled by g++ for blas_backend
 *     inside a cuda build, where residency.cuh is not, and cannot be,
 *     included).
 *
 * Both reach the registry through residency::policy<backend>, whose primary
 * template below does nothing at all: every backend other than the cuda one
 * has a single memory space, so "which side does this allocation live on" has
 * exactly one answer and every operation on it compiles away.  The cuda
 * specialisation is DECLARED here (so that a translation unit which tries to
 * use it without the registry gets an incomplete-type error rather than
 * silently picking up the no-op primary) and DEFINED at the bottom of
 * residency.cuh.
 *
 * The enums and the transfer counter struct live here rather than in
 * residency.cuh for the same reason: they appear in the signatures of the
 * policy and of the diagnostics built on top of it.
 */
namespace linalg
{
    namespace residency
    {
        // Which side of a dual resident allocation an operand is being accessed on.
        enum class side : std::uint8_t
        {
            device = 0,
            host = 1
        };

        // A standing request that an allocation be operated on from a
        // particular side, used by the registry's choose() to steer dispatch.
        // Set by whatever policy decides that a node is better handled on the
        // host, and honoured until it is cleared again.
        enum class preference : std::uint8_t
        {
            none = 0,
            device = 1,
            host = 2
        };

        namespace masks
        {
            static constexpr std::uint8_t dev = 1;
            static constexpr std::uint8_t host = 2;
        } // namespace masks

        static inline constexpr std::uint8_t mask_of(side s) { return (s == side::host ? masks::host : masks::dev); }

        // Cumulative transfer accounting.  Cheap enough to leave permanently
        // enabled (three relaxed atomics on paths that already issue a device
        // transfer) and the only way to tell a residency policy that is paying
        // for itself from one that is thrashing.
        struct transfer_stats
        {
            std::uint64_t bytes_h2d;
            std::uint64_t bytes_d2h;
            std::uint64_t n_syncs;
        };

        /*
         * Backend independent access to the residency registry.
         *
         * The primary template is the single memory space answer: there is no
         * registry, nothing is ever anywhere but "the device" (which for a
         * host backend is the host), and every entry point is an empty inline
         * function that the optimiser deletes.  Code that has to compile for
         * every backend calls through this rather than naming the registry.
         */
        template <typename backend>
        struct policy
        {
            static inline void set_preference(const void *, preference) {}
            static inline preference get_preference(const void *) { return preference::none; }
            static inline void inherit_preference(const void *, const void *) {}
            static inline side effective_side(const void *) { return side::device; }
            static inline transfer_stats stats() { return transfer_stats{0, 0, 0}; }
            static inline void reset_stats() {}
        };

#ifdef PYTTN_BUILD_CUDA
        // Defined at the bottom of backends/cuda/residency.cuh.  Declared here
        // so that a translation unit which instantiates it without having
        // included the registry fails to compile instead of quietly using the
        // no-op primary above.
        template <>
        struct policy<cuda_backend>;
#endif

    } // namespace residency
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_RESIDENCY_TYPES_HPP_//
