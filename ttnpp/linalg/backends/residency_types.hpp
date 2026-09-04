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

        /*
         * A standing request about how an allocation should be treated, used by
         * the registry's choose() to steer dispatch.  Set by whatever policy
         * decides that a node is better handled on one side, and honoured until
         * it is cleared again.
         *
         * `either` is not a side but a MODE, and says something different from
         * the other three: this allocation is SCRATCH.  Both of its buffers
         * exist, no transfer is ever made for it in either direction, and it
         * contributes nothing to a placement decision - an operation on it lands
         * wherever its other operands put it and uses that side's copy.
         *
         * That is sound exactly when the buffer is dead between uses: every use
         * writes it before it reads it, and nothing on another node or another
         * step reads what a previous use left behind.  The tree wide working
         * buffers of the sweeping algorithms - the Krylov vectors, the
         * environment contraction temporaries, the decomposition workspaces -
         * are all of that kind, and moving them costs a whole allocation per
         * host/device alternation for information that nobody wants.  Anything
         * whose content genuinely flows out to a later consumer - node tensors,
         * environment blocks, the bond matrices a neighbour contracts, the
         * populations an expansion reads - stays coherent and is never marked
         * this way.  See registry::mark_scratch and PYTTN_RESIDENCY_STRICT_SCRATCH.
         */
        enum class preference : std::uint8_t
        {
            none = 0,
            device = 1,
            host = 2,
            either = 3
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
            // page-ins of a SCRATCH allocation whose live copy was on the other
            // side: one per boundary crossing of that buffer, and the number
            // that must be zero in a run placed entirely on one side
            std::uint64_t scratch_crossings;
            // dispatch decisions answered without the registry lock, by
            // registry::scoped_choose
            std::uint64_t scoped_fast;
            // host mirror acquisitions answered without the registry lock, by
            // the host fast path of the three acquire_host_* entry points
            std::uint64_t host_fast;
        };

        /*
         * The side a node update is running on, and an identity for that
         * update.
         *
         * The id is what lets a diagnostic tell "this scratch buffer was
         * written by an EARLIER node's update, on the other side" - which is
         * legitimate and costs one page-in - from "this scratch buffer was
         * written inside THIS node's update, on the other side", which the
         * one-side-per-node-update model forbids and which is the defect worth
         * failing loudly on.
         */
        struct scope_state
        {
            preference side;
            std::uint64_t id;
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
            static inline void mark_scratch(const void *) {}
            static inline scope_state current_scope() { return scope_state{preference::none, 0}; }
            static inline void set_current_scope(scope_state) {}
            static inline std::uint64_t new_scope_id() { return 0; }
            static inline side effective_side(const void *) { return side::device; }
            static inline transfer_stats stats() { return transfer_stats{0, 0, 0, 0, 0, 0}; }
            static inline void reset_stats() {}
        };

        /*
         * The side ONE node's local update is being performed on.
         *
         * The heterogeneous model is that a node's whole local update - the
         * site update and the Krylov/expmv iteration inside it, the
         * decomposition, the environment update, the freeze evaluation - runs
         * on a single side, decided once from that node's placement.  This
         * scope is how the sweeping algorithm says so; while it is open every
         * dispatch decision inside it answers with that side and nothing else,
         * which is what makes a scratch buffer safe (its fill and its use are
         * co-placed by construction) and what makes the placement of a node's
         * work a property of the node rather than of whichever operand
         * happened to be largest.
         *
         * preference::none means "no node update is in progress"; the registry
         * then falls back to its operand rules.  A pure device run never opens
         * one, so it never reaches the registry at all.
         *
         * Compiles away entirely on a backend with one memory space.
         */
        template <typename backend>
        class current_side_scope
        {
        public:
            explicit current_side_scope(preference p) : m_previous(policy<backend>::current_scope())
            {
                // a `none` scope is "no node update in progress" - the sweep
                // opens one at gpu_threshold 0 - and must not carry an identity,
                // or the strict scratch diagnostic mistakes the operand-rule
                // dispatch inside it for a node update running on two sides
                policy<backend>::set_current_scope(scope_state{p, (p == preference::none ? 0 : policy<backend>::new_scope_id())});
            }
            current_side_scope(const current_side_scope &) = delete;
            current_side_scope &operator=(const current_side_scope &) = delete;
            ~current_side_scope() { policy<backend>::set_current_scope(m_previous); }

        private:
            scope_state m_previous;
        };

        /*
         * Tag a working buffer, or a container of them, as scratch.
         *
         * The two conveniences the owners of the sweeping algorithms' working
         * buffers actually want: they hold tensors, not raw pointers, and often
         * a vector of one per thread.  Both compile to nothing on a backend
         * with a single memory space, and to a single relaxed atomic load per
         * buffer on the cuda backend while no heterogeneous placement is in
         * effect - which is why they can sit on the per node resize paths that
         * a pure device run also runs.
         *
         * Call them where a buffer is (re)sized for a use, not once at
         * construction: the tag then re-applies after a reallocation, and it
         * cannot be applied at all before the run's first placement has told
         * the registry that anything is host resident.
         */
        template <typename backend, typename tensor_type>
        inline void mark_scratch(const tensor_type &t)
        {
            policy<backend>::mark_scratch(static_cast<const void *>(t.buffer()));
        }

        template <typename backend, typename container>
        inline void mark_scratch_each(const container &c)
        {
            for (const auto &t : c)
            {
                policy<backend>::mark_scratch(static_cast<const void *>(t.buffer()));
            }
        }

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
