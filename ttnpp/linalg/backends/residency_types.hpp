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

//class for handling host/device residency of tensors
namespace linalg
{
    namespace residency
    {
        // Where the memory actually is.
        enum class side : std::uint8_t
        {
            device = 0,
            host = 1
        };

        //how allocation should be handled.  device/host are clear.  
        //either treats it as scratch space - no syncing of results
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

        // capture the number of transfers
        struct transfer_stats
        {
            std::uint64_t bytes_host_to_device;
            std::uint64_t bytes_device_to_host;
            std::uint64_t n_syncs;
            //when scratch allocations are cross device
            std::uint64_t scratch_crossings;
            std::uint64_t scoped_fast;
            std::uint64_t host_fast;
        };

        //information about the side an update runs on
        struct scope_state
        {
            preference side;
            std::uint64_t id;
        };

        //default class defining residency 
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

        //the current side the nodes local update occurs on.  For a given node the
        //local updates for a given step will occur entirely on either host or device 
        template <typename backend>
        class current_side_scope
        {
        public:
            explicit current_side_scope(preference p) : m_previous(policy<backend>::current_scope())
            {
                // none means no node update in progress
                policy<backend>::set_current_scope(scope_state{p, (p == preference::none ? 0 : policy<backend>::new_scope_id())});
            }
            current_side_scope(const current_side_scope &) = delete;
            current_side_scope &operator=(const current_side_scope &) = delete;
            ~current_side_scope() { policy<backend>::set_current_scope(m_previous); }

        private:
            scope_state m_previous;
        };

        //tag a buffer as scratch space
        template <typename backend, typename tensor_type>
        inline void mark_scratch(const tensor_type &t)
        {
            policy<backend>::mark_scratch(static_cast<const void *>(t.buffer()));
        }

        template <typename backend, typename container>
        inline void mark_scratch_each(const container &c)
        {
            for (const auto &t : c){policy<backend>::mark_scratch(static_cast<const void *>(t.buffer()));}
        }

#ifdef PYTTN_BUILD_CUDA
        template <>
        struct policy<cuda_backend>;
#endif

    } // namespace residency
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_RESIDENCY_TYPES_HPP_//
