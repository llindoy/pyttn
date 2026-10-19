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

#ifndef PYTTN_TTNS_LIB_TTN_PLACEMENT_PROFILE_HPP_
#define PYTTN_TTNS_LIB_TTN_PLACEMENT_PROFILE_HPP_

#include <chrono>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <linalg/linalg_forward_decl.hpp>

namespace ttns
{
    // The measured placement of the nodes of a profiled workload, by node id: a node whose largest set has at least device_from[id]
    // elements is placed on the device, and a decomposition of a device node whose largest set has at most
    // host_decomposition_upto[id] elements is done on the host.
    struct placement_profile
    {
        std::vector<std::size_t> device_from;
        std::vector<std::size_t> host_decomposition_upto;
    };

    // The times (ms) of the node visits and decompositions of the sweeps run while it is active, by node id, the device synchronised
    // at either end of each, and the largest set (elements) each node had during them.
    struct placement_recorder
    {
        bool active = false;
        std::vector<double> visit, decomposition;
        std::vector<std::size_t> elements;

        void start(std::size_t nnodes)
        {
            visit.assign(nnodes, 0.0);
            decomposition.assign(nnodes, 0.0);
            elements.assign(nnodes, 0);
            active = true;
        }

        static placement_recorder &get()
        {
            static placement_recorder r;
            return r;
        }
    };

    // Adds the time of its scope to one of the recorder's entries for a node, when recording on a device backend
    template <typename backend>
    class placement_timer
    {
    public:
        placement_timer(std::vector<double> placement_recorder::*entry, std::size_t id, std::size_t elements = 0)
        {
            if constexpr (!std::is_same<backend, linalg::blas_backend>::value)
            {
                auto &r = placement_recorder::get();
                if (!r.active || id >= r.visit.size()){return;}
                if (elements > r.elements[id]){r.elements[id] = elements;}
                backend::synchronise();
                m_entry = &(r.*entry)[id];
                m_t0 = std::chrono::steady_clock::now();
            }
            else{(void)entry; (void)id; (void)elements;}
        }
        ~placement_timer()
        {
            if constexpr (!std::is_same<backend, linalg::blas_backend>::value)
            {
                if (m_entry == nullptr){return;}
                try{backend::synchronise();}
                catch (...){}
                *m_entry += 1.0e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - m_t0).count();
            }
        }
        placement_timer(const placement_timer &) = delete;
        placement_timer &operator=(const placement_timer &) = delete;

    private:
        double *m_entry = nullptr;
        std::chrono::steady_clock::time_point m_t0;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_PLACEMENT_PROFILE_HPP_
