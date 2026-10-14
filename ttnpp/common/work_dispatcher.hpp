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

#ifndef PYTTN_COMMON_WORK_DISPATCHER_HPP_
#define PYTTN_COMMON_WORK_DISPATCHER_HPP_

#include <algorithm>
#include <cstddef>
#include <utility>

#include <linalg/linalg_forward_decl.hpp>

namespace ttns
{
    inline std::size_t total_worker_count(std::size_t nbuffers, std::size_t opsum_nthreads, std::size_t set_var_nthreads)
    {
        std::size_t total = std::max<std::size_t>(std::size_t(1), opsum_nthreads) *
                            std::max<std::size_t>(std::size_t(1), set_var_nthreads);
        if (nbuffers > 0)
        {
            total = std::min(total, nbuffers);
        }
        return std::max<std::size_t>(std::size_t(1), total);
    }

    // Dispatch deterministic, independent work items. 
    template <typename backend, typename Function>
    inline void dispatch_work_items(typename linalg::traits<backend>::size_type nitems,
                                    typename linalg::traits<backend>::size_type requested_nthreads,
                                    typename linalg::traits<backend>::size_type worker_group,
                                    Function &&function)
    {
        backend::parallel_for(nitems, requested_nthreads, worker_group,
                              typename linalg::traits<backend>::size_type(0),
                              std::forward<Function>(function));
    }

    template <typename backend, typename Function>
    inline void dispatch_work_items(typename linalg::traits<backend>::size_type nitems,
                                    typename linalg::traits<backend>::size_type requested_nthreads,
                                    typename linalg::traits<backend>::size_type worker_group,
                                    typename linalg::traits<backend>::size_type chunk_hint,
                                    Function &&function)
    {
        backend::parallel_for(nitems, requested_nthreads, worker_group, chunk_hint, std::forward<Function>(function));
    }
}

#endif // PYTTN_COMMON_WORK_DISPATCHER_HPP_
