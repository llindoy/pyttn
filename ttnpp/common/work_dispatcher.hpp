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
#include <common/exception_handling.hpp>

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

    // out = slot(0) + slot(1) + ... + slot(nslots - 1) in ascending slot order, the first assigned
    template <typename Slot, typename Out>
    inline void reduce_slots(std::size_t nslots, Slot &&slot, Out &out)
    {
        const auto &first = slot(0); // a copy, also when slot returns a view by value
        out = first;
        for (std::size_t s = 1; s < nslots; ++s){out += slot(s);}
    }

    // f(item, s, acc) for the items [0, nitems) split into contiguous blocks over nslots slots (sizes differing by at most one, the
    // larger first), adding each item's contribution to acc = slot(s), the accumulator of its slot as prepared by the caller; then
    // out = slot(0) + slot(1) + ... in ascending slot order.  The slots run concurrently and each runs its items in ascending order,
    // so the order of the sums depends on nslots alone, never on which thread ran which slot.  With one slot the items run on the
    // calling thread.  A blas library whose small gemms are history dependent (MKL's JIT path) can still vary at rounding level
    // from run to run with several threads.
    template <typename backend, typename Slot, typename Out, typename Function>
    inline void dispatch_reduce(std::size_t nitems, std::size_t nslots, Slot &&slot, Out &out, Function &&f)
    {
        if (nslots <= 1)
        {
            for (std::size_t i = 0; i < nitems; ++i){f(i, std::size_t(0), slot(0));}
            reduce_slots(1, slot, out);
            return;
        }
        const std::size_t q = nitems / nslots, r = nitems % nslots;
        backend::parallel_slots(nslots, nslots, [&](std::size_t s)
        {
            const std::size_t begin = s * q + std::min(s, r), end = begin + q + (s < r ? 1 : 0);
            for (std::size_t i = begin; i < end; ++i){f(i, s, slot(s));}
        });
        reduce_slots(nslots, slot, out);
    }
}

#endif // PYTTN_COMMON_WORK_DISPATCHER_HPP_
