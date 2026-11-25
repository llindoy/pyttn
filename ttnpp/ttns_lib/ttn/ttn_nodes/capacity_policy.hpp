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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODES_CAPACITY_POLICY_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODES_CAPACITY_POLICY_HPP_

#include <cmath>
#include <cstddef>
#include <algorithm>

namespace ttns
{
    // How much storage a ttn node allocates for itself, and how it grows.
    struct capacity_policy
    {
        //whether or not to allocate to full capacity.  This prevents memory surprises but is wasteful
        bool allocate_full = true;       
        double growth_factor = 2.0; // >= 1.0

        // The capacity a buffer should be grown to given a new requested size
        static std::size_t grow_target(std::size_t cur, std::size_t need, std::size_t ceiling, double f)
        {
            if (need <= cur){return cur;}
            //if the current is zero then allocate to the needed number.  Otherwise multiply it by the factor
            const std::size_t grown_shape = (cur == 0 ? need : static_cast<std::size_t>(std::ceil(static_cast<double>(cur) * std::max(f, 1.0))));

            //if the grown shape is not larger than the need we set the target to need
            const std::size_t target = std::max(need, grown_shape);

            //finally if ceiling is nonzero and it is smaller than need we return the smallest of target or ceiling.  Otherwise we return the target.
            return (ceiling != 0 && ceiling >= need) ? std::min(target, ceiling) : target;
        }

        // Room in the tensor t for need elements, grown by the factor f past its capacity (its contents are not kept when it grows), so
        // that a scratch buffer resized to sizes that keep growing is reallocated a logarithmic number of times.
        template <typename Tensor>
        static void reserve(Tensor &t, std::size_t need, double f = 2.0)
        {
            if (need > t.capacity()){t.reallocate(grow_target(t.capacity(), need, 0, f));}
        }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_CAPACITY_POLICY_HPP_
