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

#ifndef PYTTN_LINALG_BACKENDS_COMPUTE_SCOPE_HPP_
#define PYTTN_LINALG_BACKENDS_COMPUTE_SCOPE_HPP_

#include "buffer_types.hpp"

namespace linalg
{
    //a thread local scope that sets the side on which heterogeneous buffer operations are performed.  Scopes nest, and
    //code that is not inside any scope runs on the device.  Backends without a device ignore the scope.
    class computeScope
    {
    private:
        compute_side m_side = compute_side::device;
        computeScope *m_previous_scope = nullptr;
        inline static thread_local computeScope *current_compute_scope = nullptr;

    public:
        explicit computeScope(compute_side side = compute_side::device) : m_side(side), m_previous_scope(current_compute_scope)
        {
            current_compute_scope = this;
        }

        computeScope(const computeScope &) = delete;
        computeScope &operator=(const computeScope &) = delete;
        computeScope(computeScope &&) = delete;
        computeScope &operator=(computeScope &&) = delete;

        ~computeScope() { current_compute_scope = m_previous_scope; }

        compute_side side() const noexcept { return m_side; }

        static compute_side active_compute_side() noexcept
        {
            if (current_compute_scope != nullptr){return current_compute_scope->m_side;}
            return compute_side::device;
        }

        static bool on_host() noexcept { return active_compute_side() == compute_side::host; }
        static bool on_device() noexcept { return active_compute_side() == compute_side::device; }
    };
}

#endif
