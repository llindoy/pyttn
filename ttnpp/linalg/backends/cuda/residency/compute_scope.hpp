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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_COMPUTE_SCOPE_HPP_
#define PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_COMPUTE_SCOPE_HPP

#include <cstddef>
#include <cstdint>

namespace linalg
{
    namespace residency
    {
        enum class compute_side : std::uint8_t
        {
            host = 0,
            device = 1
        };

        //a simple thread local scoped class to manage active compute side for heterogeneous buffer operations
        class computeScope
        {
        private:
            compute_side m_side = compute_side::device;
            computeScope * m_previous_scope = nullptr;
            inline static thread_local computeScope* current_compute_scope = nullptr;

        public:
            //set the current scope to the given compute side, and store the previous scope so that it can be restored when this scope is destroyed
            computeScope(compute_side side = compute_side::device) : m_side(side)
            {
                m_previous_scope = current_compute_scope;
                current_compute_scope = this;
            }

            //restore the previous scope when this scope is destroyed
            ~computeScope(){current_compute_scope = m_previous_scope;}

            //access the previous scope and default to device if the user has not scoped the section.
            static compute_side active_compute_side()
            {
                if(current_compute_scope != nullptr){return current_compute_scope->m_side;}
                else{return compute_side::device;}
            }
        };
    }
}

#endif