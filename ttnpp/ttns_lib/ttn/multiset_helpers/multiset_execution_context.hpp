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

#ifndef PYTTN_TTNS_LIB_TTN_MULTISET_EXECUTION_CONTEXT_HPP_
#define PYTTN_TTNS_LIB_TTN_MULTISET_EXECUTION_CONTEXT_HPP_

#include <memory>
#include "multiset_action_selection.hpp"

namespace ttns
{
    struct multiset_execution_context
    {
        using size_type = multiset_flat_layout::size_type;
        multiset_action_selection selection;
        size_type generation = 0;
        size_type centre = multiset_step_selection::invalid_index;
        size_type current_generation = 0;
        size_type current_centre = multiset_step_selection::invalid_index;
        size_type step_id = 0;
        bool active = false;

        void begin(const multiset_flat_layout &layout, const multiset_action_selection &s,
                   size_type state_generation, size_type state_centre, size_type id)
        {
            s.validate(layout);
            selection = s;
            generation = state_generation;
            centre = state_centre;
            current_generation = state_generation;
            current_centre = state_centre;
            step_id = id;
            active = true;
        }

        void clear() noexcept
        {
            selection.clear();
            generation = 0;
            centre = multiset_step_selection::invalid_index;
            current_generation = 0;
            current_centre = multiset_step_selection::invalid_index;
            step_id = 0;
            active = false;
        }

        bool valid(size_type state_generation, size_type state_centre) const
        {
            (void)state_centre;
            return active && generation == current_generation && current_generation == state_generation;
        }

        void set_current_position(size_type state_generation, size_type state_centre)
        {
            current_generation = state_generation;
            current_centre = state_centre;
        }

        void invalidate() noexcept { active = false; }

        class scope
        {
            std::shared_ptr<multiset_execution_context> m_context;
        public:
            explicit scope(std::shared_ptr<multiset_execution_context> context) : m_context(std::move(context)) {}
            scope(const scope&) = delete;
            scope& operator=(const scope&) = delete;
            scope(scope&&) = default;
            scope& operator=(scope&&) = default;
            ~scope() { if (m_context) m_context->clear(); }
            void release() noexcept { m_context.reset(); }
        };
    };
}

#endif
