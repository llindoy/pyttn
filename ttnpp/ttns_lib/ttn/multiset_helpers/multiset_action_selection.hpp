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

#ifndef PYTTN_TTNS_LIB_TTN_MULTISET_ACTION_SELECTION_HPP_
#define PYTTN_TTNS_LIB_TTN_MULTISET_ACTION_SELECTION_HPP_

#include <common/exception_handling.hpp>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <vector>

#include "../ttn_nodes/block_layout.hpp"

namespace ttns
{
    // Reserved selection context for multiset actions.  
    //     y = P_out H P_in x
    struct multiset_action_selection
    {
        using size_type = block_layout::size_type;
        using mask_value_type = std::uint8_t;
        using mask_type = std::vector<mask_value_type>;

    private:
        mask_type m_input_active;
        mask_type m_output_active;
        std::vector<size_type> m_active_output_rows;
        bool m_bound = false;
        bool m_all_active = false;

    public:
        void bind_all_active(const block_layout &layout)
        {
            m_input_active.assign(layout.nblocks(), mask_value_type(1));
            m_output_active.assign(layout.nblocks(), mask_value_type(1));
            m_active_output_rows.resize(layout.nblocks());
            for (size_type id = 0; id < layout.nblocks(); ++id)
            {
                m_active_output_rows[id] = id;
            }
            m_bound = true;
            m_all_active = true;
            validate(layout);
        }

        // Copy both masks at bind time.  This makes an action selection safe
        // to use for the complete set_pointer/unset_pointer lifetime even if
        // the caller's temporary mask storage is subsequently modified.
        void bind(const block_layout &layout, const mask_type &input_active, const mask_type &output_active)
        {
            m_input_active = input_active;
            m_output_active = output_active;
            m_bound = true;
            m_active_output_rows.clear();
            m_active_output_rows.reserve(layout.nblocks());
            m_all_active = true;
            for (size_type id = 0; id < layout.nblocks(); ++id)
            {
                if (m_output_active[id] == mask_value_type(1))
                {
                    m_active_output_rows.push_back(id);
                }
                m_all_active = m_all_active && m_input_active[id] == mask_value_type(1) && m_output_active[id] == mask_value_type(1);
            }
            // Rebuild the derived row cache before validation.  Rebinding is
            // allowed to change the selected rows, so validating the old
            // cache here would reject an otherwise valid selection.
            validate(layout);
        }

        void bind_all_input_active_output_subset(const block_layout &layout, const std::vector<size_type> &output_rows)
        {
            mask_type input_active(layout.nblocks(), mask_value_type(1));
            mask_type output_active(layout.nblocks(), mask_value_type(0));
            for (const size_type id : output_rows)
            {
                ASSERT(id < layout.nblocks(), "An active output row is outside the block layout.");
                output_active[id] = mask_value_type(1);
            }
            bind(layout, input_active, output_active);
        }

        // Restrict both input columns and output rows. 
        void bind_active_subset(const block_layout &layout, const std::vector<size_type> &active_rows)
        {
            ASSERT(!active_rows.empty(), "A production multiset active subset must retain at least one active set.");
            mask_type active(layout.nblocks(), mask_value_type(0));
            for (const size_type id : active_rows)
            {
                ASSERT(id < layout.nblocks(), "An active set is outside the block layout.");
                active[id] = mask_value_type(1);
            }
            bind(layout, active, active);
        }

        void clear()
        {
            m_input_active.clear();
            m_output_active.clear();
            m_active_output_rows.clear();
            m_bound = false;
            m_all_active = false;
        }

        void validate(const block_layout &layout) const
        {
            ASSERT(m_bound, "A multiset action selection must be bound before validation.");
            ASSERT(m_input_active.size() == layout.nblocks(), "Input selection mask size does not match the block layout.");
            ASSERT(m_output_active.size() == layout.nblocks(), "Output selection mask size does not match the block layout.");
            for (size_type id = 0; id < layout.nblocks(); ++id)
            {
                ASSERT(m_input_active[id] <= mask_value_type(1), "Input selection masks must contain byte values 0 or 1.");
                ASSERT(m_output_active[id] <= mask_value_type(1), "Output selection masks must contain byte values 0 or 1.");
            }
            ASSERT(std::is_sorted(m_active_output_rows.begin(), m_active_output_rows.end()), "Active output rows must be in ascending global-set order.");
            for (const size_type id : m_active_output_rows)
            {
                ASSERT(id < layout.nblocks() && m_output_active[id] == mask_value_type(1), "Cached active output row is inconsistent with its mask.");
            }
        }

        bool bound() const { return m_bound; }
        bool all_active() const { return m_bound && m_all_active; }
        size_type active_output_count() const { return m_active_output_rows.size(); }
        const std::vector<size_type> &active_output_rows() const { return m_active_output_rows; }
        bool output_active(size_type global_set_id) const { return m_output_active[global_set_id] == mask_value_type(1); }
        bool input_active(size_type global_set_id) const { return m_input_active[global_set_id] == mask_value_type(1); }

        const mask_type &input_active() const { return m_input_active; }
        const mask_type &output_active() const { return m_output_active; }
        mask_value_type input_mask(size_type global_set_id) const { return m_input_active[global_set_id]; }
        mask_value_type output_mask(size_type global_set_id) const { return m_output_active[global_set_id]; }
    };

    // Whether a block pair from set col to set row involves a set the selection updates.  Pairs between two frozen sets are skipped.
    inline bool touches_active(const multiset_action_selection *selection, std::size_t row, std::size_t col)
    {
        return selection == nullptr || selection->output_active(col) || selection->output_active(row);
    }

    // The layout of a vector that holds only the sets a selection updates, one after the other in set order.  The other sets stay
    // in the list as empty blocks.
    inline block_layout active_layout(block_layout layout, const multiset_action_selection &selection)
    {
        layout.total_size = 0;
        for (auto &block : layout.blocks)
        {
            block.offset = layout.total_size;
            if (selection.output_active(block.key)){layout.total_size += block.size;}
            else
            {
                block.size = 0;
                std::fill(block.shape.begin(), block.shape.end(), 0);
                block.logical_shape.clear();
            }
        }
        return layout;
    }

    struct multiset_step_selection
    {
        using size_type = block_layout::size_type;
        static constexpr size_type invalid_index = std::numeric_limits<size_type>::max();

    private:
        multiset_action_selection m_selection;
        size_type m_initial_centre = invalid_index;
        size_type m_expected_final_centre = invalid_index;
        size_type m_selection_id = 0;
        size_type m_estimator_actions_requested = 0;
        size_type m_estimator_actions_executed = 0;
        bool m_current_weight_candidates = false;
        bool m_previous_step_had_frozen_sets = false;
        bool m_bound = false;

    public:
        void bind(const block_layout &layout,
                  const multiset_action_selection &selection,
                  size_type initial_centre,
                  size_type expected_final_centre = invalid_index,
                  size_type selection_id = 0)
        {
            selection.validate(layout);
            m_selection = selection;
            m_initial_centre = initial_centre;
            m_expected_final_centre = expected_final_centre == invalid_index ? initial_centre : expected_final_centre;
            m_selection_id = selection_id;
            // Diagnostics are step-local.  Never carry action counts or
            // candidate flags across a new fixed-mask binding.
            m_estimator_actions_requested = 0;
            m_estimator_actions_executed = 0;
            m_current_weight_candidates = false;
            m_previous_step_had_frozen_sets = false;
            m_bound = true;
        }

        void clear()
        {
            m_selection.clear();
            m_initial_centre = invalid_index;
            m_expected_final_centre = invalid_index;
            m_selection_id = 0;
            m_estimator_actions_requested = 0;
            m_estimator_actions_executed = 0;
            m_current_weight_candidates = false;
            m_previous_step_had_frozen_sets = false;
            m_bound = false;
        }

        void validate_before_step(size_type centre) const
        {
            ASSERT(m_bound, "A multiset step selection must be bound before a sweep step.");
            ASSERT(centre == m_initial_centre, "The multiset sweep started at a different orthogonality centre than selection binding.");
        }

        void validate_after_step(size_type centre) const
        {
            CALL_AND_RETHROW(validate_after_step(centre, m_expected_final_centre));
        }

        void validate_after_step(size_type centre, size_type expected_final_centre) const
        {
            ASSERT(m_bound, "A multiset step selection must be bound before final validation.");
            ASSERT(centre == expected_final_centre, "The multiset sweep did not preserve the required final orthogonality centre.");
        }

        bool bound() const { return m_bound; }
        size_type initial_centre() const { return m_initial_centre; }
        size_type expected_final_centre() const { return m_expected_final_centre; }
        size_type selection_id() const { return m_selection_id; }
        void set_estimator_diagnostics(size_type requested_actions,
                                       size_type executed_actions,
                                       bool current_weight_candidates,
                                       bool previous_step_had_frozen_sets)
        {
            ASSERT(executed_actions <= requested_actions, "Executed estimator actions cannot exceed the requested action count.");
            m_estimator_actions_requested = requested_actions;
            m_estimator_actions_executed = executed_actions;
            m_current_weight_candidates = current_weight_candidates;
            m_previous_step_had_frozen_sets = previous_step_had_frozen_sets;
        }
        size_type estimator_actions_requested() const { return m_estimator_actions_requested; }
        size_type estimator_actions_executed() const { return m_estimator_actions_executed; }
        bool current_weight_candidates() const { return m_current_weight_candidates; }
        bool previous_step_had_frozen_sets() const { return m_previous_step_had_frozen_sets; }
        bool should_run_estimator_actions() const { return m_current_weight_candidates || m_previous_step_had_frozen_sets; }
        const multiset_action_selection &selection() const { return m_selection; }
    };
}

#endif // PYTTN_TTNS_LIB_TTN_MULTISET_ACTION_SELECTION_HPP_
