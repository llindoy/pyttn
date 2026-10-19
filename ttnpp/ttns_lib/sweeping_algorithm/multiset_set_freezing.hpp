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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_MULTISET_SET_FREEZING_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_MULTISET_SET_FREEZING_HPP_

#include <common/exception_handling.hpp>
#include <common/force_inline.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>

#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include "../ttn/ttn.hpp"
#include "../ttn/ms_ttn.hpp"

//Code for handling freezing of sets in multiset algorithms
namespace ttns
{
    template <typename real_type>
    struct multiset_set_freezing_policy
    {
        bool enabled = false;
        real_type weight_relative_tolerance = real_type(0);
        real_type weight_absolute_tolerance = real_type(0);
        real_type predicted_relative_tolerance = real_type(0);
        real_type predicted_absolute_tolerance = real_type(0);
        real_type safety_factor = real_type(1);

        std::size_t estimator_actions = 1;
        // above estimator_actions the lookahead is adaptive: it adds terms, up to this many, until the newest one puts less than
        // the predicted tolerance into every set that is a candidate for freezing.  Not archived: a loaded engine has the fixed order
        std::size_t estimator_max_actions = 0;
        bool require_one_active_set = true;
        std::size_t buffer_distance = 1;

        std::size_t largest_order() const { return std::max(estimator_actions, estimator_max_actions); }

        void validate() const
        {
            ASSERT(weight_relative_tolerance >= real_type(0), "The multiset freezing weight relative tolerance must be nonnegative.");
            ASSERT(weight_absolute_tolerance >= real_type(0), "The multiset freezing weight absolute tolerance must be nonnegative.");
            ASSERT(predicted_relative_tolerance >= real_type(0), "The multiset freezing predicted relative tolerance must be nonnegative.");
            ASSERT(predicted_absolute_tolerance >= real_type(0), "The multiset freezing predicted absolute tolerance must be nonnegative.");
            ASSERT(safety_factor >= real_type(1), "The multiset freezing safety factor must be at least one.");
            ASSERT(!enabled || estimator_actions >= 1, "Multiset set freezing requires at least one Krylov lookahead action (estimator_actions >= 1); weight-only freezing is not supported.");
        }
    };

    template <typename real_type>
    struct multiset_set_freezing_diagnostics
    {
        using size_type = std::size_t;
        multiset_action_selection::mask_type frozen_mask;
        std::vector<real_type> weights;
        std::vector<real_type> predicted_weights;
        std::vector<real_type> accumulated_neglected;
        size_type requested_estimator_actions = 0;
        size_type executed_estimator_actions = 0;
        bool fast_path_used = false;
        size_type number_frozen = 0;
        size_type selection_id = 0;

        void clear()
        {
            frozen_mask.clear();
            weights.clear();
            predicted_weights.clear();
            accumulated_neglected.clear();
            requested_estimator_actions = 0;
            executed_estimator_actions = 0;
            fast_path_used = false;
            number_frozen = 0;
            selection_id = 0;
        }
    };


    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class set_freezing_state
    {
    public:
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;
        using ttn_type = ttn_class<T, backend>;

    protected:
        multiset_set_freezing_policy<real_type> m_set_freezing_policy;
        multiset_set_freezing_diagnostics<real_type> m_set_freezing_diagnostics;
        multiset_step_selection m_set_step_selection;
        multiset_action_selection m_set_bond_selection;
        bool m_set_freezing_active = false;
        size_type m_set_selection_id = 0;
        bool m_previous_step_had_frozen_sets = false;
        std::vector<real_type> m_accumulated_neglected;
        multiset_action_selection::mask_type m_previous_frozen_mask;
        multiset_action_selection::mask_type m_revived_this_step;
        std::vector<std::vector<std::size_t>> m_set_adjacency;
        // the sets the next step updates when they are chosen by hand: consumed by that step, and not archived
        multiset_action_selection::mask_type m_requested_active;

    public:
        // Restrict the next step to updating the sets flagged in active, through the bookkeeping of the set freezing: the others are
        // frozen for that step whether or not freeze_sets is enabled.
        void select_sets_for_next_step(multiset_action_selection::mask_type active) { m_requested_active = std::move(active); }

        bool freeze_sets_enabled() const { return m_set_freezing_policy.enabled; }
        bool set_freezing_was_active() const { return m_set_freezing_active; }
        void record_previous_step_frozen_state(bool completed_with_frozen_sets) { m_previous_step_had_frozen_sets = completed_with_frozen_sets; }

        multiset_set_freezing_policy<real_type> &set_freezing_policy() { return m_set_freezing_policy; }
        const multiset_set_freezing_policy<real_type> &set_freezing_policy() const { return m_set_freezing_policy; }
        const multiset_set_freezing_diagnostics<real_type> &set_freezing_diagnostics() const { return m_set_freezing_diagnostics; }

        bool &freeze_sets() { return m_set_freezing_policy.enabled; }
        const bool &freeze_sets() const { return m_set_freezing_policy.enabled; }
        real_type &freeze_weight_relative_tolerance() { return m_set_freezing_policy.weight_relative_tolerance; }
        const real_type &freeze_weight_relative_tolerance() const { return m_set_freezing_policy.weight_relative_tolerance; }
        real_type &freeze_weight_absolute_tolerance() { return m_set_freezing_policy.weight_absolute_tolerance; }
        const real_type &freeze_weight_absolute_tolerance() const { return m_set_freezing_policy.weight_absolute_tolerance; }
        real_type &freeze_predicted_relative_tolerance() { return m_set_freezing_policy.predicted_relative_tolerance; }
        const real_type &freeze_predicted_relative_tolerance() const { return m_set_freezing_policy.predicted_relative_tolerance; }
        real_type &freeze_predicted_absolute_tolerance() { return m_set_freezing_policy.predicted_absolute_tolerance; }
        const real_type &freeze_predicted_absolute_tolerance() const { return m_set_freezing_policy.predicted_absolute_tolerance; }
        real_type &freeze_safety_factor() { return m_set_freezing_policy.safety_factor; }
        const real_type &freeze_safety_factor() const { return m_set_freezing_policy.safety_factor; }
        size_type &freeze_estimator_actions() { return m_set_freezing_policy.estimator_actions; }
        const size_type &freeze_estimator_actions() const { return m_set_freezing_policy.estimator_actions; }
        std::size_t &freeze_estimator_max_actions() { return m_set_freezing_policy.estimator_max_actions; }
        const std::size_t &freeze_estimator_max_actions() const { return m_set_freezing_policy.estimator_max_actions; }
        std::size_t &freeze_buffer_distance() { return m_set_freezing_policy.buffer_distance; }
        const std::size_t &freeze_buffer_distance() const { return m_set_freezing_policy.buffer_distance; }
        void set_freezing_adjacency(std::vector<std::vector<std::size_t>> adjacency) { m_set_adjacency = std::move(adjacency); }
        const std::vector<std::vector<std::size_t>> &set_freezing_adjacency() const { return m_set_adjacency; }
        const std::vector<std::uint8_t> &frozen_set_mask() const { return m_set_freezing_diagnostics.frozen_mask; }
        const std::vector<real_type> &current_set_weights() const { return m_set_freezing_diagnostics.weights; }
        const std::vector<real_type> &predicted_set_weights() const { return m_set_freezing_diagnostics.predicted_weights; }
        const std::vector<real_type> &accumulated_neglected_weights() const { return m_set_freezing_diagnostics.accumulated_neglected; }
        const multiset_action_selection::mask_type &revived_set_mask() const { return m_revived_this_step; }
        const multiset_action_selection &set_bond_selection() const { return m_set_bond_selection; }
        size_type requested_estimator_actions() const { return m_set_freezing_diagnostics.requested_estimator_actions; }
        size_type executed_estimator_actions() const { return m_set_freezing_diagnostics.executed_estimator_actions; }
        bool freeze_fast_path_used() const { return m_set_freezing_diagnostics.fast_path_used; }
        size_type number_frozen_sets() const { return m_set_freezing_diagnostics.number_frozen; }
        size_type freeze_selection_id() const { return m_set_freezing_diagnostics.selection_id; }

#ifdef CEREAL_LIBRARY_FOUND
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("freeze_sets", m_set_freezing_policy.enabled), cereal::make_nvp("freeze_weight_relative_tolerance", m_set_freezing_policy.weight_relative_tolerance), cereal::make_nvp("freeze_weight_absolute_tolerance", m_set_freezing_policy.weight_absolute_tolerance), cereal::make_nvp("freeze_predicted_relative_tolerance", m_set_freezing_policy.predicted_relative_tolerance), cereal::make_nvp("freeze_predicted_absolute_tolerance", m_set_freezing_policy.predicted_absolute_tolerance), cereal::make_nvp("freeze_safety_factor", m_set_freezing_policy.safety_factor), cereal::make_nvp("freeze_estimator_actions", m_set_freezing_policy.estimator_actions), cereal::make_nvp("freeze_buffer_distance", m_set_freezing_policy.buffer_distance)), "Failed to serialise set-freezing policy.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("freeze_sets", m_set_freezing_policy.enabled), cereal::make_nvp("freeze_weight_relative_tolerance", m_set_freezing_policy.weight_relative_tolerance), cereal::make_nvp("freeze_weight_absolute_tolerance", m_set_freezing_policy.weight_absolute_tolerance), cereal::make_nvp("freeze_predicted_relative_tolerance", m_set_freezing_policy.predicted_relative_tolerance), cereal::make_nvp("freeze_predicted_absolute_tolerance", m_set_freezing_policy.predicted_absolute_tolerance), cereal::make_nvp("freeze_safety_factor", m_set_freezing_policy.safety_factor), cereal::make_nvp("freeze_estimator_actions", m_set_freezing_policy.estimator_actions), cereal::make_nvp("freeze_buffer_distance", m_set_freezing_policy.buffer_distance)), "Failed to deserialise set-freezing policy.");
            m_set_freezing_policy.validate();
        }
#endif
    };

    //trivial set_freezing mix in
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class no_set_freezing : public set_freezing_state<T, backend, ttn_class>
    {
    public:
        using base_type = set_freezing_state<T, backend, ttn_class>;
        using real_type = typename base_type::real_type;
        using size_type = typename base_type::size_type;
        using ttn_type = typename base_type::ttn_type;

        template <typename TrustedAt, typename RecordTrusted>
        void canonicalise_set_freezing_centre(ttn_type &, TrustedAt &&, RecordTrusted &&) {}

        template <typename Estimator>
        void prepare_set_freezing(ttn_type &, bool, Estimator &&)
        {
            this->m_set_freezing_active = false;
            this->m_set_step_selection.clear();
            this->m_set_freezing_diagnostics.clear();
        }

        void clear_set_freezing(ttn_type &)
        {
            this->m_set_step_selection.clear();
            this->m_set_freezing_active = false;
        }

        // the set selection a bond update is restricted to: none
        static PYTTN_FORCE_INLINE constexpr std::nullptr_t bond_selection(const ttn_type &) { return nullptr; }
    };

    // Active multiset set-freezing mixin, selected by sweeping_algorithm whenever ttn_class == ms_ttn.
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class set_freezing : public set_freezing_state<T, backend, ttn_class>
    {
    public:
        using base_type = set_freezing_state<T, backend, ttn_class>;
        using real_type = typename base_type::real_type;
        using size_type = typename base_type::size_type;
        using ttn_type = typename base_type::ttn_type;
        static_assert(std::is_same<ttn_type, ms_ttn<T, backend>>::value, "set_freezing may only be used with ttn_class = ms_ttn.");

        // the set selection a bond update is restricted to: the one bound for the bonds of this step, else that of the state
        PYTTN_FORCE_INLINE const multiset_action_selection *bond_selection(const ttn_type &A) const
        {
            return this->set_bond_selection().bound() ? &this->set_bond_selection() : A.active_selection();
        }

    private:
        std::vector<real_type> centre_set_weights(const ttn_type &A) const
        {
            // this runs outside any node update scope, so the weights of the
            // orthogonality centre are evaluated on the side that node is placed on
            linalg::side_scope<backend> _side(A[A.orthogonality_centre()].compute_side());
            const auto &centre = A[A.orthogonality_centre()]();
            std::vector<real_type> weights(centre.size(), real_type(0));
            for (size_type alpha = 0; alpha < centre.size(); ++alpha)
            {
                const auto values = centre[alpha].as_rank_1();
                weights[alpha] = std::real(linalg::dot_product(linalg::conj(values), values));
            }
            return weights;
        }

    public:
        template <typename TrustedAt, typename RecordTrusted>
        void canonicalise_set_freezing_centre(ttn_type &A, TrustedAt &&trusted_canonical_at, RecordTrusted &&record_trusted_canonical)
        {
            if (!this->m_set_freezing_policy.enabled) return;

            if (trusted_canonical_at(A)) return;
            const size_type expected = A.has_orthogonality_centre() ? A.orthogonality_centre() : 0;
            A.orthogonalise(true);
            if (A.orthogonality_centre() != expected)
            {
                A.set_orthogonality_centre(expected);
            }
            record_trusted_canonical(A);
        }

        template <typename Estimator>
        void prepare_set_freezing(ttn_type &A, bool trusted_canonical, Estimator &&estimate)
        {
            this->m_set_freezing_active = false;
            this->m_set_step_selection.clear();
            this->m_set_freezing_diagnostics.clear();
            multiset_action_selection::mask_type requested;
            std::swap(requested, this->m_requested_active);
            const bool by_hand = !requested.empty();
            if (!this->m_set_freezing_policy.enabled && !by_hand)
            {
                // do not carry stale budgets into a later re-enabling of freezing
                this->m_accumulated_neglected.clear();
                this->m_previous_frozen_mask.clear();
                this->m_revived_this_step.clear();
                this->m_set_bond_selection.clear();
                return;
            }
            if (this->m_set_freezing_policy.enabled){this->m_set_freezing_policy.validate();}
            ASSERT(A.has_orthogonality_centre(), "Set freezing requires a common orthogonality centre.");

            const auto weights = trusted_canonical ? centre_set_weights(A) : A.set_weights();
            const auto layout = A[A.orthogonality_centre()]().layout();
            const bool finite_weights = !weights.empty() && std::all_of(weights.begin(), weights.end(), [](real_type w) { return std::isfinite(w) && w >= real_type(0); });
            const real_type total_weight = std::accumulate(weights.begin(), weights.end(), real_type(0));
            ASSERT(!by_hand || requested.size() == weights.size(), "A selection of the sets to update needs one flag per set.");
            if (!by_hand && (!finite_weights || !std::isfinite(total_weight) || total_weight <= real_type(0)))
            {
                multiset_action_selection all_active;
                all_active.bind_all_active(layout);
                this->m_set_bond_selection.bind_all_active(layout);
                this->m_set_step_selection.bind(layout, all_active, A.orthogonality_centre(), A.orthogonality_centre(), ++this->m_set_selection_id);
                this->m_set_step_selection.set_estimator_diagnostics(this->m_set_freezing_policy.largest_order(), 0, false, this->m_previous_step_had_frozen_sets);
                this->m_set_freezing_diagnostics.weights = weights;
                this->m_set_freezing_diagnostics.predicted_weights = weights;
                this->m_set_freezing_diagnostics.fast_path_used = false;
                this->m_set_freezing_diagnostics.selection_id = this->m_set_selection_id;
                // everything runs active this step, so budgets reset; anything frozen last step counts as revived now
                this->m_revived_this_step = this->m_previous_frozen_mask;
                this->m_revived_this_step.resize(weights.size(), 0);
                this->m_accumulated_neglected.assign(weights.size(), real_type(0));
                this->m_previous_frozen_mask.assign(weights.size(), 0);
                A.begin_execution_selection(layout, all_active, this->m_set_selection_id);
                return;
            }
            multiset_action_selection::mask_type active(weights.size(), 1);
            bool low = false;
            std::vector<real_type> predicted = weights;
            size_type executed = 0;
            bool estimator_ok = false;
            bool fast_path = false;
            if (this->m_accumulated_neglected.size() != weights.size())
            {
                this->m_accumulated_neglected.assign(weights.size(), real_type(0));
                this->m_previous_frozen_mask.assign(weights.size(), 0);
            }
            // sets chosen by hand are taken as they are: the policy neither estimates nor overrides them
            if (by_hand){for (size_type id = 0; id < active.size(); ++id){active[id] = requested[id] ? 1 : 0;}}
            else
            {
                const real_type scale = total_weight;
                const real_type threshold = this->m_set_freezing_policy.weight_absolute_tolerance + this->m_set_freezing_policy.weight_relative_tolerance * scale;
                low = std::any_of(weights.begin(), weights.end(), [threshold](real_type w) { return w <= threshold; });
                fast_path = !low && !this->m_previous_step_had_frozen_sets;
                if (!fast_path)
                {
                    // the sets the adaptive lookahead is converged on: those whose weight alone would let them be frozen
                    multiset_action_selection::mask_type candidates(weights.size(), 0);
                    for (size_type id = 0; id < weights.size(); ++id){candidates[id] = weights[id] <= threshold ? 1 : 0;}
                    const real_type term_tolerance = this->m_set_freezing_policy.predicted_absolute_tolerance + this->m_set_freezing_policy.predicted_relative_tolerance * total_weight;
                    executed = estimate(this->m_set_freezing_policy.estimator_actions, predicted, this->m_set_freezing_policy.estimator_max_actions, candidates, term_tolerance);
                    estimator_ok = executed >= this->m_set_freezing_policy.estimator_actions && predicted.size() == weights.size();
                }

                if (!fast_path && estimator_ok)
                {
                    const real_type predicted_threshold = this->m_set_freezing_policy.predicted_absolute_tolerance + this->m_set_freezing_policy.predicted_relative_tolerance * total_weight;
                    for (size_type id = 0; id < weights.size(); ++id)
                    {
                        if (weights[id] <= threshold)
                        {
                            const real_type step_flux = std::abs(predicted[id] - weights[id]);
                            const real_type projected = this->m_accumulated_neglected[id] + step_flux;
                            active[id] = (this->m_set_freezing_policy.safety_factor * projected > predicted_threshold) ? 1 : 0;
                        }
                    }
                }

                if (this->m_set_freezing_policy.buffer_distance > 0 && this->m_set_adjacency.size() == weights.size())
                {
                    multiset_action_selection::mask_type reached(weights.size(), 0);
                    std::vector<size_type> frontier;
                    for (size_type id = 0; id < weights.size(); ++id)
                    {
                        if (weights[id] > threshold)
                        {
                            reached[id] = 1;
                            frontier.push_back(id);
                        }
                    }
                    for (size_type depth = 0; depth < this->m_set_freezing_policy.buffer_distance && !frontier.empty(); ++depth)
                    {
                        std::vector<size_type> next;
                        for (size_type i : frontier)
                        {
                            for (size_type j : this->m_set_adjacency[i])
                            {
                                if (!reached[j])
                                {
                                    reached[j] = 1;
                                    active[j] = 1;
                                    next.push_back(j);
                                }
                            }
                        }
                        frontier = std::move(next);
                    }
                }
                if (this->m_set_freezing_policy.require_one_active_set && std::none_of(active.begin(), active.end(), [](std::uint8_t v) { return v != 0; }))
                {
                    const auto keep = static_cast<size_type>(std::distance(weights.begin(), std::max_element(weights.begin(), weights.end())));
                    active[keep] = 1;
                }
                if (fast_path || !estimator_ok || !low)
                {
                    std::fill(active.begin(), active.end(), 1);
                }
            }

            this->m_revived_this_step.assign(weights.size(), 0);
            for (size_type id = 0; id < weights.size(); ++id)
            {
                if (active[id])
                {
                    this->m_revived_this_step[id] = this->m_previous_frozen_mask[id];
                    this->m_accumulated_neglected[id] = real_type(0);
                }
                else if (estimator_ok)
                {
                    this->m_accumulated_neglected[id] += std::abs(predicted[id] - weights[id]);
                }
                this->m_previous_frozen_mask[id] = active[id] ? 0 : 1;
            }
            multiset_action_selection selected;
            std::vector<size_type> active_ids;
            for (size_type id = 0; id < active.size(); ++id) if (active[id]) active_ids.push_back(id);

            selected.bind_all_input_active_output_subset(layout, active_ids);
            this->m_set_bond_selection.bind_active_subset(layout, active_ids);
            this->m_set_step_selection.bind(layout, selected, A.orthogonality_centre(), A.orthogonality_centre(), ++this->m_set_selection_id);
            this->m_set_step_selection.validate_before_step(A.orthogonality_centre());
            this->m_set_step_selection.set_estimator_diagnostics(this->m_set_freezing_policy.largest_order(), executed, low, this->m_previous_step_had_frozen_sets);
            this->m_set_freezing_diagnostics.weights = weights;
            this->m_set_freezing_diagnostics.predicted_weights = predicted;
            this->m_set_freezing_diagnostics.accumulated_neglected = this->m_accumulated_neglected;
            this->m_set_freezing_diagnostics.frozen_mask.resize(active.size(), 0);
            for (size_type id = 0; id < active.size(); ++id) this->m_set_freezing_diagnostics.frozen_mask[id] = active[id] ? 0 : 1;
            this->m_set_freezing_diagnostics.requested_estimator_actions = this->m_set_freezing_policy.largest_order();
            this->m_set_freezing_diagnostics.executed_estimator_actions = executed;
            this->m_set_freezing_diagnostics.fast_path_used = fast_path;
            this->m_set_freezing_diagnostics.selection_id = this->m_set_selection_id;
            this->m_set_freezing_diagnostics.number_frozen = active.size() - active_ids.size();
            this->m_set_freezing_active = this->m_set_freezing_diagnostics.number_frozen != 0;
            A.begin_execution_selection(layout, selected, this->m_set_selection_id);
        }

        void clear_set_freezing(ttn_type &A)
        {
            A.clear_execution_context();
            this->m_set_step_selection.clear();
            this->m_set_bond_selection.clear();
            this->m_set_freezing_active = false;
        }
    };
}

#endif
