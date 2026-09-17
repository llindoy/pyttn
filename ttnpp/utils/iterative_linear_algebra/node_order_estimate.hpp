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

#ifndef PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_NODE_ORDER_ESTIMATE_HPP_
#define PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_NODE_ORDER_ESTIMATE_HPP_

#include <cmath>
#include <cstddef>
#include <vector>

namespace utils
{
    class node_order_estimate
    {
    public:
        explicit node_order_estimate(double recency_weight = 0.3, std::size_t guess_margin = 0) : m_recency_weight(recency_weight), m_guess_margin(guess_margin) {}

        void resize(std::size_t nnodes)
        {
            m_avg.assign(nnodes, 0.0);
            m_has_estimate.assign(nnodes, false);
        }

        std::size_t size() const { return m_avg.size(); }

        template <typename size_type>
        size_type guess(std::size_t node_id, size_type fall_back) const
        {
            if (node_id >= m_has_estimate.size() || !m_has_estimate[node_id]){return fall_back;}
            double rounded = std::round(m_avg[node_id]) - static_cast<double>(m_guess_margin);
            if (rounded < static_cast<double>(fall_back)){return fall_back;}
            return static_cast<size_type>(rounded);
        }

        template <typename size_type>
        void observe(std::size_t node_id, size_type order_used)
        {
            if (node_id >= m_avg.size()){return;}
            double observed = static_cast<double>(order_used);
            if (!m_has_estimate[node_id])
            {
                m_avg[node_id] = observed;
                m_has_estimate[node_id] = true;
            }
            else{m_avg[node_id] = m_recency_weight * observed + (1.0 - m_recency_weight) * m_avg[node_id];}
        }

        template <typename size_type>
        void observe_guessed(std::size_t node_id, size_type guess, size_type order_used)
        {
            if (order_used > guess || guess <= 2){observe(node_id, order_used);}
            else{observe(node_id, guess - 1);}
        }

        std::size_t guess_margin() const { return m_guess_margin; }
        std::size_t &guess_margin() { return m_guess_margin; }

        double recency_weight() const { return m_recency_weight; }
        double &recency_weight() { return m_recency_weight; }

        void reset()
        {
            m_avg.assign(m_avg.size(), 0.0);
            m_has_estimate.assign(m_has_estimate.size(), false);
        }

    protected:
        std::vector<double> m_avg;
        std::vector<bool> m_has_estimate;
        double m_recency_weight;
        std::size_t m_guess_margin;
    };
} // namespace utils

#endif // PYTTN_UTILS_ITERATIVE_LINEAR_ALGEBRA_NODE_ORDER_ESTIMATE_HPP_
