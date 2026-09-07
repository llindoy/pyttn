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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_PERMUTATIONS_TENSOR_TRANSPOSE_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_PERMUTATIONS_TENSOR_TRANSPOSE_HPP_

#include "../expression_base.hpp"

#include <vector>
#include <set>
#include <algorithm>

namespace linalg
{

    namespace expression_templates
    {
        namespace internal
        {
            // shape container for a transpose expression: std::array for static-rank operands,
            // std::vector for dynamic-rank ones
            template <typename tensor_type, bool dynamic = is_dynamic_rank<tensor_type>::value>
            struct transpose_shape_type
            {
                using size_type = typename traits<typename remove_cvref<tensor_type>::type>::size_type;
                using type = std::array<size_type, traits<typename remove_cvref<tensor_type>::type>::rank>;
                static void resize(type &, size_t) {}
            };
            template <typename tensor_type>
            struct transpose_shape_type<tensor_type, true>
            {
                using size_type = typename traits<typename remove_cvref<tensor_type>::type>::size_type;
                using type = std::vector<size_type>;
                static void resize(type &s, size_t d) { s.resize(d); }
            };
        }

        template <typename _tensor_type>
        class tensor_transpose_expression<_tensor_type, typename std::enable_if<is_dense<_tensor_type>::value, void>::type> : public expression_base<tensor_transpose_expression<_tensor_type, void>, false>

        {
        public:
            using base_type = expression_base<tensor_transpose_expression<_tensor_type>, false>;
            using tensor_type = _tensor_type;
            using value_type = typename std::remove_cv<typename traits<tensor_type>::value_type>::type;
            using backend_type = typename traits<tensor_type>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using shape_type = typename internal::transpose_shape_type<tensor_type>::type;

        protected:
            const tensor_type &m_arr;
            std::vector<size_type> m_order;

        public:
            tensor_transpose_expression() = delete;
            template <typename int_type>
            tensor_transpose_expression(const tensor_type &arr, const std::vector<int_type> &order) : base_type(arr.shape()), m_arr(arr)
            {
                ASSERT(order.size() == arr.tensor_rank(), "Insufficient indices for tensor transpose.");
                std::set<int_type> s(order.begin(), order.end());
                ASSERT(s.size() == order.size(), "Failed to compute tensor transpose, repeated index.")
                int_type irank = static_cast<int_type>(arr.tensor_rank());

                m_order.resize(order.size());
                internal::transpose_shape_type<tensor_type>::resize(this->m_shape, arr.tensor_rank());
                for (size_type i = 0; i < m_order.size(); ++i)
                {
                    ASSERT(order[i] < irank, "Failed to compute tensor transpose, index out of bounds.");
                    m_order[i] = order[i];
                    this->m_shape[i] = m_arr.shape(m_order[i]);
                }
            }

            const tensor_type &tensor() const { return m_arr; }
            const std::vector<size_type> &permutation_order() const { return m_order; }

            // function for evaluating the transpose_expression.  This function can only be applied to rank 2 dense tensors
            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value, void>::type applicative(array_type &res) const
            {
                ASSERT(res.buffer() != m_arr.buffer(), "Inplace generic tensor reordering is not supported.");
                CALL_AND_HANDLE(backend_algebra<backend_type>::tensor_transpose(m_arr.buffer(), m_arr.shape(), m_arr.stride(), res.buffer(), res.shape(), res.stride(), m_order), "Failed to compute tensor transpose.");
            }
        };

    } // namespace expression_templates
    template <typename tensor_type>
    struct traits<expression_templates::tensor_transpose_expression<tensor_type>>
    {
        using value_type = typename traits<tensor_type>::value_type;
        using backend_type = typename traits<tensor_type>::backend_type;
        using device_value_type = typename device_type<value_type, backend_type>::type;

        static constexpr size_t rank = traits<tensor_type>::rank;
        using shape_type = typename expression_templates::internal::transpose_shape_type<tensor_type>::type;
        using const_shape_reference = const shape_type &;
    };

} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_PERMUTATIONS_TENSOR_TRANSPOSE_HPP_//
