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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_ELEMENTAL_STORAGE_TRAITS_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_ELEMENTAL_STORAGE_TRAITS_HPP_

#include "../../../linalg_forward_decl.hpp"
#include "../../../linalg_type_traits.hpp"

#include <type_traits>

namespace linalg
{

    namespace expression_templates
    {
        ///////////////////////////////////////////////////////////////////////////////////////////////////
        // Structures for storing the type to be stored for various different types found in expressions
        ///////////////////////////////////////////////////////////////////////////////////////////////////
        // traits for an literal type
        template <typename T, typename backend>
        struct storage_traits<literal_type<T, backend>>
        {
            static_assert(is_number<T>::value, "Failed to initialise storage_traits object.  The literal expects a number type as an input template parameter.");
            using type = literal_type<T, backend>;
            using eval_type = typename device_type<T, backend>::type;

            static inline eval_type data(type a) { return a; }
        };

        // traits for the tensor objects
        template <typename T, size_t D, typename backend>
        struct storage_traits<tensor<T, D, backend>>
        {
            static_assert(is_number<T>::value, "Failed to initialise storage_traits object.  The tensor object expects a number type as an input template parameter.");
            using type = const tensor<T, D, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;

            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        // traits for the dynamic rank tensor objects
        template <typename T, typename backend>
        struct storage_traits<dynTensor<T, backend>>
        {
            static_assert(is_number<T>::value, "Failed to initialise storage_traits object.  The dynamic rank tensor object expects a number type as an input template parameter.");
            using type = const dynTensor<T, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;

            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        template <typename T, size_t D, typename backend>
        struct storage_traits<reinterpreted_tensor<T, D, backend>>
        {
            static_assert(is_number<T>::value, "Failed to initialise storage_traits object.  The reinterpreted tensor object expects a number type as an input template parameter.");
            using type = const reinterpreted_tensor<T, D, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;

            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        template <template <typename, size_t, typename> class arrtype, typename T1, size_t D1, typename backend, typename T, size_t D>
        struct storage_traits<tensor_slice<arrtype<T1, D1, backend>, T, D>>
        {
            static_assert(is_number<T>::value && (std::is_same<T1, T>::value || std::is_same<typename std::add_const<T1>::type, T>::value), "Failed to initialise storage_traits object.  The reinterpreted tensor object expects a number type as an input template parameter.");
            using type = const tensor_slice<arrtype<T1, D1, backend>, T, D> &;
            using eval_type = const typename device_type<T, backend>::type *;

            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        template <typename T, typename backend>
        struct storage_traits<hermitian_matrix<T, backend>>
        {
            static_assert(is_number<T>::value, "Failed to initialise storage_traits object.  The reinterpreted tensor object expects a number type as an input template parameter.");
            using type = const hermitian_matrix<T, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;

            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        template <typename T, typename backend>
        struct storage_traits<upper_hessenberg_matrix<T, backend>>
        {
            static_assert(is_number<T>::value, "Failed to initialise storage_traits object.  The reinterpreted tensor object expects a number type as an input template parameter.");
            using type = const upper_hessenberg_matrix<T, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;

            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        // traits for the different expression objects
        template <typename expr, size_t rank, typename backend>
        struct storage_traits<expression_tree<expr, rank, backend>>
        {
            using type = expression_tree<expr, rank, backend>;
            using eval_type = expr;

            static inline eval_type data(type a) { return a.expression(); }
        };

        // traits for the tensor objects
        template <typename T, typename backend>
        struct storage_traits<csr_matrix<T, backend>>
        {
            using type = const csr_matrix<T, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;
            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        namespace internal
        {
            template <typename T, typename backend>
            struct diagonal_matrix_view_storage_type
            {
                using size_type = typename traits<backend>::size_type;
                T *buffer;
                size_type incx;
                T operator[](size_type i) const;
            };
        } // namespace intenral

        // traits for the tensor objects
        template <typename T, typename backend>
        struct storage_traits<diagonal_matrix<T, backend>>
        {
            using type = const diagonal_matrix<T, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;
            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        // traits for the tensor objects
        template <typename T, typename backend>
        struct storage_traits<symmetric_tridiagonal_matrix<T, backend>>
        {
            using type = const symmetric_tridiagonal_matrix<T, backend> &;
            using eval_type = const typename device_type<T, backend>::type *;
            static inline eval_type data(type a) { return static_cast<eval_type>(a.read()); }
        };

        ///////////////////////////////////////////////////////////////////////////////////////////////////
        //  Binding the leaves of an expression.  Pointers to the elements of the tensors in an expression //
        //  are only taken when the expression is evaluated, on the side the active computeScope selects.  //
        ///////////////////////////////////////////////////////////////////////////////////////////////////
        // whether a leaf of an expression is itself an expression
        template <typename T>
        struct is_expression_tree_store : std::false_type {};

        template <typename expr, size_t rank, typename backend>
        struct is_expression_tree_store<expression_tree<expr, rank, backend>> : std::true_type {};

        // the evaluation data of a leaf when an expression is constructed.  Pointers to tensor elements are left null.
        template <typename vtype, typename store_type>
        inline typename storage_traits<vtype>::eval_type unbound_leaf(const store_type &s)
        {
            using eval_type = typename storage_traits<vtype>::eval_type;
            if constexpr (is_expression_tree_store<vtype>::value){return s.expression();}
            else if constexpr (std::is_pointer<eval_type>::value){return nullptr;}
            else{return storage_traits<vtype>::data(s);}
        }

        // the evaluation data of a leaf on the side the active computeScope selects.  Nested expressions are rebound.
        template <typename vtype, typename store_type>
        inline typename storage_traits<vtype>::eval_type bound_leaf(const store_type &s)
        {
            if constexpr (is_expression_tree_store<vtype>::value){return s.expression().rebound();}
            else{return storage_traits<vtype>::data(s);}
        }

    } // namespace expression_templates
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_ELEMENTAL_STORAGE_TRAITS_HPP_//
