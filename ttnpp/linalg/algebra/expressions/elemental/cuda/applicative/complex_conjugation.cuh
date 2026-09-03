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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_ELEMENTAL_APPLICATIVE_COMPLEX_CONJUGATION_CUH_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_ELEMENTAL_APPLICATIVE_COMPLEX_CONJUGATION_CUH_

#include "../../../../../linalg_forward_decl.hpp"
#include "../../../../../backends/cuda/cuda_backend.hpp"
#include "../../../../../backends/cuda/cuda_backend.cuh"

namespace linalg
{
    namespace expression_templates
    {
    /*
     * The apply() overloads below are __host__ __device__ rather than
     * __device__ only: the same expression tree is evaluated on the host when
     * the residency registry places its operands there (see
     * backend_algebra<cuda_backend>::evaluate_expression_tree), and that
     * evaluation reads the tree through these same operators over the
     * allocations' host mirrors.
     */

        template <>
        class conjugation_op<cuda_backend>
        {
        public:
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            template <typename T>
            static inline __host__ __device__ T apply(const T *a, size_type i) { return cuda_conj<T>::eval(a[i]); }

            template <typename T>
            static inline __host__ __device__ typename T::value_type apply(const T &a, size_type i) { return cuda_conj<T>::eval(a[i]); }
        };
    } // namespace expression_templates
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_ELEMENTAL_APPLICATIVE_COMPLEX_CONJUGATION_CUH_
