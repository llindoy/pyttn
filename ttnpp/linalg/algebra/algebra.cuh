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

#ifndef PYTTN_LINALG_ALGEBRA_ALGEBRA_CUH_
#define PYTTN_LINALG_ALGEBRA_ALGEBRA_CUH_

// include all the files required to implement the various expression template based operations supported by the code.
#include "../linalg_forward_decl.hpp"
#include "expressions/elemental/cuda/expression.cuh"
#include "expressions/expression_base.hpp"

#include "expressions/permutations/transpose_expression.hpp"
#include "expressions/permutations/tensor_transpose.hpp"

#include "expressions/contractions/dense_matrix_vector_multiplication.hpp"
#include "expressions/contractions/csr_matrix_vector_multiplication.hpp"
#include "expressions/contractions/diagonal_matrix_vector_multiplication.hpp"

#include "expressions/contractions/dense_dense_matrix_multiplication.hpp"
#include "expressions/contractions/csr_matrix_dense_matrix_multiplication.hpp"
#include "expressions/contractions/diagonal_matrix_dense_matrix_multiplication.hpp"

#include "expressions/contractions/contraction_1_mt.hpp"
#ifdef PYTTN_BUILD_EXTRA_LINALG
#include "expressions/permutations/tensor_permutation.hpp"
#include "expressions/contractions/contraction_332.hpp"
#endif

#include "overloads/expression_type_aliases.hpp"
#include "overloads/tensor_addition.hpp"
#include "overloads/hadamard.hpp"
#include "overloads/complex.hpp"
#include "overloads/exponential.hpp"
#include "overloads/real_imag.hpp"
#include "overloads/scalar_multiplication.hpp"
#include "overloads/conjugation.hpp"
#include "overloads/transposition.hpp"

#include "overloads/matrix_vector_product.hpp"
#include "overloads/matrix_matrix_product.hpp"
#include "overloads/tensor_contractions.hpp"
#include "overloads/dot_product.hpp"
#include "overloads/trace.hpp"
#include "expressions/contractions/tensor_dot.hpp"

#endif // PYTTN_LINALG_ALGEBRA_ALGEBRA_CUH_//
