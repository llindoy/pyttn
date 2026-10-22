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

#ifndef PYTTN_LINALG_ALGEBRA_INDEXED_INDEXED_HPP_
#define PYTTN_LINALG_ALGEBRA_INDEXED_INDEXED_HPP_

// Indexed algebra: sums over instances of tensor expressions, written as the maths and evaluated by the backend.
//
//     index_set r{nterms};
//     auto O1 = family(r, op1);  auto c = coefficients(r, hcoeff);
//     evaluate(ctx, into(t1) = sum(r, c[r] * O1[r] * as_vector(tensordot(O2[r], V, axes(0, 2), axes(0, 2)))));

#include "nodes.hpp"
#include "context.hpp"

#endif // PYTTN_LINALG_ALGEBRA_INDEXED_INDEXED_HPP_
