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

#include <linalg/linalg.cuh>
#include <linalg/linalg.hpp>

#include "../../../../ttns/ttn/ttnAlgebra/ttnExpression.tpp"
#include "../../../../pyttn_typedef.hpp"

void initialise_eval_mode_enum(py::module &m)
{
    initialise_ttn_expression_enum(m);
}

void initialise_ttn_expression(py::module &m)
{
    initialise_ttn_expression_types<pyttn_real_type, linalg::blas_backend>(m);
}

void initialise_ttn_expression_cuda(py::module &m)
{
    initialise_ttn_expression_types<pyttn_real_type, linalg::cuda_backend>(m);
}
