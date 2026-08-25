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

#ifndef PYTHON_BINDING_TTN_EXPRESSION_HPP
#define PYTHON_BINDING_TTN_EXPRESSION_HPP

#include <ttns_lib/ttn/ttn.hpp>
#include <ttns_lib/operators/sop_operator.hpp>
#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ttnExpression.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ms_sop_ttn_contraction.hpp>
#include <ttns_lib/ttn/ttnAlgebra/msttnExpression.hpp>
#include "../../../utils.hpp"

#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/cast.h>
#include <pybind11/stl_bind.h>
#include <pybind11/pytypes.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

// The eval_mode enum is registered on its own, and before the ttn bindings: ttn's
// apply_operator takes an eval_mode default argument, and pybind11 cannot convert a default
// argument whose type is not yet registered.
void initialise_eval_mode_enum(py::module &m);
void initialise_ttn_expression(py::module &m);

#ifdef PYTTN_BUILD_CUDA
void initialise_ttn_expression_cuda(py::module &m);
#endif

#endif // PYTHON_BINDING_TTN_EXPRESSION_HPP
