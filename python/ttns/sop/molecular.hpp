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

#ifndef PYTHON_BINDING_MOLECULAR_HPP
#define PYTHON_BINDING_MOLECULAR_HPP

#include "../../utils.hpp"

#include <ttns_lib/sop/molecular/molecular.hpp>
#include <ttns_lib/ttn/ttn.hpp>
#include <ttns_lib/ttn/ttnAlgebra/tree_cross_interpolation.hpp>

#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// Bound once, on the top level ttnpp.molecular submodule; real/blas-only, no cuda variant (the
// tree cross interpolation engine it drives is itself blas-only).
void initialise_molecular(py::module &m);

#endif // PYTHON_BINDING_MOLECULAR_HPP
