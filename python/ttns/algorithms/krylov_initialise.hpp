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

#ifndef PYTHON_BINDING_KRYLOV_INITIALISE_HPP
#define PYTHON_BINDING_KRYLOV_INITIALISE_HPP

#include "../../utils.hpp"

#include <ttns_lib/ttn/ttn.hpp>
#include <ttns_lib/ttn/ms_ttn.hpp>
#include <ttns_lib/ttn/ttnAlgebra/krylov_initialise.hpp>

#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/cast.h>
#include <pybind11/stl_bind.h>
#include <pybind11/pytypes.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>

namespace py = pybind11;

// The krylov_initialise overloads for one kind of state (ttns::ttn or ttns::ms_ttn) on one backend, explicitly instantiated
// for each combination in its own translation unit.
template <template <typename, typename> class ttn_class, typename backend>
void initialise_krylov_initialise(py::module &m);

#endif
