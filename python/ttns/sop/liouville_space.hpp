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

#ifndef PYTHON_BINDING_LIOUVILLE_SPACE_SUPEROPERATORS_HPP
#define PYTHON_BINDING_LIOUVILLE_SPACE_SUPEROPERATORS_HPP

#include "../../utils.hpp"

#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/SOP.hpp>
#include <ttns_lib/sop/liouville_space.hpp>
#include <ttns_lib/sop/operator_dictionaries/default_operator_dictionaries.hpp>

#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/cast.h>
#include <pybind11/stl_bind.h>
#include <pybind11/pytypes.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>

#include "../../pyttn_typedef.hpp"

namespace py = pybind11;

// Binds the four superoperators acting on S with coefficient C, taking an operator dictionary of type D when one is given.
template <typename S, typename C, typename... D>
void bind_superoperators(py::class_<ttns::liouville_space> &c)
{
  using namespace ttns;
  using fn = void (*)(const S &, const system_modes &, const D &..., S &, D &..., C);
  struct superoperator
  {
    const char *name;
    fn f;
  };
  const superoperator ops[] = {{"left_superoperator", &liouville_space::left_superoperator},
                               {"right_superoperator", &liouville_space::right_superoperator},
                               {"commutator_superoperator", &liouville_space::commutator_superoperator},
                               {"anticommutator_superoperator", &liouville_space::anticommutator_superoperator}};
  for (const auto &op : ops)
  {
    if constexpr (sizeof...(D) == 0)
    {
      c.def_static(op.name, op.f, py::arg(), py::arg(), py::arg(), py::arg("coeff") = C(1));
    }
    else
    {
      c.def_static(op.name, op.f, py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg("coeff") = C(1));
    }
  }
}

// Binds liouville_space with the operator dictionaries of each of the given backends.
template <typename... backends>
void bind_liouville_space(py::module &m)
{
  using namespace ttns;
  using real_type = pyttn_real_type;
  using complex_type = std::complex<real_type>;
  using _T = typename linalg::numpy_converter<complex_type>::type;

  py::class_<liouville_space> c(m, "liouville_space");
  bind_superoperators<SOP<complex_type>, _T>(c);
  (bind_superoperators<SOP<complex_type>, _T, operator_dictionary<complex_type, backends>>(c), ...);
  bind_superoperators<sSOP<complex_type>, _T>(c);
  (bind_superoperators<sSOP<complex_type>, _T, operator_dictionary<complex_type, backends>>(c), ...);
  bind_superoperators<sSOP<real_type>, real_type>(c);
#ifdef BUILD_REAL_TTN
  bind_superoperators<SOP<real_type>, real_type>(c);
  (bind_superoperators<SOP<real_type>, real_type, operator_dictionary<real_type, backends>>(c), ...);
  (bind_superoperators<sSOP<real_type>, real_type, operator_dictionary<real_type, backends>>(c), ...);
#endif
}

void initialise_liouville_space(py::module &m);

#endif
