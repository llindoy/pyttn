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

#ifndef PYTHON_BINDING_TTNS_TTNDO_TRACE_TPP
#define PYTHON_BINDING_TTNS_TTNDO_TRACE_TPP

#include "ttndo_trace.hpp"

namespace py = pybind11;

template <typename T, typename backend>
void init_ttndo_trace(py::module &m, const std::string &label)
{
  using namespace ttns;

  using _T = typename linalg::numpy_converter<T>::type;

  using siteop = site_operator<T, backend>;
  using ttndotrace = ttndo_trace<T, backend>;
  using _ttn = ttn<T, backend>;

  py::class_<ttndotrace>(m, (std::string("ttndo_trace_") + label).c_str())
      .def(py::init())
      .def(py::init<const _ttn &, size_t, bool>(), py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false)

      .def("assign", [](ttndotrace &op, const ttndotrace &o)
           { return op = o; })
      .def("__copy__", [](const ttndotrace &o)
           { return ttndotrace(o); })
      .def("__deepcopy__", [](const ttndotrace &o, py::dict)
           { return ttndotrace(o); }, py::arg("memo"))
      .def("clear", &ttndotrace::clear)

      .def("resize", [](ttndotrace &o, const _ttn &A, size_t nbuffers, bool use_capacity)
           { o.resize(A, nbuffers, use_capacity); }, py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false)

      .def("__call__", [](ttndotrace &o, const _ttn &A)
           { return o(A); })
      .def("__call__", [](ttndotrace &o, siteop &op, size_t mode, const _ttn &A)
           { return _T(o(op, mode, A)); })
      .def("__call__", [](ttndotrace &o, siteop &op, const _ttn &A)
           { return _T(o(op, A)); })

      .def("backend", [](const ttndotrace &)
           { return linalg::traits<backend>::label(); });
}

template <typename real_type, typename backend>
void initialise_ttndo_trace_types(py::module &m)
{
  using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
  init_ttndo_trace<real_type, backend>(m, "real");
#endif
  init_ttndo_trace<complex_type, backend>(m, "complex");
}
#endif // PYTHON_BINDING_TTNS_TTNDO_TRACE_TPP
