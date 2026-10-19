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

#ifndef PYTHON_BINDING_TTNS_MATRIX_ELEMENTS_TPP
#define PYTHON_BINDING_TTNS_MATRIX_ELEMENTS_TPP

#include "matrix_element.hpp"

namespace py = pybind11;

// The matrix element overloads for one kind of state (a ttn, a slice of an ms_ttn or an ms_ttn) with the sum of product
// operator that acts on it.  Each kind is bound in turn, so every overload set keeps its registration order.
template <typename T, typename backend, typename state, typename sop_op>
void bind_matrix_element_constructors(py::class_<ttns::matrix_element<T, backend>> &cls)
{
  cls.def(py::init<const state &, size_t, bool>(), py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false)
      .def(py::init<const state &, const state &, size_t, bool>(), py::arg(), py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false)
      .def(py::init<const state &, const sop_op &, size_t, bool>(), py::arg(), py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false)
      .def(py::init<const state &, const state &, const sop_op &, size_t, bool>(), py::arg(), py::arg(), py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false);
}

// A multiset state has no overloads for a product of site operators without modes or for a product_operator, and
// returns its norm as a T rather than a real.
template <typename T, typename backend, typename state, typename sop_op>
void bind_matrix_element_calls(py::class_<ttns::matrix_element<T, backend>> &cls)
{
  using namespace ttns;

  using _T = typename linalg::numpy_converter<T>::type;
  using siteop = site_operator<T, backend>;
  using prodop = product_operator<T, backend>;
  using matel = matrix_element<T, backend>;
  constexpr bool multiset = std::is_same<sop_op, multiset_sop_operator<T, backend>>::value;

  cls.def("resize", [](matel &o, const state &A, size_t nbuffers, bool use_capacity)
          { o.resize(A, nbuffers, use_capacity); }, py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false)
      .def("resize", [](matel &o, const state &A, const state &B, size_t nbuffers, bool use_capacity)
           { o.resize(A, B, nbuffers, use_capacity); }, py::arg(), py::arg(), py::arg("nbuffers") = 1, py::arg("use_capacity") = false);
  if constexpr (multiset)
  {
    cls.def("__call__", [](matel &o, const state &A, bool use_sparsity)
            { return _T(o(A, use_sparsity)); }, py::arg(), py::arg("use_sparsity") = true);
  }
  else
  {
    cls.def("__call__", [](matel &o, const state &A, bool use_sparsity)
            { return o(A, use_sparsity); }, py::arg(), py::arg("use_sparsity") = true);
  }
  cls.def("__call__", [](matel &o, siteop &op, size_t mode, const state &A, bool use_sparsity)
          { return _T(o(op, mode, A, use_sparsity)); }, py::arg(), py::arg(), py::arg(), py::arg("use_sparsity") = true);
  if constexpr (!multiset)
  {
    cls.def("__call__", [](matel &o, std::vector<siteop> &ops, const state &A, bool use_sparsity)
            { return _T(o(ops, A, use_sparsity)); }, py::arg(), py::arg(), py::arg("use_sparsity") = true);
  }
  cls.def("__call__", [](matel &o, std::vector<siteop> &ops, const std::vector<size_t> &modes, const state &A, bool use_sparsity)
          { return _T(o(ops, modes, A, use_sparsity)); }, py::arg(), py::arg(), py::arg(), py::arg("use_sparsity") = true);
  if constexpr (!multiset)
  {
    cls.def("__call__", [](matel &o, prodop &ops, const state &A, bool use_sparsity)
            { return _T(o(ops, A, use_sparsity)); }, py::arg(), py::arg(), py::arg("use_sparsity") = true);
  }
  cls.def("__call__", [](matel &o, sop_op &sop, const state &A)
          { return _T(o(sop, A)); })
      .def("__call__", [](matel &o, const state &A, const state &B)
           { return _T(o(A, B)); })
      .def("__call__", [](matel &o, siteop &op, const state &A)
           { return _T(o(op, A)); })
      .def("__call__", [](matel &o, siteop &op, const state &A, const state &B)
           { return _T(o(op, A, B)); })
      .def("__call__", [](matel &o, siteop &op, size_t mode, const state &A, const state &B)
           { return _T(o(op, mode, A, B)); })
      .def("__call__", [](matel &o, std::vector<siteop> &ops, const state &A, const state &B)
           { return _T(o(ops, A, B)); })
      .def("__call__", [](matel &o, std::vector<siteop> &ops, const std::vector<size_t> &modes, const state &A, const state &B)
           { return _T(o(ops, modes, A, B)); });
  if constexpr (!multiset)
  {
    cls.def("__call__", [](matel &o, prodop &ops, const state &A, const state &B)
            { return _T(o(ops, A, B)); });
  }
  cls.def("__call__", [](matel &o, sop_op &sop, const state &A, const state &B)
          { return _T(o(sop, A, B)); });
}

template <typename T, typename backend>
void init_matrix_element(py::module &m, const std::string &label)
{
  using namespace ttns;

  using matel = matrix_element<T, backend>;
  using _ttn = ttn<T, backend>;
  using _msttn = ms_ttn<T, backend>;
  using sop_op = sop_operator<T, backend>;
  using ms_sop_op = multiset_sop_operator<T, backend>;
  using _msttn_slice = multiset_ttn_slice<T, backend, false>;

  auto cls = py::class_<matel>(m, (std::string("matrix_element_") + label).c_str());
  cls.def(py::init());
  bind_matrix_element_constructors<T, backend, _ttn, sop_op>(cls);
  bind_matrix_element_constructors<T, backend, _msttn_slice, sop_op>(cls);
  bind_matrix_element_constructors<T, backend, _msttn, ms_sop_op>(cls);

  cls.def("assign", [](matel &op, const matel &o)
          { return op = o; })
      .def("__copy__", [](const matel &o)
           { return matel(o); })
      .def("__deepcopy__", [](const matel &o, py::dict)
           { return matel(o); }, py::arg("memo"))
      .def("clear", &matel::clear);

  bind_matrix_element_calls<T, backend, _ttn, sop_op>(cls);
  bind_matrix_element_calls<T, backend, _msttn_slice, sop_op>(cls);
  bind_matrix_element_calls<T, backend, _msttn, ms_sop_op>(cls);

  cls.def("backend", [](const matel &)
          { return linalg::traits<backend>::label(); });
}

template <typename real_type, typename backend>
void initialise_matrix_element_types(py::module &m)
{
  using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
  init_matrix_element<real_type, backend>(m, "real");
#endif
  init_matrix_element<complex_type, backend>(m, "complex");
}
#endif // PYTHON_BINDING_TTNS_MATRIX_ELEMENTS_TPP
