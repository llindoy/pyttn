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

#ifndef PYTHON_BINDING_TTNS_APPLY_OP_TPP
#define PYTHON_BINDING_TTNS_APPLY_OP_TPP

#include "applyOp.hpp"
#include "../../common_bindings.hpp"

namespace py = pybind11;

template <typename T, typename backend>
void init_apply_op(py::module &m, const std::string &label)
{
    using namespace ttns;
    using _ttn = ttn<T, backend>;
    using Optype = Op<T, backend>;
    using layer_type = op_layer<T, backend>;
    using app_type = op_application<T, backend>;
    using real_type = typename linalg::get_real_type<T>::type;

    py::class_<layer_type>(m, (std::string("op_layer_") + label).c_str(),
                           "An ordered product of dense operators, built into a single ttno.  "
                           "append(g1); append(g2) means g1 acts first.")
        .def(py::init<>())
        .def("append", &layer_type::append, py::arg("op"),
             "Add an operator that acts after everything already in the layer.")
        .def("size", &layer_type::size)
        .def("clear", &layer_type::clear)
        .def("build", [](const layer_type &l, const _ttn &A, real_type tol_op, size_t nbond_op, size_t max_cluster_dim, bool dense)
             {
                 op_ttno_options<T> o;
                 o.tol_op = tol_op; o.nbond_op = nbond_op; o.max_cluster_dim = max_cluster_dim; o.dense = dense;
                 CALL_AND_RETHROW(return l.build(A, o)); },
             py::arg("A"), py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("max_cluster_dim") = 4096, py::arg("dense") = true,
             "Build the ttno representing the whole layer, laid out on A's tree.  dense selects whether "
             "each branch node is emitted as a single dense block or as sparse (index, coefficient) terms.")
        .def("active_nodes", [](const layer_type &l, const _ttn &A)
             {
                 std::vector<bool> active;
                 op_ttno_options<T> o;
                 CALL_AND_HANDLE(l.build(A, o, &active), "Failed to determine the active nodes of a layer.");
                 return active; },
             py::arg("A"),
             "One flag per node: whether any operator in the layer acts on a leaf beneath it.  "
             "Nodes flagged False have only the identity acting on them, so their tensors cannot "
             "change and the application never needs to descend into them.");

    auto app = py::class_<app_type>(m, (std::string("op_application_") + label).c_str(),
                         "A deferred application of a product of operators to a state - the gate-layer "
                         "counterpart of ttnExpression.  Inside a pyttn.lazy scope, op @ psi builds one "
                         "of these rather than applying immediately; further operators accumulate onto "
                         "it, and the whole layer is applied in a single sweep by evaluate().  It holds "
                         "a reference to the state, so it must not outlive it.")
        .def(py::init<>())
        .def(py::init<const _ttn &, const Optype &>())
        .def("append", &app_type::append, py::arg("op"),
             "Add an operator that acts after everything already accumulated.")
        .def("__rmatmul__", [](const app_type &a, Optype &op)
             {
                 app_type out(a);
                 CALL_AND_HANDLE(out.append(op), "Failed to accumulate an operator.");
                 return out; },
             "op @ deferred - accumulate another operator, applied after those already held.")
        .def("size", &app_type::size)
        .def("evaluate", [](const app_type &a)
             { CALL_AND_RETHROW(return a.evaluate()); },
             "Apply the accumulated operators and return the resulting state.")
        .def("evaluate", [](const app_type &a, _ttn &r)
             { CALL_AND_RETHROW(a.evaluate(r)); }, py::arg("r"),
             "As evaluate(), writing the result into r.")
        .def("ttno", [](const app_type &a)
             { CALL_AND_RETHROW(return a.ttno()); },
             "Build the layer's ttno without applying it, so it can be reused or used as an "
             "ordinary operator term.")
        ;

    BIND_RW_PROPERTY(app, app_type, eval_mode, mode, "The evaluation mode used when the accumulated operators are applied.");
    BIND_RW_PROPERTY(app, app_type, size_t, nbond, "Maximum bond dimension of the resulting state.  0 leaves it uncapped.");
    BIND_RW_PROPERTY(app, app_type, real_type, tol, "Singular value tolerance applied to the resulting state.  0 disables it.");
    BIND_RW_PROPERTY(app, app_type, size_t, nsweeps, "Number of sweeps used by eval_mode.als.");
    BIND_RW_PROPERTY(app, app_type, eval_mode, als_guess, "How the eval_mode.als trial is initialised.");
    BIND_RW_PROPERTY(app, app_type, bool, full_contraction, "Whether to merge every term in one pass rather than pairwise.");
    BIND_RW_PROPERTY(app, app_type, size_t, nthreads, "threads used by the evaluation.");
    BIND_RW_PROPERTY(app, app_type, bool, restrict_active, "Whether the zipup/cbc/exact passes restrict themselves to the "
                     "nodes the ttno actually acts on, copying every other node verbatim from the input.  Only takes "
                     "effect when the input is root-canonical; on by default.");
}

template <typename real_type, typename backend>
void initialise_apply_op_types(py::module &m)
{
    using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
    init_apply_op<real_type, backend>(m, "real");
#endif
    init_apply_op<complex_type, backend>(m, "complex");
}

#endif // PYTHON_BINDING_TTNS_APPLY_OP_TPP
