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
        .def("build", [](const layer_type &l, const _ttn &A, real_type tol_op, size_t nbond_op, bool dense)
             {
                 op_ttno_options<T> o;
                 o.tol_op = tol_op; o.nbond_op = nbond_op; o.dense = dense;
                 CALL_AND_RETHROW(return l.build(A, o)); },
             py::arg("A"), py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("dense") = true,
             "Build the ttno representing the whole layer on A's tree.")
        .def("build_contracted", [](const layer_type &l, const _ttn &A, real_type tol_op, size_t nbond_op, bool dense)
             {
                 op_ttno_options<T> o;
                 o.tol_op = tol_op; o.nbond_op = nbond_op; o.dense = dense;
                 CALL_AND_RETHROW(return l.build_contracted(A, o)); },
             py::arg("A"), py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("dense") = true,
             "Build the layer's ttno through the operator ttn whether or not its operators overlap.")
        .def("operator_ttn", [](const layer_type &l, const _ttn &A, real_type tol_op, size_t nbond_op, bool canonical)
             {
                 op_ttno_options<T> o;
                 o.tol_op = tol_op; o.nbond_op = nbond_op;
                 CALL_AND_RETHROW(return l.operator_ttn(A, o, canonical)); },
             py::arg("A"), py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("canonical") = true,
             "Build the layer as a blas ttn on A's tree with one d*d leaf per mode, leaf index s*d+s' for the operator element (s, s').")
        .def("active_nodes", [](const layer_type &l, const _ttn &A)
             { CALL_AND_RETHROW(return l.active_nodes(A)); },
             py::arg("A"),
             "Whether an operator acts on a leaf beneath a node. ");

    // bound here rather than with the ttn so that the ttno type is already registered
    auto ttn_cls = py::reinterpret_borrow<py::class_<_ttn>>(m.attr((std::string("ttn_") + label).c_str()));
    ttn_cls.def("apply_ttno", [](_ttn &A, const sop_operator<T, backend> &W, py::object active, ttns::eval_mode mode, size_t nbond,
                                 real_type tol, size_t nsweeps, ttns::eval_mode als_guess, bool full_contraction, size_t nthreads,
                                 bool restrict_active, real_type intermediate_bond_factor, orthogonality::decomposition_mode decomposition_mode,
                                 size_t randomised_min_dimension, real_type randomised_max_fraction, size_t randomised_oversampling,
                                 size_t randomised_power_iterations, real_type randomised_cap_factor) -> _ttn &
                {
                    apply_options<T> a;
                    a.expr.eval = mode; a.expr.nbond = nbond; a.expr.tol = tol; a.expr.nsweeps = nsweeps; a.expr.als_guess = als_guess;
                    a.expr.full_contraction = full_contraction; a.expr.nthreads = nthreads; a.restrict_active = restrict_active;
                    a.expr.inter_bond_factor = intermediate_bond_factor; a.expr.dmode = decomposition_mode;
                    a.expr.rsvd_min_dim = randomised_min_dimension; a.expr.rsvd_max_fraction = randomised_max_fraction;
                    a.expr.rsvd_p = randomised_oversampling; a.expr.rsvd_q = randomised_power_iterations;
                    a.expr.rsvd_cap_factor = randomised_cap_factor;
                    std::vector<bool> act;
                    if (!active.is_none()){act = active.cast<std::vector<bool>>();}
                    ASSERT(act.empty() || act.size() == A.size(), "Failed to apply a ttno.  The active mask must hold one flag per node.");
                    CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, a, act.empty() ? nullptr : &act), "Failed to apply a prebuilt ttno to the state.");
                    return A; },
                py::return_value_policy::reference_internal, py::arg("W"), py::arg("active") = py::none(),
                py::arg("mode") = ttns::eval_mode::zipup, py::arg("nbond") = 0, py::arg("tol") = 0.0, py::arg("nsweeps") = 1,
                py::arg("als_guess") = ttns::eval_mode::none, py::arg("full_contraction") = false, py::arg("nthreads") = 1,
                py::arg("restrict_active") = true, py::arg("intermediate_bond_factor") = real_type(0),
                py::arg("decomposition_mode") = orthogonality::decomposition_mode::qr_first,
                py::arg("randomised_min_dimension") = 64, py::arg("randomised_max_fraction") = real_type(-1),
                py::arg("randomised_oversampling") = 8, py::arg("randomised_power_iterations") = 1, py::arg("randomised_cap_factor") = real_type(0),
                "Apply a prebuilt ttno in place with the settings of apply_operators, active being the layer's active_nodes mask.");
    ttn_cls.def("zipup_start", [](const _ttn &A, py::object active)
                {
                    std::vector<bool> act;
                    if (!active.is_none()){act = active.cast<std::vector<bool>>();}
                    CALL_AND_RETHROW(return ttns::zipup_start(A, act)); },
                py::arg("active") = py::none(),
                "The node a zipup acting on the nodes flagged in active (every node when None) starts its tour from.");

    auto app = py::class_<app_type>(m, (std::string("op_application_") + label).c_str(), "Class for lazily evaluating application of an operator on a state.")
        .def(py::init<>())
        .def(py::init<const _ttn &, const Optype &>())
        .def("append", &app_type::append, py::arg("op"), "Add an operator that acts after all current terms.")
        .def("__rmatmul__", [](const app_type &a, Optype &op)
             {
                 app_type out(a);
                 CALL_AND_HANDLE(out.append(op), "Failed to accumulate an operator.");
                 return out; },
             "op @ deferred.")
        .def("size", &app_type::size)
        .def("evaluate", [](const app_type &a)
             { CALL_AND_RETHROW(return a.evaluate()); },"Apply the operatorsand return the result.")
        .def("evaluate", [](const app_type &a, _ttn &r)
             { CALL_AND_RETHROW(a.evaluate(r)); }, py::arg("r"),"Evaluate into state r.")
        .def("ttno", [](const app_type &a)
             { CALL_AND_RETHROW(return a.ttno()); },
             "Build the layer's ttno without applying it.")
        ;

    BIND_RW_PROPERTY(app, app_type, eval_mode, mode, "The evaluation mode used when applying operators.");
    BIND_RW_PROPERTY(app, app_type, size_t, nbond, "Maximum bond dimension of the resulting state.  0 is unbounded.");
    BIND_RW_PROPERTY(app, app_type, real_type, tol, "Singular value tolerance applied to the resulting state.  0 disables it.");
    BIND_RW_PROPERTY(app, app_type, real_type, intermediate_bond_factor, "Bond dimension cap on the leaf-to-root pass of eval_mode.cbc as a factor of nbond: 0 (the default) leaves the intermediate uncapped and a factor f caps them at ceil(f*nbond).");
    BIND_RW_PROPERTY(app, app_type, size_t, nsweeps, "Number of sweeps used by eval_mode.als.");
    BIND_RW_PROPERTY(app, app_type, eval_mode, als_guess, "How the eval_mode.als trial is initialised.");
    BIND_RW_PROPERTY(app, app_type, bool, full_contraction, "Whether to merge every term in one pass rather than pairwise.");
    BIND_RW_PROPERTY(app, app_type, size_t, nthreads, "threads used by the evaluation.");
    BIND_RW_PROPERTY(app, app_type, bool, restrict_active, "Whether the zipup/cbc/exact passes are restricted to nodes the operators act on.");
    BIND_RW_PROPERTY(app, app_type, orthogonality::decomposition_mode, decomposition_mode, "How the truncations are computed.  (Default: decomposition_mode.qr_first)");
    BIND_RW_PROPERTY(app, app_type, size_t, randomised_min_dimension, "Minimum bond dimension for deciding whether to use randomised SVD. (Default: 64)");
    BIND_RW_PROPERTY(app, app_type, real_type, randomised_max_fraction, "Fraction of matrix dimension used to determine whether it is worth using randomised SVD. (Default: 0.35 on the blas backend, 0.65 on cuda)");
    BIND_RW_PROPERTY(app, app_type, size_t, randomised_oversampling, "The oversampling of the randomised sketch. (Default: 8)");
    BIND_RW_PROPERTY(app, app_type, size_t, randomised_power_iterations, "The number of power iterations of the randomised sketch. (Default: 1)");
    BIND_RW_PROPERTY(app, app_type, real_type, randomised_cap_factor, "Factor determining whether to use randomised SVD when the nbond value determines truncation. (Default: 0)");

    app.def("randomised_statistics", [](const app_type &a)
            { auto r = a.randomised_statistics(); py::dict d; d["accepted"] = r[0]; d["declined"] = r[1]; d["retries"] = r[2]; d["skipped"] = r[3]; return d; },
            "Statistics for decomposition_mode.randomised on the most recent evaluate().");
    app.def("reset_randomised_statistics", &app_type::reset_randomised_statistics,
            "Zeros randomised_statistics().");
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
