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

#ifndef PYTHON_BINDING_ALS_TPP
#define PYTHON_BINDING_ALS_TPP

#include "als.hpp"
#include "common_bindings.hpp"

#include <pybind11/stl.h>
#include <optional>

namespace py = pybind11;

template <typename T, typename backend>
void init_als(py::module &m, const std::string &label)
{
    using namespace ttns;

    using alg = als<T, backend>;
    using _ttn = typename alg::ttn_type;
    using _target = typename alg::env_type;
    using real_type = typename linalg::get_real_type<T>::type;

    auto options = [](auto &&g)
    {
        g("damping", "Damping factor for the local tensor update - 1.0 (default) performs a plain assignment; values below 1 blend the new local tensor with the previous one.", [](auto &o) -> auto & { return o.damping(); });
        g("freeze_saturated_nodes", "Whether nodes whose bond dimension fully saturates the true Hilbert-space dimension of the subtree they root are treated as fixed, gauge-only basis transforms and skipped during sweeps - unlike dmrg/tdvp, a fit optimises a caller-supplied trial whose saturated nodes are arbitrary rather than gauge, so enabling this stalls the fit. (Default: False)", [](auto &o) -> auto & { return o.freeze_saturated_nodes(); });
    };
    auto cls = py::class_<alg>(m, label.c_str());

    cls.def(py::init<>());
    cls.def(python_bindings::init_engine<alg, real_type>(options, "the ALS engine"),
            py::arg(), py::arg(), py::arg("damping") = real_type(1.0), py::arg("nthreads") = py::none(), py::arg("allocate_full") = py::none(),
            R"mydelim(
              Construct a new als object, initialising all buffers needed to fit the trial Tree
              Tensor Network A to the target ttnExpression via a DMRG-style one-site sweep, at a
              fixed bond dimension (A's own, chosen by the caller beforehand).

              :param A: The trial Tree Tensor Network to be fitted.  Its bond dimension is treated as fixed - ALS does not perform any subspace expansion.
              :type A: ttn_complex
              :param target: The target ttnExpression object being fitted against.
              :type target: ttnExpression_complex
              :param damping: Damping factor for the local tensor update - 1.0 (default) performs a plain assignment; values below 1 blend the new local tensor with the previous one.
              :type damping: float, optional
              :param nthreads: The number of openmp threads the solver splits the expression's terms over, the deprecated num_threads and set_var_num_threads standing in for it. (Default: None, which selects 1)
              :type nthreads: int, optional
              :param kwargs: Any settable property of the engine, set after construction.
              :param allocate_full: Which capacity the environment scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)
              :type allocate_full: bool, optional
              )mydelim");
    cls.def("initialise", &alg::initialise,
            py::arg(), py::arg(), py::arg("damping") = real_type(1.0), py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
            "Reinitialise this als object for a new trial Tree Tensor Network and target ttnExpression.");

    cls.def("clear", &alg::clear, "Clear all internal buffers of the als object.");
    cls.def(
        "step", [](alg &o, _ttn &A, _target &target, bool update_environment = false)
        { return o(A, target, update_environment); },
        py::arg(), py::arg(), py::arg("update_env") = false,
        "Performs a single full sweep (forward and backward) of the ALS algorithm, updating A in place to better approximate target at its current (fixed) bond dimension.");
    cls.def(
        "__call__", [](alg &o, _ttn &A, _target &target, bool update_environment = false)
        { return o(A, target, update_environment); },
        py::arg(), py::arg(), py::arg("update_env") = false,
        "Performs a single full sweep (forward and backward) of the ALS algorithm, updating A in place to better approximate target at its current (fixed) bond dimension.");
    cls.def("prepare_environment", &alg::prepare_environment, py::arg(), py::arg(), py::arg("attempt_expansion") = false,
             "Update all environment tensors required to perform an ALS sweep, without updating A itself.");
    cls.def("backend", [](const alg &)
            { return linalg::traits<backend>::label(); });

    python_bindings::bind_options(cls, options);

    python_bindings::bind_sizing_full(cls);

    cls.doc() ="A class implementing the ALS (alternating least squares) algorithm for fitting a fixed bond-dimension ttn to a ttnExpression, using the same one-site sweep skeleton as dmrg/tdvp.";

    python_bindings::bind_dtype<T>(cls);
    python_bindings::bind_copyable(cls);
    python_bindings::bind_pickleable(cls);
}

template <typename real_type, typename backend>
void initialise_als_types(py::module &m)
{
    using namespace ttns;
    using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
    init_als<real_type, backend>(m, "als_real");
#endif
    init_als<complex_type, backend>(m, "als_complex");
}

#endif // PYTHON_BINDING_ALS_TPP
