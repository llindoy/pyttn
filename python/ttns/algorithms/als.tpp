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
    using size_type = typename alg::size_type;
    using real_type = typename linalg::get_real_type<T>::type;

    auto cls = py::class_<alg>(m, label.c_str());

    cls.def(py::init<>());
    cls.def(py::init<const _ttn &, const _target &, real_type, size_type, size_type, std::optional<bool>, size_type>(),
            py::arg(), py::arg(), py::arg("damping") = real_type(1.0), py::arg("num_threads") = 1, py::arg("set_var_num_threads") = 1, py::arg("allocate_full") = py::none(), py::arg("term_batch_size") = 1,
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
              :param num_threads: The number of openmp threads to be used for parallelising over the expression's own term sum. (Default: 1)
              :type num_threads: int, optional
              :param set_var_num_threads: The number of openmp threads to be used for parallelising over the set by the solver. (Default: 1)
              :type set_var_num_threads: int, optional
              :param allocate_full: Which capacity the environment scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)
              :type allocate_full: bool, optional
              :param term_batch_size: Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path. May also be changed after construction via the read/write ``term_batch_size`` property, which takes effect immediately. (Default: 1)
              :type term_batch_size: int, optional
              )mydelim");
    cls.def("initialise", &alg::initialise,
            py::arg(), py::arg(), py::arg("damping") = real_type(1.0), py::arg("num_threads") = 1, py::arg("set_var_num_threads") = 1, py::arg("allocate_full") = py::none(), py::arg("term_batch_size") = 1,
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

    BIND_RW_PROPERTY(cls, alg, real_type, damping, "Damping factor for the local tensor update - 1.0 (default) performs a plain assignment; values below 1 blend the new local tensor with the previous one.");
    BIND_RW_PROPERTY(cls, alg, bool, freeze_saturated_nodes, "Whether nodes whose bond dimension fully saturates the true Hilbert-space dimension of the subtree they root are treated as fixed, gauge-only basis transforms and skipped during sweeps - unlike dmrg/tdvp, a fit optimises a caller-supplied trial whose saturated nodes are arbitrary rather than gauge, so enabling this stalls the fit. (Default: False)");

    python_bindings::bind_lazy_allocation_diagnostics(cls);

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
