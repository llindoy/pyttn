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

#ifndef PYTHON_BINDING_DMRGTPP
#define PYTHON_BINDING_DMRGTPP

#include "dmrg.hpp"
#include "common_bindings.hpp"
#include "../../pyttn_typedef.hpp"

#include <pybind11/stl.h>
#include <optional>

namespace py = pybind11;

namespace python_bindings
{
    inline void initialise_eigenvalue_target_enum(py::module &m)
    {
        py::enum_<utils::eigenvalue_target>(m, "eigenvalue_target", "The eigenvalue of the local effective operator each DMRG update targets.")
            .value("smallest_real", utils::eigenvalue_target::smallest_real, "The eigenvalue with the smallest real part, the ground state of a Hermitian operator (the default).")
            .value("largest_real", utils::eigenvalue_target::largest_real, "The eigenvalue with the largest real part, such as the zero eigenvalue of a generator whose other eigenvalues decay.")
            .value("largest_magnitude", utils::eigenvalue_target::largest_magnitude, "The eigenvalue of largest magnitude.");
    }
}

// Binds the DMRG engine Alg_t, with the subspace expansion properties when adaptive and the linear solver ones when shift_invert.
template <typename T, template <typename, typename> class ttn_class, typename backend, template <typename, typename, template <typename, typename> class> class Alg_t, bool adaptive, bool shift_invert>
void init_dmrg(py::module &m, const std::string &label)
{
    using namespace ttns;
    using namespace python_bindings;

    using alg = Alg_t<T, backend, ttn_class>;
    using size_type = typename alg::size_type;

    const std::string name = shift_invert ? (adaptive ? "adaptive shift-invert DMRG" : "shift-invert DMRG") : "DMRG";
    auto options = [](auto &&g)
    {
        sweep_options(g);
        eigensolver_options(g);
        if constexpr (adaptive){expansion_options<alg>(g);}
        if constexpr (shift_invert){shift_invert_options(g);}
        else{g("target", "The eigenvalue_target of the local eigensolves (default: eigenvalue_target.smallest_real).", [](auto &o) -> auto & { return o.mode(); });}
    };
    auto cls = py::class_<alg>(m, label.c_str());
    cls.def(py::init<>());
    if constexpr (adaptive)
    {
        cls.def(init_engine<alg, size_type, size_type, size_type>(options, "the " + name + " engine"),
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("subspace_krylov_dim") = 6, py::arg("subspace_neigs") = 2, py::arg("nthreads") = py::none(), py::arg("allocate_full") = py::none(),
            docs::constructor(name, true).c_str());
        cls.def("initialise", &alg::initialise,
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("subspace_krylov_dim") = 4, py::arg("subspace_neigs") = 2, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
            docs::initialise(name, true).c_str());
        cls.def("neigenvalues", &alg::neigenvalues, "Returns the number of eigenvalues that will be evaluated through the subspace expansion step.");
        if constexpr (!node_policy<typename alg::ttn_type>::has_selection)
        {
            cls.def_property_readonly("npadding", [](const alg &o){ return o.Npadding(); }, "The number of subspace expansions in which the operator padding added a state.");
        }
    }
    else
    {
        cls.def(init_engine<alg, size_type>(options, "the " + name + " engine"),
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nthreads") = py::none(), py::arg("allocate_full") = py::none(),
            docs::constructor(name, false).c_str());
        cls.def("initialise", &alg::initialise,
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
            docs::initialise(name, false).c_str());
    }
    bind_sweeping_common<backend>(cls, name);
    cls.def("E", [](const alg &o){ return T(o.E()); }, shift_invert ? "Returns the eigenvalue estimate of the targeted interior eigenstate at the last sweep." : "Returns the current energy at the last sweep.");
    bind_options(cls, options);

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_dmrg_onesite(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "one_site_dmrg_";
    init_dmrg<complex_type, ttn_class, backend, ttns::_one_site_dmrg, false, false>(m, name + "complex");
#ifdef BUILD_REAL_TTN
    init_dmrg<pyttn_real_type, ttn_class, backend, ttns::_one_site_dmrg, false, false>(m, name + "real");
#endif
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_dmrg_adaptive(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "adaptive_one_site_dmrg_";
    init_dmrg<complex_type, ttn_class, backend, ttns::_adaptive_one_site_dmrg, true, false>(m, name + "complex");
#ifdef BUILD_REAL_TTN
    init_dmrg<pyttn_real_type, ttn_class, backend, ttns::_adaptive_one_site_dmrg, true, false>(m, name + "real");
#endif
}

#endif
