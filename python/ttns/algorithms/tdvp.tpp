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

#ifndef PYTHON_BINDINGTDVPTPP
#define PYTHON_BINDINGTDVPTPP

#include "tdvp.hpp"
#include "common_bindings.hpp"
#include "../../pyttn_typedef.hpp"
#include <type_traits>
#include <pybind11/stl.h>
#include <optional>

namespace py = pybind11;

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_tdvp_onesite(py::module &m, const std::string &label)
{
    using namespace ttns;
    using namespace python_bindings;

    using tdvp = _one_site_tdvp<T, backend, ttn_class>;
    using size_type = typename tdvp::size_type;

    auto options = [](auto &&g){ sweep_options(g); tdvp_options(g); };
    auto cls = py::class_<tdvp>(m, label.c_str());
    cls.def(py::init<>());
    cls.def(init_engine<tdvp, size_type, size_type>(options, "the one-site TDVP engine"),
        py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("nthreads") = py::none(), py::arg("allocate_full") = py::none(),
        docs::constructor("TDVP", false, true).c_str());
    cls.def("initialise", &tdvp::initialise,
        py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
        docs::initialise("TDVP", false, true).c_str());
    bind_sweeping_common<backend>(cls, std::string("TDVP"));
    bind_options(cls, options);

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_tdvp_adaptive(py::module &m, const std::string &label)
{
    using namespace ttns;
    using namespace python_bindings;

    using atdvp = _adaptive_one_site_tdvp<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using size_type = typename atdvp::size_type;

    auto options = [](auto &&g)
    {
        sweep_options(g);
        tdvp_options(g);
        expansion_options<atdvp>(g);
        if constexpr (node_policy<_ttn>::has_selection){freeze_options(g);}
    };
    auto cls = py::class_<atdvp>(m, label.c_str());
    cls.def(py::init<>());
    cls.def(init_engine<atdvp, size_type, size_type, size_type, size_type>(options, "the adaptive TDVP engine"),
        py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("subspace_krylov_dim") = 6, py::arg("subspace_neigs") = 2, py::arg("nthreads") = py::none(), py::arg("allocate_full") = py::none(),
        docs::constructor("adaptive TDVP", true, true).c_str());
    cls.def("initialise", &atdvp::initialise,
        py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("subspace_krylov_dim") = 4, py::arg("subspace_neigs") = 2, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
        docs::initialise("adaptive TDVP", true, true).c_str());
    bind_sweeping_common<backend>(cls, std::string("adaptive TDVP"));
    bind_options(cls, options);
    if constexpr (!node_policy<_ttn>::has_selection)
    {
        cls.def_property_readonly("npadding", [](const atdvp &o){ return o.Npadding(); }, "The number of subspace expansions in which the operator padding added a state.");
    }
    else
    {
        cls.def_property_readonly("frozen_set_mask", &atdvp::frozen_set_mask);
        cls.def_property_readonly("revived_set_mask", [](const atdvp &o) { return o.revived_set_mask(); }, "Mask of sets that transitioned frozen -> active on the most recent step.");
    }

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_tdvp_onesite(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "one_site_tdvp_";
    // the krylov exponential (expmv) is complex only, so real states have no tdvp
    init_tdvp_onesite<complex_type, ttn_class, backend>(m, name + "complex");
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_tdvp_adaptive(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "adaptive_one_site_tdvp_";
    // the krylov exponential (expmv) is complex only, so real states have no tdvp
    init_tdvp_adaptive<complex_type, ttn_class, backend>(m, name + "complex");
}

#endif
