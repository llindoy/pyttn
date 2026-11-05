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

    template<typename Alg>
    void bind_dmrg_target(py::class_<Alg>& cls)
    {
        bind_rw_property<utils::eigenvalue_target>(cls, "target", static_cast<const utils::eigenvalue_target&(Alg::*)() const>(&Alg::mode), static_cast<utils::eigenvalue_target&(Alg::*)()>(&Alg::mode),
            "The eigenvalue_target of the local eigensolves (default: eigenvalue_target.smallest_real).");
    }

    template<typename Alg>
    void bind_dmrg_fixed_chi(py::class_<Alg>& cls, const std::string& alg_name)
    {
        using _ttn = typename Alg::ttn_type;
        using _sop = typename Alg::env_type;
        using size_type = typename Alg::size_type;
        cls.def(py::init<>());
        cls.def(py::init<const _ttn &, const _sop &, size_type, size_type, std::optional<bool>>(),
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
            docs::constructor(alg_name, false).c_str());
        cls.def("initialise", &Alg::initialise,
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
            docs::initialise(alg_name, false).c_str());

    }
    template<typename Alg>
    void bind_dmrg_adaptive_chi(py::class_<Alg>& cls, const std::string& alg_name)
    {
        using _ttn = typename Alg::ttn_type;
        using _sop = typename Alg::env_type;
        using size_type = typename Alg::size_type;

        cls.def(py::init<>());
        cls.def(py::init<const _ttn &, const _sop &, size_type, size_type, size_type, size_type, std::optional<bool>>(),
             py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("subspace_krylov_dim") = 6, py::arg("subspace_neigs") = 2, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
             docs::constructor(alg_name, true).c_str());
        cls.def("initialise", &Alg::initialise,
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("subspace_krylov_dim") = 4, py::arg("subspace_neigs") = 2, py::arg("nthreads") = 1, py::arg("allocate_full") = py::none(),
            docs::initialise(alg_name, true).c_str());
    }
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_dmrg_onesite(py::module &m, const std::string &label)
{
    using namespace ttns;

    using dmrg = _one_site_dmrg<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename dmrg::env_type;

    using size_type = typename dmrg::size_type;
    using real_type = typename linalg::get_real_type<T>::type;
    // wrapper for the sPOP type
    auto cls = py::class_<dmrg>(m, label.c_str());
    
    using namespace python_bindings;
    bind_dmrg_fixed_chi(cls, std::string("DMRG"));
    bind_sweeping_common<backend>(cls, std::string("DMRG"));
    cls.def("E", [](const dmrg &o){ return T(o.E()); }, "Returns the current energy at the last sweep.");

    BIND_RW_PROPERTY(cls, dmrg, size_type, restarts, "The number of restarts to use in the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, dmrg, real_type, eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, dmrg, real_type, eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver.");

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
    bind_dmrg_target(cls);
}

template <typename T, template <typename, typename> class ttn_class, typename backend, template <typename, typename, template <typename, typename> class> class Alg_t>
void init_dmrg_adaptive_generic(py::module &m, const std::string &label)
{
    using namespace ttns;

    using admrg = Alg_t<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename admrg::env_type;

    using size_type = typename admrg::size_type;
    using real_type = typename linalg::get_real_type<T>::type;

    // wrapper for the sPOP type
    auto cls = py::class_<admrg>(m, label.c_str());
    using namespace python_bindings;

    bind_dmrg_adaptive_chi(cls, std::string("DMRG"));
    bind_sweeping_common<backend>(cls, std::string("DMRG"));
    cls.def("neigenvalues", &admrg::neigenvalues, "Returns the number of eigenvalues that will be evaluated through the subspace expansion step.");
    cls.def("E", [](const admrg &o){ return T(o.E()); }, "Returns the current energy at the last sweep.");


    BIND_RW_PROPERTY(cls, admrg, size_type, restarts, "The number of restarts to use in the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, admrg, real_type, eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, admrg, real_type, eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, admrg, real_type, subspace_eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, admrg, real_type, subspace_eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, admrg, real_type, spawning_threshold, "The singular value threshold variable used to determine whether or not to spawn a new basis vector.");
    BIND_RW_PROPERTY(cls, admrg, real_type, unoccupied_threshold, "The variable used to determine whether or not to spawn a new basis vector based on the variables being occupied.");
    BIND_RW_PROPERTY(cls, admrg, real_type, subspace_weighting_factor,  "A coefficient used to weight the importance of the second order contributions.  Taken as 1 for the DMRG algorithm.");
    BIND_RW_PROPERTY(cls, admrg, bool, only_apply_when_no_unoccupied,  "A flag to set whether or not to apply the subspace expansion scheme at all times or only when there are no unoccupied vectors.");
    BIND_RW_PROPERTY(cls, admrg, bool, eval_but_dont_apply, "A flag to set whether to evaluate the metric for subspace expansion but not to apply the results. This should only be used for timing executation of the subspace expansion scheme.");
    BIND_RW_PROPERTY(cls, admrg, size_type, minimum_unoccupied, "The minimum number of unoccupied variables required at each subspace expansion step.  If fewer are detected, additional vectors will be added to reach this limit.");
    BIND_RW_PROPERTY(cls, admrg, size_type, maximum_bond_dimension, "The maximum bond dimension we can expand to through a subspace expansion step.");
    BIND_RW_PROPERTY(cls, admrg, orthogonality::truncation_mode, truncation_mode, "The convention used for the subspace-expansion spawning criteria: truncation_mode.singular_values_truncation (the default) compares c*sqrt(lambda_s) against spawning_threshold/unoccupied_threshold; truncation_mode.weight_truncation compares c^2*lambda_s directly.");
    BIND_RW_PROPERTY(cls, admrg, bool, adaptive_spawn_rank, "Whether the two-site energy-variance eigenpair request grows automatically while every computed direction survives the spawning threshold (default: True).");
    BIND_RW_PROPERTY(cls, admrg, size_type, max_spawn_growth_rounds, "The maximum number of growth rounds performed by the adaptive spawn-rank loop; a round at most doubles the request, so this bounds the request at 2^max_spawn_growth_rounds times the configured value.");
    BIND_RW_PROPERTY(cls, admrg, size_type, max_spawn_krylov_dim, "User-fixed ceiling on the krylov subspace dimension the adaptive spawn-rank growth loop may enlarge to. This bounds only that loop's enlargement, not the configured base krylov dimension.");
    if constexpr (!node_policy<_ttn>::has_selection)
    {
        cls.def_property("operator_padding", [](const admrg &o){ return o.operator_padding(); }, [](admrg &o, bool v){ o.operator_padding() = v; }, "Whether the subspace expansion adds one state from the operator acting on the receiving node to a bond that the two-site energy variance cannot grow because the node on its other side holds no more states (as in a bond dimension one product state) or the bond has dimension one (default: True).  Single set states only.");
        cls.def_property_readonly("npadding", [](const admrg &o){ return o.Npadding(); }, "The number of subspace expansions in which the operator padding added a state.");
    }

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
    bind_dmrg_target(cls);
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_dmrg_adaptive(py::module &m, const std::string &label)
{
    using namespace ttns;
    init_dmrg_adaptive_generic<T, ttn_class, backend, _adaptive_one_site_dmrg>(m, label);
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_dmrg_onesite(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "one_site_dmrg_";
    init_dmrg_onesite<complex_type, ttn_class, backend>(m, name + "complex");
#ifdef BUILD_REAL_TTN
    init_dmrg_onesite<pyttn_real_type, ttn_class, backend>(m, name + "real");
#endif
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_dmrg_adaptive(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "adaptive_one_site_dmrg_";
    init_dmrg_adaptive<complex_type, ttn_class, backend>(m, name + "complex");
#ifdef BUILD_REAL_TTN
    init_dmrg_adaptive<pyttn_real_type, ttn_class, backend>(m, name + "real");
#endif
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_shift_invert_dmrg_onesite(py::module &m, const std::string &label)
{
    using namespace ttns;

    using sidmrg = _one_site_shift_invert_dmrg<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename sidmrg::env_type;

    using size_type = typename sidmrg::size_type;
    using real_type = typename linalg::get_real_type<T>::type;

    auto cls = py::class_<sidmrg>(m, label.c_str());

    using namespace python_bindings;
    bind_dmrg_fixed_chi(cls, std::string("shift-invert DMRG"));
    bind_sweeping_common<backend>(cls, std::string("shift-invert DMRG"));
    cls.def("E", [](const sidmrg &o){ return T(o.E()); }, "Returns the eigenvalue estimate of the targeted interior eigenstate at the last sweep.");

    BIND_RW_PROPERTY(cls, sidmrg, size_type, restarts, "The number of restarts to use in the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, sidmrg, T, shift, "The spectral shift: each local solve targets the eigenvalue of the effective operator nearest to -shift.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, linear_solver_tol, "The relative residual tolerance of the BiCGSTAB(l) linear solver used to apply the shifted inverse: a solve is converged when ||b - A x|| <= tol ||b||.  A solve whose residual stagnates above this returns its best iterate (see require_converged_solves).");
    BIND_RW_PROPERTY(cls, sidmrg, size_t, linear_solver_max_iter, "The maximum number of BiCGSTAB(l) iterations per shifted-inverse application.");
    BIND_RW_PROPERTY(cls, sidmrg, bool, require_converged_solves, "Whether an unconverged linear solve raises an error (True) or its best iterate is used (False).");

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_shift_invert_dmrg_adaptive(py::module &m, const std::string &label)
{
    using namespace ttns;

    using sidmrg = _adaptive_one_site_shift_invert_dmrg<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename sidmrg::env_type;

    using size_type = typename sidmrg::size_type;
    using real_type = typename linalg::get_real_type<T>::type;

    auto cls = py::class_<sidmrg>(m, label.c_str());

    using namespace python_bindings;
    bind_dmrg_adaptive_chi(cls, std::string("adaptive shift-invert DMRG"));
    bind_sweeping_common<backend>(cls, std::string("adaptive shift-invert DMRG"));
    cls.def("neigenvalues", &sidmrg::neigenvalues, "Returns the number of eigenvalues that will be evaluated through the subspace expansion step.");
    cls.def("E", [](const sidmrg &o){ return T(o.E()); }, "Returns the eigenvalue estimate of the targeted interior eigenstate at the last sweep.");

    BIND_RW_PROPERTY(cls, sidmrg, size_type, restarts, "The number of restarts to use in the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver.");
    BIND_RW_PROPERTY(cls, sidmrg, T, shift, "The spectral shift: each local solve targets the eigenvalue of the effective operator nearest to -shift.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, linear_solver_tol, "The relative residual tolerance of the BiCGSTAB(l) linear solver used to apply the shifted inverse: a solve is converged when ||b - A x|| <= tol ||b||.  A solve whose residual stagnates above this returns its best iterate (see require_converged_solves).");
    BIND_RW_PROPERTY(cls, sidmrg, size_t, linear_solver_max_iter, "The maximum number of BiCGSTAB(l) iterations per shifted-inverse application.");
    BIND_RW_PROPERTY(cls, sidmrg, bool, require_converged_solves, "Whether an unconverged linear solve raises an error (True) or its best iterate is used (False).");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, subspace_eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, subspace_eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, spawning_threshold, "The singular value threshold variable used to determine whether or not to spawn a new basis vector.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, unoccupied_threshold, "The variable used to determine whether or not to spawn a new basis vector based on the variables being occupied.");
    BIND_RW_PROPERTY(cls, sidmrg, real_type, subspace_weighting_factor, "A coefficient used to weight the importance of the second order contributions.");
    BIND_RW_PROPERTY(cls, sidmrg, size_type, minimum_unoccupied, "The minimum number of unoccupied functions to be included following the subspace expansion.");
    BIND_RW_PROPERTY(cls, sidmrg, bool, adaptive_spawn_rank, "Whether the two-site energy-variance eigenpair request grows automatically while every computed direction survives the spawning threshold (default: True).");
    BIND_RW_PROPERTY(cls, sidmrg, size_type, max_spawn_growth_rounds, "The maximum number of growth rounds performed by the adaptive spawn-rank loop; a round at most doubles the request, so this bounds the request at 2^max_spawn_growth_rounds times the configured value.");
    BIND_RW_PROPERTY(cls, sidmrg, size_type, max_spawn_krylov_dim, "User-fixed ceiling on the krylov subspace dimension the adaptive spawn-rank growth loop may enlarge to. This bounds only that loop's enlargement, not the configured base krylov dimension.");
    if constexpr (!node_policy<_ttn>::has_selection)
    {
        cls.def_property("operator_padding", [](const sidmrg &o){ return o.operator_padding(); }, [](sidmrg &o, bool v){ o.operator_padding() = v; }, "Whether the subspace expansion adds one state from the operator acting on the receiving node to a bond that the two-site energy variance cannot grow because the node on its other side holds no more states (as in a bond dimension one product state) or the bond has dimension one (default: True).  Single set states only.");
        cls.def_property_readonly("npadding", [](const sidmrg &o){ return o.Npadding(); }, "The number of subspace expansions in which the operator padding added a state.");
    }

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

#endif
