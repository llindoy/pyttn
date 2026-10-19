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

namespace python_bindings
{
    template<typename Alg>
    void bind_tdvp_fixed_chi(py::class_<Alg>& cls, const std::string& alg_name)
    {
        using _ttn = typename Alg::ttn_type;
        using _sop = typename Alg::env_type;
        using size_type = typename Alg::size_type;
        cls.def(py::init<>());
        cls.def(py::init<const _ttn &, const _sop &, size_type, size_type, size_type, size_type, std::optional<bool>, size_type>(),
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("num_threads") = 1, py::arg("set_var_num_threads") = 1, py::arg("allocate_full") = py::none(), py::arg("term_batch_size") = 1,
            docs::constructor(alg_name, false, true).c_str());
        cls.def("initialise", &Alg::initialise,
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("num_threads") = 1, py::arg("set_var_num_threads") = 1, py::arg("allocate_full") = py::none(), py::arg("term_batch_size") = 1,
            docs::initialise(alg_name, false, true).c_str());

    }
    template<typename Alg>
    void bind_tdvp_adaptive_chi(py::class_<Alg>& cls, const std::string& alg_name)
    {
        using _ttn = typename Alg::ttn_type;
        using _sop = typename Alg::env_type;
        using size_type = typename Alg::size_type;

        cls.def(py::init<>());
        cls.def(py::init<const _ttn &, const _sop &, size_type, size_type, size_type, size_type, size_type, size_type, std::optional<bool>, size_type>(),
             py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1,  py::arg("subspace_krylov_dim") = 6, py::arg("subspace_neigs") = 2, py::arg("num_threads") = 1, py::arg("set_var_num_threads") = 1, py::arg("allocate_full") = py::none(), py::arg("term_batch_size") = 1,
             docs::constructor(alg_name, true, true).c_str());
        cls.def("initialise", &Alg::initialise,
            py::arg(), py::arg(), py::arg("krylov_dim") = 16, py::arg("nstep") = 1, py::arg("subspace_krylov_dim") = 4, py::arg("subspace_neigs") = 2, py::arg("num_threads") = 1, py::arg("set_var_num_threads") = 1, py::arg("allocate_full") = py::none(), py::arg("term_batch_size") = 1,
            docs::initialise(alg_name, true, true).c_str());
    }
}


template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_tdvp_onesite(py::module &m, const std::string &label)
{
    using namespace ttns;

    using tdvp = _one_site_tdvp<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename tdvp::env_type;

    using size_type = typename tdvp::size_type;
    using real_type = typename linalg::get_real_type<T>::type;
    // wrapper for the sPOP type

    // utils::eigenvalue_target& mode(){return m_eigensolver.mode();}
    // const utils::eigenvalue_target& mode() const{return m_eigensolver.mode();}
    auto cls = py::class_<tdvp>(m, label.c_str());

    using namespace python_bindings;
    bind_tdvp_fixed_chi(cls, std::string("TDVP"));
    bind_sweeping_common<backend>(cls, std::string("TDVP"));

    BIND_RW_PROPERTY(cls, tdvp, T, coefficient, "A coefficient used to scale the timestep.");
    BIND_RW_PROPERTY(cls, tdvp, real_type, t, "The current time point reached by the integrator.");
    BIND_RW_PROPERTY(cls, tdvp, real_type, dt, "The timestep used for integration of the dynamics.");
    BIND_RW_PROPERTY(cls, tdvp, real_type, expmv_tol, "The tolerance used for the krylov subspace matrix exponential.");
    BIND_RW_PROPERTY(cls, tdvp, size_type, krylov_steps, "The number of internal substeps used by the krylov subspace integrator for each real step.");
    BIND_RW_PROPERTY(cls, tdvp, bool, use_time_dependent_hamiltonian, "Whether or not to update the time variable of the Hamiltonian object throughout integration.");


    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);


}

template <typename T, template <typename, typename> class ttn_class, typename backend, template <typename, typename, template <typename, typename> class> class Alg_t>
void init_tdvp_adaptive_generic(py::module &m, const std::string &label)
{
    using namespace ttns;

    using atdvp = Alg_t<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename atdvp::env_type;

    using size_type = typename atdvp::size_type;
    using real_type = typename linalg::get_real_type<T>::type;

    auto cls = py::class_<atdvp>(m, label.c_str());

    using namespace python_bindings;
    bind_tdvp_adaptive_chi(cls, std::string("adaptive TDVP"));
    bind_sweeping_common<backend>(cls, std::string("adaptive TDVP"));

    BIND_RW_PROPERTY(cls, atdvp, T, coefficient, "A coefficient used to scale the timestep.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, t, "The current time point reached by the integrator.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, dt, "The timestep used for integration of the dynamics.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, expmv_tol, "The tolerance used for the krylov subspace matrix exponential.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, krylov_steps, "The number of internal substeps used by the krylov subspace integrator for each real step.");
    BIND_RW_PROPERTY(cls, atdvp, bool, use_time_dependent_hamiltonian, "Whether or not to update the time variable of the Hamiltonian object throughout integration.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, subspace_eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, subspace_eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, spawning_threshold, "The singular value threshold variable used to determine whether or not to spawn a new basis vector.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, unoccupied_threshold, "The variable used to determine whether or not to spawn a new basis vector based on the variables being occupied.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, subspace_weighting_factor,  "A coefficient used to weight the importance of the second order contributions.  Taken as 1 for the DMRG algorithm.");
    BIND_RW_PROPERTY(cls, atdvp, bool, only_apply_when_no_unoccupied,  "A flag to set whether or not to apply the subspace expansion scheme at all times or only when there are no unoccupied vectors.");
    BIND_RW_PROPERTY(cls, atdvp, bool, eval_but_dont_apply, "A flag to set whether to evaluate the metric for subspace expansion but not to apply the results. This should only be used for timing executation of the subspace expansion scheme.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, minimum_unoccupied, "The minimum number of unoccupied variables required at each subspace expansion step.  If fewer are detected, additional vectors will be added to reach this limit.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, maximum_bond_dimension, "The maximum bond dimension we can expand to through a subspace expansion step.");
    BIND_RW_PROPERTY(cls, atdvp, orthogonality::truncation_mode, truncation_mode, "The convention used for the subspace-expansion spawning criteria: truncation_mode.singular_values_truncation (the default) compares c*sqrt(lambda_s) against spawning_threshold/unoccupied_threshold; truncation_mode.weight_truncation compares c^2*lambda_s directly.");
    BIND_RW_PROPERTY(cls, atdvp, bool, adaptive_spawn_rank, "Whether the two-site energy-variance eigenpair request grows automatically while every computed direction survives the spawning threshold (default: True).");
    BIND_RW_PROPERTY(cls, atdvp, size_type, max_spawn_growth_rounds, "The maximum number of growth rounds performed by the adaptive spawn-rank loop; a round at most doubles the request, so this bounds the request at 2^max_spawn_growth_rounds times the configured value.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, max_spawn_krylov_dim, "User-fixed ceiling on the krylov subspace dimension the adaptive spawn-rank growth loop may enlarge to. This bounds only that loop's enlargement, not the configured base krylov dimension.");

    if constexpr (node_policy<_ttn>::has_selection)
    {
        BIND_RW_PROPERTY(cls, atdvp, bool, energy_variance_expansion_enabled, "Whether the two-site energy-variance subspace expansion criterion is applied (default: True). When False, only population/unoccupied-based expansion is used - useful for debugging bond-dimension growth, or for production runs that only want population-based expansion.");
        BIND_RW_PROPERTY(cls, atdvp, bool, freeze_sets, "Enable transient multiset set freezing for adaptive TDVP (disabled by default).");
        BIND_RW_PROPERTY(cls, atdvp, real_type, freeze_weight_relative_tolerance, "Relative current-weight threshold, scaled by total state weight.");
        BIND_RW_PROPERTY(cls, atdvp, real_type, freeze_weight_absolute_tolerance, "Absolute current-weight threshold.");
        BIND_RW_PROPERTY(cls, atdvp, real_type, freeze_predicted_relative_tolerance, "Relative predicted-weight growth threshold, scaled by total state weight.");
        BIND_RW_PROPERTY(cls, atdvp, real_type, freeze_predicted_absolute_tolerance, "Absolute predicted-weight growth threshold.");
        BIND_RW_PROPERTY(cls, atdvp, real_type, freeze_safety_factor, "Conservative multiplier applied to predicted set weight (must be at least one).");
        BIND_RW_PROPERTY(cls, atdvp, size_type, freeze_estimator_actions, "Number of Krylov lookahead actions used by the estimator (must be at least 1 whenever freeze_sets is enabled: weight-only freezing, with no lookahead, is not supported - a set with exactly zero current weight could never regain weight once frozen).");
        BIND_RW_PROPERTY(cls, atdvp, size_type, freeze_estimator_max_actions, "Largest order of the adaptive lookahead (default 0: the order is fixed at freeze_estimator_actions).  When it is above freeze_estimator_actions the estimator keeps adding Taylor terms, one effective-Hamiltonian action at the orthogonality centre each, until the newest term puts no more than the predicted-weight tolerance into any set whose weight would let it be frozen, or this many terms have been used.  A fixed order k cannot see a set more than k couplings away from the populated sets and freezes it at any tolerance.  Two caveats remain: the estimate is blind beyond this cap, and the tolerances are weights, so they bound errors in the populations only at the level of their square root.");
        BIND_RW_PROPERTY(cls, atdvp, size_type, freeze_buffer_distance, "Buffer veto depth for set freezing (default 1): a set within this many hops - over the Hamiltonian's set-coupling graph - of any weight-active set is never frozen, independent of the flux estimator, so a live ring of sets is maintained around the populated region and a transport front never runs into a frozen wall.  Depth m gives H^m connectivity without forming H^m; 0 disables the veto (the pre-buffer behaviour).");
        cls.def_property_readonly("frozen_set_mask", &atdvp::frozen_set_mask);
        cls.def_property_readonly("current_set_weights", &atdvp::current_set_weights);
        cls.def_property_readonly("predicted_set_weights", &atdvp::predicted_set_weights);
        cls.def_property_readonly("accumulated_neglected_weights", &atdvp::accumulated_neglected_weights, "Per-set error budget spent so far: the accumulated |predicted - current| weight change forgone over each set's current contiguous frozen episode.  A set is revived once safety_factor times this accumulation (plus the current step's neglected flux) would exceed the predicted tolerance, making freezing a controlled approximation with a per-set error bound.");
        cls.def_property_readonly("revived_set_mask", [](const atdvp &o) { return o.revived_set_mask(); }, "Mask of sets that transitioned frozen -> active on the most recent step.");
        cls.def_property("revival_neigenvalues",
                         [](const atdvp &o) { return o.revival_neigenvalues(); },
                         [](atdvp &o, size_type k) { o.set_revival_neigenvalues(k); },
                         "Eigenpair budget for the revival warm-start: on the first sweep after a set revives, the subspace-expansion eigensolver request for that set is boosted to this value (0, the default, disables the boost) so the revived set catches up in one targeted expansion instead of crawling at the ordinary per-step allowance.  The spawning threshold still gates every candidate vector.");
        cls.def_property_readonly("estimator_actions_requested", &atdvp::requested_estimator_actions);
        cls.def_property_readonly("estimator_actions_executed", &atdvp::executed_estimator_actions);
        cls.def_property_readonly("freeze_fast_path_used", &atdvp::freeze_fast_path_used);
        cls.def_property_readonly("number_frozen_sets", &atdvp::number_frozen_sets);
        cls.def_property_readonly("freeze_selection_id", &atdvp::freeze_selection_id);
    }

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_tdvp_adaptive(py::module &m, const std::string &label)
{
    using namespace ttns;
    init_tdvp_adaptive_generic<T, ttn_class, backend, _adaptive_one_site_tdvp>(m, label);
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_tdvp_onesite(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "one_site_tdvp_";
    init_tdvp_onesite<complex_type, ttn_class, backend>(m, name + "complex");
#ifdef BUILD_REAL_TTN
    init_tdvp_onesite<pyttn_real_type, ttn_class, backend>(m, name + "real");
#endif
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_tdvp_adaptive(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    const std::string name = python_bindings::state_binding_prefix<ttn_class<complex_type, backend>>() + "adaptive_one_site_tdvp_";
    init_tdvp_adaptive<complex_type, ttn_class, backend>(m, name + "complex");
#ifdef BUILD_REAL_TTN
    init_tdvp_adaptive<pyttn_real_type, ttn_class, backend>(m, name + "real");
#endif
}

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_tdvp_adaptive_ts_cost(py::module &m, const std::string &label)
{
    using namespace ttns;


    using atdvp = _subspace_two_site_cost_tdvp<T, backend, ttn_class>;
    using _ttn = ttn_class<T, backend>;
    using _sop = typename atdvp::env_type;

    using size_type = typename atdvp::size_type;
    using real_type = typename linalg::get_real_type<T>::type;

    auto cls = py::class_<atdvp>(m, label.c_str());

    using namespace python_bindings;
    bind_tdvp_fixed_chi(cls, std::string("twosite TDVP"));
    bind_sweeping_common<backend>(cls, std::string("twosite TDVP"));

    BIND_RW_PROPERTY(cls, atdvp, T, coefficient, "A coefficient used to scale the timestep.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, t, "The current time point reached by the integrator.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, dt, "The timestep used for integration of the dynamics.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, expmv_tol, "The tolerance used for the krylov subspace matrix exponential.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, krylov_steps, "The number of internal substeps used by the krylov subspace integrator for each real step.");
    BIND_RW_PROPERTY(cls, atdvp, bool, use_time_dependent_hamiltonian, "Whether or not to update the time variable of the Hamiltonian object throughout integration.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, subspace_eigensolver_tol, "The absolute tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, subspace_eigensolver_reltol, "The relative tolerance of the krylov subspace eigensolver used for subspace expansion.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, spawning_threshold, "The singular value threshold variable used to determine whether or not to spawn a new basis vector.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, unoccupied_threshold, "The variable used to determine whether or not to spawn a new basis vector based on the variables being occupied.");
    BIND_RW_PROPERTY(cls, atdvp, real_type, subspace_weighting_factor,  "A coefficient used to weight the importance of the second order contributions.  Taken as 1 for the DMRG algorithm.");
    BIND_RW_PROPERTY(cls, atdvp, bool, only_apply_when_no_unoccupied,  "A flag to set whether or not to apply the subspace expansion scheme at all times or only when there are no unoccupied vectors.");
    BIND_RW_PROPERTY(cls, atdvp, bool, eval_but_dont_apply, "A flag to set whether to evaluate the metric for subspace expansion but not to apply the results. This should only be used for timing executation of the subspace expansion scheme.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, minimum_unoccupied, "The minimum number of unoccupied variables required at each subspace expansion step.  If fewer are detected, additional vectors will be added to reach this limit.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, maximum_bond_dimension, "The maximum bond dimension we can expand to through a subspace expansion step.");
    BIND_RW_PROPERTY(cls, atdvp, orthogonality::truncation_mode, truncation_mode, "The convention used for the subspace-expansion spawning criteria: truncation_mode.singular_values_truncation (the default) compares c*sqrt(lambda_s) against spawning_threshold/unoccupied_threshold; truncation_mode.weight_truncation compares c^2*lambda_s directly.");
    BIND_RW_PROPERTY(cls, atdvp, bool, adaptive_spawn_rank, "Whether the two-site energy-variance eigenpair request grows automatically while every computed direction survives the spawning threshold (default: True).");
    BIND_RW_PROPERTY(cls, atdvp, size_type, max_spawn_growth_rounds, "The maximum number of growth rounds performed by the adaptive spawn-rank loop; a round at most doubles the request, so this bounds the request at 2^max_spawn_growth_rounds times the configured value.");
    BIND_RW_PROPERTY(cls, atdvp, size_type, max_spawn_krylov_dim, "User-fixed ceiling on the krylov subspace dimension the adaptive spawn-rank growth loop may enlarge to. This bounds only that loop's enlargement, not the configured base krylov dimension.");

    bind_dtype<T>(cls);
    bind_copyable(cls);
    bind_pickleable(cls);
}

#endif
