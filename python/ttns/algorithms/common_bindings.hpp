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
#ifndef PYTHON_BINDING_ALGORITHMS_COMMON_BINDINGS_HPP
#define PYTHON_BINDING_ALGORITHMS_COMMON_BINDINGS_HPP

#include "../../common_bindings.hpp"
#include "../../options_bindings.hpp"
#include <ttns_lib/ttn/node_policy.hpp>
#include <common/omp.hpp>

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>


namespace python_bindings
{
    // The prefix of the python names of the algorithm bindings for a kind of state: none for a ttn, "multiset_" for an ms_ttn.
    template <typename ttn_type>
    std::string state_binding_prefix()
    {
        const std::string kind = ttns::node_policy<ttn_type>::state_kind;
        return kind == "dense" ? std::string() : kind + "_";
    }

    inline void initialise_truncation_mode_enum(py::module &m)
    {
        using namespace ttns;
        py::enum_<orthogonality::truncation_mode>(m, "truncation_mode")
            .value("weight_truncation", orthogonality::truncation_mode::weight_truncation, "Compare the raw (squared-singular-value) weight against the threshold.")
            .value("singular_values_truncation", orthogonality::truncation_mode::singular_values_truncation, "Compare the singular value itself (the square root of the weight) against the threshold - the default, and the convention used by the c*sqrt(lambda_s) >= spawning_threshold subspace-expansion criterion.")
            .value("discarded_norm_truncation", orthogonality::truncation_mode::discarded_norm_truncation, "Drop the smallest singular values while the norm of everything dropped stays within the threshold (relative to the largest singular value when relative).  Only the ttnExpression truncations accept it.");
    }

    namespace docs
    {
        inline void add_AH_types(std::ostringstream& ss, const std::string& alg_name)
        {
            ss << ":param A: The Tree Tensor Network Object that will be optimised using the " + alg_name << " algorithm\n"
               << ":type A: ttn_complex\n"
               << ":param H: The Hamiltonian sop operator object\n"
               << ":type H: sop_operator_complex\n";
        }
        inline void add_init_types(std::ostringstream &ss, const std::string& alg_name, bool adaptive = false, bool tdvp = false)
        {
            add_AH_types(ss, alg_name);
            ss  << ":param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)\n"
                << ":type krylov_dim: int, optional\n";
            if(tdvp)
            {
                ss << ":param nstep: The number of internal krylov steps to perform perTDVP step. (Default: 1)\n"
                   << ":type nstep: int, optional\n";
            }
            if(adaptive)
            {
                ss << ":param subspace_krylov_dim: The subspace expansion based krylov subspace dimension. This is only used if expansion=\"subspace\". (Default: 6)\n"
                   << ":type subspace_krylov_dim: int, optional\n"
                   << ":param subspace_neigs: The number of eigenvalues to evaluate when performing the subspace steps. This is only used if expansion=\"subspace\". (Default: 2)\n"
                   << ":type subspace_neigs: int, optional\n";
            }
            ss  << ":param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms (and, for a multiset ttn, its sets) over, the deprecated num_threads and set_var_num_threads standing in for it.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)\n"
                << ":type nthreads: int, optional\n"
                << ":param kwargs: Any settable property of the engine, set after construction.\n"
                << "\n"
                << ".. note::\n"
                << "   This controls pyTTN's own openmp dispatch and is a per-object setting.  The thread count used *inside* the linked BLAS library is separate, genuinely process-wide state and is set with :func:`pyttn.set_blas_num_threads`.  It defaults to 1 on purpose: BLAS's own internal threading is uncoordinated with the dispatch-level parallelism above, and letting both thread at once oversubscribes the machine - for the matrix sizes typical here that is measurably slower in wall-clock time than leaving BLAS serial.\n"
                << ":param allocate_full: Which capacity the environment/Krylov/subspace-expansion/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events, so an adaptive run starting well below its cap does not pay full-capacity memory from step 0; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)\n"
                << ":type allocate_full: bool, optional\n"
                << "\n"
                << ".. note::\n"
                << "   A numpy array obtained from :func:`ttn.as_matrix` (or the equivalent node accessor) is a zero-copy view over that node's buffer.  Any bond growth - whether from an ordinary resize or a lazy-allocation grow-to-fit event - may reallocate the underlying buffer, at which point a previously obtained array no longer refers to live data.  Re-fetch the view after any operation that can grow the tree.\n";
        }
        inline std::string constructor(const std::string& alg_name, bool adaptive = false, bool tdvp = false)
        {
            std::ostringstream ss;
            ss << "Construct a new one-site " << alg_name << " object initialising all buffers needed to perform "<< alg_name << " on a Tree Tensor Network A, with Hamiltonian H.\n\n";
            add_init_types(ss, alg_name, adaptive, tdvp);
            return ss.str();
        }

        inline std::string initialise(const std::string& alg_name, bool adaptive = false, bool tdvp = false)
        {
            std::ostringstream ss;
            ss << "Construct a new one-site " << alg_name << " object initialising all buffers needed to perform "<< alg_name << " on a Tree Tensor Network A, with Hamiltonian H.\n\n";
            add_init_types(ss, alg_name, adaptive, tdvp);
            return ss.str();
        }

        inline std::string step(const std::string& alg_name)
        {
            std::ostringstream ss;
            ss << "Performs a single step of the " << alg_name << " algorithm.\n";
            add_AH_types(ss, alg_name);
            ss << ":param update_env: Whether or not to force an update of all environment tensor at the start of the update scheme.  (Default: False) \n"
               << ":type update_env: bool, optional\n";
            return ss.str();
        }

        inline std::string prepare_environment(const std::string& alg_name)
        {
            std::ostringstream ss;
            ss << "Update all environment tensors required to perform a " << alg_name << " sweep. \n ";
            add_AH_types(ss, alg_name);
            ss << ":param update_env: Whether or not to force an update of all environment tensor at the start of the update scheme.  (Default: False) \n"
               << ":type update_env: bool, optional\n";
            return ss.str();
        }

        inline std::string class_doc(const std::string& alg_name)
        {
            return "A class implementing the " + alg_name + " algorithm on trees.";
        }
    }

    template<typename Alg>
    void bind_sizing_full(py::class_<Alg>& cls)
    {
        cls.def(
            "sizing_full", [](const Alg &o){ return o.sizing_full(); },
            "The sizing basis actually resolved for the environment's dependent buffers by the last initialise(): True if they were reserved at the logical maximum, False if they were sized from A's physical capacity at initialise() time (and may since have grown).  This is the resolved value of the allocate_full ctor/initialise argument, not the argument itself - passing None resolves to A.allocate_full().");
    }

    // The visitor of the options an engine lists by calling g(name, doc, accessor) for each in options(g)
    template <typename Alg, typename Options>
    auto options_visitor(Options options)
    {
        return [options](Alg &o, const std::string &k, auto &&f)
        {
            bool found = false;
            options([&](const char *name, const char *, auto get){ if (!found && k == name){ f(get(o)); found = true; } });
            return found;
        };
    }

    // Bind every option an engine lists as a read/write property
    template <typename Alg, typename Options>
    void bind_options(py::class_<Alg> &cls, Options options)
    {
        const auto visit = options_visitor<Alg>(options);
        options([&](const char *name, const char *doc, auto){ bind_option(cls, name, doc, visit); });
    }

    template <typename ttn_type> struct state_backend;
    template <template <typename, typename> class ttn_class, typename T, typename backend> struct state_backend<ttn_class<T, backend>> { using type = backend; };

    // The thread count of an engine: nthreads, else the largest deprecated alias popped from kw, else the OpenMP thread count for a multiset ttn on the blas backend and 1
    template <typename ttn_type>
    size_t resolve_nthreads(std::optional<size_t> nthreads, py::kwargs &kw)
    {
        std::optional<size_t> legacy;
        for (const char *name : {"num_threads", "set_var_num_threads"})
        {
            py::object v = kw.attr("pop")(name, py::none());
            if (v.is_none()){continue;}
            if (PyErr_WarnEx(PyExc_DeprecationWarning, (std::string(name) + " is deprecated, use nthreads (one thread count for both the operator terms and the sets).").c_str(), 3) != 0){throw py::error_already_set();}
            legacy = std::max(legacy.value_or(0), py::int_(v).cast<size_t>());
        }
        if (nthreads){return *nthreads;}
        if (legacy){return *legacy;}
        const bool multiset_blas = std::string(ttns::node_policy<ttn_type>::state_kind) == "multiset" && std::is_same<typename state_backend<ttn_type>::type, linalg::blas_backend>::value;
        return multiset_blas ? static_cast<size_t>(std::max(1, static_cast<int>(omp_get_max_threads()))) : 1;
    }

    // The constructor of an engine from A, H and Args, its thread count resolved by resolve_nthreads and every other keyword set as one of the options it lists
    template <typename Alg, typename... Args, typename Options>
    auto init_engine(Options options, const std::string &what)
    {
        using ttn_type = typename Alg::ttn_type;
        return py::init([visit = options_visitor<Alg>(options), what](const ttn_type &A, const typename Alg::env_type &H, Args... args, std::optional<size_t> nthreads, std::optional<bool> allocate_full, py::kwargs kw)
        {
            const size_t n = resolve_nthreads<ttn_type>(nthreads, kw);
            auto o = std::make_unique<Alg>(A, H, args..., n, allocate_full);
            set_options(kw, [&](const std::string &k, auto &&f){ return visit(*o, k, f); }, what);
            return o;
        });
    }

    // The options of every sweeping engine
    template <typename G>
    void sweep_options(G &&g)
    {
        g("freeze_saturated_nodes", "Whether nodes whose bond dimension fully saturates the true Hilbert-space dimension of the subtree they root are treated as fixed, gauge-only basis transforms and skipped during sweeps (exact, not an approximation). (Default: True)", [](auto &o) -> auto & { return o.freeze_saturated_nodes(); });
    }

    // The options of the time step of a TDVP engine
    template <typename G>
    void tdvp_options(G &&g)
    {
        g("coefficient", "A coefficient used to scale the timestep.", [](auto &o) -> auto & { return o.coefficient(); });
        g("t", "The current time point reached by the integrator.", [](auto &o) -> auto & { return o.t(); });
        g("dt", "The timestep used for integration of the dynamics.", [](auto &o) -> auto & { return o.dt(); });
        g("expmv_tol", "The tolerance used for the krylov subspace matrix exponential.", [](auto &o) -> auto & { return o.expmv_tol(); });
        g("krylov_steps", "The number of internal substeps used by the krylov subspace integrator for each real step.", [](auto &o) -> auto & { return o.krylov_steps(); });
        g("use_time_dependent_hamiltonian", "Whether or not to update the time variable of the Hamiltonian object throughout integration.", [](auto &o) -> auto & { return o.use_time_dependent_hamiltonian(); });
    }

    // The options of the local eigensolver of a DMRG engine
    template <typename G>
    void eigensolver_options(G &&g)
    {
        g("restarts", "The number of restarts to use in the krylov subspace eigensolver.", [](auto &o) -> auto & { return o.restarts(); });
        g("eigensolver_tol", "The absolute tolerance of the krylov subspace eigensolver.", [](auto &o) -> auto & { return o.eigensolver_tol(); });
        g("eigensolver_reltol", "The relative tolerance of the krylov subspace eigensolver.", [](auto &o) -> auto & { return o.eigensolver_reltol(); });
    }

    // The options of the shifted inverse of a shift-invert DMRG engine
    template <typename G>
    void shift_invert_options(G &&g)
    {
        g("shift", "The spectral shift: each local solve targets the eigenvalue of the effective operator nearest to -shift.", [](auto &o) -> auto & { return o.shift(); });
        g("linear_solver_tol", "The relative residual tolerance of the BiCGSTAB(l) linear solver used to apply the shifted inverse: a solve is converged when ||b - A x|| <= tol ||b||.  A solve whose residual stagnates above this returns its best iterate (see require_converged_solves).", [](auto &o) -> auto & { return o.linear_solver_tol(); });
        g("linear_solver_max_iter", "The maximum number of BiCGSTAB(l) iterations per shifted-inverse application.", [](auto &o) -> auto & { return o.linear_solver_max_iter(); });
        g("require_converged_solves", "Whether an unconverged linear solve raises an error (True) or its best iterate is used (False).", [](auto &o) -> auto & { return o.require_converged_solves(); });
    }

    // The options of the subspace expansion of an adaptive engine, with the operator padding of a single set state
    template <typename Alg, typename G>
    void expansion_options(G &&g)
    {
        g("subspace_eigensolver_tol", "The absolute tolerance of the krylov subspace eigensolver used for subspace expansion.", [](auto &o) -> auto & { return o.subspace_eigensolver_tol(); });
        g("subspace_eigensolver_reltol", "The relative tolerance of the krylov subspace eigensolver used for subspace expansion.", [](auto &o) -> auto & { return o.subspace_eigensolver_reltol(); });
        g("spawning_threshold", "The singular value threshold variable used to determine whether or not to spawn a new basis vector.", [](auto &o) -> auto & { return o.spawning_threshold(); });
        g("unoccupied_threshold", "The variable used to determine whether or not to spawn a new basis vector based on the variables being occupied.", [](auto &o) -> auto & { return o.unoccupied_threshold(); });
        g("subspace_weighting_factor", "A coefficient used to weight the importance of the second order contributions.  Taken as 1 for the DMRG algorithm.", [](auto &o) -> auto & { return o.subspace_weighting_factor(); });
        g("only_apply_when_no_unoccupied", "A flag to set whether or not to apply the subspace expansion scheme at all times or only when there are no unoccupied vectors.", [](auto &o) -> auto & { return o.only_apply_when_no_unoccupied(); });
        g("eval_but_dont_apply", "A flag to set whether to evaluate the metric for subspace expansion but not to apply the results. This should only be used for timing executation of the subspace expansion scheme.", [](auto &o) -> auto & { return o.eval_but_dont_apply(); });
        g("energy_variance_expansion_enabled", "Whether the two-site energy-variance subspace expansion criterion is applied (default: True). When False, only population/unoccupied-based expansion is used - useful for debugging bond-dimension growth, or for production runs that only want population-based expansion.", [](auto &o) -> auto & { return o.energy_variance_expansion_enabled(); });
        g("minimum_unoccupied", "The minimum number of unoccupied variables required at each subspace expansion step.  If fewer are detected, additional vectors will be added to reach this limit.", [](auto &o) -> auto & { return o.minimum_unoccupied(); });
        g("maximum_bond_dimension", "The maximum bond dimension we can expand to through a subspace expansion step.", [](auto &o) -> auto & { return o.maximum_bond_dimension(); });
        g("truncation_mode", "The convention used for the subspace-expansion spawning criteria: truncation_mode.singular_values_truncation (the default) compares c*sqrt(lambda_s) against spawning_threshold/unoccupied_threshold; truncation_mode.weight_truncation compares c^2*lambda_s directly.", [](auto &o) -> auto & { return o.truncation_mode(); });
        g("adaptive_spawn_rank", "Whether the two-site energy-variance eigenpair request grows automatically while every computed direction survives the spawning threshold (default: True).", [](auto &o) -> auto & { return o.adaptive_spawn_rank(); });
        g("max_spawn_growth_rounds", "The maximum number of growth rounds performed by the adaptive spawn-rank loop; a round at most doubles the request, so this bounds the request at 2^max_spawn_growth_rounds times the configured value.", [](auto &o) -> auto & { return o.max_spawn_growth_rounds(); });
        g("max_spawn_krylov_dim", "User-fixed ceiling on the krylov subspace dimension the adaptive spawn-rank growth loop may enlarge to. This bounds only that loop's enlargement, not the configured base krylov dimension.", [](auto &o) -> auto & { return o.max_spawn_krylov_dim(); });
        if constexpr (!ttns::node_policy<typename Alg::ttn_type>::has_selection)
        {
            g("operator_padding", "Whether the subspace expansion adds one state from the operator acting on the receiving node to a bond that the two-site energy variance cannot grow because the node on its other side holds no more states (as in a bond dimension one product state) or the bond has dimension one (default: True).  Single set states only.", [](auto &o) -> auto & { return o.operator_padding(); });
        }
    }

    // The options of the set freezing of a multiset adaptive TDVP engine
    template <typename G>
    void freeze_options(G &&g)
    {
        g("freeze_sets", "Enable transient multiset set freezing for adaptive TDVP (disabled by default).", [](auto &o) -> auto & { return o.freeze_sets(); });
        g("freeze_weight_relative_tolerance", "Relative current-weight threshold, scaled by total state weight.", [](auto &o) -> auto & { return o.freeze_weight_relative_tolerance(); });
        g("freeze_weight_absolute_tolerance", "Absolute current-weight threshold.", [](auto &o) -> auto & { return o.freeze_weight_absolute_tolerance(); });
        g("freeze_predicted_relative_tolerance", "Relative predicted-weight growth threshold, scaled by total state weight.", [](auto &o) -> auto & { return o.freeze_predicted_relative_tolerance(); });
        g("freeze_predicted_absolute_tolerance", "Absolute predicted-weight growth threshold.", [](auto &o) -> auto & { return o.freeze_predicted_absolute_tolerance(); });
        g("freeze_safety_factor", "Conservative multiplier applied to predicted set weight (must be at least one).", [](auto &o) -> auto & { return o.freeze_safety_factor(); });
        g("freeze_estimator_actions", "Number of Krylov lookahead actions used by the estimator (must be at least 1 whenever freeze_sets is enabled: weight-only freezing, with no lookahead, is not supported - a set with exactly zero current weight could never regain weight once frozen).", [](auto &o) -> auto & { return o.freeze_estimator_actions(); });
        g("freeze_estimator_max_actions", "Largest order of the adaptive lookahead (default 0: the order is fixed at freeze_estimator_actions).  When it is above freeze_estimator_actions the estimator keeps adding Taylor terms, one effective-Hamiltonian action at the orthogonality centre each, until the newest term puts no more than the predicted-weight tolerance into any set whose weight would let it be frozen, or this many terms have been used.  A fixed order k cannot see a set more than k couplings away from the populated sets and freezes it at any tolerance.  Two caveats remain: the estimate is blind beyond this cap, and the tolerances are weights, so they bound errors in the populations only at the level of their square root.", [](auto &o) -> auto & { return o.freeze_estimator_max_actions(); });
        g("freeze_buffer_distance", "Buffer veto depth for set freezing (default 1): a set within this many hops - over the Hamiltonian's set-coupling graph - of any weight-active set is never frozen, independent of the flux estimator, so a live ring of sets is maintained around the populated region and a transport front never runs into a frozen wall.  Depth m gives H^m connectivity without forming H^m; 0 disables the veto (the pre-buffer behaviour).", [](auto &o) -> auto & { return o.freeze_buffer_distance(); });
        g("revival_neigenvalues", "Eigenpair budget for the revival warm-start: on the first sweep after a set revives, the subspace-expansion eigensolver request for that set is boosted to this value (0, the default, disables the boost) so the revived set catches up in one targeted expansion instead of crawling at the ordinary per-step allowance.  The spawning threshold still gates every candidate vector.",
          [](auto &o){ return make_setter_option(o.revival_neigenvalues(), [&o](size_t n){ o.set_revival_neigenvalues(n); }); });
    }

    template<typename backend, typename Alg>
    void bind_sweeping_common(py::class_<Alg>& cls, const std::string& alg_name)
    {
        using _ttn = typename Alg::ttn_type;
        using _sop = typename Alg::env_type;


        cls.def("clear", &Alg::clear, "Clear all internal buffers of the sweeping object.");
        cls.def("step", [](Alg &o, _ttn &A, _sop &sop, bool update_environment = false){ return o(A, sop, update_environment); },
            py::arg(), py::arg(), py::arg("update_env") = false, docs::step(alg_name).c_str());
        cls.def("__call__", [](Alg &o, _ttn &A, _sop &sop, bool update_environment = false){ return o(A, sop, update_environment); },
            py::arg(), py::arg(), py::arg("update_env") = false, docs::step(alg_name).c_str());
        cls.def("prepare_environment", &Alg::prepare_environment, py::arg(), py::arg(), py::arg("attempt_expansion") = false, docs::prepare_environment(alg_name).c_str());
        cls.def("backend", [](const Alg &){ return linalg::traits<backend>::label(); });

        bind_sizing_full(cls);

        cls.doc() = docs::class_doc(alg_name).c_str();
    }


}

#endif // PYTHON_BINDING_ALGORITHMS_COMMON_BINDINGS_HPP