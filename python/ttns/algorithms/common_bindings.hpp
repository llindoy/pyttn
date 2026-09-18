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

#include <cstdint>
#include <map>
#include <string>
#include <type_traits>


namespace python_bindings
{
    inline void initialise_truncation_mode_enum(py::module &m)
    {
        using namespace ttns;
        py::enum_<orthogonality::truncation_mode>(m, "truncation_mode")
            .value("weight_truncation", orthogonality::truncation_mode::weight_truncation, "Compare the raw (squared-singular-value) weight against the threshold.")
            .value("singular_values_truncation", orthogonality::truncation_mode::singular_values_truncation, "Compare the singular value itself (the square root of the weight) against the threshold - the default, and the convention used by the c*sqrt(lambda_s) >= spawning_threshold subspace-expansion criterion.")
            .value("second_order_truncation", orthogonality::truncation_mode::second_order_truncation, "Second-order variant of the weight-based comparison.")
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
            ss  << ":param num_threads: The number of openmp threads to be used for parallelising over the Hamiltonian sum in the solver. (Default: 1)\n"
                << ":type num_threads: int, optional\n"
                << ":param set_var_num_threads: The number of openmp threads to be used for parallelising over the set by the solver. (Default: 1)\n"
                << ":type set_var_num_threads: int, optional\n"
                << "\n"
                << ".. note::\n"
                << "   Both of the above control pyTTN's own openmp dispatch and are per-object settings.  The thread count used *inside* the linked BLAS library is separate, genuinely process-wide state and is set with :func:`pyttn.set_blas_num_threads`.  It defaults to 1 on purpose: BLAS's own internal threading is uncoordinated with the dispatch-level parallelism above, and letting both thread at once oversubscribes the machine - for the matrix sizes typical here that is measurably slower in wall-clock time than leaving BLAS serial.\n"
                << ":param allocate_full: Which capacity the environment/Krylov/subspace-expansion/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events, so an adaptive run starting well below its cap does not pay full-capacity memory from step 0; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)\n"
                << ":type allocate_full: bool, optional\n"
                << ":param term_batch_size: Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path used throughout by default; values greater than 1 route dense/sparse site, single-particle-operator, mean-field and two-site-variance evaluation through the batched primitives instead. This may also be changed after construction via the read/write :attr:`term_batch_size` property, which takes effect immediately (a synchronous buffer reallocation), not lazily deferred to the next :meth:`prepare_environment`. (Default: 1)\n"
                << ":type term_batch_size: int, optional\n"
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

    /*
     * The lazy-allocation diagnostics and batching knob every sweeping
     * algorithm class exposes (dmrg/tdvp/shift-invert-dmrg via
     * bind_sweeping_common, als directly - als.tpp does not call
     * bind_sweeping_common because it does not want the cuda residency
     * counters below).  Read only: capacity_growth_events and
     * synced_capacity report what the grow_to_fit machinery has actually done
     * (zero growth events / synced_capacity == the construction-time capacity
     * for the whole of a fully allocated run); sizing_full reports the basis
     * the environment buffers were last resolved to, i.e. the value the
     * object's own allocate_full ctor/initialise argument resolved to once
     * value_or(A.allocate_full()) was applied.  Read/write: term_batch_size
     * mirrors the object's own trailing term_batch_size ctor/initialise
     * argument (see docs::add_init_types) and, unlike allocate_full, can also
     * be changed afterwards - the change takes effect immediately (a
     * synchronous reallocation of the environment's term-batch buffers when
     * already initialised), not lazily deferred to the next
     * prepare_environment() call.
     */
    template<typename Alg>
    void bind_lazy_allocation_diagnostics(py::class_<Alg>& cls)
    {
        cls.def(
            "capacity_growth_events", [](const Alg &o){ return o.capacity_growth_events(); },
            "The number of times grow_to_fit has had to grow one of this object's dependent buffers since initialise() (or the last load()).  Zero for the whole of a fully allocated (allocate_full=True) run.");
        cls.def(
            "synced_capacity", [](const Alg &o){ return o.synced_capacity(); },
            "The (maxcapacity, buffer_maxcapacity) pair this object's dependent buffers are currently sized for, as a 2-tuple - maxcapacity is a MAX over nodes of one set slice's physical capacity, buffer_maxcapacity a MAX over nodes of the SUM over that node's sets (the two coincide for a single-set ttn).");
        cls.def(
            "sizing_full", [](const Alg &o){ return o.sizing_full(); },
            "The sizing basis actually resolved for the environment's dependent buffers by the last initialise(): True if they were reserved at the logical maximum, False if they were sized from A's physical capacity at initialise() time (and may since have grown).  This is the resolved value of the allocate_full ctor/initialise argument, not the argument itself - passing None resolves to A.allocate_full().");
        cls.def_property(
            "term_batch_size",
            [](const Alg &o){ return o.term_batch_size(); },
            [](Alg &o, typename Alg::size_type b){ o.set_term_batch_size(b); },
            "Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path; values greater than 1 route dense/sparse site, single-particle-operator, mean-field and two-site-variance evaluation through the batched primitives instead. Setting this takes effect immediately - a synchronous reallocation of the environment's term-batch buffers - rather than being deferred to the next prepare_environment() call.");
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

        BIND_RW_PROPERTY(cls, Alg, bool, freeze_saturated_nodes, "Whether nodes whose bond dimension fully saturates the true Hilbert-space dimension of the subtree they root are treated as fixed, gauge-only basis transforms and skipped during sweeps (exact, not an approximation). (Default: True)");

        bind_lazy_allocation_diagnostics(cls);

#ifdef PYTTN_BUILD_CUDA
        /*
         * The residency registry's process-wide counters, cuda only.  The
         * placement policy itself lives on the state (ttn/ms_ttn) rather than
         * here - a sweep only applies whatever policy the state it is handed
         * carries - but the counters are process wide, so a sweep is as good a
         * place as any to read them from.
         */
        if constexpr (std::is_same<backend, linalg::cuda_backend>::value)
        {
            cls.def(
                "residency_stats", [](const Alg &o)
                {
                    const auto s = o.residency_stats();
                    std::map<std::string, std::uint64_t> r;
                    r["bytes_host_to_device"] = s.bytes_host_to_device;
                    r["bytes_device_to_host"] = s.bytes_device_to_host;
                    r["n_syncs"] = s.n_syncs;
                    r["scratch_crossings"] = s.scratch_crossings;
                    r["slow_resolutions"] = s.slow_resolutions;
                    r["cache_hits"] = s.cache_hits;
                    //short names, as read by the benchmark drivers
                    r["bytes_h2d"] = s.bytes_host_to_device;
                    r["bytes_d2h"] = s.bytes_device_to_host;
                    //retained so that drivers written against the previous counters keep working
                    r["scoped_fast"] = s.cache_hits;
                    r["host_fast"] = 0;
                    return r; },
                "The residency registry's cumulative transfer and lookup counters (process wide, not per object), as a dict with the keys \"bytes_h2d\"/\"bytes_host_to_device\", \"bytes_d2h\"/\"bytes_device_to_host\", \"n_syncs\" (host <-> device transfers, each of which synchronises the device), \"scratch_crossings\" (cross side reads of scratch buffers), \"slow_resolutions\" (lookups that took the registry lock) and \"cache_hits\" (lookups answered from the thread local cache).  \"scoped_fast\" (= \"cache_hits\") and \"host_fast\" (= 0) are kept for backwards compatibility.");

            cls.def(
                "reset_residency_stats", [](Alg &o)
                { o.reset_residency_stats(); },
                "Zero the residency registry's transfer counters.");
        }
#endif

        cls.doc() = docs::class_doc(alg_name).c_str();
    }


}

#endif // PYTHON_BINDING_ALGORITHMS_COMMON_BINDINGS_HPP