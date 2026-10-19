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

#include <linalg/linalg.cuh>
#include "../../linalg/backend.hpp"
#include "../../linalg/host_svd_cost_dict.hpp"
#include "../../linalg/grouped_gemm_probe.hpp"
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace
{
    // The mixed_residency_decompositions/decomposition_costs pair of backend.initialise.
    // `None` deliberately does nothing at all, leaving the process wide route in whatever
    // state it has; an explicit True opts into the caller's constants or, if none are given,
    // a calibration of them on this device, and an explicit False forces the route off.
    void configure_mixed_residency_decompositions(std::optional<bool> mixed, const std::optional<py::dict> &costs)
    {
        if (mixed.has_value() && !(*mixed))
        {
            if (costs.has_value())
            {
                throw std::invalid_argument("decomposition_costs was given together with mixed_residency_decompositions=False, which turns the route the constants belong to off - pass one or the other");
            }
            linalg::host_svd_costs().enabled = false;
            return;
        }
        if (costs.has_value())
        {
            pyttn_host_svd_costs::apply(*costs);
            if (mixed.has_value()){linalg::host_svd_costs().enabled = true;}
            return;
        }
        if (mixed.has_value())
        {
            linalg::host_svd_costs().enabled = true;
            linalg::calibrate_host_svd_costs();
        }
    }
} // namespace

void initialise_cuda_backend(py::module &m)
{
    using namespace linalg;

    using size_type = typename linalg::traits<cuda_backend>::size_type;

    // the placement crossovers are calibrated on the device the first time they are read
    linalg::detail::host_svd_state_data().placement_calibration = []() { return linalg::calibrate_placement(); };

    py::class_<cuda_environment>(m, "environment")
        .def(py::init(), "Default construct an empty cuda environment.")
        .def(py::init<int, int>(), R"mydelim(
            Construct a cuda environment specifying the device id and number of streams

            :param device_id: The cuda device index
            :type device_id: int
            :param nstreams: The number of cuda streams to use
            :type nstreams: int
            )mydelim")
        .def("init", &cuda_environment::init, py::arg(), py::arg("nstreams") = 1, py::arg("non_blocking_streams") = false, R"mydelim(
            Construct a cuda environment specifying the device id and number of streams

            :param device_id: The cuda device index
            :type device_id: int
            :param nstreams: The number of cuda streams to use
            :type nstreams: int, Optional
            :param non_blocking_streams: Whether to create every stream, index 0 included, as a
                non blocking stream rather than using the legacy default (null) stream for index 0.
                This is required for work issued to different streams to genuinely overlap, but it
                removes the implicit ordering that the backend's remaining null stream cudaMemcpy
                calls rely on, so it is opt in. (Default: False)
            :type non_blocking_streams: bool, Optional
            )mydelim")
        .def("destroy", &cuda_environment::destroy, R"mydelim(
            Destroys the cuda environment object deallocating any internal memory.
            )mydelim")
        .def("is_initialised", &cuda_environment::is_initialised, R"mydelim(
            :returns: Whether or not the cuda_environment object has been successfully initialised.
            "rtype: bool
            )mydelim")
        .def("non_blocking_streams", &cuda_environment::non_blocking_streams, R"mydelim(
            :returns: Whether the environment's streams were created as non blocking streams.
            :rtype: bool
            )mydelim")
        .def("nstreams", &cuda_environment::nstreams, R"mydelim(
            :returns: The number of cuda streams held by the environment.
            :rtype: int
            )mydelim")
        .def("stream_synchronise", [](const cuda_environment &e, py::object id)
             {
                if(id.is_none()){ e.stream_synchronise(); }
                else { e.stream_synchronise(id.cast<cuda_environment::size_type>()); } }, py::arg("id") = py::none(), R"mydelim(
            Wait for the work queued on one of the environment's streams to complete.  In contrast
            to backend.synchronise() this does not act as a whole device barrier.

            :param id: The stream index to wait on, or None for the calling thread's current stream. (Default: None)
            :type id: int, Optional
            )mydelim")
        .def("synchronise_all_streams", &cuda_environment::synchronise_all_streams, R"mydelim(
            Wait for the work queued on every stream held by the environment to complete.
            )mydelim")
        .def_static("number_of_devices", &cuda_environment::number_of_devices, R"mydelim(
            :returns: The number of cuda devices available on the system
            :rtype: int
        )mydelim")
        .def("list_devices", []()
             {
                std::ostringstream oss;
                cuda_environment::list_devices(oss);
                return oss.str(); }, R"mydelim(
            :returns: A string of the cuda_environmen properties
            :rtype: str
            )mydelim")
        .def("__str__", [](const cuda_environment &o)
             {
                std::ostringstream oss;
                oss << o;
                return oss.str(); }, R"mydelim(
            :returns: A string of the cuda_environmen properties
            :rtype: str
            )mydelim");

    // expose the ttn node class.  This is our core tensor network object.
    py::class_<cuda_backend>(m, "backend")
        .def_static("environment", &cuda_backend::environment, py::return_value_policy::reference, R"mydelim(
            Access the cuda environment parameters bound to the backend object.
            )mydelim")
        .def_static("initialise", [](size_type device_id, size_type nstreams, bool non_blocking_streams, std::optional<bool> mixed_residency_decompositions, std::optional<py::dict> decomposition_costs)
                    {
                        cuda_backend::initialise(device_id, nstreams, non_blocking_streams);
                        // the placement crossovers belong to the device: calibrate them again on this one
                        auto &state = linalg::detail::host_svd_state_data();
                        if (state.placement_enabled){state.placement_pending.store(true);}
                        configure_mixed_residency_decompositions(mixed_residency_decompositions, decomposition_costs);
                    }, py::arg("device_id") = 0, py::arg("nstreams") = 1, py::arg("non_blocking_streams") = false, py::arg("mixed_residency_decompositions") = py::none(), py::arg("decomposition_costs") = py::none(), R"mydelim(
            Initialise cuda backend passing a user defined environment object.

            :param device_id: The device id used for the cuda backend (Default: 0)
            :type device_id: int, optional
            :param nstreams: The maximum number of streams to use (Default: 1)
            :type nstreams: int, optional
            :param non_blocking_streams: Whether to create every stream, index 0 included, as a
                non blocking stream rather than using the legacy default (null) stream for index 0.
                This is required for work issued to different streams to genuinely overlap, but it
                removes the implicit ordering that the backend's remaining null stream cudaMemcpy
                calls rely on, so it is opt in. (Default: False)
            :type non_blocking_streams: bool, optional
            :param mixed_residency_decompositions: Whether the decomposition step of a device
                node may run on the host when the cost model predicts LAPACK beats cuSOLVER for
                it, the node's data moving to the host for that step - the route of
                :func:`pyttn.set_host_svd`.  ``None``, the default, leaves the route exactly
                as it is (its own default being disabled); ``False`` forces it off; ``True``
                enables it and, if ``decomposition_costs`` is not given, spends about a second
                refitting the machine dependent constants of the cost model on this device, a fit
                that is logged at info level and can be read back with
                :meth:`decomposition_costs`. (Default: None)
            :type mixed_residency_decompositions: bool, optional
            :param decomposition_costs: The constants of that cost model, as the dict
                :meth:`decomposition_costs` (equivalently :func:`pyttn.get_host_svd_costs`)
                returns and :func:`pyttn.set_host_svd_costs` takes - any subset of the thirteen
                keys, the rest left alone.  Given together with
                ``mixed_residency_decompositions=True`` these replace the calibration; given on
                their own they are applied without changing whether the route is enabled.  It is
                an error to give them with ``mixed_residency_decompositions=False``. (Default: None)
            :type decomposition_costs: dict, optional
            )mydelim")
        .def_static("destroy", &cuda_backend::destroy, R"mydelim(
            Clear the cuda_backend object.   Free any resources allocated.
            )mydelim")
        .def_static("device_properties", []()
                    {
                std::ostringstream oss;
                cuda_backend::device_properties(oss);
                return oss.str(); }, R"mydelim(
            :returns: A string of the cuda device properties
            :rtype: str
            )mydelim")
        .def_static("nstreams", &cuda_backend::nstreams, R"mydelim(
            :returns: The number of cuda streams the backend was initialised with.
            :rtype: int
            )mydelim")
        .def_static("non_blocking_streams", &cuda_backend::non_blocking_streams, R"mydelim(
            :returns: Whether the backend's streams were created as non blocking streams.
            :rtype: bool
            )mydelim")
        .def_static("stream_id", &cuda_backend::stream_id, R"mydelim(
            :returns: The stream index currently selected on the calling thread (default: 0).
            :rtype: int
            )mydelim")
        .def_static("set_stream_id", &cuda_backend::set_stream_id, py::arg("id"), R"mydelim(
            Select a stream, and its associated cublas/cusolver/cusparse handles, for use by
            subsequent operations on the calling thread.  This selection is per-thread, so
            different threads may select different streams concurrently.

            :param id: The stream index to select, in ``[0, nstreams())``.
            :type id: int
            )mydelim")
        .def_static("reset_stream_id", &cuda_backend::reset_stream_id, R"mydelim(
            Reset the calling thread's selected stream back to stream 0.
            )mydelim")
        .def_static("mixed_residency_decompositions", []()
                    { return linalg::host_svd_costs().enabled; }, R"mydelim(
            :returns: Whether a small dense singular value decomposition may be served on the host, the state the ``mixed_residency_decompositions`` argument of initialise sets (and :func:`pyttn.get_host_svd` reads).
            :rtype: bool
            )mydelim")
        .def_static("decomposition_costs", []()
                    { return pyttn_host_svd_costs::to_dict(); }, R"mydelim(
            The constants of the cost model that places each dense singular value decomposition
            on the device or on the host, as they stand.  The same dict as
            :func:`pyttn.get_host_svd_costs`.

            :returns: The cost model constants, plus the enabled flag
            :rtype: dict
            )mydelim")
        .def_static("calibrate_decomposition_costs", []()
                    {
                        const auto r = linalg::calibrate_host_svd_costs();
                        py::dict d = pyttn_host_svd_costs::to_dict();
                        d["calibration_ok"] = py::bool_(r.ok);
                        d["calibration_seconds"] = py::float_(r.seconds);
                        d["calibration_message"] = py::str(r.message);
                        return d;
                    }, R"mydelim(
            Run the calibration of ``initialise(mixed_residency_decompositions=True)`` now,
            against the device this process is already on, and install the result.  Only the
            machine dependent fixed costs, coefficients and bus bandwidth are fitted; a route
            whose probes come out degenerate keeps its shipped constants and is named in the
            message.

            :returns: The constants now in force, plus ``calibration_ok``, ``calibration_seconds`` and ``calibration_message``
            :rtype: dict
            )mydelim");
}

// controls and counters of the cuTENSOR plan cache
void initialise_plan_cache_cuda(py::module &m)
{
    m.def(
        "plan_cache_stats", []()
        {
            auto s = linalg::cuda_backend::environment().plan_cache_statistics();
            std::map<std::string, std::uint64_t> r;
            r["hits"] = s.hits;
            r["misses"] = s.misses;
            r["evictions"] = s.evictions;
            r["size"] = s.size;
            r["bytes_workspace_limit"] = s.bytes_workspace_limit;
            return r; },
        R"mydelim(
        :returns: The cumulative counters of the cuTENSOR plan cache, as a dict with the
            keys "hits", "misses", "evictions", "size" (live cached plans) and
            "bytes_workspace_limit" (the workspaceSizeLimit new plans are currently built
            under).
        :rtype: dict
        )mydelim");

    m.def(
        "reset_plan_cache_stats", []()
        { linalg::cuda_backend::environment().reset_plan_cache_statistics(); }, R"mydelim(
        Zero the plan cache's hit/miss/eviction counters, leaving the cached plans
        themselves alone.
        )mydelim");

    m.def(
        "set_plan_cache_capacity", [](std::size_t entries)
        { linalg::cuda_backend::environment().set_plan_cache_capacity(entries); },
        py::arg("entries"), R"mydelim(
        Set the plan cache's LRU capacity, evicting the least recently used plans if it
        now holds more than requested.

        :param entries: The maximum number of distinct plans to keep cached.  Clamped to
            at least 1.  The process default is 4096.
        :type entries: int
        )mydelim");

    m.def(
        "set_plan_workspace_limit", [](std::size_t bytes)
        { linalg::cuda_backend::environment().set_plan_workspace_limit(bytes); },
        py::arg("bytes"), R"mydelim(
        Set the workspaceSizeLimit that subsequently built plans are created under.

        This limit is part of the plan cache key, so raising or lowering it does not hand
        back plans built under the old limit: existing entries stay cached and reachable,
        and the new limit only takes effect for shapes not already resident in the cache.

        :param bytes: The workspace limit, in bytes.  0 (the process default) reproduces
            the historical behaviour, under which the permutation path hard coded 0.
        :type bytes: int
        )mydelim");

    m.def(
        "clear_plan_cache", []()
        { linalg::cuda_backend::environment().clear_plans(); }, R"mydelim(
        Destroy every cached cuTENSOR plan, and the descriptors each one owns.  Does not
        touch the hit/miss/eviction counters - see :func:`reset_plan_cache_stats` for
        those.
        )mydelim");
}

// the size limits under which the products of a grouped gemm (the batched multiset actions and environment updates) go to the
// small-problem kernel rather than cuBLAS, and the test hook of the grouped gemm
void initialise_grouped_gemm_cuda(py::module &m)
{
    m.def(
        "set_grouped_gemm_limits", [](std::optional<std::size_t> max_dim, std::optional<std::size_t> max_work)
        {
            auto &l = linalg::grouped_gemm_small_limits();
            if (max_dim.has_value()){l.max_dim = *max_dim;}
            if (max_work.has_value()){l.max_work = *max_work;}
        },
        py::arg("max_dim") = py::none(), py::arg("max_work") = py::none(), R"mydelim(
        Set the size limits under which a product of a grouped gemm (the batched multiset site and bond actions and environment
        updates) is computed by the small-problem kernel, all such products of one step in one launch, rather than by cuBLAS.  A
        product is small when each of m, n and k is at most max_dim and m*n*k is at most max_work; an output summing several
        products is small when all of them are.  A limit left as None is unchanged.  0 for either sends every product to cuBLAS.

        :param max_dim: The largest m, n and k of a small product (Default: 2**30, i.e. no cap)
        :type max_dim: int, optional
        :param max_work: The largest m*n*k of a small product (Default: 2097152)
        :type max_work: int, optional
        )mydelim");

    m.def(
        "get_grouped_gemm_limits", []()
        {
            const auto &l = linalg::grouped_gemm_small_limits();
            std::map<std::string, std::size_t> r;
            r["max_dim"] = l.max_dim;
            r["max_work"] = l.max_work;
            return r; },
        R"mydelim(
        :returns: The size limits of the small-problem grouped gemm kernel, as a dict with the keys "max_dim" and "max_work".
        :rtype: dict
        )mydelim");

    pyttn_grouped_gemm_probe::bind<linalg::cuda_backend>(m);
}
