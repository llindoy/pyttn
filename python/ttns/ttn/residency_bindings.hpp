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

#ifndef PYTHON_BINDING_TTN_RESIDENCY_BINDINGS_HPP
#define PYTHON_BINDING_TTN_RESIDENCY_BINDINGS_HPP

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

#include <linalg/backends/compute_scope.hpp>
#include <ttns_lib/ttn/placement_profile.hpp>

#include <memory>
#include <vector>

namespace py = pybind11;

/*
 * The heterogeneous residency placement policy, as seen from python.
 *
 * The policy lives on the state (ttn/ms_ttn), not on the algorithm that
 * sweeps it: a node with at least gpu_threshold tensor elements is placed on
 * the device, one with fewer than gpu_return_threshold on the host, and every
 * engine that touches the state opens that node's scope around the work it
 * does there.  A threshold of zero stamps no placement at all, so every node
 * runs on the device; an unset one takes the calibrated default.
 *
 * These are bound for both backends rather than for cuda alone so that user
 * code and tests do not have to branch on the backend to read them: on blas
 * every getter answers the single-memory-space value (0 / "none") and the only
 * thing that is refused is asking for an actual split, i.e. setting a nonzero
 * gpu_threshold.
 */
template <typename Cls>
void bind_residency_policy(Cls &cls)
{
    using obj_type = typename Cls::type;
    using size_type = typename obj_type::size_type;

    cls.def_property(
        "gpu_threshold", [](const obj_type &o)
        { return o.gpu_threshold(); },
        [](obj_type &o, std::optional<size_type> v)
        {
            if constexpr (!obj_type::residency_backend())
            {
                if (v.value_or(0) != 0)
                {
                    throw std::invalid_argument("A nonzero gpu_threshold does not make sense on a backend with a single memory space.");
                }
            }
            o.gpu_threshold(v); },
        "The number of tensor elements at or above which a node of this state is placed on the GPU.  Zero disables the policy entirely, so that every node is placed on the device.  A state that has not set it, or has set it to None, follows its placement_profile if it has one, and otherwise places a node on the device when it has at least default_gpu_threshold of pyttn.get_host_svd_costs elements (all of its sets together once its bonds are at capacity, its largest set while they can grow), calibrated on the device the first time it is needed.  (Small decompositions of a device node are still done on the host, see node_host_elements and host_svd_size of pyttn.set_host_svd_costs; with both set to 0 a zero threshold runs every operation on the device.)  Lowering it below the return threshold lowers that too, so setting 32768 on a fresh state gives the (32768, 16384) band.  On a backend with a single memory space this reads 0 and only 0 may be assigned. (Default: the calibrated default_gpu_threshold)");

    cls.def_property(
        "gpu_return_threshold", [](const obj_type &o)
        { return o.gpu_return_threshold(); },
        [](obj_type &o, size_type v)
        { o.gpu_return_threshold(v); },
        "The number of tensor elements below which a node of this state is placed on the host.  Must not exceed gpu_threshold unless the policy is off; nodes between the two are left wherever they already are, which is what stops a node whose size is drifting across the threshold from being paged back and forth.  Kept across gpu_threshold = 0 so that turning the policy off and on again is lossless. (Default: 16384)");

    cls.def(
        "gpu_only", [](const obj_type &o)
        { return o.gpu_only(); },
        "Whether the residency policy is off (gpu_threshold == 0), so that every node runs on the device.");

    cls.def_property(
        "placement_profile", [](const obj_type &o) -> py::object
        {
            const auto &p = o.get_placement_profile();
            if (!p) { return py::none(); }
            py::dict d;
            d["device_from"] = p->device_from;
            d["host_decomposition_upto"] = p->host_decomposition_upto;
            return d; },
        [](obj_type &o, py::object v)
        {
            if (v.is_none()) { o.set_placement_profile(nullptr); return; }
            auto p = std::make_shared<ttns::placement_profile>();
            p->device_from = v["device_from"].cast<std::vector<std::size_t>>();
            p->host_decomposition_upto = v["host_decomposition_upto"].cast<std::vector<std::size_t>>();
            if (p->device_from.size() != o.ntensors() || p->host_decomposition_upto.size() != o.ntensors())
            {
                throw std::invalid_argument("A placement profile needs one entry per node of the state.");
            }
            o.set_placement_profile(std::move(p)); },
        "The measured placement of this state's nodes, set by pyttn.profile_placement, as a dict of per node lists: a node whose largest set has at least device_from[id] elements is placed on the device, and a decomposition of a device node whose largest set has at most host_decomposition_upto[id] elements is done on the host.  It is used only while gpu_threshold is unset, and copies of the state keep it.  None (the default) places nodes by the calibrated defaults.");

    cls.def(
        "apply_residency_policy", [](const obj_type &o)
        { o.apply_residency_policy(); },
        "Stamp every node of this state with the side its size puts it on under the current (gpu_threshold, gpu_return_threshold) band.  Engines call this themselves at the start of each evaluation; it is exposed so that the placement can be inspected without running one.  With the policy off every node is stamped \"none\".");

    cls.def(
        "device_resident_nodes", [](const obj_type &o)
        { return o.device_resident_nodes(); },
        "The number of nodes of this state currently placed on the device.  With the residency policy off (gpu_threshold == 0) every node runs on the device, so this is the number of nodes; on a backend with a single memory space, where there is no device to place anything on, it is 0.");

    cls.def(
        "number_boundary_edges", [](const obj_type &o)
        { return o.number_boundary_edges(); },
        "The number of parent/child bonds of this state whose two ends currently sit on different sides.");

    cls.def(
        "node_side", [](const obj_type &o, size_type id)
        {
            const auto side = o.stored_node_side(id);
            if (side == linalg::compute_side::host) { return std::string("host"); }
            if (side == linalg::compute_side::device) { return std::string("device"); }
            return std::string("none"); },
        py::arg(), "The side node `id` of this state has been placed on, as one of \"host\", \"device\" or \"none\" (no placement decision, so it runs on the device).");
}

/*
 * The read-only view of the same policy, for a type that only forwards to the
 * object that owns it (multiset_ttn_slice forwards to its parent ms_ttn, which
 * is where the thresholds must be set).
 */
template <typename Cls>
void bind_residency_policy_readonly(Cls &cls)
{
    using obj_type = typename Cls::type;
    using size_type = typename obj_type::size_type;

    cls.def_property_readonly(
        "gpu_threshold", [](const obj_type &o)
        { return o.gpu_threshold(); },
        "The parent state's gpu_threshold.  Read only here - the policy is owned by the ms_ttn this is a slice of.");

    cls.def_property_readonly(
        "gpu_return_threshold", [](const obj_type &o)
        { return o.gpu_return_threshold(); },
        "The parent state's gpu_return_threshold.  Read only here - the policy is owned by the ms_ttn this is a slice of.");

    cls.def(
        "gpu_only", [](const obj_type &o)
        { return o.gpu_only(); },
        "Whether the parent state's residency policy is off (gpu_threshold == 0).");

    cls.def(
        "apply_residency_policy", [](const obj_type &o)
        { o.apply_residency_policy(); },
        "Stamp every node of the parent state with the side its size puts it on under the current band.");

    cls.def(
        "device_resident_nodes", [](const obj_type &o)
        { return o.device_resident_nodes(); },
        "The number of nodes of the parent state currently placed on the device.");

    cls.def(
        "number_boundary_edges", [](const obj_type &o)
        { return o.number_boundary_edges(); },
        "The number of parent/child bonds of the parent state whose two ends currently sit on different sides.");

    cls.def(
        "node_side", [](const obj_type &o, size_type id)
        {
            const auto side = o.stored_node_side(id);
            if (side == linalg::compute_side::host) { return std::string("host"); }
            if (side == linalg::compute_side::device) { return std::string("device"); }
            return std::string("none"); },
        py::arg(), "The side node `id` of the parent state has been placed on, as one of \"host\", \"device\" or \"none\".");
}

#endif // PYTHON_BINDING_TTN_RESIDENCY_BINDINGS_HPP
