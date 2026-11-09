# This files is part of the pyTTN package.
# (C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from pyttn.ttns import ntree, ttn

from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.super_operator import SuperOp
from ..ttns.sop.system_information import SystemInfo
from ..ttns.topology import collapse_bond_dimensions, propose_and_apply_bond_dimensions
from ..ttns.ttns.topology_tree import TopoTree


@dataclass
class LiouvilleBuild:
    """Result of promoting to Liouville Space"""

    generator: object
    system_info: SystemInfo
    topology: TopoTree
    capacity: TopoTree
    representation: str
    site_map: Dict[str, int]
    nmodes: int
    system_modes: object
    trace_state: Optional[ttn] = None

    @property
    def ttn_kwargs(self) -> dict:
        if self.representation == "ttndo":
            return {"ttndo": True, "collapse_bond_matrices": False}
        return {}


def _mirror_topology(topology: TopoTree, capacity: TopoTree, suffix: str = "~") -> tuple:
    """Build the doubled ("standard"+"tilde") topology/capacity a TTNDO needs"""
    combined_tree = ntree("1")
    combined_tree.root().insert(topology.tree.root())
    combined_tree.root().insert(topology.tree.root())

    combined_capacity = ntree("1")
    combined_capacity.root().insert(capacity.tree.root())
    combined_capacity.root().insert(capacity.tree.root())

    combined_labels = list(topology.leaf_labels) + [f"{lx}{suffix}" for lx in topology.leaf_labels]
    return TopoTree(combined_tree, combined_labels), TopoTree(combined_capacity, combined_labels)


def promote_to_liouville(topology: TopoTree, capacity: TopoTree, generator: lCSOP, system_info: SystemInfo, min_chi: int, max_chi: int, representation: str = "paired", opdict=None, pinned_min: Optional[set] = None, pinned_max: Optional[set] = None, backend: str = "blas") -> LiouvilleBuild:
    """Promote a Hilbert-space (topology, generator, system_info) to a Liouville-space representation.

    :param topology: The Hilbert-space system's proposed minimum-bond-dimension topology.
    :param capacity: The Hilbert-space system's proposed maximum-bond-dimension topology (same shape as ``topology``).
    :param generator: The Hilbert-space Hamiltonian, labelled by ``system_info``'s composite labels.
    :param system_info: The Hilbert-space system's :class:`SystemInfo`.
    :param min_chi: Minimum bond dimension used when re-proposing bond dimensions on the promoted problem.
    :param max_chi: Maximum bond dimension used when re-proposing bond dimensions on the promoted problem.
    :param representation: How to represent in Liouville spaec
    :type representation: "paired" or "ttndo"
    :param opdict: Optional labelled operator dictionary forwarded to :meth:`SuperOp.commutator`.
    :param pinned_min: Paths (into ``topology``) whose bond dimension should not be overwritten by the
        proposal - e.g. a caller-pinned bath subtree. ``"paired"`` only (raises if given with ``"ttndo"``,
        since pinning a path on one mirrored branch but not tracking its tilde counterpart isn't meaningful).
    :param pinned_max: As ``pinned_min``, for ``capacity``.
    :returns: The :class:`LiouvilleBuild` describing the promoted problem.
    """
    if representation not in ("paired", "ttndo"):
        raise ValueError(f"Unknown representation '{representation}'; expected 'paired' or 'ttndo'.")
    if representation == "ttndo" and (pinned_min or pinned_max):
        raise ValueError("pinned_min/pinned_max are not supported with representation='ttndo'.")

    reference = system_info.build_system_modes(system_info.composite_labels())
    reference_site_map = reference["primitive_label_to_index"]
    H_reference = generator.compile(reference_site_map, len(reference_site_map))
    H_labelled_reference = lCSOP(H_reference, {v: k for k, v in reference_site_map.items()})

    lsys = system_info.liouville_space(grouping="paired" if representation == "paired" else "none", suffix="~")
    generator_labelled, _ = SuperOp.commutator(H_labelled_reference, system_info, lsys, opdict)

    if representation == "paired":
        promoted_topology, promoted_capacity = topology, capacity

        ordering = promoted_topology.leaf_order()
        raw = lsys.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)
        H_final = generator_labelled.compile(site_map, nmodes)

        propose_and_apply_bond_dimensions(promoted_topology, promoted_capacity, lsys, H_final, site_map, min_chi, max_chi, pinned_min=pinned_min, pinned_max=pinned_max)
    else:
        propose_and_apply_bond_dimensions(topology, capacity, system_info, H_reference, reference_site_map, min_chi, max_chi)
        promoted_topology, promoted_capacity = _mirror_topology(topology, capacity)

        ordering = promoted_topology.leaf_order()
        raw = lsys.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)
        H_final = generator_labelled.compile(site_map, nmodes)

    trace_state = None
    if representation == "paired":
        trace_topology = TopoTree(collapse_bond_dimensions(promoted_topology.tree), list(promoted_topology.leaf_labels))
        product = [np.identity(system_info.local_dim(label), dtype=np.complex128).flatten() for label in trace_topology.leaf_order()]
        trace_state = ttn(trace_topology.tree, dtype=np.complex128, backend=backend)
        trace_state.set_product(product, random_internal=False)

    return LiouvilleBuild(generator=H_final, system_info=lsys, topology=promoted_topology, capacity=promoted_capacity, representation=representation, site_map=site_map, nmodes=nmodes, system_modes=raw["system_modes"], trace_state=trace_state)
