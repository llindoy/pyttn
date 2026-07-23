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

from pyttn import ntree, ntreeBuilder, ttn

from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.super_operator import SuperOp
from ..ttns.sop.system_information import SystemInfo
from ..ttns.topology import bond_dimension_inputs, build_interaction_graph, compute_tree_cut_metrics, propose_bond_dimensions
from ..ttns.ttns.topology_tree import TopoTree


@dataclass
class LiouvilleBuild:
    """Result of :func:`promote_to_liouville`.

    ``representation="ttndo"`` has no ``trace_state`` (Tr[rho] is computed by
    contracting the state's standard/tilde subtrees directly - see
    :func:`pyttn.ttndo_trace` - there is no rank-1 state to overlap against).
    Constructing the actual :class:`~pyttn.ttn` from ``topology``/``capacity``
    must use :attr:`ttn_kwargs` - for ``"ttndo"`` this is not optional: the
    default ``collapse_bond_matrices=True`` can asymmetrically restructure the
    two (otherwise identical) standard/tilde branches, breaking the mirror
    structure the representation depends on.
    """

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
        """Keyword arguments required when constructing ``ttn(topology.tree, capacity.tree, **ttn_kwargs)``."""
        if self.representation == "ttndo":
            return {"ttndo": True, "collapse_bond_matrices": False}
        return {}


def _collapse_bond_dimensions(tree):
    """Deep copy of ``tree`` with every non-leaf bond dimension set to 1."""
    collapsed = ntree(tree)
    for node in collapsed.dfs():
        if not node.is_leaf():
            node.value = 1
    return collapsed


def _set_system_node_values(topology: TopoTree, sysinfo: SystemInfo, bond_dims: dict, key: str, skip_paths: Optional[set] = None) -> None:
    skip_paths = skip_paths or set()
    leaf_paths = topology.leaf_paths()
    path_to_label = {tuple(p): lx for lx, p in leaf_paths.items()}
    for node in topology.tree.dfs():
        path = tuple(node.index())
        if node.is_leaf():
            label = path_to_label.get(path)
            if label is not None and label in sysinfo:
                node.value = sysinfo.local_dim(label)
            continue
        if path in skip_paths:
            continue
        if path in bond_dims:
            node.value = bond_dims[path][key]


def _propose_bond_dimensions(topology: TopoTree, capacity: TopoTree, sysinfo: SystemInfo, H, site_map: Dict[str, int], min_chi: int, max_chi: int, pinned_min: Optional[set] = None, pinned_max: Optional[set] = None) -> None:
    """Propose and apply bond dimensions to ``topology``/``capacity`` in place, then sanitise.

    ``pinned_min``/``pinned_max`` (paths already present on ``topology``/``capacity``, e.g.
    from a caller-pinned subtree) are left untouched by the proposal.
    """
    index_to_label = {idx: label for label, idx in site_map.items()}
    full_graph = build_interaction_graph(lCSOP(H, index_to_label), sysinfo)

    for i, path in enumerate(topology.tree.leaf_indices()):
        topology.tree.at(path).value = i
    M, local_dims = bond_dimension_inputs(topology, sysinfo, full_graph)
    metrics = compute_tree_cut_metrics(topology.tree, M, local_dims)
    bond_dims = propose_bond_dimensions(metrics, min_chi=min_chi, max_chi=max_chi)

    _set_system_node_values(topology, sysinfo, bond_dims, "min_chi", skip_paths=pinned_min)
    _set_system_node_values(capacity, sysinfo, bond_dims, "max_chi", skip_paths=pinned_max)

    ntreeBuilder.sanitise(topology.tree)
    ntreeBuilder.sanitise(capacity.tree)


def _mirror_topology(topology: TopoTree, capacity: TopoTree, suffix: str = "~") -> tuple:
    """Build the doubled ("standard"+"tilde") topology/capacity a TTNDO needs:
    a fresh root with two structurally identical branches attached below it."""
    combined_tree = ntree("1")
    combined_tree.root().insert(topology.tree.root())
    combined_tree.root().insert(topology.tree.root())

    combined_capacity = ntree("1")
    combined_capacity.root().insert(capacity.tree.root())
    combined_capacity.root().insert(capacity.tree.root())

    combined_labels = list(topology.leaf_labels) + [f"{lx}{suffix}" for lx in topology.leaf_labels]
    return TopoTree(combined_tree, combined_labels), TopoTree(combined_capacity, combined_labels)


def promote_to_liouville(topology: TopoTree, capacity: TopoTree, generator: lCSOP, system_info: SystemInfo, min_chi: int, max_chi: int, representation: str = "paired", opdict=None, pinned_min: Optional[set] = None, pinned_max: Optional[set] = None) -> LiouvilleBuild:
    """Promote a Hilbert-space (topology, generator, system_info) triple to a Liouville-space representation.

    This is purely a tensor-network/superoperator construction - it has no notion
    of open quantum systems, baths, or any OQS-specific bookkeeping; it applies
    equally to a bare closed-system Hamiltonian problem.

    :param topology: The Hilbert-space system's proposed minimum-bond-dimension topology.
    :param capacity: The Hilbert-space system's proposed maximum-bond-dimension topology (same shape as ``topology``).
    :param generator: The Hilbert-space Hamiltonian, labelled by ``system_info``'s composite labels.
    :param system_info: The Hilbert-space system's :class:`SystemInfo`.
    :param min_chi: Minimum bond dimension used when re-proposing bond dimensions on the promoted problem.
    :param max_chi: Maximum bond dimension used when re-proposing bond dimensions on the promoted problem.
    :param representation: ``"paired"`` (tilde primitive folded into each composite - same tree, squared leaf
        dimensions, cheap rank-1 trace state) or ``"ttndo"`` (mirrored standard/tilde subtrees under a fresh
        root - leaves keep their ordinary dimension, no trace state; see :func:`pyttn.ttndo_trace`).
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

    # SuperOp.commutator applies system_info's own canonical primitive order
    # directly to the compiled expression (it only remaps labels, not
    # indices) - recompile onto that order first.
    canonical = system_info.build_system_modes(system_info.composite_labels())
    canonical_site_map = canonical["primitive_label_to_index"]
    H_canonical = generator.compile(canonical_site_map, len(canonical_site_map))
    H_labelled_canonical = lCSOP(H_canonical, {v: k for k, v in canonical_site_map.items()})

    lsys = system_info.liouville_space(grouping="paired" if representation == "paired" else "none", suffix="~")
    generator_labelled, _ = SuperOp.commutator(H_labelled_canonical, system_info, lsys, opdict)

    if representation == "paired":
        # recompile onto the SAME (Hilbert-derived) tree's leaf order - leaf
        # and bond dimensions come out Liouville-paired automatically.
        promoted_topology, promoted_capacity = topology, capacity

        ordering = promoted_topology.leaf_order()
        raw = lsys.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)
        H_final = generator_labelled.compile(site_map, nmodes)

        _propose_bond_dimensions(promoted_topology, promoted_capacity, lsys, H_final, site_map, min_chi, max_chi, pinned_min=pinned_min, pinned_max=pinned_max)
    else:
        # Propose bond dimensions ONCE on the original (un-doubled) topology,
        # using the un-promoted problem's own interaction graph (the same
        # coupling graph SuperOp.commutator preserves onto both branches),
        # then mirror the now-dimensioned tree. A generic bond-dimension
        # proposal run directly on the doubled tree could pick slightly
        # different cuts for the two (otherwise identical) branches -
        # mirroring after proposing guarantees the two stay exact structural
        # mirrors, which ttndo_trace's contraction requires.
        _propose_bond_dimensions(topology, capacity, system_info, H_canonical, canonical_site_map, min_chi, max_chi)
        promoted_topology, promoted_capacity = _mirror_topology(topology, capacity)

        ordering = promoted_topology.leaf_order()
        raw = lsys.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)
        H_final = generator_labelled.compile(site_map, nmodes)

    trace_state = None
    if representation == "paired":
        trace_topology = TopoTree(_collapse_bond_dimensions(promoted_topology.tree), list(promoted_topology.leaf_labels))
        # identity in the *original* (pre-promotion) Hilbert space, flattened -
        # lsys.local_dim would give the squared (paired) leaf dimension.
        product = [np.identity(system_info.local_dim(label), dtype=np.complex128).flatten() for label in trace_topology.leaf_order()]
        trace_state = ttn(trace_topology.tree, dtype=np.complex128)
        trace_state.set_product(product)

    return LiouvilleBuild(generator=H_final, system_info=lsys, topology=promoted_topology, capacity=promoted_capacity, representation=representation, site_map=site_map, nmodes=nmodes, system_modes=raw["system_modes"], trace_state=trace_state)
