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

from typing import Dict, Optional

from ..ttns.ntreeExt import ntree, ntreeBuilder
from ..sop.labelled_SOP import lCSOP
from ..sop.system_information import SystemInfo
from ..ttns.topology_tree import TopoTree
from .interaction_graph import build_interaction_graph
from .tree_cut_metrics import bond_dimension_inputs, compute_tree_cut_metrics, propose_bond_dimensions


def collapse_bond_dimensions(tree):
    """Deep copy of ``tree`` with every non-leaf bond dimension set to 1."""
    collapsed = ntree(tree)
    for node in collapsed.dfs():
        if not node.is_leaf():
            node.value = 1
    return collapsed


def set_system_node_values(topology: TopoTree, sysinfo: SystemInfo, bond_dims: dict, key: str, skip_paths: Optional[set] = None) -> None:
    """Write proposed bond dimensions (``bond_dims[path][key]``) onto ``topology``'s internal
    nodes, and each leaf's local Hilbert-space dimension (from ``sysinfo``), in place."""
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


def apply_fixed_bond_dimension(topology: TopoTree, sysinfo: SystemInfo, chi: int) -> None:
    """Write a single fixed bond dimension chi onto every internal node of topology, and each
    leaf's local Hilbert-space dimension, in place - then sanitise back to a valid TTN structure.
    """
    leaf_paths = topology.leaf_paths()
    path_to_label = {tuple(p): lx for lx, p in leaf_paths.items()}
    for node in topology.tree.dfs():
        path = tuple(node.index())
        if node.is_leaf():
            label = path_to_label.get(path)
            if label is not None and label in sysinfo:
                node.value = sysinfo.local_dim(label)
            continue
        node.value = chi
    ntreeBuilder.sanitise(topology.tree)


def propose_and_apply_bond_dimensions(topology: TopoTree, capacity: TopoTree, sysinfo: SystemInfo, H, site_map: Dict[str, int], min_chi: int, max_chi: int, pinned_min: Optional[set] = None, pinned_max: Optional[set] = None) -> None:
    """Propose and apply bond dimensions to ``topology``/``capacity`` in place, then sanitise.

    ``pinned_min``/``pinned_max`` (paths already present on ``topology``/``capacity``, e.g.
    from a caller-pinned subtree) are left untouched by the proposal.
    """
    # bond_dimension_inputs/compute_tree_cut_metrics key physical leaves by the raw
    # `.value` on each tree leaf, which is overloaded elsewhere (e.g. local Hilbert
    # space dimension) - reassigned to fresh unique indices here, then leaves get
    # their real local dimension back via set_system_node_values below.
    index_to_label = {idx: label for label, idx in site_map.items()}
    full_graph = build_interaction_graph(lCSOP(H, index_to_label), sysinfo)

    for i, path in enumerate(topology.tree.leaf_indices()):
        topology.tree.at(path).value = i
    M, local_dims = bond_dimension_inputs(topology, sysinfo, full_graph)
    metrics = compute_tree_cut_metrics(topology.tree, M, local_dims)
    bond_dims = propose_bond_dimensions(metrics, min_chi=min_chi, max_chi=max_chi)

    set_system_node_values(topology, sysinfo, bond_dims, "min_chi", skip_paths=pinned_min)
    set_system_node_values(capacity, sysinfo, bond_dims, "max_chi", skip_paths=pinned_max)

    # bond dimensions were proposed per-cut independently, so clamp them
    # back down to a valid TTN structure.
    ntreeBuilder.sanitise(topology.tree)
    ntreeBuilder.sanitise(capacity.tree)
