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

"""Shared tail for building a multiset (ms_ttn-compatible) BuildResult.

Used by both `pyttn.oqs.method_builder.multiset` and
`pyttn.simulation.model_builder.MultisetModelBuilder` - kept here (not in `pyttn.oqs`) so that
`pyttn.simulation` does not depend on `pyttn.oqs`.
"""

from typing import Dict, List, Optional, Union

import numpy as np

from pyttn import ntree, ms_ttn

from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.multiset_promote import promote_to_multiset
from ..ttns.sop.SOPExt import SOP
from ..ttns.sop.system_information import SystemInfo
from ..ttns.topology import apply_fixed_bond_dimension, propose_topology_for_generator
from ..ttns.ttns.topology_tree import TopoTree
from .build_result import BuildResult


def _resolve_set_mode(sysinfo: SystemInfo, effective_system_info: SystemInfo, set_mode: Union[str, int, None]) -> tuple:
    """Resolve (and if needed, construct) the composite mode to promote to the set index.

    :param sysinfo: Full system information to promote from
    :param effective_system_info: The "system" sub-info grouped when set_mode is None
    :param set_mode: Label or positional index of an existing composite mode to promote, defaults to None (group the whole system)
    :return: (sysinfo_to_promote_from, set_label)
    """
    if set_mode is not None:
        labels = sysinfo.composite_labels()
        label = labels[set_mode] if isinstance(set_mode, int) else set_mode
        return sysinfo, label

    system_labels = list(effective_system_info.composite_labels())
    if len(system_labels) == 1:
        return sysinfo, system_labels[0]

    existing = set(sysinfo.composite_labels())
    set_label = "__system_set__"
    while set_label in existing:
        set_label = f"_{set_label}"
    grouped = sysinfo.group_modes({set_label: system_labels})
    return grouped, set_label


def _combined_remaining_generator(promoted) -> lCSOP:
    """Sum every populated (i, j) block of a promoted multiset operator into a plain lCSOP, for topology proposal only."""
    compiled = promoted.compile()
    combined = SOP(compiled.nmodes())
    for _, block in compiled:
        combined += block
    return lCSOP(combined, dict(promoted.index_to_label))


def _build_multiset_trace_state(builder, topo: TopoTree, raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], nset: int, hilbert_sysinfo: Optional[SystemInfo], backend: str):
    """Build the rank-1 multiset trace state (an ms_ttn), or None if this method has no trace state."""
    if not hasattr(builder, "_trace_state_product"):
        return None
    bath_product = builder._trace_state_product(topo.leaf_order(), raw_baths, bath_leaf_labels, hilbert_sysinfo)
    d = int(round(np.sqrt(nset)))
    identity_flat = np.identity(d, dtype=np.complex128).flatten()
    trace_state = ms_ttn(nset, topo.tree, dtype=np.complex128, backend=backend)
    trace_state.set_product(identity_flat, [bath_product] * nset)
    return trace_state


def resolve_and_promote(sysinfo: SystemInfo, effective_system_info: SystemInfo, op, set_mode: Union[str, int, None], opdict=None) -> tuple:
    """Resolve the set mode and promote op to multiset form.

    :param sysinfo: Full system information to promote from
    :param effective_system_info: The "system" sub-info grouped when set_mode is None
    :param op: The labelled operator to promote
    :param set_mode: Label or positional index of an existing composite mode to promote, defaults to None (group the whole system)
    :param opdict: Optional operator dictionary used when densifying the designated mode's block
    :return: (new_sysinfo, promoted, promote_sysinfo)
    """
    promote_sysinfo, set_label = _resolve_set_mode(sysinfo, effective_system_info, set_mode)
    new_sysinfo, promoted = promote_to_multiset(op, promote_sysinfo, set_label, opdict=opdict)
    return new_sysinfo, promoted, promote_sysinfo


def finalise_multiset_build(builder, new_sysinfo: SystemInfo, promoted, raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], chi: int, lhd: Optional[int], backend: str, hilbert_sysinfo: Optional[SystemInfo] = None, promote_sysinfo: Optional[SystemInfo] = None, topology: Optional[TopoTree] = None, **tree_kwargs) -> BuildResult:
    """Propose a topology over an already-promoted multiset operator's remaining modes and assemble the BuildResult.

    :param builder: The builder instance being built (used only for its optional _trace_state_product)
    :param new_sysinfo: The remaining-modes SystemInfo (from promote_to_multiset/SystemInfo.extract_mode)
    :type new_sysinfo: SystemInfo
    :param promoted: The already-promoted multiset operator (multiset_SOP/multiset_sSOP/ms_lSOP/ms_lCSOP)
    :param raw_baths: The build's raw bath objects, keyed by tag
    :type raw_baths: dict
    :param bath_leaf_labels: Each bath's expanded leaf labels
    :type bath_leaf_labels: dict
    :param chi: Fixed bond dimension for the remaining-mode tree
    :type chi: int
    :param lhd: Maximum leaf local Hilbert-space dimension after clustering
    :type lhd: int, optional
    :param backend: Compute backend
    :type backend: str
    :param hilbert_sysinfo: The pre-Liouville system+bath SystemInfo, if any
    :type hilbert_sysinfo: SystemInfo, optional
    :param promote_sysinfo: The SystemInfo actually passed to promote_to_multiset, recorded on the BuildResult
    :type promote_sysinfo: SystemInfo, optional
    :param topology: User-supplied topology over the remaining (post-promotion) modes, proposed
        automatically if omitted - its leaves must be labelled with new_sysinfo's composite labels
    :type topology: TopoTree, optional
    :return: The multiset BuildResult
    :rtype: BuildResult
    """
    if topology is not None:
        remaining_topology = topology
    else:
        combined = _combined_remaining_generator(promoted)
        remaining_topology = propose_topology_for_generator(new_sysinfo, combined, cluster_max_lhd=lhd, **tree_kwargs)
    topo = TopoTree(ntree(remaining_topology.tree), list(remaining_topology.leaf_labels))
    apply_fixed_bond_dimension(topo, new_sysinfo, chi)

    ordering = topo.leaf_order()
    raw = new_sysinfo.build_system_modes(ordering)
    site_map = raw["primitive_label_to_index"]
    nmodes = len(site_map)

    generator = promoted.compile(site_map, nmodes)
    trace_state = _build_multiset_trace_state(builder, topo, raw_baths, bath_leaf_labels, promoted.nset(), hilbert_sysinfo, backend)

    return BuildResult(generator=generator, system_modes=raw["system_modes"], topology=topo, capacity=topo, site_map=site_map, baths=raw_baths, trace_state=trace_state, jordan_wigner_ordering=None, system_info=new_sysinfo, backend=backend, bath_leaf_labels=bath_leaf_labels, nset=promoted.nset(), set_mode_info=new_sysinfo.set_mode_info, promote_sysinfo=promote_sysinfo, hilbert_sysinfo=hilbert_sysinfo)
