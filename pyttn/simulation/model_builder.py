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

from typing import Optional, Tuple, Union


from ..ttns.sop.jordan_wigner import resolve_jordan_wigner_ordering
from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.labelled_multiset_SOP import ms_lCSOP
from ..ttns.sop.labelled_multiset_sSOP import ms_lSOP
from ..ttns.sop.labelled_operator_dictionary import remap_operator_dictionary
from ..ttns.sop.labelled_sSOP import lSOP
from ..ttns.sop.system_information import SystemInfo
from ..ttns.topology import propose_and_apply_bond_dimensions, propose_topology_for_generator
from ..ttns.ttns.topology_tree import TopoTree
from .build_result import BuildResult
from .initial_state import hilbert_leaf_vectors, validate_initial_state
from .multiset_build import finalise_multiset_build, resolve_and_promote


def resolve_chi(chi: Union[int, Tuple[int, int], None], multiset: bool = False) -> Tuple[int, int]:
    """Return the (min, max) bond dimensions of a chi given as one value, a (min, max) pair or None."""
    lo, hi = (8, 64) if chi is None else (chi, chi) if isinstance(chi, int) else tuple(chi)
    if multiset and lo != hi:
        raise ValueError(f"A multiset build has no adaptive bond growth, so it needs a single chi, got chi={chi}.")
    return lo, hi


def jordan_wigner_generator(H, site_map: dict, sysinfo: SystemInfo, ordering, leaf_order, tol: float):
    """Return a compiled generator Jordan-Wigner transformed along an ordering resolved against a leaf order, and the resolved ordering."""
    jw = resolve_jordan_wigner_ordering(ordering, leaf_order, sysinfo)
    labelled = lCSOP(H, {idx: label for label, idx in site_map.items()})
    return labelled.jordan_wigner(jw, sysinfo, tol=tol).compile(site_map, len(site_map)), jw


def system_opdict(opdict, sysinfo: SystemInfo, site_map: dict):
    """Return an operator dictionary keyed by a system's own ordering re-keyed onto a site map, and that ordering's labels."""
    prim_to_index = sysinfo.build_system_modes(sysinfo.composite_labels())["primitive_label_to_index"]
    labels = {index: label for label, index in prim_to_index.items()}
    return (None if opdict is None else remap_operator_dictionary(opdict, labels, site_map, len(site_map))), labels


class ModelBuilder:
    """Build the topology and compiled generator of a closed system."""

    def __init__(self, system_info: SystemInfo, system_generator: Union[lSOP, lCSOP, ms_lSOP, ms_lCSOP], promote_sysinfo: Optional[SystemInfo] = None):
        """Store a closed system.

        :param system_info: The system's modes, the remaining modes if system_generator is already multiset
        :type system_info: SystemInfo
        :param system_generator: The system Hamiltonian
        :type system_generator: lSOP, lCSOP, ms_lSOP or ms_lCSOP
        :param promote_sysinfo: The SystemInfo an already multiset generator was promoted from, if known
        :type promote_sysinfo: SystemInfo, optional
        """
        self.system_info = system_info
        self.promoted = isinstance(system_generator, (ms_lSOP, ms_lCSOP))
        self.system_generator = system_generator if self.promoted or isinstance(system_generator, lCSOP) else system_generator.to_lCSOP()
        self.promote_sysinfo = promote_sysinfo

    def build(self, chi=None, topology: Optional[TopoTree] = None, multiset=False, initial_state=None, opdict=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", topology_options: Optional[dict] = None) -> BuildResult:
        """Build the topology and generator of this system.

        :param chi: The bond dimension, as one value or a (min, max) pair. (Default: (8, 64))
        :type chi: int or tuple[int, int], optional
        :param topology: The tree topology, proposed automatically if omitted
        :type topology: TopoTree, optional
        :param multiset: The label of the mode to promote to the set index, or False for a single-set build. (Default: False)
        :type multiset: bool or str or int, optional
        :param initial_state: The initial state recorded on the build
        :type initial_state: InitialState or MixedState or dict, optional
        :param opdict: The operator dictionary of any user defined operators
        :type opdict: LabelledOperatorDictionary, optional
        :param jordan_wigner_ordering: The fermionic ordering, or "tree" for the topology's leaf order
        :type jordan_wigner_ordering: list[str] or str, optional
        :param jordan_wigner_tol: The tolerance of the Jordan-Wigner transform. (Default: 1e-15)
        :type jordan_wigner_tol: float, optional
        :param backend: The compute backend. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param topology_options: Keyword arguments for the topology proposal
        :type topology_options: dict, optional
        :return: The build
        :rtype: BuildResult
        """
        options = dict(topology_options or {})
        if multiset is not False or self.promoted:
            return self._build_multiset(resolve_chi(chi, True)[1], topology, multiset, initial_state, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend, options)
        full = topology if topology is not None else propose_topology_for_generator(self.system_info, self.system_generator, **options)
        return self._compile(full.copy(), full.copy(), jordan_wigner_ordering, jordan_wigner_tol, backend, opdict, initial_state, resolve_chi(chi))

    def build_generator(self, previous: BuildResult, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, opdict=None) -> BuildResult:
        """Recompile this system's generator on a previous build's tree.

        :param previous: The build whose topology is reused
        :type previous: BuildResult
        :param jordan_wigner_ordering: The fermionic ordering, the previous build's if omitted
        :type jordan_wigner_ordering: list[str] or str, optional
        :param jordan_wigner_tol: The tolerance of the Jordan-Wigner transform. (Default: 1e-15)
        :type jordan_wigner_tol: float, optional
        :param opdict: The operator dictionary of any user defined operators
        :type opdict: LabelledOperatorDictionary, optional
        :return: The recompiled build
        :rtype: BuildResult
        """
        jw = jordan_wigner_ordering if jordan_wigner_ordering is not None else previous.jordan_wigner_ordering
        return self._compile(previous.topology, previous.capacity, jw, jordan_wigner_tol, previous.backend, opdict, previous.initial_state)

    def _compile(self, topo_min, topo_max, jordan_wigner_ordering, jordan_wigner_tol, backend, opdict, initial_state, chi=None) -> BuildResult:
        """Compile the generator on a tree, proposing its bond dimensions if chi is given, and assemble the build."""
        ordering = topo_min.leaf_order()
        raw = self.system_info.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        H = self.system_generator.compile(site_map, len(site_map))
        if chi is not None:
            propose_and_apply_bond_dimensions(topo_min, topo_max, self.system_info, H, site_map, *chi)
        jw = None
        if jordan_wigner_ordering is not None:
            H, jw = jordan_wigner_generator(H, site_map, self.system_info, jordan_wigner_ordering, ordering, jordan_wigner_tol)
        labels = list(ordering)
        dims = self._system_state_dims(labels)
        if initial_state is not None:
            initial_state = validate_initial_state(initial_state, labels, dims, liouville=False)
        result_opdict, opdict_labels = system_opdict(opdict, self.system_info, site_map)
        return BuildResult(generator=H, system_modes=raw["system_modes"], topology=topo_min, capacity=topo_max, site_map=site_map, baths={}, jordan_wigner_ordering=jw, system_info=self.system_info, backend=backend,
                           system_state_labels=labels, system_state_dims=dims, local_state=self._local_state, initial_state=initial_state, opdict=result_opdict, opdict_labels=opdict_labels)

    def _build_multiset(self, chi, topology, multiset, initial_state, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend, options) -> BuildResult:
        """Build the multiset form of this system."""
        if self.promoted:
            if multiset not in (False, True):
                raise ValueError("multiset cannot name a set mode when system_generator is already an ms_lCSOP/ms_lSOP.")
            if self.system_info.set_mode_info is None:
                raise ValueError("system_info must come from SystemInfo.extract_mode(...) when system_generator is already an ms_lCSOP/ms_lSOP.")
            new_sysinfo, promoted, promote_sysinfo = self.system_info, self.system_generator, self.promote_sysinfo
        else:
            if multiset is True:
                raise ValueError("A closed system has no system/bath split to group, so multiset must name the set mode, e.g. multiset='spin'.")
            generator = self.system_generator
            if jordan_wigner_ordering is not None:
                resolved = resolve_jordan_wigner_ordering(jordan_wigner_ordering, list(self.system_info.composite_labels()), self.system_info)
                generator = generator.jordan_wigner(resolved, self.system_info, tol=jordan_wigner_tol)
            new_sysinfo, promoted, promote_sysinfo = resolve_and_promote(self.system_info, self.system_info, generator, multiset, opdict)

        result = finalise_multiset_build(self, new_sysinfo, promoted, {}, {}, chi, options.pop("cluster_max_lhd", None), backend, promote_sysinfo=promote_sysinfo, topology=topology, **options)
        result.system_state_labels = list(result.topology.leaf_order())
        result.system_state_dims = self._system_state_dims(result.system_state_labels)
        result.local_state = self._local_state
        if initial_state is not None:
            labels = list(self.system_info.composite_labels())
            result.initial_state = validate_initial_state(initial_state, labels, {label: int(self.system_info.local_dim(label)) for label in labels}, liouville=False)
        return result

    def _local_state(self, label: str, entry):
        """Return one mode's local state as a Hilbert-space leaf vector."""
        return hilbert_leaf_vectors(label, entry, int(self.system_info.local_dim(label)))

    def _system_state_dims(self, labels) -> dict:
        """Return the local dimension of every leaf that is a composite mode of this system."""
        composites = set(self.system_info.composite_labels())
        return {label: int(self.system_info.local_dim(label)) for label in labels if label in composites}
