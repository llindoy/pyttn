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

import abc
from typing import Callable, ClassVar, Optional, Union

from pyttn import ntree

from ..ttns.sop.jordan_wigner import resolve_jordan_wigner_ordering
from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.labelled_multiset_SOP import ms_lCSOP
from ..ttns.sop.labelled_multiset_sSOP import ms_lSOP
from ..ttns.sop.labelled_sSOP import lSOP
from ..ttns.sop.system_information import SystemInfo
from ..ttns.topology import generate_spanning_tree, propose_and_apply_bond_dimensions, propose_topology_for_generator
from ..ttns.ttns.topology_tree import TopoTree
from .build_result import BuildResult
from .initial_state import hilbert_leaf_vectors, validate_initial_state
from .multiset_build import finalise_multiset_build, resolve_and_promote


class ModelBuilderBase(metaclass=abc.ABCMeta):
    """Base class for dispatching single and multiset Models."""

    is_multiset: ClassVar[bool] = False

    def __new__(cls, system_info, system_generator, *, multiset: Optional[bool] = None, **kwargs):
        if cls is ModelBuilderBase or cls is ModelBuilder:
            is_ms = multiset if multiset is not None else isinstance(system_generator, (ms_lCSOP, ms_lSOP))
            concrete = MultisetModelBuilder if is_ms else ModelBuilder
        else:
            concrete = cls
        instance = super().__new__(concrete)
        if not isinstance(instance, cls):

            instance.__init__(system_info, system_generator, multiset=multiset, **kwargs)
        return instance

    @abc.abstractmethod
    def build(self, **kwargs) -> BuildResult:
        raise NotImplementedError


class ModelBuilder(ModelBuilderBase):
    """"""

    def __init__(self, system_info: SystemInfo, system_generator: Union[lSOP, lCSOP], *, multiset: Optional[bool] = None):
        """Builds a topology, system_modes, and compiled generator for a closed (bath-free) system.
            
        :param system_info: The system's degrees of freedom    
        :param system_generator: Labelled operator (Hamiltonian) describing the system
        :param multiset: Whether to use a multiset builder
        :type multiset: bool, optional
        """
        self.system_info = system_info
        self.system_generator = system_generator if isinstance(system_generator, lCSOP) else system_generator.to_lCSOP()

    def build(self, topology: Optional[TopoTree] = None, min_chi: int = 8, max_chi: int = 64, jordan_wigner_ordering: Optional[Union[list, str]] = None, jordan_wigner_tol: float = 1e-15, cluster_max_lhd: Optional[int] = None, tree_generator: Callable = generate_spanning_tree, backend: str = "blas", initial_state=None, **tree_kwargs) -> BuildResult:
        """Build the topology and generator for this system.

        :param topology: User-supplied topology, proposed automatically if omitted
        :type topology: TopoTree, optional
        :param min_chi: Minimum bond dimension to propose. (Default: 8)
        :type min_chi: int, optional
        :param max_chi: Maximum bond dimension to propose. (Default: 64)
        :type max_chi: int, optional
        :param jordan_wigner_ordering: Fermionic ordering to apply, or "tree" to reuse the topology's leaf order
        :type jordan_wigner_ordering: list[str] | str, optional
        :param cluster_max_lhd: Cluster composite modes so no leaf exceeds this local Hilbert-space dimension
        :type cluster_max_lhd: int, optional
        :param tree_generator: Function used to construct a tree from a weight matrix. (Default: generate_spanning_tree)
        :type tree_generator: Callable, optional
        :param backend: Compute backend, recorded on the returned BuildResult. (Default: "blas")
        :type backend: str, optional
        :param initial_state: The initial state to record on the build, validated here and assembled by Simulation.from_build
        :type initial_state: InitialState or dict, optional
        :param `**tree_kwargs`: Additional keyword arguments forwarded to tree_generator
        :return: The built BuildResult
        :rtype: BuildResult
        """
        full_topology = topology if topology is not None else propose_topology_for_generator(self.system_info, self.system_generator, tree_generator=tree_generator, cluster_max_lhd=cluster_max_lhd, **tree_kwargs)
        topo_min = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))
        topo_max = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))

        ordering = topo_min.leaf_order()
        raw = self.system_info.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)

        H = self.system_generator.compile(site_map, nmodes)

        propose_and_apply_bond_dimensions(topo_min, topo_max, self.system_info, H, site_map, min_chi, max_chi)

        resolved_jw_ordering = None
        if jordan_wigner_ordering is not None:
            resolved_jw_ordering = resolve_jordan_wigner_ordering(jordan_wigner_ordering, ordering, self.system_info)
            index_to_label = {idx: label for label, idx in site_map.items()}
            H = lCSOP(H, index_to_label).jordan_wigner(resolved_jw_ordering, self.system_info, tol=jordan_wigner_tol).compile(site_map, nmodes)

        labels = list(topo_min.leaf_order())
        dims = self._system_state_dims(labels)
        if initial_state is not None:
            initial_state = validate_initial_state(initial_state, labels, dims, liouville=False)
        return BuildResult(generator=H, system_modes=raw["system_modes"], topology=topo_min, capacity=topo_max, site_map=site_map, baths={}, trace_state=None, jordan_wigner_ordering=resolved_jw_ordering, system_info=self.system_info, backend=backend, bath_leaf_labels={}, system_state_labels=labels, system_state_dims=dims, local_state=self._local_state, initial_state=initial_state)

    def build_generator(self, previous: BuildResult, jordan_wigner_ordering: Optional[Union[list, str]] = None, jordan_wigner_tol: float = 1e-15) -> BuildResult:
        """Recompile this builder's system_generator against a previous build's tree/site-map.

        :param previous: The earlier BuildResult whose topology/site-map is reused
        :type previous: BuildResult
        :param jordan_wigner_ordering: Fermionic ordering to apply, defaults to previous.jordan_wigner_ordering
        :type jordan_wigner_ordering: list[str] | str, optional
        :return: The recompiled BuildResult
        :rtype: BuildResult
        """
        ordering = previous.topology.leaf_order()
        raw = previous.system_info.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)

        H = self.system_generator.compile(site_map, nmodes)

        jw = jordan_wigner_ordering if jordan_wigner_ordering is not None else previous.jordan_wigner_ordering
        resolved_jw_ordering = previous.jordan_wigner_ordering
        if jw is not None:
            resolved_jw_ordering = resolve_jordan_wigner_ordering(jw, ordering, previous.system_info)
            index_to_label = {idx: label for label, idx in site_map.items()}
            H = lCSOP(H, index_to_label).jordan_wigner(resolved_jw_ordering, previous.system_info, tol=jordan_wigner_tol).compile(site_map, nmodes)

        labels = list(previous.topology.leaf_order())
        return BuildResult(generator=H, system_modes=raw["system_modes"], topology=previous.topology, capacity=previous.capacity, site_map=site_map, baths={}, trace_state=None, jordan_wigner_ordering=resolved_jw_ordering, system_info=previous.system_info, backend=previous.backend, bath_leaf_labels={}, system_state_labels=labels, system_state_dims=self._system_state_dims(labels), local_state=self._local_state, initial_state=previous.initial_state)

    def _local_state(self, label: str, entry):
        """One mode's local state as a Hilbert-space leaf vector."""
        return hilbert_leaf_vectors(label, entry, int(self.system_info.local_dim(label)))

    def _system_state_dims(self, labels) -> dict:
        """The local Hilbert space dimension of every leaf that is a composite mode of this system."""
        composites = set(self.system_info.composite_labels())
        return {label: int(self.system_info.local_dim(label)) for label in labels if label in composites}


class MultisetModelBuilder(ModelBuilderBase):
    """Builds a multiset (ms_ttn-compatible) topology/system_modes/generator
    """

    is_multiset = True

    def __init__(self, system_info: SystemInfo, system_generator: Union[lSOP, lCSOP, ms_lSOP, ms_lCSOP], *, multiset: Optional[bool] = None, promote_sysinfo: Optional[SystemInfo] = None):
        """
        :param system_info: The system's degrees of freedom (remaining-modes SystemInfo if system_generator is already promoted)
        :param system_generator: Labelled operator (Hamiltonian), promoted or not
        :param promote_sysinfo: The SystemInfo originally passed to convert_to_multiset, if system_generator is already promoted and this is known
        :type promote_sysinfo: SystemInfo, optional
        """
        self._pre_promoted = isinstance(system_generator, (ms_lCSOP, ms_lSOP))
        if not self._pre_promoted and not isinstance(system_generator, lCSOP):
            system_generator = system_generator.to_lCSOP()
        self.system_info = system_info
        self.system_generator = system_generator
        self.promote_sysinfo = promote_sysinfo

    def build(self, set_mode: Union[str, int, None] = None, chi: int = 32, lhd: Optional[int] = None, opdict=None, jordan_wigner_ordering: Optional[Union[list, str]] = None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", topology: Optional[TopoTree] = None, initial_state=None, **tree_kwargs) -> BuildResult:
        """Build a multiset-form BuildResult.

        :param set_mode: Mode to become set index
        :type set_mode: str | int, optional
        :param chi: Fixed bond dimension for the remaining-mode tree. (Default: 32)
        :type chi: int, optional
        :param lhd: Maximum local Hilbert-space dimension after clustering
        :type lhd: int, optional
        :param opdict: Optional operator dictionary
        :param jordan_wigner_ordering: Fermionic ordering
        :type jordan_wigner_ordering: list[str] | str, optional
        :param backend: Compute backend (Default: "blas")
        :type backend: str, optional
        :param topology: User-supplied topology over all (non-set) modes, proposed automatically if omitted
        :type topology: TopoTree, optional
        :param initial_state: The initial state to record on the build, whose assembly is not yet supported for a multiset build
        :type initial_state: InitialState or dict, optional
        :param `**tree_kwargs`: Additional keyword arguments forwarded to the remaining-mode topology proposal
        :return: The multiset BuildResult
        :rtype: BuildResult

        :raises ValueError: If set_mode and system_generator are inconsisten
        """
        if self._pre_promoted:
            if set_mode is not None:
                raise ValueError("set_mode is not used when system_generator is already an ms_lCSOP/ms_lSOP.")
            if self.system_info.set_mode_info is None:
                raise ValueError("system_info must have been produced via SystemInfo.extract_mode(...) (set_mode_info is not set) when system_generator is already an ms_lCSOP/ms_lSOP.")
            new_sysinfo, promoted = self.system_info, self.system_generator
            promote_sysinfo = self.promote_sysinfo
        else:
            if set_mode is None:
                raise ValueError("MultisetModelBuilder.build() requires set_mode when system_generator is a plain lCSOP/lSOP (no bath/system split to default a promoted mode from).")
            generator = self.system_generator
            if jordan_wigner_ordering is not None:
                ordering = list(self.system_info.composite_labels())
                resolved = resolve_jordan_wigner_ordering(jordan_wigner_ordering, ordering, self.system_info)
                generator = generator.jordan_wigner(resolved, self.system_info, tol=jordan_wigner_tol)
            new_sysinfo, promoted, promote_sysinfo = resolve_and_promote(self.system_info, self.system_info, generator, set_mode, opdict)

        result = finalise_multiset_build(self, new_sysinfo, promoted, {}, {}, chi, lhd, backend, hilbert_sysinfo=None, promote_sysinfo=promote_sysinfo, topology=topology, **tree_kwargs)

        remaining_labels = list(result.topology.leaf_order())
        result.system_state_labels = remaining_labels
        result.system_state_dims = self._system_state_dims(remaining_labels)
        result.local_state = self._local_state

        if initial_state is not None:
            labels = list(self.system_info.composite_labels())
            result.initial_state = validate_initial_state(initial_state, labels, {label: int(self.system_info.local_dim(label)) for label in labels}, liouville=False)
        return result

    def _local_state(self, label: str, entry):
        """One remaining mode's local state as a Hilbert-space leaf vector."""
        return hilbert_leaf_vectors(label, entry, int(self.system_info.local_dim(label)))

    def _system_state_dims(self, labels) -> dict:
        """The local Hilbert space dimension of every leaf that is a composite mode of this system."""
        composites = set(self.system_info.composite_labels())
        return {label: int(self.system_info.local_dim(label)) for label in labels if label in composites}
