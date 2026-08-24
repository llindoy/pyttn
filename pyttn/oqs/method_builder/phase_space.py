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
from typing import Callable, Dict, List, Optional, Union

from pyttn import boson_mode, fermion_mode, ntree

from ...ttns.sop.jordan_wigner import resolve_jordan_wigner_ordering
from ...ttns.sop.labelled_SOP import lCSOP
from ...ttns.sop.system_information import SystemInfo
from ...ttns.topology import propose_and_apply_bond_dimensions
from ...ttns.ttns.topology_tree import TopoTree
from ..baths.bath import BathSpec
from ..topology import attach_bath_placeholders, build_joint_interaction_graph, propose_joint_topology, propose_system_topology
from .base import BuildResult, Method, MethodBuilder, _is_fermionic, _normalise_method, _resolve_params


def _validate_channels(spec: BathSpec, channels, fermionic: bool) -> None:
    """Shared bath-spec 'channels' param validation (only 'filled_empty', fermionic-only)."""
    if channels is not None and channels != "filled_empty":
        raise ValueError(f"Bath '{spec.tag}': unknown channels '{channels}'; expected 'filled_empty' or None.")
    if channels is not None and not fermionic:
        raise ValueError(f"Bath '{spec.tag}': channels='{channels}' is only supported for fermionic baths.")


class BathPhaseSpaceMethodBuilder(MethodBuilder, metaclass=abc.ABCMeta):
    """Shared machinery for methods that augment the system with additional
    bath phase-space modes (unitary, TEDOPA, HEOM, pseudomode, Liouville-unitary).

    Concrete subclasses provide: ``_effective_model``, ``_build_raw_bath``,
    ``_add_system_bath``, ``_bath_primitive_groups``, ``default_degree``, and
    optionally override ``_build_trace_state`` (default: no trace state).
    """

    def __init__(self, model, method: Union[str, Method, None] = None, multiset: bool = False):
        """:param method: Which of ``handled_methods`` this instance builds for; defaults to the first.
        :param multiset: Unused here - see :meth:`MethodBuilder.__init__`."""
        super().__init__(model)
        resolved = _normalise_method(method) if method is not None else self.handled_methods[0]
        if resolved not in self.handled_methods:
            raise ValueError(f"{type(self).__name__} does not support method '{resolved.value}'; expected one of {[m.value for m in self.handled_methods]}.")
        self.method = resolved

    def build(self, method: Union[str, Method, None] = None, topology: Optional[TopoTree] = None, min_chi: int = 8, max_chi: int = 64, opdict=None, bath_placement: str = "attach", bath_weight: Optional[Callable[[BathSpec, SystemInfo], Dict[str, float]]] = None, jordan_wigner_ordering: Optional[Union[List[str], str]] = None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", **kwargs) -> BuildResult:
        """Build the topology and generator to run dynamics under this method.

        :param topology: User-supplied system topology, proposed automatically if omitted
        :type topology: TopoTree, optional
        :param bath_placement: How to place bath modes in the topology
        :type bath_placement: {"attach", "joint"}, optional
        :param bath_weight: Callable (spec, sysinfo) -> {label: weight} controlling automatic proposal
        :type bath_weight: Callable, optional
        :param jordan_wigner_ordering: Fermionic ordering, required if the model has fermionic content
        :type jordan_wigner_ordering: list[str] | str, optional
        :param backend: Compute device this build's tensors target, recorded on the returned BuildResult
        :type backend: {"blas", "cuda"}, optional
        :param `**kwargs`: Forwarded to :func:`propose_system_topology`/:func:`propose_joint_topology`
        :return: The built BuildResult
        :rtype: BuildResult
        """
        if method is not None and _normalise_method(method) is not self.method:
            raise ValueError(f"{type(self).__name__} builds method '{self.method.value}'; got method='{method}'.")

        (topo_min, topo_max, H, merged_sysinfo, site_map, nmodes, system_modes_raw, raw_baths, bath_leaf_labels, has_fermionic, pinned_min, pinned_max) = self._build_topology_and_generator(topology, opdict, bath_placement, bath_weight, **kwargs)
        return self._finalise_build(topo_min, topo_max, H, merged_sysinfo, site_map, nmodes, system_modes_raw, min_chi, max_chi, raw_baths, bath_leaf_labels, has_fermionic, jordan_wigner_ordering, jordan_wigner_tol, pinned_min=pinned_min, pinned_max=pinned_max, backend=backend)

    def build_generator(self, previous: BuildResult, opdict=None, jordan_wigner_ordering: Optional[Union[List[str], str]] = None, jordan_wigner_tol: float = 1e-15) -> BuildResult:
        """Recompile this builder's model's generator against a previous build's tree/site-map.

        :param previous: The earlier BuildResult whose topology/site-map is reused
        :type previous: BuildResult
        :param opdict: Optional operator dictionary forwarded to the generator compile
        :param jordan_wigner_ordering: Fermionic ordering, defaults to previous.jordan_wigner_ordering
        :type jordan_wigner_ordering: list[str] | str, optional
        :return: The recompiled BuildResult
        :rtype: BuildResult
        """
        model = self.model
        model.validate()
        promoted, effective_system_info, effective_generator = self._effective_model()

        ordering = previous.topology.leaf_order()
        raw = previous.system_info.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)

        raw_baths: Dict[str, object] = {}
        bath_leaf_labels: Dict[str, List[str]] = {}
        for spec in model.baths:
            raw_bath = previous.baths.get(spec.tag)
            if raw_bath is None:
                raw_bath = self._build_raw_bath(spec)
            raw_baths[spec.tag] = raw_bath

            leaf_labels = previous.bath_leaf_labels.get(spec.tag)
            if leaf_labels is None:
                leaf_labels = [lx for lx in ordering if lx == spec.tag or lx.startswith(f"{spec.tag}_")]
            bath_leaf_labels[spec.tag] = leaf_labels

        H = self._compile_generator_with_baths(effective_generator, site_map, nmodes, model, raw_baths, bath_leaf_labels, opdict, effective_system_info, promoted)

        resolved_jw_ordering = previous.jordan_wigner_ordering
        if any(_is_fermionic(spec.bath) for spec in model.baths):
            resolved_jw_ordering = self._resolve_jordan_wigner_ordering(jordan_wigner_ordering if jordan_wigner_ordering is not None else previous.jordan_wigner_ordering, ordering, previous.system_info)
            index_to_label = {idx: label for label, idx in site_map.items()}
            H = lCSOP(H, index_to_label).jordan_wigner(resolved_jw_ordering, previous.system_info, tol=jordan_wigner_tol).compile(site_map, nmodes)

        return BuildResult(generator=H, system_modes=raw["system_modes"], topology=previous.topology, capacity=previous.capacity, site_map=site_map, baths=raw_baths, trace_state=previous.trace_state, jordan_wigner_ordering=resolved_jw_ordering, system_info=previous.system_info, backend=previous.backend, bath_leaf_labels=bath_leaf_labels)

    def _build_topology_and_generator(self, topology: Optional[TopoTree], opdict, bath_placement: str, bath_weight, **kwargs) -> tuple:
        """Propose topology, expand baths, and compile the generator - everything
        needed to run :meth:`_finalise_build`. Split out from ``build()`` so it
        can be reused (e.g. by :class:`~.liouville_unitary.LiouvilleUnitaryMethodBuilder`'s
        default topology strategy) without duplicating bath-construction logic.
        """
        model = self.model
        model.validate()

        for spec in model.baths:
            if spec.nchannels() != 1:
                raise NotImplementedError(f"Bath '{spec.tag}' has {spec.nchannels()} coupling channels; only a single channel (symmetric, or asymmetric via BathCoupling) is currently supported.")

        promoted, effective_system_info, effective_generator = self._effective_model()

        if topology is not None:
            full_topology = attach_bath_placeholders(model, topology)
        elif bath_placement == "attach":
            system_topology = propose_system_topology(model, system_info=effective_system_info, system_generator=effective_generator, **kwargs)
            full_topology = attach_bath_placeholders(model, system_topology)
        elif bath_placement == "joint":
            graph = build_joint_interaction_graph(model, sysinfo=effective_system_info, system_generator=effective_generator, bath_weight=bath_weight)
            full_topology = propose_joint_topology(model, system_info=effective_system_info, system_generator=effective_generator, graph=graph, **kwargs)
        else:
            raise ValueError(f"Unknown bath_placement '{bath_placement}'; expected 'attach' or 'joint'.")

        topo_min = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))
        topo_max = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))

        raw_baths: Dict[str, object] = {}
        bath_leaf_labels: Dict[str, List[str]] = {}
        pinned_min: set = set()
        pinned_max: set = set()
        for spec in model.baths:
            raw_bath = self._build_raw_bath(spec)
            raw_baths[spec.tag] = raw_bath

            params = _resolve_params(spec, self.method)
            degree = params.get("degree", self.default_degree)
            lhd = params.get("lhd", None)
            chi0 = params.get("chi0")
            chi = params.get("chi")

            labels, path_min = self._expand_bath(topo_min, spec.tag, raw_bath, degree, chi0 if chi0 is not None else 1, chi0)
            _, path_max = self._expand_bath(topo_max, spec.tag, raw_bath, degree, chi if chi is not None else 1, lhd, labels=labels)
            bath_leaf_labels[spec.tag] = labels

            if chi0 is not None:
                pinned_min.update(self._subtree_paths(topo_min.tree, path_min))
            if chi is not None:
                pinned_max.update(self._subtree_paths(topo_max.tree, path_max))

        merged_sysinfo = self._merged_system_info(effective_system_info, model.baths, raw_baths, bath_leaf_labels)

        ordering = topo_min.leaf_order()
        raw = merged_sysinfo.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)

        H = self._compile_generator_with_baths(effective_generator, site_map, nmodes, model, raw_baths, bath_leaf_labels, opdict, effective_system_info, promoted)

        has_fermionic = any(_is_fermionic(spec.bath) for spec in model.baths)
        return topo_min, topo_max, H, merged_sysinfo, site_map, nmodes, raw["system_modes"], raw_baths, bath_leaf_labels, has_fermionic, pinned_min, pinned_max

    def _finalise_build(self, topo_min: TopoTree, topo_max: TopoTree, H, merged_sysinfo: SystemInfo, site_map: Dict[str, int], nmodes: int, system_modes_raw, min_chi: int, max_chi: int, raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], has_fermionic: bool, jordan_wigner_ordering, jordan_wigner_tol: float, pinned_min: Optional[set] = None, pinned_max: Optional[set] = None, hilbert_sysinfo: Optional[SystemInfo] = None, backend: str = "blas") -> BuildResult:
        """Shared tail: bond-dimension proposal, sanitise, trace state, JW transform, BuildResult.

        Reused as-is by every family, however the tree/generator were built.
        ``hilbert_sysinfo`` (pre-Liouville-promotion, system+bath) is only used
        by :meth:`_build_trace_state` overrides that need per-composite Hilbert
        dimensions (e.g. :class:`~.liouville_unitary.LiouvilleUnitaryMethodBuilder`).
        """
        pinned_min = pinned_min or set()
        pinned_max = pinned_max or set()

        propose_and_apply_bond_dimensions(topo_min, topo_max, merged_sysinfo, H, site_map, min_chi, max_chi, pinned_min=pinned_min, pinned_max=pinned_max)

        trace_state = self._build_trace_state(topo_min, raw_baths, bath_leaf_labels, hilbert_sysinfo, backend=backend)

        resolved_jw_ordering = None
        if has_fermionic:
            resolved_jw_ordering = self._resolve_jordan_wigner_ordering(jordan_wigner_ordering, topo_min.leaf_order(), merged_sysinfo)
            index_to_label = {idx: label for label, idx in site_map.items()}
            H = lCSOP(H, index_to_label).jordan_wigner(resolved_jw_ordering, merged_sysinfo, tol=jordan_wigner_tol).compile(site_map, nmodes)

        return BuildResult(generator=H, system_modes=system_modes_raw, topology=topo_min, capacity=topo_max, site_map=site_map, baths=raw_baths, trace_state=trace_state, jordan_wigner_ordering=resolved_jw_ordering, system_info=merged_sysinfo, backend=backend, bath_leaf_labels=bath_leaf_labels)

    # -- hooks concrete families implement --------------------------------

    @property
    @abc.abstractmethod
    def default_degree(self) -> int:
        """Default bath tree degree used when a bath spec omits ``degree``."""

    @abc.abstractmethod
    def _effective_model(self):
        """Return (promoted, system_info, system_generator) actually used for this build."""

    @abc.abstractmethod
    def _build_raw_bath(self, spec: BathSpec):
        """Construct the raw (Discrete/ExpFit) bath object for a bath spec."""

    @abc.abstractmethod
    def _add_system_bath(self, H, spec: BathSpec, raw_bath, binds: List[int], site_map: Dict[str, int], nmodes: int, opdict, effective_system_info: SystemInfo, promoted: bool):
        """Attach a bath's system-bath coupling (and internal) terms to H."""

    @abc.abstractmethod
    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        """Per tree leaf/composite, the raw primitive-mode indices it groups."""

    @abc.abstractmethod
    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        """Local Hilbert space dimension of each raw primitive mode, in raw mode order."""

    def _build_trace_state(self, topo_min: TopoTree, raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], hilbert_sysinfo: Optional[SystemInfo] = None, backend: str = "blas"):
        """Rank-1 identity/trace state for Tr[op rho] evaluation. None for Hilbert-space methods."""
        return None

    # -- shared helpers, identical across every family ---------------------

    _resolve_jordan_wigner_ordering = staticmethod(resolve_jordan_wigner_ordering)

    def _expand_bath(self, topology: TopoTree, tag: str, raw_bath, degree: int, chi: int, lhd, labels: Optional[List[str]] = None) -> tuple:
        """Replace a bath's placeholder leaf in ``topology`` with its expanded tree."""
        pos = topology.leaf_order().index(tag)
        path = topology.tree.leaf_indices()[pos]
        node = topology.tree.at(path)
        node.value = chi
        raw_bath.add_bath_tree(node, degree, chi, lhd)
        n_new = len(node.leaf_indices())

        if labels is None:
            labels = [f"{tag}_{i}" for i in range(n_new)]
        elif len(labels) != n_new:
            raise RuntimeError(f"Bath '{tag}' produced {n_new} modes here but {len(labels)} previously; " "topology and capacity trees are inconsistent.")

        topology.leaf_labels[pos:pos + 1] = labels
        return labels, path

    @staticmethod
    def _subtree_paths(tree, root_path) -> set:
        """Paths (internal and leaf) at or below ``root_path``."""
        root_path = tuple(root_path)
        node = tree.root() if len(root_path) == 0 else tree.at(list(root_path))
        paths = set()

        # iterative walk: deep chain topologies (e.g. >1000 bath modes as an
        # MPS tail) overflow Python's recursion limit with a recursive visit
        stack = [(node, root_path)]
        while stack:
            n, prefix = stack.pop()
            paths.add(prefix)
            for i in range(n.size()):
                child = n.at(i)
                stack.append((child, prefix + (i,)))
        return paths

    def _compile_generator_with_baths(self, effective_generator, site_map: Dict[str, int], nmodes: int, model, raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], opdict, effective_system_info: SystemInfo, promoted: bool):
        """Compile effective_generator and attach every bath's system-bath (and internal) terms.

        Shared by :meth:`_build_topology_and_generator` (fresh topology) and :meth:`build_generator`
        (reusing a previous build's topology/site-map) - only how ``raw_baths``/``bath_leaf_labels``
        were obtained differs between the two callers.
        """
        H = effective_generator.compile(site_map, nmodes)
        for spec in model.baths:
            raw_bath = raw_baths[spec.tag]
            prim_labels = self._bath_primitive_labels(raw_bath, bath_leaf_labels[spec.tag])
            binds = [site_map[lx] for lx in prim_labels]
            H = self._add_system_bath(H, spec, raw_bath, binds, site_map, nmodes, opdict, effective_system_info, promoted)
        return H

    def _bath_primitive_labels(self, raw_bath, leaf_labels: List[str]) -> List[str]:
        """Flatten a bath's leaf labels into per-primitive labels, in raw mode order."""
        groups = self._bath_primitive_groups(raw_bath)
        flat: List[str] = []
        for leaf_label, group in zip(leaf_labels, groups):
            if len(group) == 1:
                flat.append(leaf_label)
            else:
                flat.extend(f"{leaf_label}_{j}" for j in range(len(group)))
        return flat

    def _merged_system_info(self, system_info: SystemInfo, bath_specs, raw_baths, bath_leaf_labels) -> SystemInfo:
        merged = SystemInfo(system_info.as_dict())
        for spec in bath_specs:
            raw_bath = raw_baths[spec.tag]
            leaf_labels = bath_leaf_labels[spec.tag]
            groups = self._bath_primitive_groups(raw_bath)
            prim_dims = self._bath_primitive_dims(raw_bath)
            fermionic = _is_fermionic(spec.bath)

            for leaf_label, group in zip(leaf_labels, groups):
                if len(group) == 1:
                    dim = prim_dims[group[0]]
                    merged[leaf_label] = fermion_mode() if fermionic else boson_mode(dim)
                else:
                    prims = {}
                    for j, p in enumerate(group):
                        dim = prim_dims[p]
                        prims[f"{leaf_label}_{j}"] = fermion_mode() if fermionic else boson_mode(dim)
                    merged[leaf_label] = prims
        return merged

    def _compile_hilbert(self, op: lCSOP, site_map: Dict[str, int], nmodes: int):
        return op.expand().compile(site_map, nmodes, backend="ssop")
