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
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np

from pyttn import boson_mode, fermion_mode, ntree, sSOP, ttn
from pyttn.simulation.initial_state import hilbert_leaf_vectors, validate_initial_state
from pyttn.simulation.model_builder import jordan_wigner_generator, resolve_chi, system_opdict
from pyttn.simulation.multiset_build import finalise_multiset_build, resolve_and_promote
from pyttn.ttns.sop.jordan_wigner import resolve_jordan_wigner_ordering
from pyttn.ttns.sop.labelled_SOP import lCSOP
from pyttn.ttns.sop.labelled_sSOP import lSOP
from pyttn.ttns.sop.system_information import SystemInfo
from pyttn.ttns.topology import collapse_bond_dimensions, propose_and_apply_bond_dimensions
from pyttn.ttns.ttns.topology_tree import TopoTree
from ..baths.bath import BathSpec
from ..baths.discretised_bath import SplitDiscreteFermionicBath
from ..baths.exponential_fit_bath import SplitExpFitFermionicBath
from ..topology import attach_bath_placeholders, build_joint_interaction_graph, propose_joint_topology, propose_system_topology
from .base import BuildResult, MethodBuilder, _is_fermionic, _model_is_fermionic


def _validate_channels(spec: BathSpec, channels, fermionic: bool) -> None:
    """Check a bath's channels option, which only fermionic baths may set to "filled_empty"."""
    if channels is not None and channels != "filled_empty":
        raise ValueError(f"Bath '{spec.tag}': unknown channels '{channels}'; expected 'filled_empty' or None.")
    if channels is not None and not fermionic:
        raise ValueError(f"Bath '{spec.tag}': channels='{channels}' is only supported for fermionic baths.")


def _split(pair):
    """Return a (filled, empty) pair from a pair or a single decomposition."""
    return pair if isinstance(pair, tuple) else (pair, pair)


def _bath_chi(chi):
    """Return a bath's (min, max) bond dimensions, either of which may be None."""
    return (chi, chi) if isinstance(chi, int) else (None, None) if chi is None else tuple(chi)


class BathPhaseSpaceMethodBuilder(MethodBuilder, metaclass=abc.ABCMeta):
    """Shared pipeline of the methods that add bath modes to the tree."""

    default_degree = 2

    def build(self, chi=None, topology=None, multiset=False, initial_state=None, opdict=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", topology_options=None) -> BuildResult:
        """Build the topology and generator of this method.

        :param chi: The bond dimension, as one value or a (min, max) pair. (Default: (8, 64))
        :type chi: int or tuple[int, int], optional
        :param topology: The system topology, or the remaining-mode topology of a multiset build, proposed if omitted
        :type topology: TopoTree, optional
        :param multiset: True to promote the system to the set index, the label of one mode to promote, or False. (Default: False)
        :type multiset: bool or str or int, optional
        :param initial_state: The initial state of the system modes recorded on the build
        :type initial_state: InitialState or MixedState or dict, optional
        :param opdict: The operator dictionary of any user defined operators
        :type opdict: LabelledOperatorDictionary, optional
        :param jordan_wigner_ordering: The fermionic ordering, or "tree" for the topology's leaf order
        :type jordan_wigner_ordering: list[str] or str, optional
        :param jordan_wigner_tol: The tolerance of the Jordan-Wigner transform. (Default: 1e-15)
        :type jordan_wigner_tol: float, optional
        :param backend: The compute backend. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param topology_options: Keyword arguments for the topology proposal, including bath_weight for joint placement
        :type topology_options: dict, optional
        :return: The build
        :rtype: BuildResult
        """
        options = dict(topology_options or {})
        method = self.method.resolved(self.model)
        min_chi, max_chi = resolve_chi(chi, multiset is not False)
        ns = self._assemble(method, None if multiset is not False else topology, opdict, options)
        if multiset is not False:
            result = self._finalise_multiset(ns, max_chi, topology, multiset, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend, options)
        else:
            result = self._finalise(ns, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend)
        result.method = method
        self._attach_hooks(result, ns, initial_state)
        return result

    def build_generator(self, previous: BuildResult, opdict=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15) -> BuildResult:
        """Recompile this builder's model's generator on a previous build's tree.

        :param previous: The single-set build whose topology is reused
        :type previous: BuildResult
        :param opdict: The operator dictionary of any user defined operators
        :type opdict: LabelledOperatorDictionary, optional
        :param jordan_wigner_ordering: The fermionic ordering, the previous build's if omitted
        :type jordan_wigner_ordering: list[str] or str, optional
        :param jordan_wigner_tol: The tolerance of the Jordan-Wigner transform. (Default: 1e-15)
        :type jordan_wigner_tol: float, optional
        :return: The recompiled build
        :rtype: BuildResult
        """
        if previous.state_kind == "multiset":
            raise NotImplementedError("build_generator does not support multiset builds; build a new one instead.")
        model = self.model
        model.validate()
        method = self.method.resolved(model)
        promoted, effective_system_info, effective_generator = self._effective_model(opdict)
        ordering = previous.topology.leaf_order()
        raw = previous.system_info.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]

        raw_baths, labels = {}, {}
        for spec in model.baths:
            options = method.baths[spec.tag]
            raw_baths[spec.tag] = self._build_raw_bath(spec, options)
            # attaching the bath to a scratch leaf sets up its mode grouping exactly as the previous build's tree did
            raw_baths[spec.tag].add_bath_tree(ntree("1").root(), options.degree if options.degree is not None else self.default_degree, 1, options.lhd)
            labels[spec.tag] = previous.bath_leaf_labels.get(spec.tag) or [lx for lx in ordering if lx == spec.tag or lx.startswith(f"{spec.tag}_")]
            if spec.tag in previous.baths and self._bath_primitive_dims(raw_baths[spec.tag]) != self._bath_primitive_dims(previous.baths[spec.tag]):
                raise ValueError(f"Bath '{spec.tag}' no longer has the modes of the previous build's tree; use build() instead.")

        H = self._compile_generator_with_baths(effective_generator, site_map, method, raw_baths, labels, opdict, effective_system_info, promoted)
        jw = previous.jordan_wigner_ordering
        if _model_is_fermionic(model):
            jw = resolve_jordan_wigner_ordering(jordan_wigner_ordering if jordan_wigner_ordering is not None else jw, ordering, previous.system_info)
            H = jordan_wigner_generator(H, site_map, previous.system_info, jw, jordan_wigner_tol)

        result = BuildResult(generator=H, system_modes=raw["system_modes"], topology=previous.topology, capacity=previous.capacity, site_map=site_map, baths=raw_baths, trace_state=previous.trace_state, jordan_wigner_ordering=jw,
                             system_info=previous.system_info, backend=previous.backend, bath_leaf_labels=labels, opdict=self._result_opdict(opdict, site_map), opdict_labels=self._opdict_labels(), method=method)
        self._attach_hooks(result, SimpleNamespace(raw_baths=raw_baths, labels=labels), None)
        result.initial_state = previous.initial_state
        return result

    # -- pipeline stages ---------------------------------------------------

    def _assemble(self, method, topology, opdict, options) -> SimpleNamespace:
        """Expand every bath, place it on a tree and compile the generator on that tree."""
        model = self.model
        model.validate()
        for spec in model.baths:
            if spec.nchannels() != 1:
                raise NotImplementedError(f"Bath '{spec.tag}' has {spec.nchannels()} coupling channels; only a single channel (symmetric, or asymmetric via BathCoupling) is currently supported.")
        promoted, effective_system_info, effective_generator = self._effective_model(opdict)
        raw_baths = {spec.tag: self._build_raw_bath(spec, method.baths[spec.tag]) for spec in model.baths}
        bath_weight = options.pop("bath_weight", None)

        if method.bath_placement == "full":
            return self._assemble_full(method, topology, opdict, options, raw_baths, promoted, effective_system_info, effective_generator)
        if topology is not None:
            full_topology = attach_bath_placeholders(model, topology)
        elif method.bath_placement == "attach":
            full_topology = attach_bath_placeholders(model, propose_system_topology(model, system_info=effective_system_info, system_generator=effective_generator, **options))
        elif method.bath_placement == "joint":
            graph = build_joint_interaction_graph(model, sysinfo=effective_system_info, system_generator=effective_generator, bath_weight=bath_weight)
            full_topology = propose_joint_topology(model, system_info=effective_system_info, system_generator=effective_generator, graph=graph, **options)
        else:
            raise ValueError(f"Unknown bath_placement '{method.bath_placement}'; expected 'attach', 'joint' or 'full'.")

        topo_min = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))
        topo_max = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))
        labels: Dict[str, List[str]] = {}
        pinned_min, pinned_max = set(), set()
        for spec in model.baths:
            bath_options, raw_bath = method.baths[spec.tag], raw_baths[spec.tag]
            degree = bath_options.degree if bath_options.degree is not None else self.default_degree
            chi0, chi = _bath_chi(bath_options.chi)
            labels[spec.tag], path_min = self._expand_bath(topo_min, spec.tag, raw_bath, degree, chi0 if chi0 is not None else 1, chi0)
            _, path_max = self._expand_bath(topo_max, spec.tag, raw_bath, degree, chi if chi is not None else 1, bath_options.lhd, labels=labels[spec.tag])
            if chi0 is not None:
                pinned_min.update(self._subtree_paths(topo_min.tree, path_min))
            if chi is not None:
                pinned_max.update(self._subtree_paths(topo_max.tree, path_max))

        sysinfo = self._merged_system_info(effective_system_info, model.baths, raw_baths, labels)
        raw = sysinfo.build_system_modes(topo_min.leaf_order())
        site_map = raw["primitive_label_to_index"]
        H = self._compile_generator_with_baths(effective_generator, site_map, method, raw_baths, labels, opdict, effective_system_info, promoted)
        return SimpleNamespace(topo_min=topo_min, topo_max=topo_max, H=H, sysinfo=sysinfo, site_map=site_map, system_modes=raw["system_modes"], raw_baths=raw_baths, labels=labels,
                               pinned_min=pinned_min, pinned_max=pinned_max, promoted=promoted, effective_system_info=effective_system_info)

    def _assemble_full(self, method, topology, opdict, options, raw_baths, promoted, effective_system_info, effective_generator) -> SimpleNamespace:
        """Assemble the whole system and bath generator and cluster every mode of it together."""
        model = self.model
        primitives = [p for c in effective_system_info.composite_labels() for p in effective_system_info.primitive_labels(c)]
        full = effective_generator.expand()
        labels: Dict[str, List[str]] = {}
        for spec in model.baths:
            raw_bath = raw_baths[spec.tag]
            if isinstance(raw_bath, (SplitDiscreteFermionicBath, SplitExpFitFermionicBath)):
                raise NotImplementedError(f"Bath '{spec.tag}': a split fermionic bath only has a mode ordering once it is attached to a tree, so it cannot use bath_placement='full'.")
            labels[spec.tag] = [f"{spec.tag}_{i}" for i in range(len(self._bath_primitive_groups(raw_bath)))]
            bath_primitives = self._bath_primitive_labels(raw_bath, labels[spec.tag])
            sites = spec.channels[0].sites()
            local = {lx: i for i, lx in enumerate(sorted(p for p in primitives if p in sites or (p.endswith("~") and p[:-1] in sites)) + bath_primitives)}
            term = self._add_system_bath(sSOP(), spec, method.baths[spec.tag], raw_bath, [local[lx] for lx in bath_primitives], local, opdict, effective_system_info, promoted)
            full = full + lSOP(term, {i: lx for lx, i in local.items()})

        sysinfo = self._merged_system_info(effective_system_info, model.baths, raw_baths, labels)
        generator = full.to_lCSOP()
        tree = topology if topology is not None else propose_system_topology(model, system_info=sysinfo, system_generator=generator, **options)
        topo_min = TopoTree(ntree(tree.tree), list(tree.leaf_labels))
        topo_max = TopoTree(ntree(tree.tree), list(tree.leaf_labels))
        raw = sysinfo.build_system_modes(topo_min.leaf_order())
        site_map = raw["primitive_label_to_index"]
        return SimpleNamespace(topo_min=topo_min, topo_max=topo_max, H=generator.compile(site_map, len(site_map)), sysinfo=sysinfo, site_map=site_map, system_modes=raw["system_modes"], raw_baths=raw_baths, labels=labels,
                               pinned_min=set(), pinned_max=set(), promoted=promoted, effective_system_info=effective_system_info)

    def _finalise(self, ns, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend) -> BuildResult:
        """Propose the bond dimensions, build the trace state and Jordan-Wigner transform the generator."""
        propose_and_apply_bond_dimensions(ns.topo_min, ns.topo_max, ns.sysinfo, ns.H, ns.site_map, min_chi, max_chi, pinned_min=ns.pinned_min, pinned_max=ns.pinned_max)
        trace_state = self._build_trace_state(ns.topo_min, ns.raw_baths, ns.labels, backend)
        H, jw = ns.H, None
        if _model_is_fermionic(self.model):
            jw = resolve_jordan_wigner_ordering(jordan_wigner_ordering, ns.topo_min.leaf_order(), ns.sysinfo)
            H = jordan_wigner_generator(H, ns.site_map, ns.sysinfo, jw, jordan_wigner_tol)
        return BuildResult(generator=H, system_modes=ns.system_modes, topology=ns.topo_min, capacity=ns.topo_max, site_map=ns.site_map, baths=ns.raw_baths, trace_state=trace_state, jordan_wigner_ordering=jw,
                           system_info=ns.sysinfo, backend=backend, bath_leaf_labels=ns.labels, opdict=self._result_opdict(opdict, ns.site_map), opdict_labels=self._opdict_labels())

    def _finalise_multiset(self, ns, chi, topology, multiset, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend, options) -> BuildResult:
        """Promote the set mode and propose a topology over the remaining modes."""
        H = lCSOP(ns.H, {idx: label for label, idx in ns.site_map.items()})
        if _model_is_fermionic(self.model):
            H = H.jordan_wigner(resolve_jordan_wigner_ordering(jordan_wigner_ordering, ns.topo_min.leaf_order(), ns.sysinfo), ns.sysinfo, tol=jordan_wigner_tol)
        H, sysinfo, effective_system_info, hilbert_sysinfo = self._multiset_generator(H, ns, opdict)
        new_sysinfo, promoted, promote_sysinfo = resolve_and_promote(sysinfo, effective_system_info, H, None if multiset is True else multiset, opdict)
        return finalise_multiset_build(self, new_sysinfo, promoted, ns.raw_baths, ns.labels, chi, options.pop("cluster_max_lhd", None), backend, hilbert_sysinfo=hilbert_sysinfo, promote_sysinfo=promote_sysinfo, topology=topology, **options)

    def _multiset_generator(self, H, ns, opdict) -> tuple:
        """Return the generator to promote, its SystemInfo, the system part of it, and the Hilbert SystemInfo of the trace state."""
        return H, ns.sysinfo, ns.effective_system_info, self.model.system_info if ns.promoted else None

    def _attach_hooks(self, result: BuildResult, ns, initial_state) -> None:
        """Record what Simulation.from_build needs to assemble an initial state on this build."""
        labels = self._system_state_labels(result.topology)
        result.system_state_labels = labels
        result.system_state_dims = self._system_state_dims(labels)
        result.local_state = self._local_state
        result.method_leaf_state = self._bath_state_vectors(result.topology, ns.raw_baths, ns.labels, result.system_info)
        if initial_state is not None:
            named = labels if result.nset is None else list(self.model.system_info.composite_labels())
            result.initial_state = validate_initial_state(initial_state, named, self._system_state_dims(named), liouville=result.trace_state is not None)

    def _build_trace_state(self, topology: TopoTree, raw_baths, labels, backend: str):
        """Return the rank-1 state whose overlap is Tr[rho], or None for a Hilbert-space method."""
        if not hasattr(self, "_trace_state_product"):
            return None
        tree = TopoTree(collapse_bond_dimensions(topology.tree), list(topology.leaf_labels))
        trace_state = ttn(tree.tree, dtype=np.complex128, backend=backend)
        trace_state.set_product(self._trace_state_product(tree.leaf_order(), raw_baths, labels, None), random_internal=False)
        return trace_state

    # -- hooks concrete families implement --------------------------------

    @abc.abstractmethod
    def _effective_model(self, opdict=None):
        """Return (promoted, system_info, system_generator) of the system this method compiles."""

    @abc.abstractmethod
    def _build_raw_bath(self, spec: BathSpec, options):
        """Return the raw (discrete or exponential fit) bath object of a bath."""

    @abc.abstractmethod
    def _add_system_bath(self, H, spec: BathSpec, options, raw_bath, binds: List[int], site_map: Dict[str, int], opdict, effective_system_info: SystemInfo, promoted: bool):
        """Return H with a bath's system-bath coupling and internal terms added."""

    @abc.abstractmethod
    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        """Return the raw primitive mode indices each bath leaf groups."""

    @abc.abstractmethod
    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        """Return the local dimension of each raw primitive bath mode."""

    def _system_state_labels(self, topology: TopoTree) -> List[str]:
        """Return the system leaves of a topology, the only labels an initial state may name."""
        system = set(self.model.system_info.composite_labels())
        return [label for label in topology.leaf_order() if label in system]

    def _system_state_dims(self, labels: List[str]) -> Dict[str, int]:
        """Return the local Hilbert space dimension of every named system mode."""
        return {label: int(self.model.system_info.local_dim(label)) for label in labels}

    def _opdict_labels(self) -> Dict[int, str]:
        """Return the primitive label of each mode index of an operator dictionary given to the build."""
        return system_opdict(None, self.model.system_info, {})[1]

    def _result_opdict(self, opdict, site_map: Dict[str, int]):
        """Return the build's operator dictionary keyed by site_map, or None."""
        return system_opdict(opdict, self.model.system_info, site_map)[0]

    def _local_state(self, label: str, entry):
        """Return one system mode's local state as a leaf vector of this method."""
        return hilbert_leaf_vectors(label, entry, int(self.model.system_info.local_dim(label)))

    def _bath_state_vectors(self, topology: TopoTree, raw_baths, labels, sysinfo: SystemInfo) -> Dict[str, np.ndarray]:
        """Return each bath leaf's initial vector, the bath's own initial product state or else its lowest state."""
        vectors = {}
        for tag, leaf_labels in labels.items():
            own = raw_baths[tag].initial_product_state(method=self.method.name) if hasattr(raw_baths[tag], "initial_product_state") else None
            for index, leaf in enumerate(leaf_labels):
                if own is not None:
                    vectors[leaf] = np.asarray(own[index], dtype=np.complex128)
                else:
                    vectors[leaf] = np.zeros(int(sysinfo.local_dim(leaf)), dtype=np.complex128)
                    vectors[leaf][0] = 1.0
        return vectors

    # -- shared helpers ----------------------------------------------------

    def _expand_bath(self, topology: TopoTree, tag: str, raw_bath, degree: int, chi: int, lhd, labels: Optional[List[str]] = None) -> tuple:
        """Replace a bath's placeholder leaf in a topology with its expanded tree."""
        pos = topology.leaf_order().index(tag)
        path = topology.tree.leaf_indices()[pos]
        node = topology.tree.at(path)
        node.value = chi
        raw_bath.add_bath_tree(node, degree, chi, lhd)
        n_new = len(node.leaf_indices())
        if labels is None:
            labels = [f"{tag}_{i}" for i in range(n_new)]
        elif len(labels) != n_new:
            raise RuntimeError(f"Bath '{tag}' produced {n_new} modes here but {len(labels)} previously; topology and capacity trees are inconsistent.")
        topology.leaf_labels[pos:pos + 1] = labels
        return labels, path

    @staticmethod
    def _subtree_paths(tree, root_path) -> set:
        """Return the paths at or below root_path, walked iteratively so deep chains do not overflow the stack."""
        root_path = tuple(root_path)
        stack = [(tree.root() if len(root_path) == 0 else tree.at(list(root_path)), root_path)]
        paths = set()
        while stack:
            node, prefix = stack.pop()
            paths.add(prefix)
            stack.extend((node.at(i), prefix + (i,)) for i in range(node.size()))
        return paths

    def _compile_generator_with_baths(self, effective_generator, site_map: Dict[str, int], method, raw_baths, labels, opdict, effective_system_info: SystemInfo, promoted: bool):
        """Compile the system generator and add every bath's terms."""
        H = effective_generator.compile(site_map, len(site_map))
        for spec in self.model.baths:
            binds = [site_map[lx] for lx in self._bath_primitive_labels(raw_baths[spec.tag], labels[spec.tag])]
            H = self._add_system_bath(H, spec, method.baths[spec.tag], raw_baths[spec.tag], binds, site_map, opdict, effective_system_info, promoted)
        return H

    def _bath_primitive_labels(self, raw_bath, leaf_labels: List[str]) -> List[str]:
        """Return a bath's per-primitive labels, in raw mode order."""
        flat = []
        for leaf_label, group in zip(leaf_labels, self._bath_primitive_groups(raw_bath)):
            flat.extend([leaf_label] if len(group) == 1 else [f"{leaf_label}_{j}" for j in range(len(group))])
        return flat

    def _merged_system_info(self, system_info: SystemInfo, bath_specs, raw_baths, labels) -> SystemInfo:
        """Return the SystemInfo of the system and every bath leaf."""
        merged = SystemInfo(system_info.as_dict())
        for spec in bath_specs:
            raw_bath = raw_baths[spec.tag]
            dims = self._bath_primitive_dims(raw_bath)
            mode = (lambda d: fermion_mode()) if _is_fermionic(spec.bath) else boson_mode
            for leaf_label, group in zip(labels[spec.tag], self._bath_primitive_groups(raw_bath)):
                merged[leaf_label] = mode(dims[group[0]]) if len(group) == 1 else {f"{leaf_label}_{j}": mode(dims[p]) for j, p in enumerate(group)}
        return merged

    def _compile_hilbert(self, op: lCSOP, site_map: Dict[str, int]):
        """Compile a labelled operator as an sSOP on a site map."""
        return op.expand().compile(site_map, len(site_map), backend="ssop")
