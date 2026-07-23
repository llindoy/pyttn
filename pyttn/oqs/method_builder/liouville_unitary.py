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

from typing import Dict, List, Optional, Union

import numpy as np

from pyttn import ntree, sSOP, ttn

from ...simulation.liouville import promote_to_liouville
from ...ttns.sop.labelled_SOP import lCSOP
from ...ttns.sop.labelled_sSOP import lSOP
from ...ttns.sop.super_operator import SuperOp
from ...ttns.sop.system_information import SystemInfo
from ...ttns.ttns.topology_tree import TopoTree
from ..baths.bath import BathSpec
from ..baths.discretised_bath import DiscreteBosonicBath, DiscreteFermionicBath
from ..topology import propose_system_topology
from .base import BuildResult, Method, _is_fermionic, _normalise_method, _resolve_params
from .phase_space import BathPhaseSpaceMethodBuilder, _validate_channels


class LiouvilleUnitaryMethodBuilder(BathPhaseSpaceMethodBuilder):
    """Full system+discretised-bath unitary dynamics, represented in Liouville space.

    Promotes the full system+bath Hamiltonian (paired tilde grouping, so the
    trace state is rank 1) and builds/compiles the Liouvillian over one of two
    ``topology_strategy`` choices:

    - ``"hierarchical"`` (default): reuse :class:`~.hamiltonian.
      HamiltonianBathMethodBuilder`'s own topology construction (system
      topology, bath ``attach``/``joint`` placement, per-bath structural
      expansion, ``channels="filled_empty"`` - everything) and re-fit the
      promoted Liouvillian onto that same tree (leaf/bond dimensions come out
      Liouville-paired automatically). Cheap; the tree shape is decided from
      the Hilbert-space problem, not the doubled one.
    - ``"joint"``: assemble the full labelled Hamiltonian from scratch (no
      a-priori bath geometry/tree-degree choice, only the bath's own operator
      representation via ``geom``) and run interaction-graph clustering
      directly on the promoted Liouvillian over every mode, system and bath
      jointly. More expensive, but the tree can better reflect the actual
      (doubled) problem; does not support ``channels="filled_empty"`` (needs
      a tree to exist first, which this path never builds one before
      assembling).

    Note (bath params, ``"hierarchical"`` only): per-method-keyed bath params
    (``params={"unitary": {...}}``) are looked up under ``Method.UNITARY``,
    since topology construction delegates to a ``HamiltonianBathMethodBuilder``
    helper internally - only matters if a bath is configured differently per
    method.
    """

    handled_methods = (Method.LIOUVILLE_UNITARY,)

    def build(self, method: Union[str, Method, None] = None, topology: Optional[TopoTree] = None, min_chi: int = 8, max_chi: int = 64, opdict=None, bath_placement: str = "attach", bath_weight=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, topology_strategy: str = "hierarchical", representation: str = "paired", **kwargs) -> BuildResult:
        """Build the topology and Liouvillian for this method.

        ``topology_strategy`` ({"hierarchical", "joint"}, default "hierarchical")
        picks the topology-construction strategy - see the class docstring.
        ``bath_placement``/``bath_weight`` only apply to ``"hierarchical"``.
        ``representation`` ({"paired", "ttndo"}, default "paired") picks the
        Liouville-space promotion (see :func:`pyttn.simulation.promote_to_liouville`);
        ``"ttndo"`` requires ``topology_strategy="hierarchical"`` (a TTNDO's mirrored
        standard/tilde branches are incompatible with joint clustering over the
        whole doubled pool). For ``"ttndo"``, ``BuildResult.trace_state`` is
        ``None`` - build a :func:`pyttn.ttndo_trace` evaluator against the result
        directly instead.
        ``**kwargs`` forwarded to :func:`propose_system_topology` either way.
        """
        if method is not None and _normalise_method(method) is not self.method:
            raise ValueError(f"{type(self).__name__} builds method '{self.method.value}'; got method='{method}'.")
        if representation not in ("paired", "ttndo"):
            raise ValueError(f"Unknown representation '{representation}'; expected 'paired' or 'ttndo'.")
        if representation == "ttndo" and topology_strategy == "joint":
            raise ValueError("representation='ttndo' requires topology_strategy='hierarchical' (joint clustering over the whole doubled standard+tilde pool is incompatible with a ttndo's mirrored-branch structure).")

        model = self.model
        model.validate()
        if not model.hilbert_space():
            raise ValueError(f"Method '{self.method.value}' requires a Hilbert-space OQSModel.")

        for spec in model.baths:
            if spec.nchannels() != 1:
                raise NotImplementedError(f"Bath '{spec.tag}' has {spec.nchannels()} coupling channels; only a single channel (symmetric, or asymmetric via BathCoupling) is currently supported.")

        if topology_strategy == "hierarchical":
            return self._build_hierarchical(topology, min_chi, max_chi, opdict, bath_placement, bath_weight, jordan_wigner_ordering, jordan_wigner_tol, representation, **kwargs)
        if topology_strategy == "joint":
            return self._build_joint(topology, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, **kwargs)
        raise ValueError(f"Unknown topology_strategy '{topology_strategy}'; expected 'hierarchical' or 'joint'.")

    def _build_hierarchical(self, topology, min_chi, max_chi, opdict, bath_placement, bath_weight, jordan_wigner_ordering, jordan_wigner_tol, representation, **kwargs) -> BuildResult:
        # deferred import: hamiltonian.py doesn't depend on this module, so no cycle
        from .hamiltonian import HamiltonianBathMethodBuilder

        helper = HamiltonianBathMethodBuilder(self.model, method=Method.UNITARY)
        (topo_min, topo_max, H, hilbert_sysinfo, site_map, nmodes, system_modes_raw, raw_baths, bath_leaf_labels, has_fermionic, pinned_min, pinned_max) = helper._build_topology_and_generator(topology, opdict, bath_placement, bath_weight, **kwargs)

        index_to_label = {idx: label for label, idx in site_map.items()}
        H_labelled = lCSOP(H, index_to_label)

        # everything below (canonical reordering, SuperOp.commutator promotion,
        # bond-dimension re-proposal, trace state) is bath-agnostic tensor-network
        # machinery - delegated to the general facility.
        pinned_kwargs = {"pinned_min": pinned_min, "pinned_max": pinned_max} if representation == "paired" else {}
        build = promote_to_liouville(topo_min, topo_max, H_labelled, hilbert_sysinfo, min_chi, max_chi, representation=representation, opdict=opdict, **pinned_kwargs)

        H_final = build.generator
        resolved_jw_ordering = None
        if has_fermionic:
            index_to_label_L = {idx: label for label, idx in build.site_map.items()}
            resolved_jw_ordering = self._resolve_jordan_wigner_ordering(jordan_wigner_ordering, build.topology.leaf_order(), build.system_info)
            H_final = lCSOP(H_final, index_to_label_L).jordan_wigner(resolved_jw_ordering, build.system_info, tol=jordan_wigner_tol).compile(build.site_map, build.nmodes)

        return BuildResult(generator=H_final, system_modes=build.system_modes, topology=build.topology, capacity=build.capacity, site_map=build.site_map, baths=raw_baths, trace_state=build.trace_state, jordan_wigner_ordering=resolved_jw_ordering, system_info=build.system_info)

    def _build_joint(self, topology, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, **kwargs) -> BuildResult:
        model = self.model

        # 1. Fully construct the labelled Hilbert-space system+bath Hamiltonian.
        raw_baths: Dict[str, object] = {}
        bath_leaf_labels: Dict[str, List[str]] = {}
        full = model.system_generator.expand()
        for spec in model.baths:
            raw_bath = self._build_raw_bath(spec)
            raw_baths[spec.tag] = raw_bath
            labels = [f"{spec.tag}_{i}" for i in range(len(raw_bath.primitive_mode_dims))]
            bath_leaf_labels[spec.tag] = labels

            geom = self._resolve_geom(_resolve_params(spec, self.method))
            channel = spec.channels[0]

            local_order = sorted(channel.sites()) + labels
            local_site_map = {label: i for i, label in enumerate(local_order)}
            local_nmodes = len(local_order)
            index_to_label = {i: label for label, i in local_site_map.items()}

            Sp = self._compile_hilbert(channel.Sp, local_site_map, local_nmodes)
            Sm = self._compile_hilbert(channel.Sm, local_site_map, local_nmodes) if channel.Sm is not None else None
            binds = [local_site_map[lx] for lx in labels]

            bath_term = raw_bath.add_system_bath_hamiltonian(sSOP(), Sp, Sm, geom=geom, binds=binds)
            full = full + lSOP(bath_term, index_to_label)

        hilbert_sysinfo = self._merged_system_info(model.system_info, model.baths, raw_baths, bath_leaf_labels)

        # SuperOp.commutator/left/right apply hsys's own canonical primitive
        # order directly to the compiled expression (it only remaps labels,
        # not indices) - H_labelled must already be compiled in that order.
        canonical = hilbert_sysinfo.build_system_modes(hilbert_sysinfo.composite_labels())
        canonical_site_map = canonical["primitive_label_to_index"]
        canonical_order = [None] * len(canonical_site_map)
        for label, i in canonical_site_map.items():
            canonical_order[i] = label
        H_labelled = full.to_lCSOP(ordering=canonical_order)

        # 2. Promote to Liouville space - paired grouping so the trace state is rank 1.
        lsys = hilbert_sysinfo.liouville_space(grouping="paired", suffix="~")
        generator_labelled, _ = SuperOp.commutator(H_labelled, hilbert_sysinfo, lsys, opdict)

        # 3. Full node clustering + tree proposal over the Liouvillian, system and bath jointly.
        full_topology = topology if topology is not None else propose_system_topology(model, system_info=lsys, system_generator=generator_labelled, **kwargs)
        topo_min = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))
        topo_max = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))

        ordering = topo_min.leaf_order()
        raw = lsys.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)

        H = generator_labelled.compile(site_map, nmodes)

        has_fermionic = any(_is_fermionic(spec.bath) for spec in model.baths)
        return self._finalise_build(topo_min, topo_max, H, lsys, site_map, nmodes, raw["system_modes"], min_chi, max_chi, raw_baths, bath_leaf_labels, has_fermionic, jordan_wigner_ordering, jordan_wigner_tol, hilbert_sysinfo=hilbert_sysinfo)

    def _resolve_geom(self, params: dict) -> str:
        geom = params.get("geom")
        if geom is None:
            raise ValueError("geom must be specified in bath params for method='liouville_unitary' (no default geometry).")
        return geom

    def _build_raw_bath(self, spec: BathSpec):
        """Used by the ``"joint"`` topology strategy only (``"hierarchical"``
        reuses HamiltonianBathMethodBuilder's own, which also supports
        channels="filled_empty")."""
        params = _resolve_params(spec, self.method)
        decomposition = params.get("decomposition")
        if decomposition is None:
            raise ValueError(f"Bath '{spec.tag}' is missing a 'decomposition' parameter for method '{self.method.value}'.")
        truncation = params.get("truncation")
        fermionic = _is_fermionic(spec.bath)
        channels = params.get("channels")
        _validate_channels(spec, channels, fermionic)
        if channels == "filled_empty":
            raise NotImplementedError(f"Bath '{spec.tag}': channels='filled_empty' is not supported with topology_strategy='joint' (SplitDiscreteFermionicBath's primitive ordering is only established by add_bath_tree, which this path never calls) - use the default topology_strategy='hierarchical' instead.")

        g, w = spec.bath.discretise(decomposition)
        raw_bath = DiscreteFermionicBath(g, w) if fermionic else DiscreteBosonicBath(g, w)

        if truncation is not None:
            raw_bath.truncate_modes(truncation)
        else:
            raw_bath.truncate_modes()
        raw_bath.system_information()
        return raw_bath

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return [[i] for i in range(len(raw_bath.primitive_mode_dims))]

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.primitive_mode_dims

    def _build_trace_state(self, topo_min: TopoTree, raw_baths, bath_leaf_labels, hilbert_sysinfo: Optional[SystemInfo] = None):
        """Rank-1 state: identity on every leaf (system and bath alike - both are ordinary Hilbert-space modes here)."""
        trace_topology = TopoTree(self._collapse_bond_dimensions(topo_min.tree), list(topo_min.leaf_labels))
        product = [np.identity(hilbert_sysinfo.local_dim(label), dtype=np.complex128).flatten() for label in trace_topology.leaf_order()]
        trace_state = ttn(trace_topology.tree, dtype=np.complex128)
        trace_state.set_product(product)
        return trace_state

    # -- not used: this class fuses bath construction and Liouville promotion
    # in build() directly (both strategies) rather than through the per-bath
    # template hooks.

    @property
    def default_degree(self) -> int:
        raise NotImplementedError("Not used - tree structure comes from HamiltonianBathMethodBuilder delegation or joint interaction-graph clustering, not a per-bath tree degree.")

    def _effective_model(self):
        raise NotImplementedError("Not used - see build().")

    def _add_system_bath(self, *args, **kwargs):
        raise NotImplementedError("Not used - system-bath coupling is fused into the labelled Hamiltonian before promotion; see build().")
