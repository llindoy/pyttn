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
from typing import Dict, List, Union

import numpy as np

from pyttn import ntree, sSOP, ttn

from ...ttns.sop.labelled_sSOP import lSOP
from ...ttns.sop.super_operator import SuperOp
from ...ttns.topology import collapse_bond_dimensions
from ...ttns.ttns.topology_tree import TopoTree
from ..baths.bath import BathSpec
from ..baths.exponential_fit_bath import ExpFitBosonicBath, SplitExpFitFermionicBath
from ..topology import propose_system_topology
from .base import BuildResult, Method, _is_fermionic, _normalise_method, _resolve_params
from .phase_space import BathPhaseSpaceMethodBuilder, _validate_channels


class LiouvillePhaseSpaceMethodBuilder(BathPhaseSpaceMethodBuilder, metaclass=abc.ABCMeta):
    """ExpFit-bath, Liouville-space methods: HEOM and pseudomode.

    Both promote the system generator to Liouville space up front and build a trace state
    for Tr[rho] evaluation. ``build``'s ``topology_strategy`` ({"hierarchical", "joint"},
    default "hierarchical") picks between attaching each bath's tree structurally (cheaper)
    or clustering the whole system+bath generator jointly (potentially a better-fitted tree).
    """

    default_degree = 2

    def build(self, method: Union[str, Method, None] = None, topology=None, min_chi: int = 8, max_chi: int = 64, opdict=None, bath_placement: str = "attach", bath_weight=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, topology_strategy: str = "hierarchical", backend: str = "blas", **kwargs) -> BuildResult:
        if topology_strategy == "hierarchical":
            return super().build(method, topology=topology, min_chi=min_chi, max_chi=max_chi, opdict=opdict, bath_placement=bath_placement, bath_weight=bath_weight, jordan_wigner_ordering=jordan_wigner_ordering, jordan_wigner_tol=jordan_wigner_tol, backend=backend, **kwargs)
        if topology_strategy == "joint":
            if method is not None and _normalise_method(method) is not self.method:
                raise ValueError(f"{type(self).__name__} builds method '{self.method.value}'; got method='{method}'.")
            return self._build_joint(topology, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend, **kwargs)
        raise ValueError(f"Unknown topology_strategy '{topology_strategy}'; expected 'hierarchical' or 'joint'.")

    def _build_joint(self, topology, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend: str = "blas", **kwargs) -> BuildResult:
        """Assemble the whole (already-Liouville) system+bath generator, then cluster every mode jointly."""
        model = self.model
        model.validate()

        for spec in model.baths:
            if spec.nchannels() != 1:
                raise NotImplementedError(f"Bath '{spec.tag}' has {spec.nchannels()} coupling channels; only a single channel (symmetric, or asymmetric via BathCoupling) is currently supported.")

        promoted, effective_system_info, effective_generator = self._effective_model()
        full = effective_generator.expand()

        raw_baths: Dict[str, object] = {}
        bath_leaf_labels: Dict[str, List[str]] = {}
        for spec in model.baths:
            raw_bath = self._build_raw_bath(spec)
            raw_baths[spec.tag] = raw_bath
            groups = self._bath_primitive_groups(raw_bath)
            leaf_labels = [f"{spec.tag}_{i}" for i in range(len(groups))]
            bath_leaf_labels[spec.tag] = leaf_labels
            prim_labels = self._bath_primitive_labels(raw_bath, leaf_labels)

            channel = spec.channels[0]
            coupling_labels = channel.sites()
            tilde_labels = {f"{lx}~" for lx in coupling_labels}
            local_order = sorted(coupling_labels | tilde_labels) + prim_labels
            local_site_map = {label: i for i, label in enumerate(local_order)}
            local_nmodes = len(local_order)
            index_to_label = {i: label for label, i in local_site_map.items()}

            Sp, Sm = self._compile_liouville_coupling(spec, effective_system_info, promoted, local_site_map, local_nmodes, opdict)
            binds = [local_site_map[lx] for lx in prim_labels]

            bath_term = raw_bath.add_system_bath_generator(sSOP(), Sp, Sm=Sm, method=self.method.value, binds=binds, **self._ado_scaling_kwargs(spec))
            full = full + lSOP(bath_term, index_to_label)

        H_labelled = full.to_lCSOP()
        merged_sysinfo = self._merged_system_info(effective_system_info, model.baths, raw_baths, bath_leaf_labels)

        full_topology = topology if topology is not None else propose_system_topology(model, system_info=merged_sysinfo, system_generator=H_labelled, **kwargs)
        topo_min = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))
        topo_max = TopoTree(ntree(full_topology.tree), list(full_topology.leaf_labels))

        ordering = topo_min.leaf_order()
        raw = merged_sysinfo.build_system_modes(ordering)
        site_map = raw["primitive_label_to_index"]
        nmodes = len(site_map)

        H = H_labelled.compile(site_map, nmodes)

        has_fermionic = any(_is_fermionic(spec.bath) for spec in model.baths)
        return self._finalise_build(topo_min, topo_max, H, merged_sysinfo, site_map, nmodes, raw["system_modes"], min_chi, max_chi, raw_baths, bath_leaf_labels, has_fermionic, jordan_wigner_ordering, jordan_wigner_tol, backend=backend)

    def _effective_model(self):
        model = self.model
        if model.hilbert_space():
            lsys = model.system_info.liouville_space(grouping="paired", suffix="~")
            generator, _ = SuperOp.commutator(model.system_generator, model.system_info, lsys)
            return True, lsys, generator
        return False, model.system_info, model.system_generator

    def _build_raw_bath(self, spec: BathSpec):
        params = _resolve_params(spec, self.method)
        decomposition = params.get("decomposition")
        if decomposition is None:
            raise ValueError(f"Bath '{spec.tag}' is missing a 'decomposition' parameter for method '{self.method.value}'.")
        truncation = params.get("truncation")
        fermionic = _is_fermionic(spec.bath)
        channels = params.get("channels")
        _validate_channels(spec, channels, fermionic)

        if fermionic:
            # A single-channel exponential-fit fermionic bath is never physically
            # meaningful (it can't correctly capture both the particle and hole content
            # of a real fermionic reservoir) - always split into filled/empty channels,
            # regardless of the 'channels' param.
            Ef = params.get("Ef", 0.0)
            decomp_filled, decomp_empty = decomposition if isinstance(decomposition, tuple) else (decomposition, decomposition)
            dkp, zkp = spec.bath.expfit(decomp_filled, Ef=Ef, sigma="+")
            dkm, zkm = spec.bath.expfit(decomp_empty, Ef=Ef, sigma="-")
            raw_bath = SplitExpFitFermionicBath(dkp, zkp, dkm, zkm, attachment=params.get("attachment", "branch"), ordering=params.get("ordering", "filled_first"))
        else:
            dk, zk = spec.bath.expfit(decomposition)[:2]
            # combine_real collapses an exactly-real exponent onto a SINGLE
            # bath site instead of a forward/backward pair.  It is restricted
            # to HEOM because the pseudomode generator requires every mode to
            # carry both paths and raises otherwise.  Pair it with the pole
            # refinement on the decomposition: without that, a fitted pole
            # carries a small spurious imaginary part and no sane tolerance
            # fires, so the collapse silently never happens.
            combine_real = bool(params.get("combine_real", False))
            if combine_real and self.method.value != "heom":
                raise RuntimeError(
                    "combine_real is only valid for HEOM; the pseudomode "
                    "generator requires forward and backward paths for every "
                    f"mode (method={self.method.value})")
            raw_bath = ExpFitBosonicBath(
                dk, zk, combine_real=combine_real,
                tol=float(params.get("combine_real_tol", 1e-12)))

        if truncation is not None:
            raw_bath.truncate_modes(truncation)
        else:
            raw_bath.truncate_modes()
        raw_bath.system_information()
        return raw_bath

    def _compile_liouville_pair(self, op, hsys, lsys, site_map: Dict[str, int], nmodes: int, opdict):
        left, _ = SuperOp.left(op, hsys, lsys, opdict)
        right, _ = SuperOp.right(op, hsys, lsys, opdict)
        return [self._compile_hilbert(left, site_map, nmodes), self._compile_hilbert(right, site_map, nmodes)]

    def _compile_liouville_coupling(self, spec: BathSpec, effective_system_info, promoted: bool, site_map: Dict[str, int], nmodes: int, opdict):
        channel = spec.channels[0]
        if promoted:
            Sp = self._compile_liouville_pair(channel.Sp, self.model.system_info, effective_system_info, site_map, nmodes, opdict)
            Sm = self._compile_liouville_pair(channel.Sm, self.model.system_info, effective_system_info, site_map, nmodes, opdict) if channel.Sm is not None else Sp
            return Sp, Sm

        # advanced/manual path: model.representation was already LIOUVILLE, so
        # the channel is expected to already be expressed in Liouville space,
        # as an explicit BathCoupling(left-acting, right-acting).
        if channel.Sm is None:
            raise ValueError(f"Bath '{spec.tag}': for a pre-built Liouville-space OQSModel, the channel must be a BathCoupling(Sp, Sm) with both left-acting and right-acting operators given explicitly.")
        Sp = [self._compile_hilbert(channel.Sp, site_map, nmodes), self._compile_hilbert(channel.Sm, site_map, nmodes)]
        return Sp, Sp

    def _add_system_bath(self, H, spec: BathSpec, raw_bath, binds: List[int], site_map: Dict[str, int], nmodes: int, opdict, effective_system_info, promoted: bool):
        Sp, Sm = self._compile_liouville_coupling(spec, effective_system_info, promoted, site_map, nmodes, opdict)
        return raw_bath.add_system_bath_generator(H, Sp, Sm=Sm, method=self.method.value, binds=binds, **self._ado_scaling_kwargs(spec))


    @staticmethod
    def _ado_scaling_kwargs(spec) -> dict:
        """ADO rescaling options carried on the bath spec's params, if any.

        The HEOM generator is non-normal when the correlation-function fit has a
        near-static mode of appreciable weight (large |d_k/z_k|), which drives
        unbounded growth of the state 2-norm while every observable stays finite;
        the rescaling is a gauge transformation that leaves the spectrum alone.
        Silently ignored by the pseudomode generator, which does not accept them.
        """
        params = getattr(spec, "params", None) or {}
        keys = ("ado_scaling", "ado_scaling_power", "ado_scaling_threshold", "ado_scaling_maximum")
        return {k: params[k] for k in keys if k in params}

    def _trace_state_product(self, leaf_order: List[str], raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], hilbert_sysinfo=None) -> List[np.ndarray]:
        """Per-leaf (in leaf_order) rank-1 trace vector: identity on every system leaf, each bath's own identity_product_state on its leaves.

        Indexes into each bath's own identity_product_state() list by that leaf's position within
        bath_leaf_labels[tag] (its bath-intrinsic mode order), rather than consuming the list in
        leaf_order - leaf_order need not match a bath's own canonical mode order (e.g. an
        auto-proposed multiset topology can visit a bath's leaves in a different order than the
        bath's own identity_product_state() produces them in), so naive positional consumption
        silently pairs the wrong vector with the wrong leaf.
        """
        system_labels = set(self.model.system_info.composite_labels())
        leaf_to_bath = {label: tag for tag, labels in bath_leaf_labels.items() for label in labels}
        bath_states = {tag: raw_baths[tag].identity_product_state(method=self.method.value) for tag in bath_leaf_labels}

        product = []
        for label in leaf_order:
            if label in system_labels:
                sysinfo = self.model.system_info
                fermi = [sysinfo[label][p].fermionic() for p in sysinfo.primitive_labels(label)]
                if any(fermi):
                    # Superfermion (Dzhioev-Kosov) vectorisation: the trace
                    # vector of each fermionic (mode, tilde) pair is the phased
                    # pairing state (1, 0, 0, -i), not a flattened identity.
                    if not all(fermi):
                        raise NotImplementedError(
                            f"System composite '{label}' mixes fermionic and "
                            "non-fermionic primitives; the Liouville-space trace "
                            "state for mixed composites is not supported."
                        )
                    pair = np.array([1.0, 0.0, 0.0, -1.0j], dtype=np.complex128)
                    vec = np.array([1.0], dtype=np.complex128)
                    for p in sysinfo.primitive_labels(label):
                        lhd = sysinfo[label][p].lhd
                        lhd = lhd() if callable(lhd) else lhd
                        if lhd != 2:
                            raise NotImplementedError(
                                f"Fermionic primitive '{p}' has local dimension "
                                f"{lhd}; only dimension-2 fermionic modes are "
                                "supported."
                            )
                        vec = np.kron(vec, pair)
                    product.append(vec)
                else:
                    d = self.model.system_info.local_dim(label)
                    product.append(np.identity(d, dtype=np.complex128).flatten())
            else:
                tag = leaf_to_bath[label]
                idx = bath_leaf_labels[tag].index(label)
                product.append(bath_states[tag][idx])
        return product

    def _build_trace_state(self, topo_min: TopoTree, raw_baths: Dict[str, object], bath_leaf_labels: Dict[str, List[str]], hilbert_sysinfo=None, backend: str = "blas"):
        """Rank-1 state: identity on every system leaf, each bath's own identity_product_state on its leaves."""
        trace_topology = TopoTree(collapse_bond_dimensions(topo_min.tree), list(topo_min.leaf_labels))
        product = self._trace_state_product(trace_topology.leaf_order(), raw_baths, bath_leaf_labels, hilbert_sysinfo)
        trace_state = ttn(trace_topology.tree, dtype=np.complex128, backend=backend)
        trace_state.set_product(product)
        return trace_state


class HEOMMethodBuilder(LiouvillePhaseSpaceMethodBuilder):
    """HEOM: auxiliary density operators via the exponential-fit bath decomposition."""

    handled_methods = (Method.HEOM,)

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return raw_bath._composite_modes

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.mode_dims


class PseudomodeMethodBuilder(LiouvillePhaseSpaceMethodBuilder):
    """Pseudomode: damped auxiliary oscillators via the same exponential-fit bath decomposition."""

    handled_methods = (Method.PSEUDOMODE,)

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return raw_bath._composite_modes

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.mode_dims
