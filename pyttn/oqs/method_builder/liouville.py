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

from typing import Dict, List

import numpy as np

from pyttn.simulation.initial_state import paired_liouville_leaf_vectors
from pyttn.ttns.sop.labelled_operator_dictionary import remap_operator_dictionary
from pyttn.ttns.sop.super_operator import SuperOp
from ..baths.bath import BathSpec
from ..baths.exponential_fit_bath import ExpFitBosonicBath, SplitExpFitFermionicBath
from ..heom import heom_stability_preflight
from .base import _is_fermionic
from .influence_functional import _composite_of, _local_matrix
from .methods import HEOM, Pseudomode
from .phase_space import BathPhaseSpaceMethodBuilder, _split, _validate_channels


class LiouvillePhaseSpaceMethodBuilder(BathPhaseSpaceMethodBuilder):
    """Shared base of HEOM and Pseudomode, which fit each bath with exponentials and work in Liouville space."""

    def _effective_model(self, opdict=None):
        model = self.model
        if model.hilbert_space():
            generator, _ = SuperOp.commutator(model.system_generator, model.system_info, self._liouville_system_info(), opdict)
            return True, self._liouville_system_info(), generator
        return False, model.system_info, model.system_generator

    def _liouville_system_info(self):
        """Return the paired Liouville space SystemInfo of the model's system."""
        return self.model.system_info.liouville_space(grouping="paired", suffix="~")

    def _result_opdict(self, opdict, site_map: Dict[str, int]):
        """Return the build's operator dictionary promoted to Liouville space as the generator was, keyed by site_map."""
        if opdict is None or not self.model.hilbert_space():
            return super()._result_opdict(opdict, site_map)
        hsys, lsys = self.model.system_info, self._liouville_system_info()
        _, merged = SuperOp.commutator(self.model.system_generator, hsys, lsys, opdict)
        for spec in self.model.baths:
            for op in (spec.channels[0].Sp, spec.channels[0].Sm):
                if op is not None:
                    merged = SuperOp._merge_opdicts(SuperOp._merge_opdicts(merged, SuperOp.left(op, hsys, lsys, opdict)[1]), SuperOp.right(op, hsys, lsys, opdict)[1])
        prim_to_index = lsys.build_system_modes(lsys.composite_labels())["primitive_label_to_index"]
        return remap_operator_dictionary(merged, {index: label for label, index in prim_to_index.items()}, site_map, len(site_map))

    def _build_raw_bath(self, spec: BathSpec, options):
        if options.decomposition is None:
            raise ValueError(f"Bath '{spec.tag}' has no decomposition for {type(self.method).__name__}.")
        fermionic = _is_fermionic(spec.bath)
        _validate_channels(spec, options.channels, fermionic)
        if fermionic:
            # a single exponential-fit channel cannot hold both the particle and hole content of a fermionic bath, so it is always split
            filled, empty = _split(options.decomposition)
            dkp, zkp = spec.bath.expfit(filled, Ef=options.Ef, sigma="+")
            dkm, zkm = spec.bath.expfit(empty, Ef=options.Ef, sigma="-")
            raw_bath = SplitExpFitFermionicBath(dkp, zkp, dkm, zkm, attachment=options.attachment, ordering=options.ordering)
        else:
            if options.combine_real and not isinstance(self.method, HEOM):
                raise ValueError("combine_real is only valid for HEOM, since a pseudomode needs a forward and a backward path for every mode.")
            dk, zk = spec.bath.expfit(options.decomposition)[:2]
            raw_bath = ExpFitBosonicBath(dk, zk, combine_real=options.combine_real, tol=options.combine_real_tol)
        raw_bath.truncate_modes(options.truncation)
        raw_bath.system_information()
        return raw_bath

    def _local_state(self, label: str, entry):
        """Return one system mode's local density operator vectorised in the paired Liouville convention."""
        if not self.model.hilbert_space():
            raise NotImplementedError(f"{type(self.method).__name__} was built from a Liouville-space OQSModel, so give the initial state as basis indices over every leaf, or as A=, in that model's own convention.")
        sysinfo = self.model.system_info
        if any(sysinfo[label][p].fermionic() for p in sysinfo.primitive_labels(label)):
            raise NotImplementedError(f"System mode '{label}' is fermionic, whose superfermion vectorisation is not a plain vec(rho); give the initial state as basis indices over every leaf, or as A=, instead.")
        return paired_liouville_leaf_vectors(label, entry, int(sysinfo.local_dim(label)))

    def _compile_liouville_pair(self, op, site_map: Dict[str, int], opdict):
        """Return the left- and right-acting superoperators of a Hilbert-space operator, compiled on a site map."""
        hsys, lsys = self.model.system_info, self._liouville_system_info()
        return [self._compile_hilbert(SuperOp.left(op, hsys, lsys, opdict)[0], site_map), self._compile_hilbert(SuperOp.right(op, hsys, lsys, opdict)[0], site_map)]

    def _add_system_bath(self, H, spec: BathSpec, options, raw_bath, binds: List[int], site_map, opdict, effective_system_info, promoted: bool):
        channel = spec.channels[0]
        if promoted:
            Sp = self._compile_liouville_pair(channel.Sp, site_map, opdict)
            Sm = self._compile_liouville_pair(channel.Sm, site_map, opdict) if channel.Sm is not None else Sp
        elif channel.Sm is None:
            raise ValueError(f"Bath '{spec.tag}': a Liouville-space OQSModel needs each channel as BathCoupling(left-acting, right-acting).")
        else:
            Sp = Sm = [self._compile_hilbert(channel.Sp, site_map), self._compile_hilbert(channel.Sm, site_map)]
        if promoted and channel.Sm is None and options.preflight and isinstance(self.method, HEOM) and not _is_fermionic(spec.bath):
            self._heom_preflight(spec, options, raw_bath)
        return raw_bath.add_system_bath_generator(H, Sp, Sm=Sm, method=self.method.name, binds=binds, **options.ado_kwargs())

    def _heom_preflight(self, spec: BathSpec, options, raw_bath) -> None:
        """Run the warning-only stability check at the extreme eigenvalues of a coupling held on one composite mode, storing the report on the bath."""
        sysinfo = self.model.system_info
        try:
            s = np.linalg.eigvalsh(_local_matrix(spec.channels[0].Sp, sysinfo, _composite_of(sysinfo, spec.channels[0].sites())))
        except (ValueError, RuntimeError):  # coupling spans composites or needs a user operator dictionary: the check must never stop a build
            return
        raw_bath.preflight = heom_stability_preflight(raw_bath.heom_modes(**options.ado_kwargs()), raw_bath.mode_dims, s_left=float(s[-1]), s_right=float(s[0]))

    def _trace_state_product(self, leaf_order: List[str], raw_baths, bath_leaf_labels, hilbert_sysinfo=None) -> List[np.ndarray]:
        """Return each leaf's trace vector: the identity on system leaves and each bath's identity product state on its own leaves."""
        sysinfo = self.model.system_info
        leaf_to_bath = {label: tag for tag, labels in bath_leaf_labels.items() for label in labels}
        bath_states = {tag: raw_baths[tag].identity_product_state(method=self.method.name) for tag in bath_leaf_labels}
        product = []
        for label in leaf_order:
            if label in leaf_to_bath:
                tag = leaf_to_bath[label]
                product.append(bath_states[tag][bath_leaf_labels[tag].index(label)])
                continue
            fermi = [sysinfo[label][p].fermionic() for p in sysinfo.primitive_labels(label)]
            if not any(fermi):
                product.append(np.identity(sysinfo.local_dim(label), dtype=np.complex128).flatten())
                continue
            if not all(fermi):
                raise NotImplementedError(f"System composite '{label}' mixes fermionic and non-fermionic primitives, whose Liouville-space trace state is not supported.")
            # the superfermion trace vector of each fermionic (mode, tilde) pair is the phased pairing state (1, 0, 0, -i)
            vec = np.array([1.0], dtype=np.complex128)
            for p in sysinfo.primitive_labels(label):
                lhd = sysinfo[label][p].lhd
                if (lhd() if callable(lhd) else lhd) != 2:
                    raise NotImplementedError(f"Fermionic primitive '{p}' does not have local dimension 2, the only one supported.")
                vec = np.kron(vec, np.array([1.0, 0.0, 0.0, -1.0j], dtype=np.complex128))
            product.append(vec)
        return product


class HEOMMethodBuilder(LiouvillePhaseSpaceMethodBuilder):
    """Build HEOM simulations, with auxiliary density operators from an exponential fit of each bath."""

    methods = (HEOM,)

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return raw_bath._composite_modes

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.mode_dims


class PseudomodeMethodBuilder(LiouvillePhaseSpaceMethodBuilder):
    """Build pseudomode simulations, with damped auxiliary oscillators from an exponential fit of each bath."""

    methods = (Pseudomode,)

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return raw_bath._composite_modes

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.mode_dims
