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

from typing import List

import numpy as np

from pyttn.simulation.initial_state import paired_liouville_leaf_vectors
from pyttn.simulation.liouville import promote_to_liouville
from pyttn.simulation.model_builder import jordan_wigner_generator
from pyttn.ttns.sop.jordan_wigner import resolve_jordan_wigner_ordering
from pyttn.ttns.sop.labelled_SOP import lCSOP
from pyttn.ttns.sop.super_operator import SuperOp
from .base import BuildResult, _model_is_fermionic
from .hamiltonian import HamiltonianBathMethodBuilder
from .methods import LiouvilleUnitary


class LiouvilleUnitaryMethodBuilder(HamiltonianBathMethodBuilder):
    """Build Liouville-space unitary simulations: the Unitary system and bath, promoted to Liouville space."""

    methods = (LiouvilleUnitary,)

    def _finalise(self, ns, min_chi, max_chi, opdict, jordan_wigner_ordering, jordan_wigner_tol, backend) -> BuildResult:
        """Promote the Hilbert-space generator to Liouville space on the same tree, then Jordan-Wigner transform it."""
        representation = self.method.representation
        if representation == "ttndo" and self.method.bath_placement == "full":
            raise ValueError("representation='ttndo' needs a hierarchical tree to mirror, so it cannot use bath_placement='full'.")
        pinned = {"pinned_min": ns.pinned_min, "pinned_max": ns.pinned_max} if representation == "paired" else {}
        H = lCSOP(ns.H, {idx: label for label, idx in ns.site_map.items()})
        build = promote_to_liouville(ns.topo_min, ns.topo_max, H, ns.sysinfo, min_chi, max_chi, representation=representation, opdict=opdict, backend=backend, **pinned)
        generator, jw = build.generator, None
        if _model_is_fermionic(self.model):
            jw = resolve_jordan_wigner_ordering(jordan_wigner_ordering, build.topology.leaf_order(), build.system_info)
            generator = jordan_wigner_generator(generator, build.site_map, build.system_info, jw, jordan_wigner_tol)
        return BuildResult(generator=generator, system_modes=build.system_modes, topology=build.topology, capacity=build.capacity, site_map=build.site_map, baths=ns.raw_baths, trace_state=build.trace_state,
                           jordan_wigner_ordering=jw, system_info=build.system_info, backend=backend, bath_leaf_labels=ns.labels)

    def _multiset_generator(self, H, ns, opdict) -> tuple:
        """Return the commutator superoperator of the system and bath Hamiltonian, in paired Liouville space."""
        canonical = ns.sysinfo.build_system_modes(ns.sysinfo.composite_labels())["primitive_label_to_index"]
        H = lCSOP(H.compile(canonical, len(canonical)), {v: k for k, v in canonical.items()})
        lsys = ns.sysinfo.liouville_space(grouping="paired", suffix="~")
        return SuperOp.commutator(H, ns.sysinfo, lsys, opdict)[0], lsys, self.model.system_info, ns.sysinfo

    def _attach_hooks(self, result: BuildResult, ns, initial_state) -> None:
        if self.method.representation == "paired":
            return super()._attach_hooks(result, ns, initial_state)
        if initial_state is not None:
            raise NotImplementedError("representation='ttndo' cannot record an initial_state, since its mirrored tilde leaves have no vectorisation hook; use 'paired', or pass A= to from_build.")

    def build_generator(self, previous, opdict=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15):
        raise NotImplementedError("LiouvilleUnitary does not support build_generator; use build() instead.")

    def _result_opdict(self, opdict, site_map):
        return None

    def _local_state(self, label: str, entry):
        """Return one system mode's local density operator vectorised in the paired Liouville convention."""
        sysinfo = self.model.system_info
        if any(sysinfo[label][p].fermionic() for p in sysinfo.primitive_labels(label)):
            raise NotImplementedError(f"System mode '{label}' is fermionic, whose Jordan-Wigner ordered vectorisation is not a plain vec(rho); give the initial state as basis indices over every leaf, or as A=, instead.")
        return paired_liouville_leaf_vectors(label, entry, int(sysinfo.local_dim(label)))

    def _trace_state_product(self, leaf_order: List[str], raw_baths, bath_leaf_labels, hilbert_sysinfo=None) -> List[np.ndarray]:
        """Return each leaf's trace vector, the identity, since system and bath leaves are all Hilbert-space modes."""
        return [np.identity(hilbert_sysinfo.local_dim(label), dtype=np.complex128).flatten() for label in leaf_order]
