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

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from pyttn.simulation.initial_state import InitialState, initial_state_terms, validate_initial_state
from pyttn.ttnpp import convert_to_dense
from pyttn.ttns.sop.system_information import SystemInfo
from ..tempo.influence import influence_coefficients, influence_coefficients_exponential
from ..tempo.tree_engine import TreeTempo
from ..topology import propose_system_topology
from .base import BuildResult, MethodBuilder, _model_is_fermionic
from .methods import TEMPO

__all__ = ["TEMPOMethodBuilder", "TempoBuild"]


@dataclass
class TempoBuild(BuildResult):
    """A build whose propagator advances the system itself rather than a generator.

    :param propagator: The engine the dynamics is run with, by repeated calls to its step
    :type propagator: TreeTempo
    """

    propagator: object = None


def _composite_of(sysinfo: SystemInfo, primitives: set) -> str:
    """Return the single composite mode holding a set of primitive labels."""
    owner = {p: c for c in sysinfo.composite_labels() for p in sysinfo.primitive_labels(c)}
    missing = {p for p in primitives if p not in owner}
    if missing:
        raise ValueError(f"The coupling operator acts on unknown primitive modes {sorted(missing)}.")
    composites = {owner[p] for p in primitives}
    if len(composites) != 1:
        raise ValueError(f"The coupling operator acts on the composite modes {sorted(composites)}.")
    return composites.pop()


def _local_matrix(op, sysinfo: SystemInfo, composite: str) -> np.ndarray:
    """Return the dense matrix of a labelled operator on one composite mode."""
    raw = SystemInfo({composite: dict(sysinfo[composite])}).build_system_modes([composite])
    site_map = raw["primitive_label_to_index"]
    return np.array(convert_to_dense(op.compile(site_map, len(site_map)), raw["system_modes"]), dtype=complex)


class TEMPOMethodBuilder(MethodBuilder):
    """Build TEMPO simulations, with one memory chain of the system's history per coupled mode."""

    methods = (TEMPO,)

    def build(self, chi=None, topology=None, multiset=False, initial_state=None, opdict=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", topology_options=None) -> TempoBuild:
        """Build the TEMPO propagator, taking the time step and memory from the TEMPO method object.

        :param chi: Not used; TEMPO truncates by the method's tol
        :param topology: The system topology, proposed if omitted
        :type topology: TopoTree, optional
        :param multiset: Not supported
        :param initial_state: The initial state, the lowest state of every mode if omitted
        :type initial_state: InitialState or MixedState or dict, optional
        :param opdict: Not supported
        :param jordan_wigner_ordering: Not supported, since TEMPO has no fermionic form
        :param jordan_wigner_tol: Not used
        :param backend: The backend of the propagator's state. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param topology_options: Keyword arguments for the system topology proposal
        :type topology_options: dict, optional
        :return: The build, whose propagator runs the dynamics
        :rtype: TempoBuild
        """
        method, model = self.method.resolved(self.model), self.model
        unsupported = {"chi": chi, "multiset": multiset or None, "opdict": opdict, "jordan_wigner_ordering": jordan_wigner_ordering}
        if any(v is not None for v in unsupported.values()):
            raise ValueError(f"TEMPO does not take {[k for k, v in unsupported.items() if v is not None]}; set its tol and memory on oqs.TEMPO(...).")
        if method.dt is None or method.nmemory is None:
            raise ValueError("TEMPO needs a time step and memory length, e.g. oqs.TEMPO(dt=0.01, nmemory=64).")
        model.validate()
        if not model.hilbert_space():
            raise ValueError("TEMPO requires a Hilbert-space OQSModel.")
        if _model_is_fermionic(model):
            raise NotImplementedError("TEMPO does not support fermionic content, since a fermionic coupling's Jordan-Wigner string is not a single-site operator.")
        if not model.baths:
            raise ValueError("TEMPO needs at least one bath.")

        system_topology = topology if topology is not None else propose_system_topology(model, **(topology_options or {}))
        couplings: Dict[str, List[tuple]] = {}
        for spec in model.baths:
            label, svals = self._coupling(spec, method.diagonal_tol)
            couplings.setdefault(label, []).append((svals, self._influence_coefficients(spec, method)))
        self._check_commuting(method.diagonal_tol)

        sysinfo = model.system_info
        labels = list(sysinfo.composite_labels())
        dims = {label: int(sysinfo.local_dim(label)) for label in labels}
        terms = initial_state_terms(initial_state if initial_state is not None else InitialState.product(), labels, dims)
        engine = TreeTempo(system_topology, sysinfo, model.system_generator, couplings, method.dt, method.nmemory, terms, tol=method.tol, order=method.order, propagator=method.propagator, backend=backend, **method.options)
        return TempoBuild(generator=None, system_modes=engine.system_modes, topology=engine.topology, capacity=engine.topology, site_map=engine.site_map, baths={spec.tag: spec.bath for spec in model.baths},
                          trace_state=engine.trace_state, system_info=sysinfo.liouville_space(grouping="paired", suffix="~"), backend=backend, propagator=engine, system_state_labels=labels, system_state_dims=dims,
                          initial_state=validate_initial_state(initial_state, labels, dims, liouville=True) if initial_state is not None else None, method=method)

    def _coupling(self, spec, diagonal_tol: float) -> tuple:
        """Return a bath's coupled mode and coupling eigenvalues, checking the coupling is one diagonal single-site operator."""
        if spec.nchannels() != 1 or spec.channels[0].Sm is not None:
            raise NotImplementedError(f"Bath '{spec.tag}': TEMPO needs one symmetric (Hermitian) coupling channel per bath.")
        try:
            label = _composite_of(self.model.system_info, spec.channels[0].sites())
        except ValueError as exc:
            raise ValueError(f"Bath '{spec.tag}': {exc}  TEMPO needs a single-site coupling operator, one that acts on one mode of the tree.") from None
        matrix = _local_matrix(spec.channels[0].Sp, self.model.system_info, label)
        if np.max(np.abs(matrix - np.diag(np.diag(matrix)))) > diagonal_tol:
            raise ValueError(f"Bath '{spec.tag}' couples through an operator that is not diagonal in the basis of mode '{label}'; work in the coupling eigenbasis of that mode instead.")
        return label, np.real(np.diag(matrix))

    def _check_commuting(self, diagonal_tol: float) -> None:
        """Check that the coupling operators of baths sharing a mode commute."""
        sysinfo, baths = self.model.system_info, self.model.baths
        for i, first in enumerate(baths):
            for second in baths[i + 1:]:
                label = _composite_of(sysinfo, first.channels[0].sites())
                if label != _composite_of(sysinfo, second.channels[0].sites()):
                    continue
                A, B = _local_matrix(first.channels[0].Sp, sysinfo, label), _local_matrix(second.channels[0].Sp, sysinfo, label)
                if np.max(np.abs(A @ B - B @ A)) > diagonal_tol:
                    raise ValueError(f"The coupling operators of baths '{first.tag}' and '{second.tag}' do not commute; TEMPO needs all coupling operators to share an eigenbasis.")

    def _influence_coefficients(self, spec, method) -> np.ndarray:
        """Return a bath's influence coefficients, in closed form when it has an exponential decomposition."""
        options = method.baths[spec.tag]
        if options.decomposition is not None:
            dk, zk = spec.bath.expfit(options.decomposition)[:2]
            return influence_coefficients_exponential(dk, zk, method.dt, method.nmemory)
        return influence_coefficients(spec.bath.Ct, method.dt, method.nmemory, npoints=options.npoints)
