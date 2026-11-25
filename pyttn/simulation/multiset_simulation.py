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

from typing import Union

from pyttn.ttns import ms_sop_operator

from .build_result import BuildResult
from .initial_state import multiset_state_from_initial_state, topology_max_bond
from .multiset_observable import multiset_matrix_element, multiset_observable
from .observable import Observable
from .simulation import DMRGSimulation, TDVPSimulation

__all__ = ["MultisetDMRGSimulation", "MultisetTDVPSimulation", "multiset_state_from_initial_state"]


def _prime_multiset_mel(mel, A, nset: int, trace_state=None) -> None:
    """Prime a matrix_element evaluator's per-slice environments, required before it is used with an ms_ttn."""
    for i in range(nset):
        mel(A.slice(i))
    if trace_state is not None:
        for i in range(nset):
            mel(trace_state.slice(i))


class _MultisetSimulationMixin:
    """Shared construction, observable compilation and evaluation for the multiset siblings of :class:`TDVPSimulation`/:class:`DMRGSimulation`.

    :param build_result: The multiset build this simulation drives, used to route/compile observables via :func:`multiset_observable`/:func:`multiset_matrix_element`
    :type build_result: BuildResult
    :param opdict: Optional operator dictionary used to compile observables
    :type opdict: dict, optional
    """

    def __init__(self, A, H, *args, build_result: BuildResult, **kwargs):
        super().__init__(A, H, *args, build_result=build_result, **kwargs)
        _prime_multiset_mel(self.mel, self.A, self._build.nset, self._build.trace_state)

    _operator = staticmethod(ms_sop_operator)
    _multiset_sibling = None

    def refresh(self) -> None:
        """Rebuild the integrator's environment tensors and re-prime the matrix-element evaluator's per-slice environments."""
        super().refresh()
        _prime_multiset_mel(self.mel, self.A, self._build.nset, self._build.trace_state)

    def _compile_observable(self, obs: Observable) -> Observable:
        if obs.op is None:
            return obs
        promoted = multiset_observable(self._build, obs.op, opdict=self._opdict)
        return Observable(obs.label, op=promoted, mode=obs.mode)

    def _evaluate(self, observable: Observable, *extra_states) -> Union[float, complex]:
        ket = extra_states[0] if extra_states else self.A
        if observable.op is None:
            return sum(self.mel(self.A.slice(i), ket.slice(i)) for i in range(self._build.nset))
        return multiset_matrix_element(self.mel, self._build, observable.op, self.A, ket, opdict=self._opdict, backend=self.backend)


class MultisetTDVPSimulation(_MultisetSimulationMixin, TDVPSimulation):
    """The multiset sibling of :class:`TDVPSimulation`, driving an ``ms_ttn``/``ms_sop_operator`` pair.

    Observables are compiled through :func:`multiset_observable` and evaluated block by block through
    :func:`multiset_matrix_element`, rather than through a single :class:`matrix_element` call.
    """

    handled_builds = ()

    @classmethod
    def _seed_from_build(cls, build: BuildResult, A, dtype, pad: bool, kwargs: dict) -> dict:
        """Fill an assembled multiset state up to the build's largest proposed bond dimension, without padding."""
        if kwargs["krylov_init_max_chi"] is None and pad:
            return dict(kwargs, krylov_init_max_chi=topology_max_bond(build.topology.tree, dtype=dtype))
        return kwargs


class MultisetDMRGSimulation(_MultisetSimulationMixin, DMRGSimulation):
    """The multiset sibling of :class:`DMRGSimulation`, driving an ``ms_ttn``/``ms_sop_operator`` pair.

    Observables are compiled through :func:`multiset_observable` and evaluated block by block through
    :func:`multiset_matrix_element`, rather than through a single :class:`matrix_element` call.
    """

    handled_builds = ()
