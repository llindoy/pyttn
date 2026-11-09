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

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pyttn import matrix_element, ms_sop_operator, ms_ttn

from .build_result import BuildResult
from .initial_state import (
    Entry,
    InitialState,
    MixedState,
    _as_vector,
    _normalised_state,
    assemble_sum_of_products,
    pad_to_topology,
    local_density_matrix,
    mixed_state_from_entries,
    mixed_product_terms,
    resolve_terms,
    topology_max_bond,
    validate_initial_state,
)
from .multiset_observable import multiset_matrix_element, multiset_observable
from .observable import Observable
from .simulation import _build_opdict, DMRGSimulation, TDVPSimulation, default_krylov_init_order

__all__ = ["MultisetDMRGSimulation", "MultisetTDVPSimulation", "multiset_state_from_initial_state"]


def _prime_multiset_mel(mel, A, nset: int, trace_state=None) -> None:
    """Prime a matrix_element evaluator's per-slice environments, required before it is used with an ms_ttn."""
    for i in range(nset):
        mel(A.slice(i))
    if trace_state is not None:
        for i in range(nset):
            mel(trace_state.slice(i))


def _set_mode_local_dim(build: BuildResult, set_label: str, liouville: bool) -> int:
    """The Hilbert-space dimension a set-mode entry is validated/vectorised against: sqrt(nset) on a Liouville build (paired grouping), nset otherwise."""
    if not liouville:
        return build.nset
    dim = int(round(build.nset ** 0.5))
    if dim * dim != build.nset:
        raise NotImplementedError(f"The promoted set mode '{set_label}' has nset={build.nset}, which is not a perfect square, so it cannot be a paired Liouville-space composite (label, label~); an InitialState/MixedState cannot be routed to its slices in this build's convention.")
    return dim


def _check_set_mode_not_fermionic(build: BuildResult, set_label: str) -> None:
    """Raise if the promoted set mode has fermionic primitive content, whose vectorisation this module does not implement."""
    primitives = (build.set_mode_info or (None, {}))[1]
    if any(mode.fermionic() for mode in primitives.values()):
        raise NotImplementedError(f"The promoted set mode '{set_label}' is fermionic, and a fermionic local state is vectorised in the phased superfermion convention rather than as a plain vec(rho); give the initial state as a ready made A=, instead.")


def _set_mode_amplitudes(build: BuildResult, set_label: str, entry: Entry, liouville: bool, dim: int) -> np.ndarray:
    """The length-nset vector of slice amplitudes a set-mode entry (index/vector, or a density matrix on a Liouville build) expands to."""
    if liouville:
        return local_density_matrix(entry, dim, set_label).reshape(-1)
    return _as_vector(entry, dim, set_label)


def multiset_state_from_initial_state(build: BuildResult, initial_state=None, dtype=np.complex128, normalise: bool = True, options: Optional[dict] = None, pad: bool = True):
    """Assemble a multiset initial state on a build's topology, routing each product term to the slice its set-mode entry names.

    :param build: The multiset build (``build.nset`` set) whose topology, capacity and initial-state hooks the state is assembled against
    :type build: BuildResult
    :param initial_state: The pure or mixed state over the build's system modes (the promoted set mode included), the build's own default when omitted
    :type initial_state: InitialState or MixedState or dict, optional
    :param dtype: The dtype of the assembled state. (Default: np.complex128)
    :type dtype: type, optional
    :param normalise: Whether to scale the state to unit norm, or to unit trace on a Liouville-family build. (Default: True)
    :type normalise: bool, optional
    :param options: Attributes to set on the ttnExpression assembling any slice that needs a genuine sum of terms
    :type options: dict, optional
    :param pad: Whether a slice assembled from a sum is padded up to the build's proposed bond dimensions, so that every slice starts on the same manifold. (Default: True)
    :type pad: bool, optional
    :return: The assembled multiset state
    :rtype: ms_ttn

    :raises NotImplementedError: If this build has no set_mode_info, or if the set mode's local state cannot be vectorised in this build's convention
    :raises ValueError: If a term names a mode that is not a system mode of this build
    """
    if initial_state is None:
        initial_state = build.initial_state
    if isinstance(initial_state, dict):
        initial_state = mixed_state_from_entries(initial_state)
    if initial_state is None and build.local_state is not None:
        initial_state = InitialState.product()
    if not isinstance(initial_state, (InitialState, MixedState)):
        raise NotImplementedError("A multiset initial state is assembled from an InitialState, a MixedState or a dict of local states; a list of basis indices over every leaf has no single meaning across slices for a multiset build - pass one of those, or a ready made A=.")
    if build.set_mode_info is None:
        raise NotImplementedError("This multiset build carries no set_mode_info (the promoted set-mode label is unknown), so an initial state cannot be routed to its slices; pass a ready made A= instead.")

    if normalise:
        initial_state = _normalised_state(initial_state)

    set_label = build.set_mode_info[0]
    liouville = build.trace_state is not None
    _check_set_mode_not_fermionic(build, set_label)
    dim = _set_mode_local_dim(build, set_label, liouville)

    system_labels = [set_label] + list(build.system_state_labels or [])
    local_dims = dict(build.system_state_dims or {})
    local_dims[set_label] = dim
    validate_initial_state(initial_state, system_labels, local_dims, liouville=liouville)

    raw_terms = mixed_product_terms(initial_state) if liouville else (initial_state.terms or [(1.0, {})])

    by_slice: Dict[int, List[Tuple[complex, Dict[str, Entry]]]] = {}
    for coefficient, entries in raw_terms:
        remaining = {label: entry for label, entry in entries.items() if label != set_label}
        amplitudes = _set_mode_amplitudes(build, set_label, entries.get(set_label, 0), liouville, dim)
        for k, amplitude in enumerate(amplitudes):
            if amplitude == 0.0:
                continue
            by_slice.setdefault(k, []).append((complex(coefficient) * complex(amplitude), remaining))

    return _assemble_slices(build, by_slice, dtype=dtype, options=options, pad=pad)


def _assemble_slices(build: BuildResult, by_slice: Dict[int, List[Tuple[complex, Dict[str, Entry]]]], dtype, options: Optional[dict], pad: bool = True):
    """Build every slice of a multiset state: single-term (and unpopulated) slices batched through ms_ttn.set_product, multi-term slices overwritten one at a time via assign_slice."""
    nset = build.nset
    leaf_order = build.topology.leaf_order()

    coefficients: List[complex] = [0.0 + 0.0j] * nset
    products: List[Optional[List[np.ndarray]]] = [None] * nset
    summed: Dict[int, List[Tuple[complex, Dict[str, np.ndarray]]]] = {}

    for k in range(nset):
        terms_k = by_slice.get(k) or [(0.0 + 0.0j, {})]
        resolved = resolve_terms(build, terms_k) if len(terms_k) == 1 else None
        if resolved is not None and len(resolved) == 1:
            coefficient, vectors = resolved[0]
            missing = [leaf for leaf in leaf_order if leaf not in vectors]
            if missing:
                raise ValueError(f"No initial state was resolved for the leaves {missing} of slice {k}; the builder's method_leaf_state hook must cover every leaf of the topology that is not a system mode.")
            coefficients[k] = coefficient
            products[k] = [np.ascontiguousarray(vectors[leaf]) for leaf in leaf_order]
        else:
            summed[k] = resolve_terms(build, terms_k)

    placeholder = None
    for k in summed:
        if placeholder is None:
            placeholder = resolve_terms(build, [(1.0, {})])[0][1]
            placeholder = [np.ascontiguousarray(placeholder[leaf]) for leaf in leaf_order]
        products[k] = placeholder

    A = ms_ttn(nset, build.topology.tree, build.capacity.tree, dtype=dtype, backend=build.backend)
    A.set_product(np.array(coefficients, dtype=dtype), products, random_internal=False)

    for k, terms_k in summed.items():
        slice_state = assemble_sum_of_products(build.topology.tree, leaf_order, terms_k, dtype=dtype, backend=build.backend, capacity=build.capacity.tree, options=options)
        A.assign_slice(k, slice_state)

    # only a slice assembled from a sum comes out below the proposed bond dimensions
    if pad and summed:
        pad_to_topology(A, build)

    return A


class _MultisetSimulationMixin:
    """Shared construction, observable compilation and evaluation for the multiset siblings of :class:`TDVPSimulation`/:class:`DMRGSimulation`.

    :param build_result: The multiset build this simulation drives, used to route/compile observables via :func:`multiset_observable`/:func:`multiset_matrix_element`
    :type build_result: BuildResult
    :param opdict: Optional operator dictionary used to compile observables
    :type opdict: dict, optional
    """

    def __init__(self, A, H, *args, build_result: BuildResult, opdict: Optional[dict] = None, **kwargs):
        self._build = build_result
        self._opdict = opdict
        super().__init__(A, H, *args, **kwargs)
        _prime_multiset_mel(self.mel, self.A, self._build.nset, self._build.trace_state)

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
    def _from_build(cls, build: BuildResult, dt: Optional[float] = None, A=None, initial_state=None,
                    observables: Optional[Sequence[Observable]] = None, dtype=np.complex128, opdict=None,
                    krylov_init_order: Optional[int] = None, krylov_init_pad: bool = True, normalise: bool = True,
                    initial_state_options: Optional[dict] = None, **kwargs) -> "MultisetTDVPSimulation":
        """Construct a multiset TDVP simulation driving a build's generator - see :meth:`TDVPSimulation._from_build` for the parameters."""
        if dt is None:
            raise ValueError("Simulation.from_build needs a timestep for an integrator based method: pass dt=... .")
        supplied = A is not None
        if not supplied:
            A = multiset_state_from_initial_state(build, initial_state=initial_state, dtype=dtype, normalise=normalise, options=initial_state_options, pad=krylov_init_pad)
        elif initial_state is not None:
            raise ValueError("from_build was given both a ready made A= and an initial_state=; pass one or the other.")

        if krylov_init_order is None:
            krylov_init_order = default_krylov_init_order(kwargs.get("integrator"))
        if not supplied and krylov_init_order and kwargs.get("krylov_init_max_chi") is None and krylov_init_pad:
            kwargs["krylov_init_max_chi"] = topology_max_bond(build.topology.tree, dtype=dtype)
        kwargs["krylov_init_pad"] = krylov_init_pad

        # a build with custom operators carries their dictionary, keyed by its own mode ordering
        H = ms_sop_operator(build.generator, A, build.system_modes, *_build_opdict(build), hermitian=getattr(build, "hermitian", False))
        trace_state = build.trace_state
        mel = matrix_element(A, trace_state) if trace_state is not None else matrix_element(A)
        return cls(A, H, dt=dt, build_result=build, opdict=opdict, mel=mel, observables=observables,
                   reference_states=(trace_state,) if trace_state is not None else None,
                   system_modes=build.system_modes, site_map=build.site_map, dtype=dtype, backend=build.backend,
                   krylov_init_order=krylov_init_order, **kwargs)


class MultisetDMRGSimulation(_MultisetSimulationMixin, DMRGSimulation):
    """The multiset sibling of :class:`DMRGSimulation`, driving an ``ms_ttn``/``ms_sop_operator`` pair.

    Observables are compiled through :func:`multiset_observable` and evaluated block by block through
    :func:`multiset_matrix_element`, rather than through a single :class:`matrix_element` call.
    """

    handled_builds = ()

    @classmethod
    def _from_build(cls, build: BuildResult, nsweep: Optional[int] = None, A=None, initial_state=None,
                    observables: Optional[Sequence[Observable]] = None, dtype=np.complex128, opdict=None,
                    normalise: bool = True, initial_state_options: Optional[dict] = None, pad: bool = True,
                    **kwargs) -> "MultisetDMRGSimulation":
        """Construct a multiset DMRG ground state search over a build's generator - see :meth:`DMRGSimulation._from_build` for the parameters."""
        if nsweep is None:
            raise ValueError("DMRGSimulation.from_build needs a sweep count: pass nsweep=... .")
        if A is not None and initial_state is not None:
            raise ValueError("from_build was given both a ready made A= and an initial_state=; pass one or the other.")
        if A is None:
            A = multiset_state_from_initial_state(build, initial_state=initial_state, dtype=dtype, normalise=normalise, options=initial_state_options, pad=pad)

        # a build with custom operators carries their dictionary, keyed by its own mode ordering
        H = ms_sop_operator(build.generator, A, build.system_modes, *_build_opdict(build), hermitian=getattr(build, "hermitian", False))
        trace_state = build.trace_state
        mel = matrix_element(A, trace_state) if trace_state is not None else matrix_element(A)
        return cls(A, H, nsweep=nsweep, build_result=build, opdict=opdict, mel=mel, observables=observables,
                   reference_states=(trace_state,) if trace_state is not None else None,
                   system_modes=build.system_modes, site_map=build.site_map, dtype=dtype, backend=build.backend, **kwargs)
