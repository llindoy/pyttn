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

from abc import ABC, abstractmethod
import copy
from typing import ClassVar, Dict, List, Optional, Sequence, Tuple, Union
import time

import numpy as np

from pyttn.ttns import dmrg, matrix_element, sop_operator, tdvp
from pyttn import ttnpp
from pyttn._renamed import renamed_keywords, renamed_property
from pyttn.ttns.sop import lCSOP, lSOP
from pyttn.ttns.operators.build import build_operator

from .build_result import BuildResult
from .initial_state import state_from_build, topology_max_bond
from .observable import Observable
from .operators import compile_operator
from .results import ResultsBuffer


def _compiled_observable(obs: Observable, A, system_modes, site_map: Optional[Dict[str, int]], backend: str) -> Observable:
    """Compile obs's operator if it is a labelled lSOP/lCSOP, otherwise return obs unchanged."""
    if not isinstance(obs.op, (lSOP, lCSOP)):
        return obs
    if site_map is None or system_modes is None:
        raise ValueError(f"Observable '{obs.label}' has a labelled (lSOP/lCSOP) operator, but no site_map/system_modes was given to compile it - pass site_map=... and system_modes=... (e.g. result.site_map/result.system_modes from a MethodBuilder.build(...) call) to the Simulation constructor.")
    compiled = build_operator(obs.op, system_modes, site_map=site_map, nmodes=len(site_map), A=A, backend=backend)
    return Observable(obs.label, op=compiled, mode=obs.mode)


def _normalise_states(states) -> tuple:
    """Convert ``states`` into a tuple of reference states."""
    if states is None:
        return ()
    if isinstance(states, (list, tuple)):
        return tuple(states)
    return (states,)


def _logarithmic_ramp(integrator, A, H, dt: float, t0: float = 0.0, nstep: int = 5, nscale: float = 1e-5) -> float:
    """Advance the first timestep using logarithmically spaced substeps.

    :param integrator: The integrator to advance
    :type integrator: TDVP
    :param A: The state to evolve
    :type A: ttn or ms_ttn
    :param H: The generator
    :type H: sop_operator or ms_sop_operator
    :param dt: The timestep this ramp replaces
    :type dt: float
    :param t0: Initial time, defaults to 0.0
    :type t0: float, optional
    :param nstep: The number of logarithmically spaced substeps, defaults to 5
    :type nstep: int, optional
    :param nscale: The size of the first substep, as a fraction of ``dt``, defaults to 1e-5
    :type nscale: float, optional
    :return: The time reached after the ramp, ``t0 + dt``
    :rtype: float
    """
    tp = 0.0
    ts = np.logspace(np.log10(dt * nscale), np.log10(dt), nstep)
    for ti in ts:
        integrator.dt = ti - tp
        integrator.step(A, H)
        tp = ti
    return t0 + tp


class Simulation(ABC):
    """Base class for simulation workflows, owning the observables, the results buffer and the run/step scaffolding.

    :param observables: The observables to measure at each recorded step
    :type observables: list[Observable], optional
    :param reference_states: Additional fixed states passed to observables
    :type reference_states: object or sequence, optional
    :param extra_labels: Additional results columns filled by :meth:`_extra_values`
    :type extra_labels: list[str], optional
    :param nrecords: The number of records to preallocate in the results buffer. (Default: 1)
    :type nrecords: int, optional
    :param dtype: The dtype used for the observable columns of the results buffer
    :type dtype: type, optional
    :param stride: Measurement interval, in steps. (Default: 1)
    :type stride: int, optional
    :param nstep: The number of steps this simulation runs for, or None if it is open ended
    :type nstep: int, optional
    :param output_file: Optional intermediate results file
    :type output_file: str, optional
    :param output_stride: Results flush interval, in records. (Default: 10)
    :type output_stride: int, optional
    :param checkpoint_file: Optional checkpoint file
    :type checkpoint_file: str, optional
    :param checkpoint_stride: Checkpoint interval, in records
    :type checkpoint_stride: int, optional
    """

    handled_builds: ClassVar[Tuple[type, ...]] = ()
    _build_registry: ClassVar[Dict[type, type]] = {}

    @renamed_keywords(nsteps="nstep")
    def __init__(self, observables: Optional[Sequence[Observable]] = None, reference_states: Optional[Sequence] = None,
                 extra_labels: Optional[Sequence[str]] = None, nrecords: int = 1, dtype=np.complex128, stride: int = 1,
                 nstep: Optional[int] = None, output_file: Optional[str] = None, output_stride: int = 10,
                 checkpoint_file: Optional[str] = None, checkpoint_stride: Optional[int] = None,
    ):
        self.observables: List[Observable] = [self._compile_observable(obs) for obs in (observables or [])]
        self.reference_states = _normalise_states(reference_states)

        labels = [obs.label for obs in self.observables] + list(extra_labels or [])
        self.results = ResultsBuffer(labels, nrecords, dtype=dtype, grow=True)

        self.stride = stride
        self.output_file = output_file
        self.output_stride = output_stride
        self.checkpoint_file = checkpoint_file
        self.checkpoint_stride = checkpoint_stride

        self.nstep = nstep
        self._t_start = 0
        self._position = 0.0
        self._steps_taken = 0
        self._record_index = 0
        self._initialised = False
        self._finalised = False
        self._adhoc: Dict[int, Tuple[object, Observable]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        for build_type in cls.__dict__.get("handled_builds", ()):
            Simulation._build_registry[build_type] = cls

    @classmethod
    def from_build(cls, build, **kwargs) -> "Simulation":
        """Construct the :class:`Simulation` that handles this build's type.

        :param build: The build to drive
        :type build: BuildResult or a method specific build type
        :param `**kwargs`: Additional keyword arguments forwarded to the handling simulation's constructor
        :return: The constructed simulation
        :rtype: Simulation

        :raises TypeError: If no registered simulation handles this build type
        """
        if cls is not Simulation:
            return cls._from_build(build, **kwargs)
        for base in type(build).__mro__:
            handler = Simulation._build_registry.get(base)
            if handler is not None:
                return handler._from_build(build, **kwargs)
        raise TypeError(f"No Simulation is registered for build type '{type(build).__name__}'; registered build types are {[t.__name__ for t in Simulation._build_registry]} (a handling Simulation subclass declares 'handled_builds = ({type(build).__name__},)'). Is the package providing it imported?")

    @classmethod
    def _from_build(cls, build, **kwargs) -> "Simulation":
        """Construct this simulation from a build it handles."""
        raise NotImplementedError(f"{cls.__name__} does not implement construction from a build.")

    def start_timer(self) -> None:
        """(Re)start the wall-clock timer used to record ``runtime`` at each
        :meth:`measure` call; called automatically by :meth:`initialise`."""
        self._t_start = time.perf_counter()

    def elapsed(self) -> float:
        """Return the wall-clock seconds since :meth:`start_timer` was last called."""
        return time.perf_counter() - self._t_start

    @property
    @abstractmethod
    def state(self):
        """The current state acted on by this simulation."""

    @property
    def time(self) -> float:
        """The current position of the simulation: its time, or its sweep index for a sweep based method."""
        return self._position

    @property
    def steps_taken(self) -> int:
        """The number of steps taken so far."""
        return self._steps_taken

    nsteps = renamed_property("nsteps", "nstep")

    @property
    def finished(self) -> bool:
        """Whether this simulation has reached its final step or converged."""
        return self.nstep is not None and self._steps_taken >= self.nstep

    def initialise(self) -> None:
        """Start the timer and record the initial point, doing nothing if this has already happened."""
        if self._initialised:
            return
        self._initialised = True
        self.start_timer()

        position = self._initial_point()
        if position is not None:
            self._position = position
            self.measure(self._record_index, position, extra_states=self.reference_states, extra_values=self._extra_values())
            self._record_index += 1

    def step(self, n: int = 1) -> Optional[Dict[str, Union[float, complex]]]:
        """Advance the simulation by ``n`` steps, measuring and recording as configured.

        :param n: The number of steps to take. (Default: 1)
        :type n: int, optional
        :return: The values recorded by the last of these steps, or None if that step was not a measured one
        :rtype: dict[str, float or complex] or None
        """
        self.initialise()

        values = None
        for _ in range(n):
            if self.finished:
                break
            values = None
            self._position = self._advance()
            self._steps_taken += 1

            if self._steps_taken % self.stride == 0:
                values = self.measure(self._record_index, self._position, extra_states=self.reference_states, extra_values=self._extra_values())
                self._record_index += 1
                self._flush(self._record_index)
        return values

    def finalise(self) -> None:
        """Write the final results and checkpoint, doing nothing if this has already happened."""
        if self._finalised:
            return
        self._finalised = True
        if self.output_file:
            self.results.to_hdf5(self.output_file)
        if self.checkpoint_file:
            self.checkpoint(self.checkpoint_file)

    def run(self) -> ResultsBuffer:
        """Run this simulation to completion from wherever it currently is, returning its populated results.

        :return: The results recorded throughout the run
        :rtype: ResultsBuffer

        :raises ValueError: If this simulation is open ended, and so has no completion to run to
        """
        if self.nstep is None:
            raise ValueError(f"{type(self).__name__}.run() needs a step count to run to, but this simulation is open ended (nstep is None) - drive it with initialise()/step()/finalise() instead.")
        self.initialise()
        self.step(self.nstep - self._steps_taken)
        self.finalise()
        return self.results

    def measure(self, index: int, t: float, extra_states: Sequence = (), extra_values: Optional[Dict[str, Union[float, complex]]] = None) -> Dict[str, Union[float, complex]]:
        """Evaluate and record all observables.

        :param index: The results buffer index
        :type index: int
        :param t: The time (or step position) to record
        :type t: float
        :param extra_states: Additional states passed to observables.
        :type extra_states: tuple, optional
        :param extra_values: Additional label/value pairs to record (e.g. a DMRG sweep energy, which is not evaluated through a matrix element)
        :type extra_values: dict, optional
        :return:  Recorded values keyed by label.
        :rtype: dict[str, float or complex]
        """
        values = {obs.label: self._evaluate(obs, *extra_states) for obs in self.observables}
        if extra_values:
            values.update(extra_values)
        self.results.record(index, t, values, maxchi=self._maximum_bond_dimension(), runtime=self.elapsed())
        return values

    def evaluate(self, *observables) -> Dict[str, Union[float, complex]]:
        """Evaluate observables at the current state without recording anything.

        :param `*observables`: The quantities to evaluate: a registered observable's label, an :class:`Observable`, or a bare operator, defaulting to every registered observable
        :return: The evaluated values, keyed by label (an operator given bare is keyed "obs<argument index>")
        :rtype: dict[str, float or complex]

        :raises KeyError: If a label is given that no registered observable carries
        """
        if not observables:
            return {obs.label: self._evaluate(obs, *self.reference_states) for obs in self.observables}

        resolved = [self._resolve_observable(obs, index) for index, obs in enumerate(observables)]
        return {obs.label: self._evaluate(obs, *self.reference_states) for obs in resolved}

    def checkpoint(self, fname: str) -> None:
        """Save the current state to disk.

        :param fname: The output file name
        :type fname: str
        """
        self.state.save(fname)

    def _resolve_observable(self, obs, index: int) -> Observable:
        """Return the compiled :class:`Observable` for one :meth:`evaluate` argument, compiling and caching it if it is new."""
        if isinstance(obs, str):
            for registered in self.observables:
                if registered.label == obs:
                    return registered
            raise KeyError(f"'{obs}' is not a registered observable of this simulation; its labels are {[o.label for o in self.observables]}.")

        key = id(obs)
        if key in self._adhoc:
            return self._adhoc[key][1]
        compiled = self._compile_observable(obs if isinstance(obs, Observable) else Observable(f"obs{index}", op=obs))
        self._adhoc[key] = (obs, compiled)
        return compiled

    def _compile_observable(self, obs: Observable) -> Observable:
        """Return obs in the form this simulation's :meth:`_evaluate` needs, by default unchanged."""
        return obs

    def _initial_point(self) -> Optional[float]:
        """Return the position at which the initial point is recorded, or None if this method records none."""
        return 0.0

    def _extra_values(self) -> Optional[Dict[str, Union[float, complex]]]:
        """Return any non-observable values to record alongside a measurement."""
        return None

    def _maximum_bond_dimension(self) -> float:
        """Return the maximum bond dimension of the current state."""
        return 0.0

    @abstractmethod
    def _advance(self) -> float:
        """Advance the simulation by one step, returning the position reached."""

    @abstractmethod
    def _evaluate(self, observable: Observable, *extra_states) -> Union[float, complex]:
        """Evaluate one observable at the current state."""

    def _flush(self, record_index: int) -> None:
        if self.output_file and record_index % self.output_stride == 0:
            self.results.to_hdf5(self.output_file)
        if self.checkpoint_file and self.checkpoint_stride and record_index % self.checkpoint_stride == 0:
            self.checkpoint(self.checkpoint_file)


class IntegratorSimulation(Simulation):
    """A :class:`Simulation` advancing a state ``A`` under a generator ``H`` with a pyTTN integrator.

    :param A: The state to act on
    :type A: ttn or ms_ttn
    :param H: The generator
    :type H: sop_operator or ms_sop_operator
    :param integrator: Optional pre-built integrator.
    :type integrator: TDVP or DMRG, optional
    :param expansion: The bond dimension expansion strategy to use
    :type expansion: str, optional
    :param integrator_kwargs: Additional integrator arguments.
    :type integrator_kwargs: dict, optional
    :param mel: Optional matrix-element evaluator.
    :type mel: matrix_element, optional
    :param observables: The observables to measure at each recorded step
    :type observables: list[Observable], optional
    :param reference_states: Additional fixed states passed to observables
    :type reference_states: object or sequence, optional
    :param system_modes: The system_modes describing ``A`` - only needed if any ``observables`` use a labelled (``lSOP``/``lCSOP``) operator
    :type system_modes: system_modes, optional
    :param site_map: Mapping from site label to physical mode index, required  alongside ``system_modes``
    :type site_map: dict[str, int], optional
    :param backend: Compute backend ({"blas","cuda"}) used to compile labelled observable operators; defaults to ``A.backend()``
    :type backend: str, optional
    :param build_result: The build A lives on, whose Jordan-Wigner ordering and operator dictionaries labelled observables are compiled with
    :type build_result: BuildResult, optional
    :param opdict: Optional operator dictionary used to compile observables against ``build_result``
    :type opdict: OperatorDictionary or LabelledOperatorDictionary, optional
    :param `**kwargs`: Additional keyword arguments forwarded to :class:`Simulation`
    """

    def __init__(self, A, H, integrator=None, expansion: str = "onesite", integrator_kwargs: Optional[dict] = None,
                 mel=None, observables: Optional[Sequence[Observable]] = None, reference_states: Optional[Sequence] = None,
                 system_modes=None, site_map: Optional[Dict[str, int]] = None, backend: Optional[str] = None,
                 build_result: Optional[BuildResult] = None, opdict=None, **kwargs,
    ):
        self.A = A
        self.H = H
        self.integrator = integrator if integrator is not None else self._build_integrator(A, H, expansion, **(integrator_kwargs or {}))
        self.mel = mel if mel is not None else matrix_element(A, *_normalise_states(reference_states))
        self.backend = backend if backend is not None else A.backend()
        self._system_modes = system_modes
        self._site_map = site_map
        self._build = build_result
        self._opdict = opdict

        super().__init__(observables=observables, reference_states=reference_states, **kwargs)

    #: the operator class a build's generator is compiled to
    _operator = staticmethod(sop_operator)
    #: the name of the multiset_simulation class that drives a multiset build in place of this one
    _multiset_sibling: ClassVar[Optional[str]] = None

    @classmethod
    def _from_build(cls, build: BuildResult, A=None, initial_state=None, observables: Optional[Sequence[Observable]] = None,
                    dtype=np.complex128, opdict=None, normalise: bool = True, initial_state_options: Optional[dict] = None,
                    pad: bool = True, **kwargs) -> "IntegratorSimulation":
        """Construct this simulation, or its multiset sibling for a multiset build, driving a build's generator from A or from a state assembled on the build."""
        if build.state_kind == "multiset" and cls._multiset_sibling is not None:
            from . import multiset_simulation

            cls = getattr(multiset_simulation, cls._multiset_sibling)
        if A is not None and initial_state is not None:
            raise ValueError("from_build was given both a ready made A= and an initial_state=; pass one or the other.")
        if A is None:
            A = state_from_build(build, initial_state=initial_state, dtype=dtype, normalise=normalise, options=initial_state_options, pad=pad)
            kwargs = cls._seed_from_build(build, A, dtype, pad, kwargs)

        # a build with custom operators carries their dictionary, keyed by its own mode ordering
        H = cls._operator(build.generator, A, build.system_modes, *_build_opdict(build), hermitian=getattr(build, "hermitian", False))
        trace_state = build.trace_state
        return cls(A, H, observables=observables, reference_states=(trace_state,) if trace_state is not None else None, system_modes=build.system_modes,
                   site_map=build.site_map, dtype=dtype, backend=build.backend, build_result=build, opdict=opdict, **kwargs)

    @classmethod
    def _seed_from_build(cls, build: BuildResult, A, dtype, pad: bool, kwargs: dict) -> dict:
        """Return the constructor keywords of a simulation of a state assembled on a build."""
        return kwargs

    @staticmethod
    @abstractmethod
    def _build_integrator(A, H, expansion: str, **kwargs):
        """Build the default integrator for this simulation type."""

    @property
    def state(self):
        """The current state acted on by this simulation."""
        return self.A

    @state.setter
    def state(self, A) -> None:
        if type(A) is not type(self.A):
            raise TypeError(f"This simulation's state is a {type(self.A).__name__}, so it cannot be replaced by a {type(A).__name__}.")
        if A.backend() != self.A.backend():
            raise ValueError(f"The replacement state is on the '{A.backend()}' backend, but this simulation runs on '{self.A.backend()}'.")
        if A.ntensors() != self.A.ntensors() or list(A.mode_dimensions()) != list(self.A.mode_dimensions()):
            raise ValueError("The replacement state does not have this simulation's topology (its node count or mode dimensions differ), and the generator and observables are compiled against that topology.")
        self.A = A
        self.mel = matrix_element(A, *self.reference_states) if self.reference_states else matrix_element(A)
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the integrator's environment tensors after the state has been changed in place or replaced."""
        self.integrator.prepare_environment(self.A, self.H)

    def _compile_observable(self, obs: Observable) -> Observable:
        if self._build is None:
            return _compiled_observable(obs, self.A, self._system_modes, self._site_map, self.backend)
        return Observable(obs.label, op=compile_operator(obs.op, self._build, A=self.A, opdict=self._opdict, backend=self.backend), mode=obs.mode)

    def _evaluate(self, observable: Observable, *extra_states) -> Union[float, complex]:
        return observable.evaluate(self.mel, self.A, *extra_states)

    def _maximum_bond_dimension(self) -> float:
        return self.A.maximum_bond_dimension()


# the largest bond the Krylov fill builds on: its Taylor terms are compressed to the fill's bond dimension, so filling
# up to a large fixed chi costs hours, while a small fill padded to the target gives the same dynamics
_KRYLOV_FILL_CHI = 16


def default_krylov_init_order(integrator=None) -> int:
    """The default krylov_init_order, 2 for a run whose integrator is built here and 0 with a pre-built integrator."""
    return 0 if integrator is not None else 2


def krylov_initialise(A, H, dt, order, tol, max_chi):
    """Fill the unoccupied functions of A with the Krylov initialisation of the backend A lives on."""
    module = ttnpp.cuda if A.backend() == "cuda" else ttnpp
    module.krylov_initialise(A, H, dt, order, tol, max_chi)


def _seed(A, H, dt, order, tol, max_chi, pad_target=None) -> None:
    """Fill the unoccupied functions of A by Krylov initialisation, then pad it to the bond dimensions of a reference state or a build."""
    krylov_initialise(A, H, dt, order, tol, max_chi)
    if isinstance(pad_target, BuildResult):
        A.pad_to(pad_target.topology.tree, pad_target.capacity.tree)
    elif pad_target is not None:
        A.pad_to(pad_target)


def _build_opdict(build):
    """The build's operator dictionary as an optional trailing argument of the operator constructors."""
    opdict = getattr(build, "opdict", None)
    return () if opdict is None else (opdict,)


class TDVPSimulation(IntegratorSimulation):
    """A :class:`Simulation` performing real- or imaginary-time dynamics with TDVP.

    :param A: The initial state
    :type A: ttn or ms_ttn
    :param H: The generator
    :type H: sop_operator or ms_sop_operator
    :param dt: The timestep used for integration
    :type dt: float
    :param nstep: The number of timesteps to perform
    :type nstep: int
    :param coefficient: Evolution coefficient (``-1j`` for real time,``-1`` for imaginary time)
    :type coefficient: complex, optional
    :param stride: Measurement interval, defaults to 1
    :type stride: int, optional
    :param output_file: Optional intermediate results file
    :type output_file: str, optional
    :param output_stride: Results flush interval, defaults to 10
    :type output_stride: int, optional
    :param checkpoint_file: Optional checkpoint file.
    :type checkpoint_file: str, optional
    :param checkpoint_stride: Checkpoint interval.
    :type checkpoint_stride: int, optional
    :param initial_ramp_steps: Number of logarithmic startup substeps.
    :type initial_ramp_steps: int, optional
    :param initial_ramp_scale: Relative size of the first startup substep., defaults to 1e-5
    :type initial_ramp_scale: float, optional
    :param krylov_init_order: The number of applications of ``H`` used to fill ``A``'s unoccupied single-particle functions before the integrator is built, 0 leaving ``A`` untouched, defaulting to :func:`default_krylov_init_order`.  An unseeded or product state start of an adaptive run, abelian ones especially, needs this seed to open the labels its first steps reach
    :type krylov_init_order: int, optional
    :param krylov_init_tol: The singular value tolerance used by that initialisation. (Default: 1e-14)
    :type krylov_init_tol: float, optional
    :param krylov_init_max_chi: The maximum bond dimension that initialisation grows a bond to, taken from ``expansion`` and ``krylov_init_pad`` when omitted
    :type krylov_init_max_chi: int, optional
    :param krylov_init_pad: Whether a subspace expansion run's initialisation grows the bonds towards ``A``'s bond capacities and a fixed bond run's fills at most 16 functions and is padded back to ``A``'s bond dimensions, rather than both filling within ``A``'s largest bond dimension, or a build whose proposed bond dimensions a fill of at most 16 functions is padded to. (Default: True)
    :type krylov_init_pad: bool or BuildResult, optional
    :param `**kwargs`: Additional keyword arguments forwarded to :class:`IntegratorSimulation`
    """

    handled_builds = (BuildResult,)
    _multiset_sibling = "MultisetTDVPSimulation"

    def __init__(self, A, H, dt: float, nstep: int, coefficient: Union[float, complex] = -1.0j, stride: int = 1, *,
                integrator=None, expansion: str = "onesite", dtype=np.complex128, initial_ramp_steps: int = 5,
                initial_ramp_scale: float = 1e-5, krylov_init_order: Optional[int] = None, krylov_init_tol: float = 1e-14,
                krylov_init_max_chi: Optional[int] = None, krylov_init_pad: Union[bool, BuildResult] = True, **kwargs,
    ):
        if krylov_init_order is None:
            krylov_init_order = default_krylov_init_order(integrator)
        if krylov_init_order:
            if integrator is not None:
                raise ValueError("krylov_init_order fills the unoccupied single-particle functions of A before the integrator is built, so it cannot be combined with a pre-built integrator= (its environment tensors would be sized from the state as it was); let TDVPSimulation build the integrator, or call pyttn.ttnpp.krylov_initialise yourself.")
            max_chi, pad_target = krylov_init_max_chi, None
            if isinstance(krylov_init_pad, BuildResult):
                # a state assembled on a build fills at most to _KRYLOV_FILL_CHI and is padded to the build's proposed bonds
                pad_target = krylov_init_pad
                if max_chi is None:
                    max_chi = min(_KRYLOV_FILL_CHI, topology_max_bond(pad_target.topology.tree, dtype=dtype))
            elif max_chi is None and expansion != "subspace":
                # a fixed bond run fills its bonds, at most to _KRYLOV_FILL_CHI, and is padded back to the bonds it had
                pad_target = copy.deepcopy(A) if krylov_init_pad else None
                max_chi = min(_KRYLOV_FILL_CHI, A.maximum_bond_dimension()) if krylov_init_pad else A.maximum_bond_dimension()
            elif max_chi is None:
                # an adaptive run leaves its bonds unfilled, short of their caps, so that the expansion has room
                max_chi = 0 if krylov_init_pad else A.maximum_bond_dimension()
            _seed(A, H, dt, krylov_init_order, krylov_init_tol, max_chi, pad_target)

        super().__init__(A, H, integrator=integrator, expansion=expansion, dtype=dtype, stride=stride, nrecords=nstep // stride + 1, nstep=nstep, **kwargs)
        self.integrator.dt = dt
        self.integrator.coefficient = coefficient

        self.dt = dt
        self.initial_ramp_steps = initial_ramp_steps
        self.initial_ramp_scale = initial_ramp_scale

    @staticmethod
    def _build_integrator(A, H, expansion: str, **kwargs):
        return tdvp(A, H, expansion=expansion, **kwargs)

    @classmethod
    def _from_build(cls, build: BuildResult, dt: Optional[float] = None, A=None, initial_state=None,
                    observables: Optional[Sequence[Observable]] = None, dtype=np.complex128, opdict=None,
                    krylov_init_order: Optional[int] = None, krylov_init_tol: float = 1e-14,
                    krylov_init_max_chi: Optional[int] = None, krylov_init_pad: bool = True,
                    normalise: bool = True, initial_state_options: Optional[dict] = None, **kwargs) -> "TDVPSimulation":
        """Construct a TDVP simulation driving a build's generator.

        :param build: The build to drive
        :type build: BuildResult
        :param dt: The timestep used for integration
        :type dt: float
        :param A: The initial state, constructed from the build's topology if omitted
        :type A: ttn, optional
        :param initial_state: The initial state of the system modes, whose bath and auxiliary leaves the build fills in, or a list of basis indices over every leaf (which overrides the build's own bath state), the lowest state of every mode if omitted
        :type initial_state: InitialState or MixedState or dict or list[int], optional
        :param observables: The observables to measure, whose operators are compiled against the build
        :type observables: list[Observable], optional
        :param dtype: The dtype of a constructed ``A`` and of the results columns
        :type dtype: type, optional
        :param opdict: Optional operator dictionary used to compile the observables
        :type opdict: dict, optional
        :param krylov_init_order: The number of applications of the generator used to fill the unoccupied single-particle functions of ``A``, 0 disabling it, defaulting to :func:`default_krylov_init_order`
        :type krylov_init_order: int, optional
        :param krylov_init_max_chi: The maximum bond dimension that initialisation grows a bond to before the padding, at most 16 when omitted and padding is on
        :type krylov_init_max_chi: int, optional
        :param krylov_init_tol: The singular value tolerance used by that initialisation. (Default: 1e-14)
        :type krylov_init_tol: float, optional
        :param krylov_init_pad: Whether the assembled state is padded out to the build's proposed initial bond dimensions, so that it starts on the same manifold as a single product term. (Default: True)
        :type krylov_init_pad: bool, optional
        :param normalise: Whether the initial state is scaled to unit norm, or to unit trace on a Liouville-family build. (Default: True)
        :type normalise: bool, optional
        :param initial_state_options: Attributes to set on the ttnExpression that sums the initial state's terms, each overriding the default evaluation option for it
        :type initial_state_options: dict, optional
        :param `**kwargs`: Additional keyword arguments forwarded to :class:`TDVPSimulation`
        :return: The constructed simulation
        :rtype: TDVPSimulation

        :raises ValueError: If no timestep is given
        """
        if dt is None:
            raise ValueError("Simulation.from_build needs a timestep for an integrator based method: pass dt=... (only a build that fixes its own timestep, such as a TEMPO build, may omit it).")
        return super()._from_build(build, dt=dt, A=A, initial_state=initial_state, observables=observables, dtype=dtype, opdict=opdict,
                                   normalise=normalise, initial_state_options=initial_state_options, pad=krylov_init_pad,
                                   krylov_init_order=krylov_init_order, krylov_init_tol=krylov_init_tol,
                                   krylov_init_max_chi=krylov_init_max_chi, krylov_init_pad=krylov_init_pad, **kwargs)

    @classmethod
    def _seed_from_build(cls, build: BuildResult, A, dtype, pad: bool, kwargs: dict) -> dict:
        """Pad the seed of a state assembled on a build to the build's proposed bond dimensions."""
        return dict(kwargs, krylov_init_pad=build) if pad else kwargs

    def _advance(self) -> float:
        if self._steps_taken == 0 and self.initial_ramp_steps:
            t = _logarithmic_ramp(self.integrator, self.A, self.H, self.dt, t0=self._position, nstep=self.initial_ramp_steps, nscale=self.initial_ramp_scale)
            self.integrator.dt = self.dt
            return t
        self.integrator.step(self.A, self.H)
        return self._position + self.dt


class DMRGSimulation(IntegratorSimulation):
    """A :class:`Simulation` performing a ground state search with DMRG.

    :param A: The initial state
    :type A: ttn or ms_ttn
    :param H: The generator
    :type H: sop_operator or ms_sop_operator
    :param nsweep: The maximum number of sweeps to perform
    :type nsweep: int
    :param energy_tol: Optional energy convergence tolerance
    :type energy_tol: float, optional
    :param output_file: Optional intermediate results file
    :type output_file: str, optional
    :param output_stride: Results flush interval, defaults to 10
    :type output_stride: int, optional
    :param checkpoint_file: Optional checkpoint file.
    :type checkpoint_file: str, optional
    :param checkpoint_stride: Checkpoint interval.
    :type checkpoint_stride: int, optional
    :param `**kwargs`: Additional keyword arguments forwarded to :class:`IntegratorSimulation`
    """

    _multiset_sibling = "MultisetDMRGSimulation"

    def __init__(self, A, H, nsweep: int, energy_tol: Optional[float] = None, **kwargs):
        super().__init__(A, H, extra_labels=["E"], nrecords=nsweep, nstep=nsweep, **kwargs)

        self.nsweep = nsweep
        self.energy_tol = energy_tol
        self._energy = None
        self._converged = False

    @staticmethod
    def _build_integrator(A, H, expansion: str, **kwargs):
        return dmrg(A, H, expansion=expansion, **kwargs)

    @property
    def finished(self) -> bool:
        """Whether the maximum number of sweeps has been taken, or the energy has converged to ``energy_tol``."""
        return self._converged or super().finished

    def _initial_point(self) -> Optional[float]:
        return None

    def _advance(self) -> float:
        sweep = self._steps_taken
        self.integrator.step(self.A, self.H)
        energy = self.integrator.E()

        if self.energy_tol is not None and self._energy is not None and abs(energy - self._energy) < self.energy_tol:
            self._converged = True
        self._energy = energy
        return sweep

    def _extra_values(self) -> Dict[str, Union[float, complex]]:
        return {"E": self._energy}

    @classmethod
    def _from_build(cls, build: BuildResult, nsweep: Optional[int] = None, A=None, initial_state=None,
                    observables: Optional[Sequence[Observable]] = None, dtype=np.complex128, opdict=None,
                    normalise: bool = True, initial_state_options: Optional[dict] = None, pad: bool = True,
                    **kwargs) -> "DMRGSimulation":
        """Construct a DMRG ground state search over a build's generator.

        :param build: The build to search
        :type build: BuildResult
        :param nsweep: The maximum number of sweeps to perform
        :type nsweep: int
        :param A: The initial state, constructed from the build's topology if omitted
        :type A: ttn, optional
        :param initial_state: The initial state to start from, taken from the build when omitted
        :type initial_state: InitialState or MixedState or dict or list[int], optional
        :param observables: The observables to measure, whose operators are compiled against the build
        :type observables: list[Observable], optional
        :param dtype: The dtype of a constructed ``A`` and of the results columns
        :type dtype: type, optional
        :param opdict: Optional operator dictionary used to compile the observables
        :type opdict: dict, optional
        :param normalise: Whether the initial state is scaled to unit norm, or to unit trace on a Liouville-family build. (Default: True)
        :type normalise: bool, optional
        :param initial_state_options: Attributes to set on the ttnExpression that sums the initial state's terms, each overriding the default evaluation option for it
        :type initial_state_options: dict, optional
        :param pad: Whether an assembled sum is padded out to the build's proposed initial bond dimensions. (Default: True)
        :type pad: bool, optional
        :param `**kwargs`: Additional keyword arguments forwarded to :class:`DMRGSimulation`
        :return: The constructed simulation
        :rtype: DMRGSimulation

        :raises ValueError: If no sweep count is given, or if both ``A`` and ``initial_state`` are given
        """
        if nsweep is None:
            raise ValueError("DMRGSimulation.from_build needs a sweep count: pass nsweep=... .")
        return super()._from_build(build, nsweep=nsweep, A=A, initial_state=initial_state, observables=observables, dtype=dtype, opdict=opdict,
                                   normalise=normalise, initial_state_options=initial_state_options, pad=pad, **kwargs)
