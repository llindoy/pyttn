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

"""The :class:`~pyttn.simulation.Simulation` driving a TEMPO :class:`~.tempo.tree_engine.TreeTempo` propagator."""

from typing import Optional, Sequence, Union

from pyttn.simulation import Observable, Simulation
from pyttn.ttns.sop import lCSOP, lSOP

from .method_builder.influence_functional import TempoBuild

__all__ = ["TEMPOSimulation"]


class TEMPOSimulation(Simulation):
    """A :class:`~pyttn.simulation.Simulation` that advances a :class:`~.tempo.tree_engine.TreeTempo` propagator, measuring only through its ``expect``.

    :param build: The TEMPO build to drive.
    :type build: TempoBuild
    :param observables: The observables to measure at each recorded step, each a labelled (``lSOP``/``lCSOP``) operator or a ``{label: matrix}`` dict.
    :type observables: list[Observable], optional
    :param `**kwargs`: Additional keyword arguments forwarded to :class:`~pyttn.simulation.Simulation`.
    """

    handled_builds = (TempoBuild,)

    def __init__(self, build: TempoBuild, observables: Optional[Sequence[Observable]] = None, **kwargs):
        self.propagator = build.propagator
        self.dt = self.propagator.dt
        super().__init__(observables=observables, **kwargs)

    @classmethod
    def _from_build(cls, build: TempoBuild, nstep: Optional[int] = None, dt: Optional[float] = None,
                     observables: Optional[Sequence[Observable]] = None, initial_state=None, **kwargs) -> "TEMPOSimulation":
        """Construct a TEMPO simulation driving a build's propagator.

        :param build: The TEMPO build to drive.
        :type build: TempoBuild
        :param nstep: The number of steps this simulation runs for, or None if it is open ended.
        :type nstep: int, optional
        :param dt: Must equal the build's own fixed timestep, if given.
        :type dt: float, optional
        :param observables: The observables to measure at each recorded step.
        :type observables: list[Observable], optional
        :param initial_state: An initial state replacing the one the build was made with, which re-seeds the propagator.
        :type initial_state: InitialState or MixedState or dict, optional
        :param `**kwargs`: Additional keyword arguments forwarded to :class:`TEMPOSimulation`.
        :return: The constructed simulation.
        :rtype: TEMPOSimulation
        """
        if dt is not None and dt != build.propagator.dt:
            raise ValueError(f"This TEMPO build's timestep is fixed at dt={build.propagator.dt}, but dt={dt} was requested.")
        if initial_state is not None:
            build.propagator.reset(initial_state)
            build.initial_state = initial_state
        return cls(build, observables=observables, nsteps=nstep, **kwargs)

    @property
    def state(self):
        """The propagator's current tensor network state, which is read only because the engine's memory chains and canonical centre are bound to the tensor it owns.

        :return: The state.
        :rtype: ttn
        """
        return self.propagator.state

    def _compile_observable(self, obs: Observable) -> Observable:
        """Pass a dict or labelled (lSOP/lCSOP) operator through unchanged; reject anything else."""
        if isinstance(obs.op, dict) or isinstance(obs.op, (lSOP, lCSOP)):
            return obs
        raise ValueError(
            f"Observable '{obs.label}' has operator {obs.op!r}; TEMPOSimulation only accepts a labelled "
            "lSOP/lCSOP operator or a {label: matrix} dict - a site_operator's mode indices address this "
            "propagator's chain tree, not the system's own modes, so it cannot be used to measure with."
        )

    def _evaluate(self, observable: Observable, *extra_states) -> Union[float, complex]:
        if self._steps_taken == 0:
            # a freshly built propagator is already at t = dt (see TreeTempo.time), so the first advance uses the initial density matrices instead
            return self.propagator.initial_expectation(observable.op)
        return self.propagator.expect(observable.op)

    def _advance(self) -> float:
        if self._steps_taken == 0:
            # the propagator was already built up to t = dt; reveal it without a redundant step
            return self.propagator.time
        self.propagator.step()
        return self.propagator.time

    def _maximum_bond_dimension(self) -> float:
        return float(self.propagator.maximum_bond_dimension)

    def finalise(self) -> None:
        """Flush and checkpoint as usual, then close the propagator (restoring the process-wide host-SVD flag)."""
        super().finalise()
        self.propagator.close()

    def __enter__(self) -> "TEMPOSimulation":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finalise()
        return False
