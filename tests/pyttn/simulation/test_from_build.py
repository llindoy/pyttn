import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn.simulation import Observable, Simulation, TDVPSimulation, compile_operator
from pyttn.simulation.build_result import BuildResult
from pyttn.simulation.model_builder import ModelBuilder, MultisetModelBuilder
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def _labelled_tfim_model(N=4, J=1.0, h=1.0):
    sysinfo = SystemInfo()
    labels = [f"s{i}" for i in range(N)]
    for label in labels:
        sysinfo[label] = pyttn.tls_mode()

    b = OperatorBuilder()
    H = -1.0 * h * b.op("sx", labels[0])
    for i in range(1, N):
        H = H + -1.0 * h * b.op("sx", labels[i])
    for i in range(N - 1):
        H = H + -1.0 * J * b.op("sz", labels[i]) * b.op("sz", labels[i + 1])

    return sysinfo, b.wrap(H).to_lCSOP(), labels


def _spin_boson_labelled_model():
    sysinfo = SystemInfo()
    sysinfo["spin"] = pyttn.tls_mode()
    sysinfo["b0"] = pyttn.boson_mode(4)
    sysinfo["b1"] = pyttn.boson_mode(4)

    b = OperatorBuilder()
    H = 0.5 * b.op("sx", "spin") + 0.3 * b.op("sz", "spin") * b.op("n", "b0") + 0.2 * b.op("n", "b1")
    return sysinfo, b.wrap(H).to_lCSOP()


def test_from_build_matches_the_hand_written_driver():
    """from_build on a closed-system build reproduces the hand-written TDVP boilerplate exactly."""
    N, nstep, dt = 4, 5, 0.05
    sysinfo, H, labels = _labelled_tfim_model(N)
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8)

    b = OperatorBuilder()
    sz0 = b.wrap(b.op("sz", labels[0]))

    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    h = pyttn.sop_operator(build.generator, A, build.system_modes)
    mel = pyttn.matrix_element(A)
    op = compile_operator(sz0, build, A=A)
    expected = TDVPSimulation(A, h, dt=dt, nstep=nstep, mel=mel, observables=[Observable("sz0", op=op)],
                              initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12}).run()

    sim = Simulation.from_build(build, dt=dt, nstep=nstep, observables=[Observable("sz0", op=sz0)],
                                initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12})
    results = sim.run()

    assert isinstance(sim, TDVPSimulation)
    np.testing.assert_allclose(results.data["sz0"][: results.count], expected.data["sz0"][: expected.count], rtol=1e-10, atol=1e-12)
    assert np.array_equal(results.t[: results.count], expected.t[: expected.count])


def test_from_build_accepts_a_supplied_state_and_initial_state():
    sysinfo, H, labels = _labelled_tfim_model(4)
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8)
    b = OperatorBuilder()
    state = [0 for _ in range(build.system_modes.nmodes())]
    state[build.site_map[labels[0]]] = 1

    sim = Simulation.from_build(build, dt=0.05, nstep=1, initial_state=state,
                                observables=[Observable("sz0", op=b.wrap(b.op("sz", labels[0])))],
                                initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12})
    assert np.real(sim.evaluate("sz0")["sz0"]) == pytest.approx(-1.0)

    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    supplied = Simulation.from_build(build, dt=0.05, nstep=1, A=A, initial_ramp_steps=0)
    assert supplied.state is A


def test_from_build_requires_dt():
    sysinfo, H, _ = _labelled_tfim_model(4)
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8)
    with pytest.raises(ValueError):
        Simulation.from_build(build, nstep=2)


def test_from_build_dispatches_a_multiset_build_to_the_multiset_simulation():
    """See test_multiset_simulation.py for full multiset from_build coverage; this only checks dispatch."""
    from pyttn.simulation.multiset_simulation import MultisetTDVPSimulation

    sysinfo, H = _spin_boson_labelled_model()
    build = MultisetModelBuilder(sysinfo, H).build(set_mode="spin", chi=8)
    assert build.nset is not None
    sim = Simulation.from_build(build, dt=0.05, nstep=1, initial_ramp_steps=0)
    assert isinstance(sim, MultisetTDVPSimulation)


def test_from_build_without_a_handler_raises():
    class _UnhandledBuild:
        pass

    with pytest.raises(TypeError):
        Simulation.from_build(_UnhandledBuild())


class _ToyBuild(BuildResult):
    """A build type only the toy simulation below handles."""


class _ToySimulation(Simulation):
    """A stand-in for a method carrying no state, generator or integrator of its own, as TEMPO does."""

    handled_builds = (_ToyBuild,)

    def __init__(self, dt=None, nstep=None, observables=None, **kwargs):
        self._dt = dt
        self._tensor = np.zeros(2)
        super().__init__(observables=observables, nsteps=nstep, nrecords=0, **kwargs)

    @classmethod
    def _from_build(cls, build, dt=None, **kwargs):
        if dt is not None and dt != build.capacity:
            raise ValueError("this build fixes its own timestep")
        return cls(dt=build.capacity, **kwargs)

    @property
    def state(self):
        return self._tensor

    def _advance(self):
        self._tensor = self._tensor + 1.0
        return self._position + self._dt

    def _evaluate(self, observable, *extra_states):
        return self._tensor[0]

    def _maximum_bond_dimension(self):
        return 3.0


def _toy_build(dt=0.25):
    """A toy build whose 'capacity' field carries its fixed timestep."""
    return _ToyBuild(generator=None, system_modes=None, topology=None, capacity=dt, site_map={}, baths={})


def test_registry_dispatches_to_the_most_specific_handler():
    sysinfo, H, _ = _labelled_tfim_model(4)
    plain = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8)

    assert type(Simulation.from_build(plain, dt=0.05, nstep=1, initial_ramp_steps=0)) is TDVPSimulation
    assert type(Simulation.from_build(_toy_build(), nstep=2, observables=[Observable("n")])) is _ToySimulation


def test_a_build_fixed_timestep_rejects_a_different_dt():
    Simulation.from_build(_toy_build(), dt=0.25, nstep=1)
    with pytest.raises(ValueError):
        Simulation.from_build(_toy_build(), dt=0.5, nstep=1)


def test_a_non_integrator_simulation_runs_through_the_base_scaffolding():
    sim = Simulation.from_build(_toy_build(), nstep=4, observables=[Observable("n")])
    results = sim.run()

    assert sim.finished and sim.steps_taken == 4
    assert results.count == 5
    np.testing.assert_allclose(np.real(results.as_dict()["n"]), [0.0, 1.0, 2.0, 3.0, 4.0], rtol=1e-10, atol=1e-12)
    assert results.t[results.count - 1] == pytest.approx(1.0)
    assert np.array_equal(results.as_dict()["maxchi"], [3.0] * 5)
    assert sim.evaluate()["n"] == 4.0


def test_from_build_on_a_subclass_uses_that_subclass():
    build = _toy_build()
    assert type(_ToySimulation.from_build(build, nstep=1)) is _ToySimulation
