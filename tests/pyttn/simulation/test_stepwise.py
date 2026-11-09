import os

os.environ["OMP_NUM_THREADS"] = "1"

import copy

import numpy as np
import pytest

from pyttn import SOP, matrix_element, ntreeBuilder, sOP, site_operator, sop_operator, system_modes, tls_mode, ttn
from pyttn.simulation import DMRGSimulation, Observable, ResultsBuffer, Simulation, TDVPSimulation
from pyttn.simulation.build_result import BuildResult
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def _tfim(N, J=1.0, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()

    H = SOP(N)
    for i in range(N):
        H += -1.0 * h * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * J * sOP("sz", i) * sOP("sz", i + 1)

    return sysinf, H


def _build_state(dims, chi, seed=0):
    np.random.seed(seed)
    A = ttn(ntreeBuilder.mps_tree(dims, chi), dtype=np.complex128)
    A.random()
    A.normalise()
    return A


def _tdvp_pair(N=4, nstep=6, stride=1, ramp=0, seed=0, **kwargs):
    """Two TDVP simulations of the same random initial state, one to run() and one to step by hand."""
    sysinf, H = _tfim(N)
    A1 = _build_state([2 for _ in range(N)], 8, seed=seed)
    A2 = copy.deepcopy(A1)

    sims = []
    for A in (A1, A2):
        op = site_operator(sOP("sz", 0), sysinf)
        sims.append(TDVPSimulation(A, sop_operator(H, A, sysinf), dt=0.05, nstep=nstep, stride=stride,
                                   initial_ramp_steps=ramp, observables=[Observable("sz0", op=op)],
                                   integrator_kwargs={"krylov_dim": 12}, **kwargs))
    return sims


def _same_records(a: ResultsBuffer, b: ResultsBuffer) -> bool:
    """Whether two buffers hold the same records (values to rounding), excluding the wall-clock runtime column."""
    if a.count != b.count:
        return False
    if not (np.array_equal(a.t[: a.count], b.t[: b.count]) and np.array_equal(a.maxchi[: a.count], b.maxchi[: b.count])):
        return False
    return all(np.allclose(arr[: a.count], b.data[label][: b.count], rtol=1e-10, atol=1e-12) for label, arr in a.data.items())


@pytest.mark.parametrize("ramp", [0, 5])
def test_tdvp_stepwise_matches_run(ramp):
    sim_run, sim_step = _tdvp_pair(ramp=ramp)
    expected = sim_run.run()

    sim_step.initialise()
    while not sim_step.finished:
        sim_step.step()
    sim_step.finalise()

    assert _same_records(expected, sim_step.results)
    assert sim_step.steps_taken == 6
    assert sim_step.time == pytest.approx(expected.t[expected.count - 1])


def test_tdvp_step_n_matches_single_steps():
    sim_a, sim_b = _tdvp_pair(nstep=6)
    sim_a.run()

    sim_b.initialise()
    sim_b.step(3)
    values = sim_b.step(3)
    sim_b.finalise()

    assert _same_records(sim_a.results, sim_b.results)
    assert values is not None and values["sz0"] == sim_b.results.data["sz0"][sim_b.results.count - 1]


def test_tdvp_run_after_partial_stepping_finishes_the_job():
    sim_a, sim_b = _tdvp_pair(nstep=6, ramp=5)
    sim_a.run()

    sim_b.step(2)
    sim_b.run()

    assert _same_records(sim_a.results, sim_b.results)
    assert sim_b.finished and sim_b.steps_taken == 6


def test_step_returns_none_when_the_step_was_not_measured():
    _, sim = _tdvp_pair(nstep=4, stride=2)
    sim.initialise()
    assert sim.step() is None
    assert sim.step() is not None
    assert sim.steps_taken == 2


def test_finished_and_steps_taken_track_the_run():
    _, sim = _tdvp_pair(nstep=3)
    assert sim.nstep == 3 and sim.steps_taken == 0 and not sim.finished
    sim.step(3)
    assert sim.steps_taken == 3 and sim.finished
    sim.step(2)
    assert sim.steps_taken == 3


def test_initialise_and_finalise_are_idempotent():
    _, sim = _tdvp_pair(nstep=2)
    sim.initialise()
    sim.initialise()
    assert sim.results.count == 1
    sim.step(2)
    sim.finalise()
    sim.finalise()
    assert sim.results.count == 3


def _dmrg_pair(N=6, nsweep=8, seed=1, **kwargs):
    sysinf, H = _tfim(N)
    A1 = _build_state([2 for _ in range(N)], 8, seed=seed)
    A2 = copy.deepcopy(A1)
    return [DMRGSimulation(A, sop_operator(H, A, sysinf), nsweep=nsweep, integrator_kwargs={"krylov_dim": 12}, **kwargs) for A in (A1, A2)]


def test_dmrg_stepwise_matches_run_with_energy_tol():
    sim_run, sim_step = _dmrg_pair(energy_tol=1e-8)
    sim_run.run()

    sim_step.initialise()
    while not sim_step.finished:
        sim_step.step()
    sim_step.finalise()

    assert _same_records(sim_run.results, sim_step.results)
    assert sim_step.results.count < 8
    assert sim_step.results.t[0] == 0


def test_dmrg_run_after_partial_stepping():
    sim_run, sim_step = _dmrg_pair(nsweep=4)
    sim_run.run()
    sim_step.step(2)
    sim_step.run()
    assert _same_records(sim_run.results, sim_step.results)


def test_evaluate_changes_nothing(tmp_path):
    pytest.importorskip("h5py")
    plain_file, probed_file = tmp_path / "plain.h5", tmp_path / "probed.h5"
    sim_a, sim_b = _tdvp_pair(nstep=6, stride=2, output_stride=1)
    sim_a.output_file, sim_b.output_file = str(plain_file), str(probed_file)
    # a deterministic stub for the wall-clock column, so the two files can be compared byte for byte
    sim_a.elapsed = lambda: 0.0
    sim_b.elapsed = lambda: 0.0

    sim_a.run()

    extra = site_operator(sOP("sx", 1), _tfim(4)[0])
    sim_b.initialise()
    sim_b.evaluate()
    while not sim_b.finished:
        sim_b.step()
        sim_b.evaluate("sz0")
        sim_b.evaluate(extra)
        sim_b.evaluate(Observable("probe", op=extra))
    sim_b.finalise()

    assert _same_records(sim_a.results, sim_b.results)
    assert sim_b.steps_taken == 6
    assert plain_file.read_bytes() == probed_file.read_bytes()
    assert np.array_equal(sim_a.results.runtime, sim_b.results.runtime)
    assert sim_a.mel(site_operator(sOP("sz", 0), _tfim(4)[0]), sim_a.state) == sim_b.mel(site_operator(sOP("sz", 0), _tfim(4)[0]), sim_b.state)


def test_evaluate_accepts_labels_observables_and_bare_operators():
    sysinf, _ = _tfim(4)
    _, sim = _tdvp_pair(nstep=2)
    sim.step(1)

    op = site_operator(sOP("sz", 0), sysinf)
    from_label = sim.evaluate("sz0")
    from_bare = sim.evaluate(op)
    from_observable = sim.evaluate(Observable("sz0_probe", op=op))

    assert list(from_label) == ["sz0"] and list(from_bare) == ["obs0"] and list(from_observable) == ["sz0_probe"]
    assert from_label["sz0"] == from_bare["obs0"] == from_observable["sz0_probe"]
    assert sim.evaluate() == from_label


def test_evaluate_compiles_an_ad_hoc_operator_once():
    N = 4
    sysinfo = SystemInfo()
    labels = [f"s{i}" for i in range(N)]
    for label in labels:
        sysinfo[label] = tls_mode()
    b = OperatorBuilder()
    Hl = b.wrap(-1.0 * b.op("sx", labels[0]) + -1.0 * b.op("sz", labels[0]) * b.op("sz", labels[1]))
    raw = sysinfo.build_system_modes(labels)
    site_map = raw["primitive_label_to_index"]

    A = _build_state([2 for _ in range(N)], 8)
    sim = TDVPSimulation(A, sop_operator(Hl.compile(site_map, len(site_map)), A, raw["system_modes"]), dt=0.05, nstep=2,
                         initial_ramp_steps=0, system_modes=raw["system_modes"], site_map=site_map, integrator_kwargs={"krylov_dim": 12})

    probe = b.wrap(b.op("sz", labels[1]))
    first = sim.evaluate(probe)
    compiled = sim._adhoc[id(probe)][1]
    assert sim.evaluate(probe)["obs0"] == first["obs0"]
    assert sim._adhoc[id(probe)][1] is compiled


def test_evaluate_unknown_label_raises():
    _, sim = _tdvp_pair(nstep=1)
    with pytest.raises(KeyError):
        sim.evaluate("not_registered")


class _DummyBuild(BuildResult):
    """A build type no core simulation handles."""


class _CounterSimulation(Simulation):
    """A stand-in for a method that holds no state, generator or integrator of its own."""

    handled_builds = (_DummyBuild,)

    def __init__(self, nstep=None, **kwargs):
        self._value = 0.0
        super().__init__(observables=[Observable("n")], nstep=nstep, nrecords=0, **kwargs)

    @classmethod
    def _from_build(cls, build, **kwargs):
        return cls(**kwargs)

    @property
    def state(self):
        return self._value

    def _advance(self):
        self._value += 1.0
        return self._value

    def _evaluate(self, observable, *extra_states):
        return self._value


def test_open_ended_stepping_grows_the_results_buffer():
    sim = _CounterSimulation()
    assert sim.nstep is None and not sim.finished
    sim.step(25)

    assert sim.results.count == 26
    assert sim.results.nrecords >= 26
    assert list(np.real(sim.results.as_dict()["n"])) == [float(i) for i in range(26)]


def test_open_ended_run_raises():
    with pytest.raises(ValueError):
        _CounterSimulation().run()


def test_results_buffer_grows_only_when_asked():
    fixed = ResultsBuffer(["sz"], nrecords=1)
    with pytest.raises(IndexError):
        fixed.record(1, 0.1, {"sz": 1.0})

    growing = ResultsBuffer(["sz"], nrecords=1, dtype=np.float64, grow=True)
    for i in range(5):
        growing.record(i, 0.1 * i, {"sz": float(i)}, maxchi=i)
    data = growing.as_dict()
    assert growing.count == 5 and len(data["sz"]) == 5
    assert list(data["sz"]) == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
    assert list(data["maxchi"]) == pytest.approx([0, 1, 2, 3, 4])


def test_nsteps_is_a_deprecated_alias_of_nstep():
    with pytest.warns(DeprecationWarning, match="nsteps"):
        sim = _CounterSimulation(nsteps=3)
    assert sim.nstep == 3
    with pytest.warns(DeprecationWarning, match="nsteps"):
        assert sim.nsteps == 3
    with pytest.raises(TypeError):
        _CounterSimulation(nstep=2, nsteps=3)
