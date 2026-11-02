import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import get_host_svd, tls_mode
from pyttn.oqs import BosonicBath, ESPRITDecomposition, TEMPOSimulation
from pyttn.oqs.method_builder import TEMPO, MethodBuilder
from pyttn.oqs.model import OQSModel
from pyttn.simulation import Observable, Simulation, TDVPSimulation
from pyttn.ttns.sop import OperatorBuilder, SystemInfo

# pyTTN's "sx"/"sz" are the Pauli matrices, so a physical spin operator carries an explicit half.
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
SZ = 0.5 * PAULI_Z

ALPHA, WC, S = 0.2, 5.0, 1
DT = 0.05
NMEMORY = 6
TOL = 1e-10


def _spectral_density(w):
    return np.abs(np.pi / 2 * ALPHA * WC * np.power(w / WC, S) * np.exp(-np.abs(w / WC))) * np.where(w > 0, 1.0, -1.0)


def _spin_boson_model(decomposition_K=2):
    """A two-spin model with one bath on spin A, ready for the tempo builder."""
    sysinfo = SystemInfo()
    sysinfo["A"], sysinfo["B"] = tls_mode(), tls_mode()
    b = OperatorBuilder()
    expression = 0.5 * 1.3 * b.op("sx", "A") + 0.5 * 0.7 * b.op("sx", "B") + 0.25 * 0.9 * b.op("sz", "A") * b.op("sz", "B")
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(expression).to_lCSOP())

    bath = BosonicBath(_spectral_density, beta=None)
    c = OperatorBuilder()
    model.add_bath(bath, c.wrap(0.5 * c.op("sz", "A")).to_lCSOP(), tag="phonon",
                   params={"tempo": {"decomposition": ESPRITDecomposition(K=decomposition_K, tmax=2.0, Nt=41)},
                           "heom": {"decomposition": ESPRITDecomposition(K=decomposition_K, tmax=2.0, Nt=41), "degree": 2, "chi0": 8, "chi": 32}})
    return model


def _tempo_build(nmemory=NMEMORY, dt=DT, tol=TOL):
    return MethodBuilder(_spin_boson_model(), TEMPO(dt=dt, nmemory=nmemory, tol=tol)).build()


def _sz_observables():
    return [Observable("A", op={"A": SZ}), Observable("B", op={"B": SZ})]


# --------------------------------------------------------------------- (a)

def test_tempo_simulation_matches_hand_stepped_propagator():
    """TEMPOSimulation.run() reproduces a by-hand stepped TreeTempo exactly, on the grid 0, dt, 2dt, ..."""
    nsteps = 6
    build_ref = _tempo_build()
    build_sim = _tempo_build()
    engine = build_ref.propagator

    times = [0.0]
    values = {"A": [complex(np.trace(engine.initial_state["A"] @ SZ))], "B": [complex(np.trace(engine.initial_state["B"] @ SZ))]}
    # the propagator is already built up to t = dt, so the first recorded step needs no engine.step()
    times.append(engine.time)
    for label in ("A", "B"):
        values[label].append(engine.expect({label: SZ}))
    for _ in range(nsteps - 1):
        engine.step()
        times.append(engine.time)
        for label in ("A", "B"):
            values[label].append(engine.expect({label: SZ}))

    sim = Simulation.from_build(build_sim, nstep=nsteps, observables=_sz_observables())
    results = sim.run()

    assert isinstance(sim, TEMPOSimulation)
    assert results.count == nsteps + 1
    np.testing.assert_allclose(results.t[: results.count], times, rtol=0, atol=1e-13)
    for label in ("A", "B"):
        np.testing.assert_allclose(results.data[label][: results.count], values[label], rtol=0, atol=1e-13)
    sim.finalise()


# --------------------------------------------------------------------- (b)

def test_stepwise_matches_run():
    """Hand-stepping to completion agrees exactly with run()."""
    nsteps = 5
    sim_run = Simulation.from_build(_tempo_build(), nstep=nsteps, observables=_sz_observables())
    expected = sim_run.run()

    sim_step = Simulation.from_build(_tempo_build(), nstep=nsteps, observables=_sz_observables())
    sim_step.initialise()
    for _ in range(nsteps):
        sim_step.step()
    sim_step.finalise()

    np.testing.assert_allclose(sim_step.results.t[: sim_step.results.count], expected.t[: expected.count], rtol=0, atol=1e-13)
    for label in ("A", "B"):
        np.testing.assert_allclose(sim_step.results.data[label][: sim_step.results.count], expected.data[label][: expected.count], rtol=0, atol=1e-13)


def test_run_after_partial_stepping_finishes_the_job():
    """run() after a few manual steps completes the remaining ones and matches an uninterrupted run."""
    nsteps = 5
    expected = Simulation.from_build(_tempo_build(), nstep=nsteps, observables=_sz_observables()).run()

    sim = Simulation.from_build(_tempo_build(), nstep=nsteps, observables=_sz_observables())
    sim.initialise()
    sim.step(2)
    assert not sim.finished
    results = sim.run()

    assert sim.finished
    np.testing.assert_allclose(results.t[: results.count], expected.t[: expected.count], rtol=0, atol=1e-13)
    for label in ("A", "B"):
        np.testing.assert_allclose(results.data[label][: results.count], expected.data[label][: expected.count], rtol=0, atol=1e-13)


# --------------------------------------------------------------------- (c)

def test_evaluate_records_nothing_and_matches_propagator_expect():
    """evaluate() answers from the initial state before the first advance, then from propagator.expect(), and records nothing."""
    sim = Simulation.from_build(_tempo_build(), nstep=3, observables=_sz_observables())

    before = sim.evaluate()
    assert sim.results.count == 0
    assert before["A"] == pytest.approx(complex(np.trace(sim.propagator.initial_state["A"] @ SZ)), abs=1e-13)
    assert before["B"] == pytest.approx(complex(np.trace(sim.propagator.initial_state["B"] @ SZ)), abs=1e-13)

    sim.initialise()
    count0 = sim.results.count
    sim.step()
    count1 = sim.results.count
    probe = sim.evaluate()
    assert sim.results.count == count1  # evaluate() recorded nothing

    assert probe["A"] == pytest.approx(sim.propagator.expect({"A": SZ}), abs=1e-13)
    assert probe["B"] == pytest.approx(sim.propagator.expect({"B": SZ}), abs=1e-13)
    assert count1 == count0 + 1


def test_evaluate_interleaved_with_step_does_not_perturb_the_trajectory():
    """Calling evaluate() between step() calls leaves the recorded trajectory unchanged."""
    nsteps = 4
    expected = Simulation.from_build(_tempo_build(), nstep=nsteps, observables=_sz_observables()).run()

    sim = Simulation.from_build(_tempo_build(), nstep=nsteps, observables=_sz_observables())
    sim.initialise()
    sim.evaluate()
    for _ in range(nsteps):
        sim.step()
        sim.evaluate()
    sim.finalise()

    np.testing.assert_allclose(sim.results.t[: sim.results.count], expected.t[: expected.count], rtol=0, atol=1e-13)
    for label in ("A", "B"):
        np.testing.assert_allclose(sim.results.data[label][: sim.results.count], expected.data[label][: expected.count], rtol=0, atol=1e-13)


# --------------------------------------------------------------------- (d)

def test_registry_dispatch_and_agreement_with_heom():
    """from_build dispatches tempo/heom builds to their own Simulation subclasses, and the trajectories agree."""
    tmax, dt_tempo, dt_heom = 0.6, DT, DT / 4
    model = _spin_boson_model(decomposition_K=6)

    b = OperatorBuilder()
    sz_A, sz_B = b.wrap(0.5 * b.op("sz", "A")), b.wrap(0.5 * b.op("sz", "B"))

    tempo_build = MethodBuilder(model, TEMPO(dt=dt_tempo, nmemory=int(round(tmax / dt_tempo)), tol=1e-10)).build()
    nstep_tempo = int(round(tmax / dt_tempo))
    tempo_sim = Simulation.from_build(tempo_build, nstep=nstep_tempo, observables=[Observable("sz_A", op=sz_A), Observable("sz_B", op=sz_B)])
    assert isinstance(tempo_sim, TEMPOSimulation)
    tempo_results = tempo_sim.run()

    heom_build = MethodBuilder(model, "heom").build(chi=(8, 32))
    nstep_heom = int(round(tmax / dt_heom))
    heom_sim = Simulation.from_build(heom_build, dt=dt_heom, nstep=nstep_heom, observables=[Observable("sz_A", op=sz_A), Observable("sz_B", op=sz_B)],
                                     initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12, "subspace_neigs": 2}, expansion="subspace")
    assert isinstance(heom_sim, TDVPSimulation)
    heom_results = heom_sim.run()

    # the two runs take different steps, so they are differenced only at the times they share
    ratio = int(round(dt_tempo / dt_heom))
    for label in ("sz_A", "sz_B"):
        heom_on_tempo_grid = heom_results.data[label][:: ratio][: tempo_results.count]
        assert np.max(np.abs(tempo_results.data[label][: tempo_results.count] - heom_on_tempo_grid)) < 1e-4


# --------------------------------------------------------------------- (e)

def test_a_tempo_build_fixed_timestep_rejects_a_different_dt():
    """Passing dt= to from_build must match the TEMPO build's own fixed timestep."""
    build = _tempo_build()
    Simulation.from_build(build, dt=DT, nstep=1)  # the same dt is accepted
    with pytest.raises(ValueError):
        Simulation.from_build(_tempo_build(), dt=DT * 2, nstep=1)


# --------------------------------------------------------------------- (f)

def test_integer_mode_site_operator_is_rejected():
    """A site_operator's mode indices address the chain tree, not the system, and must be rejected."""
    build = _tempo_build()
    leaf_dim = 4  # the paired-Liouville dimension of a tls_mode() leaf, d^2 = 2^2
    op = pyttn.site_operator(np.eye(leaf_dim, dtype=complex), optype="matrix", mode=build.site_map["A"], backend=build.backend)
    with pytest.raises(ValueError):
        Simulation.from_build(build, nstep=1, observables=[Observable("sz_A", op=op)])


# --------------------------------------------------------------------- (g)

def test_finalise_closes_the_propagator():
    """finalise() closes the propagator, leaving the process-wide host-SVD flag untouched on blas."""
    before = get_host_svd()
    sim = Simulation.from_build(_tempo_build(), nstep=1, observables=_sz_observables())
    sim.run()
    assert get_host_svd() == before

    with Simulation.from_build(_tempo_build(), nstep=1, observables=_sz_observables()) as ctx_sim:
        ctx_sim.run()
    assert get_host_svd() == before
