import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn.simulation import DMRGSimulation, InitialState, Observable, Simulation, TDVPSimulation
from pyttn.simulation.model_builder import ModelBuilder, MultisetModelBuilder
from pyttn.simulation.multiset_simulation import MultisetDMRGSimulation, MultisetTDVPSimulation, multiset_state_from_initial_state
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def _model():
    """A tiny closed system: s0 (promoted to the multiset set index), s1, and one bath boson mode."""
    sysinfo = SystemInfo()
    sysinfo["s0"] = pyttn.tls_mode()
    sysinfo["s1"] = pyttn.tls_mode()
    sysinfo["b0"] = pyttn.boson_mode(3)

    b = OperatorBuilder()
    H = (
        0.5 * b.op("sx", "s0")
        + 0.4 * b.op("sx", "s1")
        + 0.3 * b.op("sz", "s0") * b.op("sz", "s1")
        + 0.2 * b.op("sz", "s1") * b.op("n", "b0")
        + 0.1 * (b.op("a", "b0") + b.op("adag", "b0"))
    )
    return sysinfo, b.wrap(H).to_lCSOP()


def _plain_build(min_chi=4, max_chi=8):
    sysinfo, H = _model()
    return ModelBuilder(sysinfo, H).build(min_chi=min_chi, max_chi=max_chi)


def _multiset_build(chi=8):
    sysinfo, H = _model()
    return MultisetModelBuilder(sysinfo, H).build(set_mode="s0", chi=chi)


def _n_b0_labelled():
    """A labelled (lCSOP) observable, the only form a multiset build can promote to its slices."""
    b = OperatorBuilder()
    return b.wrap(b.op("n", "b0")).to_lCSOP()


def _n_b0_observable(result):
    """A plain (non-multiset) build's n(b0) observable, built directly against its own system_modes/site_map."""
    return Observable("n_b0", op=pyttn.site_operator(pyttn.sOP("n", result.site_map["b0"]), result.system_modes))


def _n_b0_multiset_observable():
    return Observable("n_b0", op=_n_b0_labelled())


# =============================================================================
# from_build dispatch
# =============================================================================


def test_from_build_dispatches_multiset_tdvp():
    build = _multiset_build()
    sim = Simulation.from_build(build, dt=0.05, nstep=2, initial_ramp_steps=0)
    assert isinstance(sim, MultisetTDVPSimulation)


def test_from_build_dispatches_multiset_dmrg():
    # the generic Simulation.from_build registry only ever resolves to TDVPSimulation (the only
    # Simulation subclass that declares handled_builds) - DMRG is reached via DMRGSimulation.from_build
    # directly, exactly as for a plain (non-multiset) build.
    build = _multiset_build()
    sim = DMRGSimulation.from_build(build, nsweep=2)
    assert isinstance(sim, MultisetDMRGSimulation)


def test_tdvp_from_build_dispatches_directly():
    build = _multiset_build()
    sim = TDVPSimulation.from_build(build, dt=0.05, nstep=2, initial_ramp_steps=0)
    assert isinstance(sim, MultisetTDVPSimulation)


def test_dmrg_from_build_dispatches_directly():
    build = _multiset_build()
    sim = DMRGSimulation.from_build(build, nsweep=2)
    assert isinstance(sim, MultisetDMRGSimulation)


# =============================================================================
# TDVP trajectory: multiset must match a plain build of the same closed model
# =============================================================================


def test_multiset_tdvp_trajectory_matches_plain():
    dt, nstep = 0.05, 6

    plain = _plain_build()
    initial_state = InitialState.product({"s0": 1, "s1": 0})
    sim_plain = Simulation.from_build(plain, dt=dt, nstep=nstep, initial_state=initial_state,
                                       observables=[_n_b0_observable(plain)], initial_ramp_steps=0,
                                       krylov_init_order=0)

    ms = _multiset_build()
    sim_ms = Simulation.from_build(ms, dt=dt, nstep=nstep, initial_state=InitialState.product({"s1": 0}),
                                    observables=[_n_b0_multiset_observable()], initial_ramp_steps=0,
                                    krylov_init_order=0)

    got_plain = sim_plain.run().data["n_b0"][: sim_plain.results.count]
    got_ms = sim_ms.run().data["n_b0"][: sim_ms.results.count]
    assert np.allclose(got_plain.real, got_ms.real, atol=1e-8)


def test_multiset_tdvp_matches_plain_with_krylov_initialisation():
    """The default krylov_init_order=2 fill must not change the trajectory relative to the plain build."""
    dt, nstep = 0.05, 4

    plain = _plain_build()
    sim_plain = Simulation.from_build(plain, dt=dt, nstep=nstep, initial_state=InitialState.product({"s0": 1}),
                                       observables=[_n_b0_observable(plain)], initial_ramp_steps=0)

    ms = _multiset_build()
    sim_ms = Simulation.from_build(ms, dt=dt, nstep=nstep, observables=[_n_b0_multiset_observable()], initial_ramp_steps=0)

    got_plain = sim_plain.run().data["n_b0"][: sim_plain.results.count]
    got_ms = sim_ms.run().data["n_b0"][: sim_ms.results.count]
    assert np.allclose(got_plain.real, got_ms.real, atol=1e-6)


# =============================================================================
# DMRG ground energy: multiset must match a plain build
# =============================================================================


def test_multiset_dmrg_matches_plain_ground_energy():
    plain = _plain_build()
    sim_plain = DMRGSimulation.from_build(plain, nsweep=8, initial_state=InitialState.product({"s0": 1}))
    sim_plain.run()
    e_plain = sim_plain.results.data["E"][sim_plain.results.count - 1]

    ms = _multiset_build()
    sim_ms = DMRGSimulation.from_build(ms, nsweep=8)
    sim_ms.run()
    e_ms = sim_ms.results.data["E"][sim_ms.results.count - 1]

    assert np.real(e_ms) == pytest.approx(np.real(e_plain), abs=1e-6)


# =============================================================================
# Initial-state routing
# =============================================================================


def test_initial_state_routes_a_single_index_to_its_slice():
    build = _multiset_build()
    A = multiset_state_from_initial_state(build, InitialState.product({"s0": 1, "s1": 0}), normalise=True)
    mel = pyttn.matrix_element(A)
    for i in range(build.nset):
        mel(A.slice(i))
    assert mel(A.slice(1)) == pytest.approx(1.0, abs=1e-10)
    assert mel(A.slice(0)) == pytest.approx(0.0, abs=1e-10)


def test_initial_state_superposition_splits_weight_across_slices():
    """A set-mode entry given as a vector spreads the term over slices with those amplitudes,
    checked exactly against the analytic weight |amplitude_k|^2 - the remaining-mode content
    is identical in both slices, so this is an exact dense reference, not a numerical one."""
    build = _multiset_build()
    a, b = 1.0 / np.sqrt(3.0), np.sqrt(2.0 / 3.0)
    state = InitialState.product({"s0": np.array([a, b]), "s1": 0})
    A = multiset_state_from_initial_state(build, state, normalise=True)
    mel = pyttn.matrix_element(A)
    for i in range(build.nset):
        mel(A.slice(i))
    assert mel(A.slice(0)) == pytest.approx(a ** 2, abs=1e-10)
    assert mel(A.slice(1)) == pytest.approx(b ** 2, abs=1e-10)


def test_unpopulated_slices_are_normalised_fillers_with_zero_weight():
    build = _multiset_build()
    A = multiset_state_from_initial_state(build, InitialState.product({"s0": 0, "s1": 0}), normalise=True)
    mel = pyttn.matrix_element(A)
    for i in range(build.nset):
        mel(A.slice(i))
    # slice 1 received no term: it must carry zero weight ...
    assert mel(A.slice(1)) == pytest.approx(0.0, abs=1e-12)
    # ... but its content is a well formed, normalisable product state, not raw zero tensors:
    # scaling it back up to unit weight and re-evaluating must not raise/NaN.
    filler = multiset_state_from_initial_state(build, InitialState.product({"s0": 1, "s1": 0}), normalise=True)
    mel_filler = pyttn.matrix_element(filler)
    for i in range(build.nset):
        mel_filler(filler.slice(i))
    assert mel_filler(filler.slice(1)) == pytest.approx(1.0, abs=1e-10)
    assert not np.isnan(mel(A.slice(0)))


def test_krylov_initialisation_does_not_change_t0_observables():
    ms_no_init = _multiset_build()
    sim_no_init = Simulation.from_build(ms_no_init, dt=0.05, nstep=1, observables=[_n_b0_multiset_observable()],
                                         initial_ramp_steps=0, krylov_init_order=0)
    sim_no_init.initialise()
    v0_no_init = sim_no_init.evaluate("n_b0")["n_b0"]

    ms_init = _multiset_build()
    sim_init = Simulation.from_build(ms_init, dt=0.05, nstep=1, observables=[_n_b0_multiset_observable()],
                                      initial_ramp_steps=0, krylov_init_order=2)
    sim_init.initialise()
    v0_init = sim_init.evaluate("n_b0")["n_b0"]

    assert np.real(v0_no_init) == pytest.approx(np.real(v0_init), abs=1e-12)


# =============================================================================
# Scaffolding: stepwise == run, evaluate() records nothing, precedence, errors
# =============================================================================


def test_stepwise_matches_run():
    dt, nstep = 0.05, 4

    build_a = _multiset_build()
    sim_a = Simulation.from_build(build_a, dt=dt, nstep=nstep, observables=[_n_b0_multiset_observable()],
                                   initial_ramp_steps=0, krylov_init_order=0)
    got_run = sim_a.run().data["n_b0"][: sim_a.results.count].copy()

    build_b = _multiset_build()
    sim_b = Simulation.from_build(build_b, dt=dt, nstep=nstep, observables=[_n_b0_multiset_observable()],
                                   initial_ramp_steps=0, krylov_init_order=0)
    sim_b.initialise()
    for _ in range(nstep):
        sim_b.step(1)
    got_stepwise = sim_b.results.data["n_b0"][: sim_b.results.count]

    assert np.allclose(got_run.real, got_stepwise.real, atol=1e-12)


def test_evaluate_records_nothing():
    build = _multiset_build()
    sim = Simulation.from_build(build, dt=0.05, nstep=3, observables=[_n_b0_multiset_observable()],
                                 initial_ramp_steps=0, krylov_init_order=0)
    sim.initialise()
    before = sim.results.count
    sim.evaluate("n_b0")
    sim.evaluate(_n_b0_multiset_observable().op)
    assert sim.results.count == before


def test_precedence_A_over_initial_state_over_build_initial_state():
    build = _multiset_build()
    build.initial_state = InitialState.product({"s0": 0})
    A_ready = multiset_state_from_initial_state(build, InitialState.product({"s0": 1}), normalise=True)

    sim = Simulation.from_build(build, dt=0.05, nstep=1, A=A_ready, initial_ramp_steps=0, krylov_init_order=0)
    assert sim.A is A_ready


def test_A_and_initial_state_both_given_raises():
    build = _multiset_build()
    A_ready = multiset_state_from_initial_state(build, InitialState.product({"s0": 1}), normalise=True)
    with pytest.raises(ValueError):
        Simulation.from_build(build, dt=0.05, nstep=1, A=A_ready, initial_state=InitialState.product({"s0": 0}))


def test_missing_dt_raises():
    build = _multiset_build()
    with pytest.raises(ValueError):
        Simulation.from_build(build, nstep=1)


def test_unknown_label_in_initial_state_raises():
    build = _multiset_build()
    with pytest.raises(ValueError):
        Simulation.from_build(build, dt=0.05, nstep=1, initial_state=InitialState.product({"not_a_label": 0}))


def test_list_of_indices_initial_state_is_not_supported_for_multiset():
    build = _multiset_build()
    with pytest.raises(NotImplementedError):
        multiset_state_from_initial_state(build, [0, 0, 0])
