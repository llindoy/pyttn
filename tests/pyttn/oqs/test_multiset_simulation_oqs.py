import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import tls_mode
from pyttn.oqs import BosonicBath, ESPRITDecomposition, OrthopolDiscretisation
from pyttn.oqs.method_builder import MethodBuilder
from pyttn.oqs.model import OQSModel
from pyttn.simulation import InitialState, MixedState, Observable, Simulation, outer
from pyttn.simulation.multiset_simulation import MultisetTDVPSimulation
from pyttn.ttns.sop import OperatorBuilder, SystemInfo

ALPHA, WC, S = 1.0, 5.0, 1
DELTA, EPS = 0.5, 0.3


def _spectral_density(w):
    return np.abs(np.pi / 2 * ALPHA * WC * np.power(w / WC, S) * np.exp(-np.abs(w / WC))) * np.where(w > 0, 1.0, -1.0)


def _spin_boson_model():
    sysinfo = SystemInfo()
    sysinfo["spin"] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(DELTA * b.op("sx", "spin") + EPS * b.op("sz", "spin")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "spin")).to_lCSOP()

    decomp = OrthopolDiscretisation(8, bath.find_wmin(8 * WC), 8 * WC)
    heom_decomp = ESPRITDecomposition(K=2, tmax=1.6, Nt=17)
    model.add_bath(bath, A, tag="phonon", params={
        "unitary": {"decomposition": decomp, "degree": 2, "chi0": 4, "chi": 8, "geom": "star"},
        "heom": {"decomposition": heom_decomp, "degree": 2, "chi0": 4, "chi": 8},
    })
    return model


def _sz_labelled():
    b = OperatorBuilder()
    return b.wrap(b.op("sz", "spin")).to_lCSOP()


def test_multiset_unitary_matches_single_set_unitary_trajectory():
    dt, nstep = 0.05, 6
    model = _spin_boson_model()
    state = InitialState.product({"spin": 1})

    plain = MethodBuilder(model, "unitary").build(chi=8)
    sim_plain = Simulation.from_build(plain, dt=dt, nstep=nstep, initial_state=state,
                                       observables=[Observable("sz", op=_sz_labelled())], initial_ramp_steps=0, krylov_init_order=0)

    ms = MethodBuilder(model, "unitary").build(chi=8, multiset="spin")
    sim_ms = Simulation.from_build(ms, dt=dt, nstep=nstep, initial_state=state,
                                    observables=[Observable("sz", op=_sz_labelled())], initial_ramp_steps=0, krylov_init_order=0)
    assert isinstance(sim_ms, MultisetTDVPSimulation)

    got_plain = sim_plain.run().data["sz"][: sim_plain.results.count]
    got_ms = sim_ms.run().data["sz"][: sim_ms.results.count]
    # the single-set build clusters spin+bath jointly while the multiset build clusters the
    # remaining bath modes alone, so the two auto-proposed trees differ (e.g. balanced vs
    # chain-like) even at the same chi=8 cap - a small truncation-choice difference, not a
    # routing bug (t=0 matches to machine precision; see below).
    assert got_plain[0].real == pytest.approx(got_ms[0].real, abs=1e-10)
    assert np.allclose(got_plain.real, got_ms.real, atol=5e-4)


def test_multiset_heom_matches_single_set_heom_trajectory():
    dt, nstep = 0.05, 6
    model = _spin_boson_model()
    state = InitialState.product({"spin": 1})

    plain = MethodBuilder(model, "heom").build(chi=8)
    sim_plain = Simulation.from_build(plain, dt=dt, nstep=nstep, initial_state=state,
                                       observables=[Observable("sz", op=_sz_labelled())], initial_ramp_steps=0, krylov_init_order=0)

    ms = MethodBuilder(model, "heom").build(chi=8, multiset="spin")
    sim_ms = Simulation.from_build(ms, dt=dt, nstep=nstep, initial_state=state,
                                    observables=[Observable("sz", op=_sz_labelled())], initial_ramp_steps=0, krylov_init_order=0)
    assert isinstance(sim_ms, MultisetTDVPSimulation)

    got_plain = sim_plain.run().data["sz"][: sim_plain.results.count]
    got_ms = sim_ms.run().data["sz"][: sim_ms.results.count]
    # the single-set build clusters spin+bath jointly while the multiset build clusters the
    # remaining bath modes alone, so the two auto-proposed trees differ (e.g. balanced vs
    # chain-like) even at the same chi=8 cap - a small truncation-choice difference, not a
    # routing bug (t=0 matches to machine precision; see below).
    assert got_plain[0].real == pytest.approx(got_ms[0].real, abs=1e-10)
    assert np.allclose(got_plain.real, got_ms.real, atol=5e-4)


def test_multiset_heom_trace_is_one_at_t0():
    model = _spin_boson_model()
    ms = MethodBuilder(model, "heom").build(chi=8, multiset="spin")
    sim = Simulation.from_build(ms, dt=0.05, nstep=1, initial_state=InitialState.product({"spin": 1}),
                                 observables=[Observable("trace", op=None)], initial_ramp_steps=0)
    sim.initialise()
    trace0 = sim.results.data["trace"][0]
    assert np.real(trace0) == pytest.approx(1.0, abs=1e-8)


def test_multiset_heom_matches_single_set_from_a_mixed_state():
    """The same MixedState run on a multiset HEOM build and on the single-set one agree to within the two trees' own truncation error."""
    dt, nstep = 0.05, 4
    model = _spin_boson_model()

    def sz_trajectory(build, state):
        sim = Simulation.from_build(build, dt=dt, nstep=nstep, initial_state=state,
                                     observables=[Observable("sz", op=_sz_labelled())], initial_ramp_steps=0, krylov_init_order=0)
        return sim.run().data["sz"][: sim.results.count].real

    rho0 = 0.3 * outer(InitialState.product({"spin": 0})) + 0.7 * outer(InitialState.product({"spin": 1}))
    assert isinstance(rho0, MixedState)

    single = sz_trajectory(MethodBuilder(model, "heom").build(chi=8), rho0)
    ms = MethodBuilder(model, "heom").build(chi=8, multiset="spin")
    got_ms = sz_trajectory(ms, rho0)

    assert got_ms[0] == pytest.approx(single[0], abs=1e-10)
    assert np.allclose(got_ms, single, atol=2e-4)

    # both start from the mixture, so both track the weighted sum of the pure runs to the fixed-rank TDVP error of their manifolds
    sz0 = sz_trajectory(MethodBuilder(model, "heom").build(chi=8), InitialState.product({"spin": 0}))
    sz1 = sz_trajectory(MethodBuilder(model, "heom").build(chi=8), InitialState.product({"spin": 1}))
    assert np.allclose(got_ms, 0.3 * sz0 + 0.7 * sz1, atol=1e-3)


def test_a_multiset_slice_sum_starts_on_the_proposed_bond_dimensions():
    """A slice assembled from a sum of terms is padded to the build's proposed bond dimensions, like every single-term slice."""
    model = _spin_boson_model()
    ms = MethodBuilder(model, "heom").build(chi=8, multiset="spin")
    proposed = pyttn.ttn(ms.topology.tree, ms.capacity.tree, dtype=np.complex128).bond_dimensions()

    rho0 = 0.3 * outer(InitialState.product({"spin": 0})) + 0.7 * outer(InitialState.product({"spin": 1}))
    sim = Simulation.from_build(ms, dt=0.05, nstep=1, initial_state=rho0,
                                observables=[Observable("sz", op=_sz_labelled())], initial_ramp_steps=0, krylov_init_order=0)
    sim.initialise()
    for bond, dimensions in sim.state.bond_dimensions().items():
        assert all(dimension == proposed[bond] for dimension in dimensions), bond
