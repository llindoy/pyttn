import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import tls_mode
from pyttn.oqs import BosonicBath, ESPRITDecomposition, OrthopolDiscretisation
from pyttn.oqs.method_builder import TEMPO, LiouvilleUnitary, MethodBuilder, TempoBuild
from pyttn.oqs.model import OQSModel
from pyttn.simulation import InitialState, MixedState, Observable, Simulation, outer
from pyttn.ttns.sop import OperatorBuilder, SystemInfo
from pyttn.ttns.topology import collapse_bond_dimensions

ALPHA, WC = 0.2, 5.0
SZ = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
SX = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
LIOUVILLE_METHODS = ("liouville_unitary", "heom", "pseudomode")
ALL_METHODS = ("unitary",) + LIOUVILLE_METHODS
BUILD_METHODS = ALL_METHODS + ("tempo",)


def _spectral_density(w):
    return np.abs(np.pi / 2 * ALPHA * WC * (w / WC) * np.exp(-np.abs(w / WC))) * np.where(w > 0, 1.0, -1.0)


def _two_spin_model(tempo_tmax=2.0, K=2):
    """A two-spin model with one bath on spin A, parameterised for every method used here."""
    sysinfo = SystemInfo()
    sysinfo["A"], sysinfo["B"] = tls_mode(), tls_mode()
    b = OperatorBuilder()
    expression = 0.5 * 1.3 * b.op("sx", "A") + 0.5 * 0.7 * b.op("sx", "B") + 0.25 * 0.9 * b.op("sz", "A") * b.op("sz", "B")
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(expression).to_lCSOP())

    bath = BosonicBath(_spectral_density, beta=None)
    discretisation = OrthopolDiscretisation(6, bath.find_wmin(8 * WC), 8 * WC)
    exponential = ESPRITDecomposition(K=K, tmax=tempo_tmax, Nt=41)
    c = OperatorBuilder()
    model.add_bath(bath, c.wrap(0.5 * c.op("sz", "A")).to_lCSOP(), tag="phonon",
                   params={"unitary": {"decomposition": discretisation, "geom": "star", "degree": 2, "chi0": 4, "chi": 8, "lhd": 4},
                           "liouville_unitary": {"decomposition": discretisation, "geom": "star", "degree": 2, "chi0": 4, "chi": 8, "lhd": 4},
                           "heom": {"decomposition": exponential, "degree": 2, "chi0": 4, "chi": 16},
                           "pseudomode": {"decomposition": exponential, "degree": 2, "chi0": 4, "chi": 16},
                           "tempo": {"decomposition": exponential}})
    return model


def _build(method, **kwargs):
    if method == "tempo":
        return MethodBuilder(_two_spin_model(), TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build(**kwargs)
    return MethodBuilder(_two_spin_model(), method).build(chi=(4, 8), **kwargs)


def _sz_operators():
    b = OperatorBuilder()
    return b.wrap(0.5 * b.op("sz", "A")), b.wrap(0.5 * b.op("sz", "B"))


def _sx_A():
    b = OperatorBuilder()
    return b.wrap(0.5 * b.op("sx", "A"))


def _overlap(first, second):
    """The normalised overlap of two states on the same topology."""
    return abs(pyttn.matrix_element(first, second)(first, second)) / (first.norm() * second.norm())


def _simulation(build, state, nstep=1, dt=0.01, **kwargs):
    sz_A, sz_B = _sz_operators()
    if isinstance(build, TempoBuild):
        return Simulation.from_build(build, nstep=nstep, initial_state=state,
                                     observables=[Observable("sz_A", op={"A": SZ}), Observable("sz_B", op={"B": SZ})], **kwargs)
    return Simulation.from_build(build, dt=dt, nstep=nstep, initial_state=state, initial_ramp_steps=0,
                                 observables=[Observable("sz_A", op=sz_A), Observable("sz_B", op=sz_B)], **kwargs)


def _trace(sim, build):
    """Tr[rho] for a Liouville build, or the norm for a Hilbert one."""
    if build.trace_state is None:
        return sim.state.norm()
    return sim.mel(sim.state, build.trace_state)


# ------------------------------------------------------- the bath is automatic

@pytest.mark.parametrize("method", ALL_METHODS)
def test_a_single_term_state_puts_the_hook_vectors_on_every_bath_leaf(method):
    """The assembled state is exactly the product of the user's system vectors and the build's own bath vectors."""
    build = _build(method)
    assert set(build.method_leaf_state) == {label for labels in build.bath_leaf_labels.values() for label in labels}
    assert build.system_state_labels == [label for label in build.topology.leaf_order() if label in ("A", "B")]

    sim = _simulation(build, InitialState.product({"A": 1}))

    vectors = dict(build.method_leaf_state)
    for label in build.system_state_labels:
        local = np.zeros(2, dtype=complex)
        local[1 if label == "A" else 0] = 1.0
        vectors[label] = local if build.trace_state is None else np.outer(local, np.conj(local)).reshape(-1)

    reference = pyttn.ttn(collapse_bond_dimensions(build.topology.tree), dtype=np.complex128, backend=build.backend)
    reference.set_product([np.ascontiguousarray(vectors[label]) for label in build.topology.leaf_order()], False)
    overlap = pyttn.matrix_element(sim.state, reference)(sim.state, reference)
    assert abs(abs(overlap) / (sim.state.norm() * reference.norm()) - 1.0) < 1e-12


@pytest.mark.parametrize("method", ALL_METHODS)
def test_naming_a_bath_leaf_raises(method):
    build = _build(method)
    bath_leaf = build.bath_leaf_labels["phonon"][0]
    with pytest.raises(ValueError, match="not a system mode"):
        _simulation(build, InitialState.product({bath_leaf: 1}))


# ------------------------------------------------- system observables at t = 0

@pytest.mark.parametrize("method", ALL_METHODS)
def test_a_superposition_gives_the_dense_expected_observables(method):
    """A pure superposition on spin A, with spin B excited, reproduces the dense expectation values at t = 0."""
    build = _build(method)
    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    sim = _simulation(build, InitialState.product({"A": plus, "B": 1}))

    values = sim.evaluate()
    assert values["sz_A"] == pytest.approx(0.0, abs=1e-12)
    assert values["sz_B"] == pytest.approx(-0.5, abs=1e-12)
    assert abs(_trace(sim, build) - 1.0) < 1e-12


@pytest.mark.parametrize("method", ALL_METHODS)
def test_a_two_term_superposition_gives_the_dense_expected_observables(method):
    """The sum of two product terms is the superposition, not the mixture, of them."""
    build = _build(method)
    state = InitialState.product({"A": 0}) + 1.0j * InitialState.product({"A": 1})
    sim = _simulation(build, state)

    psi = np.array([1.0, 1.0j]) / np.sqrt(2.0)
    rho = np.outer(psi, np.conj(psi))
    values = sim.evaluate()
    assert values["sz_A"] == pytest.approx(complex(np.trace(rho @ SZ)), abs=1e-12)
    assert values["sz_B"] == pytest.approx(0.5, abs=1e-12)
    assert abs(_trace(sim, build) - 1.0) < 1e-12

    # this two term sum is itself a product, so the bath leaves of every term can be checked against the hook
    lowest = np.array([1.0, 0.0], dtype=complex)
    vectors = dict(build.method_leaf_state)
    vectors["A"] = psi if build.trace_state is None else rho.reshape(-1)
    vectors["B"] = lowest if build.trace_state is None else np.outer(lowest, lowest).reshape(-1)
    reference = pyttn.ttn(collapse_bond_dimensions(build.topology.tree), dtype=np.complex128, backend=build.backend)
    reference.set_product([np.ascontiguousarray(vectors[label]) for label in build.topology.leaf_order()], False)
    overlap = pyttn.matrix_element(sim.state, reference)(sim.state, reference)
    assert abs(abs(overlap) / (sim.state.norm() * reference.norm()) - 1.0) < 1e-12


@pytest.mark.parametrize("method", LIOUVILLE_METHODS)
def test_a_mixed_local_state_gives_the_dense_expected_observables(method):
    """A local density matrix on spin A is propagated as a mixed state, with the right trace and observables."""
    build = _build(method)
    rho = np.array([[0.75, 0.1j], [-0.1j, 0.25]], dtype=complex)
    sim = _simulation(build, MixedState.product({"A": rho}))

    values = sim.evaluate()
    assert values["sz_A"] == pytest.approx(complex(np.trace(rho @ SZ)), abs=1e-12)
    assert values["sz_B"] == pytest.approx(0.5, abs=1e-12)
    assert abs(_trace(sim, build) - 1.0) < 1e-12


def test_a_mixed_state_on_a_hilbert_build_raises():
    build = _build("unitary")
    rho = np.diag([0.75, 0.25]).astype(complex)
    with pytest.raises(ValueError, match="wavefunction"):
        _simulation(build, MixedState.product({"A": rho}))
    with pytest.raises(ValueError, match="wavefunction"):
        MethodBuilder(_two_spin_model(), "unitary").build(chi=(4, 8), initial_state=MixedState.product({"A": rho}))


def test_a_local_density_matrix_inside_a_pure_state_raises():
    with pytest.raises(ValueError, match="pure state"):
        InitialState.product({"A": np.diag([0.75, 0.25]).astype(complex)})


@pytest.mark.parametrize("method", ("heom", "liouville_unitary"))
def test_outer_of_a_pure_state_is_the_implicit_pure_path(method):
    """outer(psi) is exactly what a pure InitialState means on a Liouville-family build."""
    psi = InitialState.product({"A": np.array([1.0, 1.0j]) / np.sqrt(2.0)}) + 0.5 * InitialState.product({"A": 0, "B": 1})
    implicit = _simulation(_build(method), psi)
    explicit = _simulation(_build(method), outer(psi))
    assert abs(_overlap(implicit.state, explicit.state) - 1.0) < 1e-12
    assert implicit.evaluate()["sz_A"] == pytest.approx(explicit.evaluate()["sz_A"], abs=1e-12)


@pytest.mark.parametrize("method", LIOUVILLE_METHODS)
def test_a_statistical_mixture_gives_the_dense_expected_observables(method):
    """0.7 |up><up| + 0.3 |down><down| is a mixture, not a superposition."""
    up, down = InitialState.product({"A": 0}), InitialState.product({"A": 1})
    sim = _simulation(_build(method), 0.7 * outer(up) + 0.3 * outer(down))

    values = sim.evaluate()
    assert values["sz_A"] == pytest.approx(0.5 * (0.7 - 0.3), abs=1e-12)
    assert values["sz_B"] == pytest.approx(0.5, abs=1e-12)
    assert abs(_trace(sim, _build(method)) - 1.0) < 1e-12


@pytest.mark.parametrize("method", LIOUVILLE_METHODS)
def test_a_coherence_term_gives_the_dense_expected_observables(method):
    """Off-diagonal outer products carry the coherences: 0.5 (I + sigma_x) has <sx> = 1/2 and <sz> = 0."""
    build = _build(method)
    up, down = InitialState.product({"A": 0}), InitialState.product({"A": 1})
    rho = 0.5 * (outer(up) + outer(down)) + 0.5 * (outer(up, down) + outer(down, up))

    sz_A, sz_B = _sz_operators()
    sim = Simulation.from_build(build, dt=0.01, nstep=1, initial_state=rho, initial_ramp_steps=0,
                               observables=[Observable("sz_A", op=sz_A), Observable("sx_A", op=_sx_A())])
    values = sim.evaluate()
    assert values["sz_A"] == pytest.approx(0.0, abs=1e-12)
    assert values["sx_A"] == pytest.approx(0.5, abs=1e-12)
    assert abs(_trace(sim, build) - 1.0) < 1e-12


def test_a_bath_label_inside_a_bra_raises():
    build = _build("heom")
    bath_leaf = build.bath_leaf_labels["phonon"][0]
    bra = InitialState.product({bath_leaf: 0})
    with pytest.raises(ValueError, match="not a system mode"):
        _simulation(build, outer(InitialState.product({"A": 1}), bra))
    with pytest.raises(ValueError, match="not a system mode"):
        MethodBuilder(_two_spin_model(), "heom").build(chi=(4, 8), initial_state=MixedState.product({bath_leaf: 0}))


def test_a_ttndo_build_has_no_initial_state_hooks():
    """The mirrored tilde-leaf representation is not supported yet, and says so rather than mis-vectorising."""
    build = MethodBuilder(_two_spin_model(), LiouvilleUnitary(representation="ttndo")).build(chi=(4, 8))
    assert build.local_state is None
    with pytest.raises(NotImplementedError, match="initial-state hooks"):
        _simulation(build, InitialState.product({"A": 1}))


# ------------------------------------------------------------ against dynamics

def test_the_initial_state_survives_a_short_heom_trajectory():
    """A superposition start stays trace normalised and tracks the liouville_unitary dynamics over a few steps."""
    dt, nstep = 0.01, 5
    state = InitialState.product({"A": np.array([1.0, 1.0]) / np.sqrt(2.0)})

    heom = _simulation(_build("heom"), state, nstep=nstep, dt=dt, integrator_kwargs={"krylov_dim": 12}).run()
    unitary = _simulation(_build("liouville_unitary"), state, nstep=nstep, dt=dt, integrator_kwargs={"krylov_dim": 12}).run()

    assert np.max(np.abs(heom.data["sz_A"][: heom.count] - unitary.data["sz_A"][: unitary.count])) < 5e-3


def test_heom_and_tempo_agree_from_the_same_initial_state():
    """The same non-trivial InitialState gives the same trajectory through the TEMPO and HEOM builds."""
    tmax, dt_tempo, dt_heom = 0.4, 0.05, 0.05 / 4
    model = _two_spin_model(tempo_tmax=2.4, K=6)
    sz_A, sz_B = _sz_operators()
    observables = [Observable("sz_A", op=sz_A), Observable("sz_B", op=sz_B)]
    state = InitialState.product({"A": np.array([1.0, 1.0]) / np.sqrt(2.0), "B": 1})

    nstep_tempo = int(round(tmax / dt_tempo))
    tempo_build = MethodBuilder(model, TEMPO(dt=dt_tempo, nmemory=nstep_tempo, tol=1e-10)).build(initial_state=state)
    tempo = Simulation.from_build(tempo_build, nstep=nstep_tempo, observables=observables).run()

    heom_build = MethodBuilder(model, "heom").build(chi=(8, 32))
    nstep_heom = int(round(tmax / dt_heom))
    heom = Simulation.from_build(heom_build, dt=dt_heom, nstep=nstep_heom, initial_state=state, observables=observables,
                                 initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12}, expansion="subspace").run()

    ratio = int(round(dt_tempo / dt_heom))
    for label in ("sz_A", "sz_B"):
        on_grid = heom.data[label][::ratio][: tempo.count]
        assert np.max(np.abs(tempo.data[label][: tempo.count] - on_grid)) < 1e-3


def test_tempo_accepts_an_initial_state():
    """A TEMPO build's initial expectation values come from the initial state it was built with."""
    model = _two_spin_model()
    state = InitialState.product({"A": np.array([1.0, 1.0]) / np.sqrt(2.0)}) + 0.0 * InitialState.product({"A": 1})
    build = MethodBuilder(model, TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build(initial_state=state)

    engine = build.propagator
    assert len(engine.initial_state) == 4
    assert engine.initial_expectation({"A": SZ}) == pytest.approx(0.0, abs=1e-12)
    assert engine.initial_expectation({"B": SZ}) == pytest.approx(0.5, abs=1e-12)
    assert build.initial_state is state

    sim = Simulation.from_build(build, nstep=1, observables=[Observable("sz_A", op={"A": SZ})])
    assert sim.evaluate()["sz_A"] == pytest.approx(0.0, abs=1e-12)


def test_tempo_still_accepts_a_dict_of_density_matrices():
    model = _two_spin_model()
    rho = np.array([[0.75, 0.0], [0.0, 0.25]], dtype=complex)
    build = MethodBuilder(model, TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build(initial_state={"A": rho})
    assert np.array_equal(build.propagator.initial_state["A"], rho)
    assert build.propagator.initial_expectation({"A": SZ}) == pytest.approx(0.25, abs=1e-12)


def test_tempo_accepts_every_equivalent_form_of_the_same_state():
    """A pure superposition, a dict of vectors, a dict of indices and the equivalent dict of matrices all propagate identically."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    down = np.array([0.0, 1.0], dtype=complex)
    forms = {
        "pure": InitialState.product({"A": plus, "B": 1}),
        "outer": outer(InitialState.product({"A": plus, "B": 1})),
        "vectors": {"A": plus, "B": down},
        "indices": {"A": plus, "B": 1},
        "matrices": {"A": np.outer(plus, np.conj(plus)), "B": np.outer(down, down)},
    }

    reference = None
    for name, state in forms.items():
        build = MethodBuilder(_two_spin_model(), TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build(initial_state=state)
        results = Simulation.from_build(build, nstep=3, observables=[Observable("sz_A", op={"A": SZ}), Observable("sz_B", op={"B": SZ})]).run()
        values = np.concatenate([results.data["sz_A"][: results.count], results.data["sz_B"][: results.count]])
        if reference is None:
            reference = values
        assert np.max(np.abs(values - reference)) < 1e-12, name


def test_heom_accepts_every_equivalent_form_of_the_same_state():
    """The same equivalence holds for a from_build integrator method."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    down = np.array([0.0, 1.0], dtype=complex)
    forms = [InitialState.product({"A": plus, "B": 1}),
             outer(InitialState.product({"A": plus, "B": 1})),
             {"A": plus, "B": down},
             {"A": plus, "B": 1},
             MixedState.product({"A": np.outer(plus, np.conj(plus)), "B": np.outer(down, down)})]

    build = _build("heom")
    reference = None
    for state in forms:
        results = _simulation(build, state, nstep=3, dt=0.01, integrator_kwargs={"krylov_dim": 12}).run()
        values = np.concatenate([results.data["sz_A"][: results.count], results.data["sz_B"][: results.count]])
        if reference is None:
            reference = values
        assert np.max(np.abs(values - reference)) < 1e-7


def test_tempo_from_build_can_reseed_the_propagator():
    """Passing initial_state to a TEMPO build's from_build re-seeds the propagator, matching a build made with it."""
    state = InitialState.product({"A": np.array([1.0, 1.0]) / np.sqrt(2.0), "B": 1})
    observables = [Observable("sz_A", op={"A": SZ}), Observable("sz_B", op={"B": SZ})]

    at_build = Simulation.from_build(MethodBuilder(_two_spin_model(), TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build(initial_state=state),
                                     nstep=3, observables=observables).run()
    reseeded = Simulation.from_build(MethodBuilder(_two_spin_model(), TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build(),
                                     nstep=3, observables=observables, initial_state=state).run()
    for label in ("sz_A", "sz_B"):
        assert np.max(np.abs(at_build.data[label][: at_build.count] - reseeded.data[label][: reseeded.count])) < 1e-12


def test_a_stepped_tempo_propagator_refuses_to_be_reseeded():
    """Once the engine has taken a step of its own its initial state can no longer be replaced."""
    build = MethodBuilder(_two_spin_model(), TEMPO(dt=0.05, nmemory=4, tol=1e-10)).build()
    sim = Simulation.from_build(build, nstep=3, observables=[Observable("sz_A", op={"A": SZ})])
    sim.step(2)
    with pytest.raises(RuntimeError, match="already taken"):
        build.propagator.reset(InitialState.product({"A": 1}))


# ------------------------------------------------- initial_state on every build

@pytest.mark.parametrize("method", ALL_METHODS)
def test_a_build_initial_state_matches_passing_it_to_from_build(method):
    """Recording the state on one build gives the same trajectory as passing it to that build's from_build."""
    state = InitialState.product({"A": np.array([1.0, 1.0]) / np.sqrt(2.0)}) + 0.5 * InitialState.product({"A": 0, "B": 1})

    build = _build(method)
    on_call = _simulation(build, state, nstep=2).run()
    build.initial_state = state
    on_build = _simulation(build, None, nstep=2).run()
    for label in ("sz_A", "sz_B"):
        assert np.max(np.abs(on_build.data[label][: on_build.count] - on_call.data[label][: on_call.count])) < 1e-7


def test_a_tempo_build_initial_state_matches_passing_it_to_from_build():
    """The same for TEMPO, whose propagator is built with the state and cannot be shared between the two runs."""
    state = InitialState.product({"A": np.array([1.0, 1.0]) / np.sqrt(2.0)}) + 0.5 * InitialState.product({"A": 0, "B": 1})

    on_build = _simulation(_build("tempo", initial_state=state), None, nstep=2).run()
    on_call = _simulation(_build("tempo"), state, nstep=2).run()
    for label in ("sz_A", "sz_B"):
        assert np.max(np.abs(on_build.data[label][: on_build.count] - on_call.data[label][: on_call.count])) < 1e-12


@pytest.mark.parametrize("method", BUILD_METHODS)
def test_from_build_overrides_the_build_initial_state(method):
    build = _build(method, initial_state=InitialState.product({"A": 1}))

    overridden = _simulation(build, InitialState.product({"B": 1}))
    assert overridden.evaluate()["sz_A"] == pytest.approx(0.5, abs=1e-12)
    assert overridden.evaluate()["sz_B"] == pytest.approx(-0.5, abs=1e-12)


# ------------------------------------------------------------------- linearity

def test_a_mixture_follows_the_weighted_sum_of_its_pure_trajectories():
    """A diagonal mixture tracks the weighted sum of the two pure runs to within the fixed-rank TDVP error of this build.

    The generator is linear, but one-site TDVP is not: at a rank-deficient point of a fixed bond
    dimension manifold the projected dynamics depends on the state, so the agreement is limited by
    that manifold's own error (measured here: 1.7e-3 at the proposed bonds [4, 4, 4], and 1.8e-4
    once the bath bonds are converged, in both cases unchanged by halving the timestep). What the
    assembly must guarantee is that the mixture starts on the SAME manifold as the pure runs; before
    that padding was guaranteed the deviation was 1.8e-2.
    """
    dt, nstep = 0.05, 20
    up, down = InitialState.product({"A": 0}), InitialState.product({"A": 1})
    sz_A, _ = _sz_operators()

    def trajectory(state):
        build = _build("heom")
        sim = Simulation.from_build(build, dt=dt, nstep=nstep, initial_state=state, initial_ramp_steps=0,
                                    observables=[Observable("sz_A", op=sz_A)], integrator_kwargs={"krylov_dim": 16})
        sim.initialise()
        dims = sim.state.bond_dimensions()
        proposed = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()
        results = sim.run()
        return results.data["sz_A"][: results.count].real, dims, proposed

    pure_up, dims_up, proposed = trajectory(up)
    pure_down, _, _ = trajectory(down)
    mixed, dims_mixed, _ = trajectory(0.3 * outer(up) + 0.7 * outer(down))

    assert dims_up == proposed and dims_mixed == proposed
    assert np.max(np.abs(mixed - (0.3 * pure_up + 0.7 * pure_down))) < 3e-3


def test_a_mixed_state_starts_on_the_proposed_bond_dimensions():
    """Every Liouville-family build assembles a MixedState at the bond dimensions it proposed."""
    for method in LIOUVILLE_METHODS:
        build = _build(method)
        proposed = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()
        up, down = InitialState.product({"A": 0}), InitialState.product({"A": 1})
        sim = _simulation(build, 0.3 * outer(up) + 0.7 * outer(down))
        sim.initialise()
        assert sim.state.bond_dimensions() == proposed, method
        assert abs(_trace(sim, build) - 1.0) < 1e-12
