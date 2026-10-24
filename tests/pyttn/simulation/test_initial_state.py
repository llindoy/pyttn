import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn.simulation import DMRGSimulation, InitialState, MixedState, ModelBuilder, MultisetModelBuilder, Observable, Simulation, TDVPSimulation, compile_operator, outer
from pyttn.simulation.initial_state import _resolved_terms, assemble_sum_of_products, pad_bond_dimensions
from pyttn.simulation.simulation import _state_from_build
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def _tfim(N=4, J=1.0, h=1.0):
    """A transverse field Ising chain, as (system_info, labelled Hamiltonian, labels)."""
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


def _build(N=4, min_chi=4, max_chi=8):
    sysinfo, H, labels = _tfim(N)
    return ModelBuilder(sysinfo, H).build(min_chi=min_chi, max_chi=max_chi), labels


def _dense_product(build, vectors):
    """The dense vector of a product state, given each leaf's vector keyed by label."""
    out = np.array([1.0], dtype=complex)
    for label in build.topology.leaf_order():
        out = np.kron(out, vectors[label])
    return out


def _sz(label):
    b = OperatorBuilder()
    return b.wrap(b.op("sz", label))


# ------------------------------------------------------------------ assembly

def test_a_single_index_term_is_the_state_today_builds():
    """One product term of basis indices gives exactly the state the index-list path builds."""
    build, labels = _build()

    expected = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    expected.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)

    got = _state_from_build(build, initial_state=InitialState.product())
    np.testing.assert_allclose(np.array(got.todense()).reshape(-1), np.array(expected.todense()).reshape(-1), rtol=1e-10, atol=1e-12)
    assert got.bond_capacities() == expected.bond_capacities()


def test_a_named_index_term_matches_the_index_list_path():
    build, labels = _build()
    indices = [0 for _ in range(build.system_modes.nmodes())]
    indices[build.site_map[labels[0]]] = 1

    expected = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    expected.set_state(indices, random_internal=False)
    got = _state_from_build(build, initial_state=InitialState.product({labels[0]: 1}))
    np.testing.assert_allclose(np.array(got.todense()).reshape(-1), np.array(expected.todense()).reshape(-1), rtol=1e-10, atol=1e-12)


def test_a_dict_is_taken_as_a_single_product_term():
    build, labels = _build()
    got = _state_from_build(build, initial_state={labels[0]: 1})
    expected = _state_from_build(build, initial_state=InitialState.product({labels[0]: 1}))
    np.testing.assert_allclose(np.array(got.todense()).reshape(-1), np.array(expected.todense()).reshape(-1), rtol=1e-10, atol=1e-12)


def test_a_two_term_superposition_matches_the_dense_vector():
    """A sum of two product terms, one with a local state vector, agrees with the dense superposition."""
    build, labels = _build()
    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: plus})

    A = _state_from_build(build, initial_state=state)

    lowest = {label: np.array([1.0, 0.0], dtype=complex) for label in labels}
    first = dict(lowest, **{labels[0]: np.array([0.0, 1.0], dtype=complex)})
    second = dict(lowest, **{labels[1]: plus.astype(complex)})
    reference = _dense_product(build, first) + 0.5 * _dense_product(build, second)
    reference = reference / np.linalg.norm(reference)

    assert np.max(np.abs(np.array(A.todense()).reshape(-1) - reference)) < 1e-12
    assert A.norm() == pytest.approx(1.0, abs=1e-12)
    assert A.bond_capacities() == pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_capacities()


def test_a_compressible_sum_comes_out_at_the_minimal_bond_by_default():
    """Four product terms whose sum is itself a product are compressed by the default options, not left at four."""
    build, labels = _build(N=4, min_chi=4, max_chi=8)
    terms = InitialState([(1.0, {}), (1.0, {labels[0]: 1}), (1.0, {labels[1]: 1}), (1.0, {labels[0]: 1, labels[1]: 1})])
    resolved = _resolved_terms(build, terms)
    assert len(resolved) == 4

    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    vectors = {label: np.array([1.0, 0.0], dtype=complex) for label in labels}
    vectors[labels[0]] = plus.astype(complex)
    vectors[labels[1]] = plus.astype(complex)
    reference = _dense_product(build, vectors)

    default = assemble_sum_of_products(build.topology.tree, build.topology.leaf_order(), resolved)
    exact = assemble_sum_of_products(build.topology.tree, build.topology.leaf_order(), resolved,
                                     options={"mode": pyttn.ttnpp.eval_mode.exact})
    assert np.max(np.abs(np.array(default.todense()).reshape(-1) - 2.0 * reference)) < 1e-12
    assert np.max(np.abs(np.array(exact.todense()).reshape(-1) - 2.0 * reference)) < 1e-12
    assert max(default.bond_dimensions().values()) <= 2
    assert max(default.bond_dimensions().values()) < max(exact.bond_dimensions().values())

    A = _state_from_build(build, initial_state=terms)
    assert np.max(np.abs(np.array(A.todense()).reshape(-1) - reference)) < 1e-12


def test_an_unknown_evaluation_option_raises():
    build, labels = _build()
    state = InitialState.product({labels[0]: 1}) + InitialState.product({labels[1]: 1})
    with pytest.raises(ValueError, match="not an option"):
        _state_from_build(build, initial_state=state, options={"not_an_option": 1})


def test_normalise_false_leaves_the_state_unscaled():
    build, labels = _build()
    state = InitialState.product({labels[0]: 1}) + InitialState.product({labels[1]: 1})
    A = _state_from_build(build, initial_state=state, normalise=False)
    assert A.norm() == pytest.approx(np.sqrt(2.0), abs=1e-12)


def _rank_four_state(labels):
    """A sum of four product terms whose rank is four across the bond splitting the first two modes from the last two."""
    state = InitialState()
    for left, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
        state = state + InitialState.product({labels[0]: left, labels[1]: right, labels[2]: left, labels[3]: right})
    return state


def _rank_four_reference(build, labels):
    """The dense normalised vector of :func:`_rank_four_state`."""
    reference = np.zeros(2 ** len(labels), dtype=complex)
    for left, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
        values = {labels[0]: left, labels[1]: right, labels[2]: left, labels[3]: right}
        index = 0
        for label in build.topology.leaf_order():
            index = 2 * index + values[label]
        reference[index] += 1.0
    return reference / np.linalg.norm(reference)


def test_a_state_of_higher_rank_than_the_capacity_raises():
    """The default options cap the sum at the build's capacity, so a state of higher rank is refused rather than silently truncated."""
    build, labels = _build(N=4, min_chi=2, max_chi=2)
    with pytest.raises(ValueError, match="could not be represented"):
        _state_from_build(build, initial_state=_rank_four_state(labels))


def test_an_exact_evaluation_keeps_a_state_of_higher_rank_than_the_capacity():
    """Asking for the lossless direct sum keeps the state the caller gave, whatever the build's capacity says."""
    build, labels = _build(N=4, min_chi=2, max_chi=2)
    A = _state_from_build(build, initial_state=_rank_four_state(labels), options={"mode": pyttn.ttnpp.eval_mode.exact})
    assert np.max(np.abs(np.array(A.todense()).reshape(-1) - _rank_four_reference(build, labels))) < 1e-12
    assert A.norm() == pytest.approx(1.0, abs=1e-12)


def test_a_requested_truncation_is_used_without_complaint():
    """A caller who asks for a truncating option gets the truncated state, not an error."""
    build, labels = _build(N=4, min_chi=2, max_chi=2)
    A = _state_from_build(build, initial_state=_rank_four_state(labels),
                          options={"mode": pyttn.ttnpp.eval_mode.cbc, "tol": 1e-12, "nbond": 2})
    assert max(A.bond_dimensions().values()) <= 2
    assert np.max(np.abs(np.array(A.todense()).reshape(-1) - _rank_four_reference(build, labels))) > 1e-6


# --------------------------------------------------------------------- sugar

def test_the_algebra_sugar_builds_the_expected_terms():
    state = 2.0 * InitialState.product({"a": 1}) + InitialState.product({"b": 0}, coefficient=0.5)
    assert len(state) == 2
    assert state.terms[0][0] == 2.0 and state.terms[1][0] == 0.5
    assert state.labels() == ["a", "b"]

    negated = -state
    assert [coefficient for coefficient, _ in negated.terms] == [-2.0, -0.5]
    assert len(state - state) == 4
    assert len(InitialState.product()) == 1
    assert len(InitialState()) == 0


def test_the_sugar_rejects_a_product_of_two_states():
    with pytest.raises(TypeError):
        InitialState.product({"a": 0}) * InitialState.product({"a": 1})


# --------------------------------------------------------------------- errors

def test_naming_a_mode_the_build_does_not_have_raises():
    build, labels = _build()
    with pytest.raises(ValueError, match="not a system mode"):
        _state_from_build(build, initial_state=InitialState.product({"not_a_mode": 0}))


def test_a_local_density_matrix_inside_a_pure_state_raises():
    build, labels = _build()
    rho = np.diag([0.75, 0.25]).astype(complex)
    with pytest.raises(ValueError, match="pure state"):
        InitialState.product({labels[0]: rho})


def test_a_mixed_state_on_a_hilbert_build_raises():
    build, labels = _build()
    rho = np.diag([0.75, 0.25]).astype(complex)
    with pytest.raises(ValueError, match="wavefunction"):
        _state_from_build(build, initial_state=MixedState.product({labels[0]: rho}))
    with pytest.raises(ValueError, match="wavefunction"):
        _state_from_build(build, initial_state=outer(InitialState.product({labels[0]: 1})))
    with pytest.raises(ValueError, match="wavefunction"):
        ModelBuilder(*_tfim()[:2]).build(min_chi=4, max_chi=8, initial_state=MixedState.product({labels[0]: rho}))


# ---------------------------------------------------------------- mixed states

def test_the_mixed_state_algebra_builds_the_expected_terms():
    up, down = InitialState.product({"a": 0}), InitialState.product({"a": 1})
    rho = 0.7 * outer(up) + 0.3 * outer(down)
    assert len(rho) == 2 and rho.labels() == ["a"]
    assert [term.coefficient for term in rho.terms] == [0.7, 0.3]

    coherence = outer(up, down) + outer(down, up)
    assert len(coherence) == 2
    assert coherence.terms[0].ket is up and coherence.terms[0].bra is down
    assert len(rho - rho) == 4
    assert [term.coefficient for term in (-rho).terms] == [-0.7, -0.3]
    assert up.outer().terms[0].bra is up
    assert len(MixedState.product({"a": np.diag([0.5, 0.5])})) == 1


def test_the_mixed_state_sugar_rejects_a_product_of_states():
    up = InitialState.product({"a": 0})
    with pytest.raises(TypeError):
        outer(up) * outer(up)
    with pytest.raises(TypeError):
        outer(up, "not a state")


def test_outer_terms_are_held_unexpanded():
    """An outer term keeps its ket and bra, expanding only when the state is assembled."""
    psi = InitialState.product({"a": 0}) + InitialState.product({"a": 1})
    rho = outer(psi)
    assert len(rho) == 1 and len(rho.terms[0].ket) == 2

    from pyttn.simulation.initial_state import mixed_product_terms, mixed_state_trace
    assert len(mixed_product_terms(rho)) == 4
    assert mixed_state_trace(rho) == pytest.approx(2.0)


def test_liouville_normalisation_gives_the_same_density_matrix_for_every_equivalent_form():
    """A pure ket, its outer product, a dict of vectors/indices and the equivalent dict of matrices all normalise to the same local density matrices."""
    from pyttn.simulation.initial_state import _normalised_state, local_density_matrix, mixed_product_terms, mixed_state_from_entries

    plus = np.array([1.0, 1.0]) / np.sqrt(2.0)
    down = np.array([0.0, 1.0], dtype=complex)
    dims = {"a": 2, "b": 2}
    forms = [InitialState.product({"a": plus, "b": 1}),
             outer(InitialState.product({"a": plus, "b": 1})),
             mixed_state_from_entries({"a": plus, "b": down}),
             mixed_state_from_entries({"a": plus, "b": 1}),
             MixedState.product({"a": np.outer(plus, np.conj(plus)), "b": np.outer(down, down)})]

    reference = None
    for state in forms:
        coefficient, entries = mixed_product_terms(_normalised_state(state, liouville=True))[0]
        matrices = {label: local_density_matrix(entry, dims[label], label) for label, entry in entries.items()}
        if reference is None:
            reference = matrices
            continue
        for label in dims:
            np.testing.assert_allclose(matrices[label], reference[label], rtol=1e-10, atol=1e-12, err_msg=str(label))


def test_a_malformed_local_entry_raises():
    build, labels = _build()
    with pytest.raises(ValueError, match="outside its local dimension"):
        _state_from_build(build, initial_state=InitialState.product({labels[0]: 5}))
    with pytest.raises(ValueError, match="local dimension"):
        _state_from_build(build, initial_state=InitialState.product({labels[0]: np.ones(3)}))


def test_both_a_state_and_an_initial_state_raises():
    build, labels = _build()
    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    with pytest.raises(ValueError, match="one or the other"):
        Simulation.from_build(build, dt=0.05, nstep=1, A=A, initial_state=InitialState.product())


# ------------------------------------------------------- krylov initialisation

def _hand_written(build, dt, nstep, label, krylov_order=0):
    """The hand-written TDVP driver, optionally with the same unoccupied single-particle function filling."""
    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    H = pyttn.sop_operator(build.generator, A, build.system_modes)
    if krylov_order:
        pyttn.ttnpp.krylov_initialise(A, H, dt, krylov_order, 1e-14, A.maximum_bond_dimension())
    op = compile_operator(_sz(label), build, A=A)
    return TDVPSimulation(A, H, dt=dt, nstep=nstep, observables=[Observable("sz", op=op)], initial_ramp_steps=0,
                          integrator_kwargs={"krylov_dim": 12}).run()


def test_krylov_init_order_zero_matches_the_hand_written_driver():
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    dt, nstep = 0.02, 3
    expected = _hand_written(build, dt, nstep, labels[0])

    sim = Simulation.from_build(build, dt=dt, nstep=nstep, observables=[Observable("sz", op=_sz(labels[0]))],
                                initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12}, krylov_init_order=0)
    results = sim.run()
    np.testing.assert_allclose(results.data["sz"][: results.count], expected.data["sz"][: expected.count], rtol=1e-10, atol=1e-12)


def test_krylov_init_leaves_the_initial_observables_unchanged():
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    plain = Simulation.from_build(build, dt=0.02, nstep=1, observables=[Observable("sz", op=_sz(labels[0]))],
                                  initial_ramp_steps=0, krylov_init_order=0)
    filled = Simulation.from_build(build, dt=0.02, nstep=1, observables=[Observable("sz", op=_sz(labels[0]))],
                                   initial_ramp_steps=0, krylov_init_order=2)

    assert filled.evaluate()["sz"] == pytest.approx(plain.evaluate()["sz"], abs=1e-12)
    assert filled.state.norm() == pytest.approx(1.0, abs=1e-12)


def test_krylov_init_agrees_with_the_unfilled_trajectory():
    """The filled and unfilled starts follow the same trajectory at a converged bond dimension."""
    build, labels = _build(N=6, min_chi=8, max_chi=16)
    dt, nstep = 0.02, 5
    observables = [Observable("sz", op=_sz(labels[0]))]

    plain = Simulation.from_build(build, dt=dt, nstep=nstep, observables=observables, initial_ramp_steps=0,
                                  integrator_kwargs={"krylov_dim": 12}, krylov_init_order=0).run()
    filled = Simulation.from_build(build, dt=dt, nstep=nstep, observables=observables, initial_ramp_steps=0,
                                   integrator_kwargs={"krylov_dim": 12}, krylov_init_order=2).run()

    assert np.max(np.abs(plain.data["sz"][: plain.count] - filled.data["sz"][: filled.count])) < 1e-8


def test_krylov_init_restores_the_builds_initial_bond_dimensions():
    """A compressed initial state is grown back to the bond dimensions the build proposed, which is the manifold one-site TDVP is meant to run on."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})
    expected = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()

    filled = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=state, initial_ramp_steps=0, krylov_init_order=2)
    assert filled.state.bond_dimensions() == expected
    assert filled.state.bond_capacities() == pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_capacities()
    assert filled.state.norm() == pytest.approx(1.0, abs=1e-12)


def test_krylov_init_leaves_a_supplied_state_alone():
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    before = np.array(A.todense()).reshape(-1).copy()

    Simulation.from_build(build, dt=0.02, nstep=1, A=A, initial_ramp_steps=0)
    assert np.array_equal(np.array(A.todense()).reshape(-1), before)


def test_krylov_init_rejects_a_pre_built_integrator():
    build, labels = _build()
    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    H = pyttn.sop_operator(build.generator, A, build.system_modes)
    with pytest.raises(ValueError, match="pre-built integrator"):
        TDVPSimulation(A, H, dt=0.01, nstep=1, integrator=pyttn.tdvp(A, H), krylov_init_order=2)


# ---------------------------------------------------------------- state access

def test_the_state_can_be_replaced_between_steps():
    """Swapping in a state part way through matches a simulation started from that state."""
    build, labels = _build(N=4, min_chi=4, max_chi=8)
    dt, nstep = 0.02, 4
    observables = [Observable("sz", op=_sz(labels[0]))]

    sim = Simulation.from_build(build, dt=dt, nstep=nstep, observables=observables, initial_ramp_steps=0, krylov_init_order=0)
    sim.step(2)

    replacement = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    replacement.set_state([1 for _ in range(build.system_modes.nmodes())], random_internal=False)
    sim.state = replacement
    assert sim.state is replacement
    continued = sim.step(2)

    fresh = Simulation.from_build(build, dt=dt, nstep=2, observables=observables, initial_state=[1 for _ in range(build.system_modes.nmodes())],
                                  initial_ramp_steps=0, krylov_init_order=0).run()
    assert continued["sz"] == pytest.approx(fresh.data["sz"][fresh.count - 1], abs=1e-9)


def test_replacing_the_state_with_an_incompatible_one_raises():
    build, labels = _build(N=4)
    other, _ = _build(N=3)
    sim = Simulation.from_build(build, dt=0.02, nstep=1, initial_ramp_steps=0)
    B = pyttn.ttn(other.topology.tree, other.capacity.tree, dtype=np.complex128)
    B.set_state([0, 0, 0], random_internal=False)
    with pytest.raises(ValueError, match="topology"):
        sim.state = B
    with pytest.raises(TypeError):
        sim.state = "not a state"


def test_refresh_after_an_in_place_change_of_the_state():
    """An operator applied to the live state, followed by refresh(), matches a simulation started from that state."""
    build, labels = _build(N=4, min_chi=4, max_chi=8)
    dt = 0.02
    observables = [Observable("sz", op=_sz(labels[0]))]

    sim = Simulation.from_build(build, dt=dt, nstep=3, observables=observables, initial_ramp_steps=0, krylov_init_order=0)
    sim.step()

    sx = pyttn.site_operator(np.ascontiguousarray(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)), optype="matrix", mode=build.site_map[labels[0]])
    sim.state.apply_operator(sx)
    sim.state.normalise()
    sim.refresh()
    reference = pyttn.ttn(sim.state)
    values = sim.step(2)

    fresh = TDVPSimulation(reference, pyttn.sop_operator(build.generator, reference, build.system_modes), dt=dt, nstep=2,
                           observables=[Observable("sz", op=compile_operator(_sz(labels[0]), build, A=reference))],
                           initial_ramp_steps=0).run()
    assert values["sz"] == pytest.approx(fresh.data["sz"][fresh.count - 1], abs=1e-9)


# ----------------------------------------------------- initial_state on a build

def test_a_build_initial_state_matches_passing_it_to_from_build():
    """Recording the state on the build gives the same state as passing it to from_build."""
    sysinfo, H, labels = _tfim()
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})

    on_build = Simulation.from_build(ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=state),
                                     dt=0.02, nstep=1, initial_ramp_steps=0, krylov_init_order=0)
    on_call = Simulation.from_build(ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8),
                                    dt=0.02, nstep=1, initial_state=state, initial_ramp_steps=0, krylov_init_order=0)
    assert np.max(np.abs(np.array(on_build.state.todense()).reshape(-1) - np.array(on_call.state.todense()).reshape(-1))) < 1e-12


def test_from_build_overrides_the_build_initial_state():
    sysinfo, H, labels = _tfim()
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=InitialState.product({labels[0]: 1}))
    sim = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=InitialState.product(), initial_ramp_steps=0, krylov_init_order=0)
    expected = _state_from_build(build.__class__(**{**build.__dict__, "initial_state": None}), initial_state=InitialState.product())
    np.testing.assert_allclose(np.array(sim.state.todense()).reshape(-1), np.array(expected.todense()).reshape(-1), rtol=1e-10, atol=1e-12)


def test_a_supplied_state_takes_precedence_over_the_build_initial_state():
    sysinfo, H, labels = _tfim()
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=InitialState.product({labels[0]: 1}))
    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    sim = Simulation.from_build(build, dt=0.02, nstep=1, A=A, initial_ramp_steps=0)
    assert sim.state is A


def test_an_unknown_label_fails_at_build_time():
    sysinfo, H, _ = _tfim()
    with pytest.raises(ValueError, match="not a system mode"):
        ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=InitialState.product({"not_a_mode": 0}))


def test_a_malformed_entry_fails_at_build_time():
    sysinfo, H, labels = _tfim()
    with pytest.raises(ValueError, match="local dimension"):
        ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=InitialState.product({labels[0]: np.ones(3)}))


def test_a_multiset_build_stores_the_initial_state_and_from_build_now_uses_it():
    """A multiset build's stored initial_state is picked up by from_build (see test_multiset_simulation.py
    for full multiset initial-state/from_build coverage) - this only checks that the two-stage
    'validated and stored at build() time, assembled and routed to slices at from_build() time'
    hand-off works end to end."""
    sysinfo = SystemInfo()
    sysinfo["spin"] = pyttn.tls_mode()
    sysinfo["b0"] = pyttn.boson_mode(4)
    sysinfo["b1"] = pyttn.boson_mode(4)
    b = OperatorBuilder()
    H = b.wrap(0.5 * b.op("sx", "spin") + 0.3 * b.op("sz", "spin") * b.op("n", "b0") + 0.2 * b.op("n", "b1")).to_lCSOP()
    state = InitialState.product({"b0": 1})
    build = MultisetModelBuilder(sysinfo, H).build(set_mode="spin", chi=8, initial_state=state)

    assert build.initial_state is state
    sim = Simulation.from_build(build, dt=0.05, nstep=1, initial_ramp_steps=0, krylov_init_order=0)
    assert pyttn.is_ms_ttn(sim.A)


def test_dmrg_from_build_uses_the_same_initial_state_precedence():
    sysinfo, H, labels = _tfim()
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=InitialState.product({labels[0]: 1}))
    sim = DMRGSimulation.from_build(build, nsweep=2)
    assert isinstance(sim, DMRGSimulation)
    sim.step()
    assert sim.results.data["E"][0] is not None

    with pytest.raises(ValueError, match="one or the other"):
        DMRGSimulation.from_build(build, nsweep=1, A=sim.state, initial_state=InitialState.product())
    with pytest.raises(ValueError, match="sweep count"):
        DMRGSimulation.from_build(build)


# ------------------------------------------------------------ padding the fill

def _adaptive(build, labels, state, dt, nstep, expansion="subspace", **kwargs):
    """A TDVP run over a build from a given initial state, returning its results and the bond dimensions it started and ended at."""
    sim = Simulation.from_build(build, dt=dt, nstep=nstep, initial_state=state, observables=[Observable("sz", op=_sz(labels[0]))],
                                initial_ramp_steps=0, expansion=expansion, integrator_kwargs={"krylov_dim": 12}, **kwargs)
    start = dict(sim.state.bond_dimensions())
    results = sim.run()
    return results, start, dict(sim.state.bond_dimensions())


def test_a_sum_starts_on_the_same_manifold_as_a_single_term():
    """An assembled sum is padded to the build's proposed bond dimensions, so it starts on the same manifold a single product term would."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    proposed = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()
    single = _state_from_build(build, initial_state=InitialState.product({labels[0]: 1}))
    summed = _state_from_build(build, initial_state=InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1}))
    exact_rank = _state_from_build(build, initial_state=InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1}), pad=False)

    assert single.bond_dimensions() == proposed
    assert summed.bond_dimensions() == proposed
    assert max(exact_rank.bond_dimensions().values()) < max(proposed.values())
    assert summed.norm() == pytest.approx(1.0, abs=1e-12)


def test_padding_leaves_the_state_it_holds_unchanged():
    """Padding only adds unoccupied functions, so the state and every observable are untouched."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})
    padded = _state_from_build(build, initial_state=state)
    exact_rank = _state_from_build(build, initial_state=state, pad=False)

    assert np.max(np.abs(np.array(padded.todense()).reshape(-1) - np.array(exact_rank.todense()).reshape(-1))) < 1e-12
    mel = pyttn.matrix_element(padded)
    op = compile_operator(_sz(labels[0]), build, A=padded)
    assert mel(op, padded, padded) == pytest.approx(mel(op, exact_rank, exact_rank), abs=1e-12)


def test_padding_reaches_the_target_without_any_krylov_fill():
    """The padding is a guarantee, not a by-product of the Krylov fill, so it holds with the fill switched off."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    proposed = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})
    sim = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=state, initial_ramp_steps=0, krylov_init_order=0)
    assert sim.state.bond_dimensions() == proposed
    assert sim.state.norm() == pytest.approx(1.0, abs=1e-12)


def test_pad_bond_dimensions_grows_a_state_without_changing_it():
    """The padding primitive grows every bond to the reference's and leaves the state it holds alone."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    reference = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    state = _state_from_build(build, initial_state=InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1}), pad=False)
    before = np.array(state.todense()).reshape(-1)

    pad_bond_dimensions(state, reference)
    state.orthogonalise()
    assert state.bond_dimensions() == reference.bond_dimensions()
    assert np.max(np.abs(np.array(state.todense()).reshape(-1) - before)) < 1e-12
    assert state.norm() == pytest.approx(1.0, abs=1e-12)


def test_pad_bond_dimensions_rejects_a_mismatched_reference():
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    other, _ = _build(N=4, min_chi=4, max_chi=8)
    state = _state_from_build(build, initial_state=InitialState.product(), pad=False)
    with pytest.raises(RuntimeError, match="same tree structure"):
        pad_bond_dimensions(state, pyttn.ttn(other.topology.tree, other.capacity.tree, dtype=np.complex128))


def test_krylov_init_padding_fills_out_to_the_builds_bond_dimensions():
    """Padding grows the assembled state to the build's proposed initial bond dimensions, and not padding leaves its own."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})
    proposed = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()

    observables = [Observable("sz", op=_sz(labels[0]))]
    padded = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=state, observables=observables, initial_ramp_steps=0, krylov_init_pad=True)
    unpadded = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=state, observables=observables, initial_ramp_steps=0, krylov_init_pad=False)

    assert padded.state.bond_dimensions() == proposed
    assert max(unpadded.state.bond_dimensions().values()) < max(proposed.values())
    assert padded.state.norm() == pytest.approx(1.0, abs=1e-12)
    assert unpadded.state.norm() == pytest.approx(1.0, abs=1e-12)
    assert padded.evaluate()["sz"] == pytest.approx(unpadded.evaluate()["sz"], abs=1e-12)


def _dense_tfim_trajectory(build, labels, dt, nstep, J=1.0, h=1.0):
    """The exact <sz> of the first mode over the same grid, by dense diagonalisation of the same model."""
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    order = build.topology.leaf_order()
    position = {label: index for index, label in enumerate(order)}

    def embedded(matrix, site):
        out = np.array([[1.0]], dtype=complex)
        for index in range(len(order)):
            out = np.kron(out, matrix if index == site else np.eye(2, dtype=complex))
        return out

    dense = np.zeros((2 ** len(order),) * 2, dtype=complex)
    for index in range(len(labels)):
        dense += -h * embedded(pauli_x, position[labels[index]])
    for index in range(len(labels) - 1):
        dense += -J * embedded(pauli_z, position[labels[index]]) @ embedded(pauli_z, position[labels[index + 1]])

    def index_of(entries):
        flat = 0
        for label in order:
            flat = 2 * flat + entries.get(label, 0)
        return flat

    psi = np.zeros(2 ** len(order), dtype=complex)
    psi[index_of({labels[0]: 1})] += 1.0
    psi[index_of({labels[1]: 1})] += 0.5
    psi /= np.linalg.norm(psi)

    values, vectors = np.linalg.eigh(dense)
    observable = embedded(pauli_z, position[labels[0]])
    trajectory = []
    for step in range(nstep + 1):
        evolved = vectors @ (np.exp(-1.0j * values * dt * step) * (vectors.conj().T @ psi))
        trajectory.append(np.conj(evolved) @ observable @ evolved)
    return np.array(trajectory)


def test_krylov_init_padding_matters_on_an_adaptive_run():
    """With the subspace-expansion spawning criteria at their working defaults (spawning_threshold=1e-6,
    unoccupied_threshold=1e-5, minimum_unoccupied=1 - previously both disabled, so this adaptive run
    never actually spawned anything), both a padded and an unpadded start now genuinely grow bonds and
    track the exact dynamics: padded starts on the build's proposed manifold, already closer to the
    dense trajectory, while unpadded starts at the sum's own (smaller) exact rank and must expand to
    catch up, so its error is measured separately with its own, looser gate rather than compared as a
    multiple of the padded one (before this fix neither run could expand at all, so the padded/unpadded
    contrast then was capacity headroom alone, not the spawning criteria this test now exercises)."""
    dt, nstep = 0.05, 40
    sysinfo, H, labels = _tfim(6)
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})

    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=16)
    exact = _dense_tfim_trajectory(build, labels, dt, nstep)
    padded, padded_start, padded_end = _adaptive(build, labels, state, dt, nstep, krylov_init_pad=True)
    unpadded, unpadded_start, unpadded_end = _adaptive(ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=16), labels, state, dt, nstep, krylov_init_pad=False)

    padded_error = np.max(np.abs(padded.data["sz"][: padded.count] - exact))
    unpadded_error = np.max(np.abs(unpadded.data["sz"][: unpadded.count] - exact))
    # measured with the working defaults: unpadded grows e.g. (1,0): 2->4, (2,1): 2->8, (3,2): 2->4
    # and reaches an error of order 1e-5; padded starts on a larger manifold already and is at least
    # as good.  Gates below are set with a wide margin over those measurements.
    assert padded_error < 1e-2
    assert unpadded_error < 1e-3
    assert max(padded_start.values()) > max(unpadded_start.values())
    assert max(unpadded_end.values()) > max(unpadded_start.values()), "unpadded run should have grown its own bonds under the default spawning criteria"
    assert max(padded_end.values()) >= max(unpadded_start.values())


def test_the_padding_option_holds_the_same_state_with_the_fill_off():
    """With the Krylov fill off, padding still reaches the proposed bond dimensions and leaves the state alone."""
    build, labels = _build(N=6, min_chi=4, max_chi=8)
    proposed = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128).bond_dimensions()
    state = InitialState.product({labels[0]: 1}) + 0.5 * InitialState.product({labels[1]: 1})
    padded = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=state, initial_ramp_steps=0, krylov_init_order=0, krylov_init_pad=True)
    unpadded = Simulation.from_build(build, dt=0.02, nstep=1, initial_state=state, initial_ramp_steps=0, krylov_init_order=0, krylov_init_pad=False)

    assert padded.state.bond_dimensions() == proposed
    assert max(unpadded.state.bond_dimensions().values()) < max(proposed.values())
    assert np.max(np.abs(np.array(padded.state.todense()).reshape(-1) - np.array(unpadded.state.todense()).reshape(-1))) < 1e-12


# ------------------------------------------------------------------- core only

def test_the_initial_state_module_carries_no_open_system_concepts():
    """The core initial state objects know only about system labels, method owned leaves and the build's two hooks."""
    import inspect

    from pyttn.simulation import initial_state as module

    source = inspect.getsource(module).lower()
    for word in ("bath", "heom", "pseudomode", "liouville_unitary", "thermofield", "oqs"):
        assert word not in source, word
    assert all(not getattr(value, "__module__", "").startswith("pyttn_oqs") for value in vars(module).values())


def test_the_core_classes_drive_a_closed_system_build_on_their_own():
    """InitialState, MixedState and outer are exported by pyttn.simulation and work with the core ModelBuilder alone."""
    from pyttn import simulation

    assert {"InitialState", "MixedState", "outer"} <= set(simulation.__all__)
    sysinfo, H, labels = _tfim(4)
    build = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, initial_state=simulation.InitialState.product({labels[0]: 1}))
    sim = simulation.Simulation.from_build(build, dt=0.02, nstep=1, observables=[Observable("sz", op=_sz(labels[0]))], initial_ramp_steps=0)
    assert np.real(sim.evaluate()["sz"]) == pytest.approx(-1.0, abs=1e-12)
    mixed = simulation.outer(simulation.InitialState.product({labels[0]: 1}))
    with pytest.raises(ValueError, match="density operator"):
        _state_from_build(build, initial_state=mixed)
