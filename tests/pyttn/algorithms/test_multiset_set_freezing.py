"""Integration coverage for the public multiset set-freezing controls.

These tests are intentionally collected, rather than executed, by the build
check.  They exercise the complete-step invariants when run in the normal
runtime test suite.
"""

import numpy as np

from pyttn import (
    boson_mode,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    system_modes,
    tdvp,
)


def _small_multiset_problem():
    nset, nmodes = 3, 2
    modes = system_modes(nmodes)
    for i in range(nmodes):
        modes[i] = boson_mode(2)
    hamiltonian = multiset_SOP(nset, nmodes)
    for alpha in range(nset):
        hamiltonian[alpha, alpha] += sOP("n", 0) + 0.2 * sOP("n", 1)
    hamiltonian[0, 1] += 0.1
    hamiltonian[1, 0] += 0.1
    topology = ntreeBuilder.mps_tree([2] * nmodes, 2)
    state = ms_ttn(nset, topology, dtype=np.complex128)
    coefficients = np.zeros(nset)
    coefficients[0] = 1.0
    configurations = [[0] * nmodes for _ in range(nset)]
    configurations[0] = [1, 0]
    state.set_state(coefficients, configurations)
    operator = ms_sop_operator(hamiltonian, state, modes)
    return state, operator


def _snapshot_all_set_blocks(state):
    # ms_ttn_node_complex does not expose the C++ node id as a Python method.
    # Traversal order is stable for the duration of this comparison.
    return {
        (index, alpha): np.array(node()[alpha].as_matrix(), copy=True)
        for index, node in enumerate(state)
        for alpha in range(state.nset())
    }


def _assert_snapshots_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_allclose(left[key], right[key], rtol=1e-10, atol=1e-12)


def test_set_weights_match_dense_per_set_norms():
    state, operator = _small_multiset_problem()
    sweep = tdvp(
        state, operator, expansion="subspace", krylov_dim=4,
        freeze_sets=True, freeze_weight_absolute_tolerance=1e-14,
        freeze_estimator_actions=1,
    )
    sweep.dt = 0.0
    sweep.coefficient = 0.0
    sweep.step(state, operator)
    dense = np.asarray(state.todense())
    expected = np.sum(np.abs(dense) ** 2, axis=1)
    np.testing.assert_allclose(np.asarray(sweep.current_set_weights), expected, atol=1e-11)
    np.testing.assert_allclose(np.sum(sweep.current_set_weights), np.sum(expected), atol=1e-11)


def test_set_weights_are_gauge_invariant_for_random_state():
    state, operator = _small_multiset_problem()
    state.random()
    state.normalise()
    state.set_orthogonality_centre(1)
    dense = np.asarray(state.todense())
    expected = np.sum(np.abs(dense) ** 2, axis=1)

    sweep = tdvp(
        state, operator, expansion="subspace", krylov_dim=4,
        freeze_sets=True, freeze_weight_absolute_tolerance=0.0,
        freeze_weight_relative_tolerance=0.0, freeze_estimator_actions=1,
    )
    sweep.dt = 0.0
    sweep.coefficient = 0.0
    sweep.step(state, operator)
    np.testing.assert_allclose(np.asarray(sweep.current_set_weights), expected, atol=1e-10)
    np.testing.assert_allclose(np.sum(sweep.current_set_weights), 1.0, atol=1e-10)


def test_lookahead_freezing_preserves_frozen_blocks_and_returns_centre():
    # Weight-only freezing (deciding to freeze from current weight alone,
    # with no Krylov lookahead) is not supported: a set with exactly zero
    # current weight can never regain weight once frozen, so it would
    # permanently and incorrectly freeze any currently-empty but
    # Hamiltonian-coupled set.  _small_multiset_problem's set 1 is coupled
    # to the initially-populated set 0 via a 0.1 cross term and should stay
    # active (predicted growth > 0); its set 2 has no coupling to anything
    # populated and should be the one that gets frozen.
    state, operator = _small_multiset_problem()
    initial_centre = state.orthogonality_centre()
    before = _snapshot_all_set_blocks(state)
    sweep = tdvp(
        state, operator, expansion="subspace", krylov_dim=4,
        freeze_sets=True, freeze_weight_absolute_tolerance=1e-14,
        freeze_predicted_absolute_tolerance=1e-14,
        freeze_estimator_actions=1,
    )
    sweep.dt = 0.01
    sweep.coefficient = -1.0j
    sweep.step(state, operator)
    frozen = np.asarray(sweep.frozen_set_mask, dtype=bool)
    assert frozen.any() and (~frozen).any()
    assert frozen[2] and not frozen[1]
    after = _snapshot_all_set_blocks(state)
    active_changed = False
    for key, value in before.items():
        if frozen[key[1]]:
            np.testing.assert_array_equal(after[key], value)
        elif not np.array_equal(after[key], value):
            active_changed = True
    assert active_changed
    assert state.orthogonality_centre() == initial_centre
    assert sweep.estimator_actions_requested == 1
    assert sweep.estimator_actions_executed == 1


def test_depth_one_and_two_estimator_diagnostics_are_deterministic():
    diagnostics = {}
    for depth in (1, 2):
        runs = []
        for _ in range(2):
            state, operator = _small_multiset_problem()
            sweep = tdvp(state, operator, expansion="subspace", krylov_dim=4,
                         freeze_sets=True, freeze_estimator_actions=depth,
                         freeze_weight_absolute_tolerance=1e-14,
                         freeze_predicted_absolute_tolerance=1e-14)
            sweep.dt = 0.01
            sweep.coefficient = -1.0j
            sweep.step(state, operator)
            runs.append((sweep.estimator_actions_executed,
                         np.asarray(sweep.predicted_set_weights)))
        assert all(executed == depth for executed, _ in runs)
        assert np.isfinite(runs[0][1]).all()
        np.testing.assert_allclose(runs[0][1], runs[1][1], rtol=1e-10, atol=1e-12)
        diagnostics[depth] = runs[0]


def test_two_steps_without_candidates_use_zero_action_fast_path():
    state, operator = _small_multiset_problem()
    state.random()
    state.normalise()
    sweep = tdvp(
        state, operator, expansion="subspace", krylov_dim=4,
        freeze_sets=True, freeze_weight_absolute_tolerance=0.0,
        freeze_weight_relative_tolerance=0.0, freeze_estimator_actions=2,
    )
    sweep.dt = 0.01
    sweep.coefficient = -1.0j
    for _ in range(2):
        sweep.step(state, operator)
        assert sweep.number_frozen_sets == 0
        assert sweep.freeze_fast_path_used
        assert sweep.estimator_actions_requested == 2
        assert sweep.estimator_actions_executed == 0


def test_disabled_multiset_freezing_is_all_active():
    state, operator = _small_multiset_problem()
    reference, reference_operator = _small_multiset_problem()
    initial_centre = state.orthogonality_centre()
    sweep = tdvp(state, operator, expansion="subspace", krylov_dim=4,
                 freeze_sets=False)
    reference_sweep = tdvp(reference, reference_operator, expansion="subspace",
                           krylov_dim=4)
    sweep.dt = reference_sweep.dt = 0.01
    sweep.coefficient = reference_sweep.coefficient = -1.0j
    sweep.step(state, operator)
    reference_sweep.step(reference, reference_operator)
    assert state.orthogonality_centre() == initial_centre
    assert reference.orthogonality_centre() == initial_centre
    assert sweep.frozen_set_mask == [] or not np.asarray(sweep.frozen_set_mask).any()
    _assert_snapshots_equal(_snapshot_all_set_blocks(state),
                            _snapshot_all_set_blocks(reference))
