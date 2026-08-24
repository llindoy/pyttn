"""Small multiset Holstein-chain integration tests covering set freezing
(freeze_sets - approximate, skips near-zero-weight electronic sets) and site
freezing (freeze_saturated_nodes - exact, skips nodes whose bond dimension
already fully saturates their subtree's true Hilbert-space dimension), both
independently and interacting together, against a no-freezing reference.

Model matches src/multiset_holstein_diagnostic.cpp (this repo's fast native
iteration tool for the same physics): N electronic sets on a ring with
nearest-neighbour hopping J, each site's electronic energy coupled to every
bosonic mode via w0*n(j) (diagonal in the electronic index - it cannot itself
move population between sets), and each electronic set locally coupled to its
own bosonic mode via g*(adag + a) (the actual Holstein coupling).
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


def _holstein_problem(nset=4, nbose=3, chi_max=4, g=0.5, w0=1.0, J=-1.0):
    modes = system_modes(nset)
    for i in range(nset):
        modes[i] = boson_mode(nbose)

    hamiltonian = multiset_SOP(nset, nset)
    for i in range(nset):
        j = (i + 1) % nset
        hamiltonian[i, j] += J
        hamiltonian[j, i] += J
    for i in range(nset):
        for j in range(nset):
            hamiltonian[i, i] += w0 * sOP("n", j)
    for i in range(nset):
        hamiltonian[i, i] += g * (sOP("adag", i) + sOP("a", i))

    topology = ntreeBuilder.mps_tree([nbose] * nset, chi_max)
    state = ms_ttn(nset, topology, dtype=np.complex128)
    coefficients = np.zeros(nset)
    coefficients[nset // 2] = 1.0
    configurations = [[0] * nset for _ in range(nset)]
    state.set_state(coefficients, configurations)
    operator = ms_sop_operator(hamiltonian, state, modes)
    return state, operator


def _run(freeze_sets, freeze_saturated_nodes, nsteps=6, dt=0.05, **freeze_kwargs):
    state, operator = _holstein_problem()
    sweep = tdvp(
        state, operator, expansion="subspace", krylov_dim=8,
        subspace_krylov_dim=4, freeze_sets=freeze_sets, **freeze_kwargs,
    )
    sweep.spawning_threshold = 1e-4
    sweep.unoccupied_threshold = 1e-5
    sweep.minimum_unoccupied = 1
    sweep.freeze_saturated_nodes = freeze_saturated_nodes
    sweep.dt = dt
    sweep.coefficient = -1.0j
    # state.set_weights() (unlike sweep.current_set_weights, which is a
    # freezing-diagnostics field only populated when freeze_sets=True) works
    # identically regardless of the freezing configuration, so it is the
    # right observable for comparing across freeze_sets on/off.
    weights_history = []
    for _ in range(nsteps):
        sweep.step(state, operator)
        weights_history.append(np.asarray(state.set_weights(), dtype=float))
    return np.asarray(weights_history)


def test_holstein_short_run_with_and_without_set_freezing_agree():
    reference = _run(freeze_sets=False, freeze_saturated_nodes=False)
    frozen = _run(
        freeze_sets=True, freeze_saturated_nodes=False,
        freeze_weight_absolute_tolerance=1e-6,
        freeze_predicted_absolute_tolerance=1e-6,
        freeze_estimator_actions=1,
    )
    np.testing.assert_allclose(np.sum(reference, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(np.sum(frozen, axis=1), 1.0, atol=1e-8)
    # set_sets freezing is a lookahead-guarded approximation (a set only
    # freezes once its predicted-to-stay-negligible weight passes the
    # estimator check), so exact agreement isn't expected, but with a tight
    # tolerance like this it should track the unfrozen reference closely.
    np.testing.assert_allclose(frozen, reference, atol=5e-3)


def test_site_and_set_freezing_interact_correctly():
    # freeze_saturated_nodes is documented as exact (a gauge-only basis
    # transform skip, not an approximation) - with nbose small relative to
    # chi_max, leaf nodes saturate quickly, so this should agree with the
    # fully-unfrozen reference to floating point tolerance on its own, and
    # combining it with set freezing should not change set freezing's own
    # (looser, approximate) tolerance either.
    reference = _run(freeze_sets=False, freeze_saturated_nodes=False)
    site_only = _run(freeze_sets=False, freeze_saturated_nodes=True)
    np.testing.assert_allclose(site_only, reference, atol=1e-9)

    set_kwargs = dict(
        freeze_weight_absolute_tolerance=1e-6,
        freeze_predicted_absolute_tolerance=1e-6,
        freeze_estimator_actions=1,
    )
    set_only = _run(freeze_sets=True, freeze_saturated_nodes=False, **set_kwargs)
    both = _run(freeze_sets=True, freeze_saturated_nodes=True, **set_kwargs)

    for weights, label in (
        (site_only, "site_only"), (set_only, "set_only"), (both, "both"),
    ):
        np.testing.assert_allclose(np.sum(weights, axis=1), 1.0, atol=1e-8, err_msg=label)

    # Site freezing is exact, so turning it on alongside set freezing should
    # not perturb set freezing's own result beyond its own approximation
    # tolerance.
    np.testing.assert_allclose(both, set_only, atol=5e-3)
    # And both combinations should still track the fully-unfrozen reference
    # within set freezing's approximation tolerance.
    np.testing.assert_allclose(set_only, reference, atol=5e-3)
    np.testing.assert_allclose(both, reference, atol=5e-3)
