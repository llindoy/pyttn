"""Regression coverage ensuring multiset adaptive subspace expansion behaves
identically (up to numerical tolerance) regardless of nthreads.

This guards against a real bug: the nthreads>1 code path dispatches
per-set work to persistent per-worker copies of the subspace expansion
engine, snapshotted once inside set_expansion_nthreads() - which runs during
construction, before callers have had a chance to set policy properties
like spawning_threshold/unoccupied_threshold/minimum_unoccupied (the normal
usage pattern, matching every example in this test suite, is to construct
the tdvp object first and then set these as properties). Without resyncing
those properties into the worker copies on every step, the workers silently
keep the disabled defaults (spawning_threshold defaults to -1.0, which
disables spawning outright) forever - so bond dimensions never grow on the
nthreads>1 path, no matter what the caller configures, while the
nthreads=1 path (which does not go through worker copies at all)
works correctly. This is exactly the kind of silent, no-exception-raised
divergence that would otherwise go unnoticed.
"""

import copy

import numpy as np
import pytest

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


def _small_multiset_problem(chi_max=6):
    nset, nmodes = 3, 2
    modes = system_modes(nmodes)
    for i in range(nmodes):
        modes[i] = boson_mode(4)
    hamiltonian = multiset_SOP(nset, nmodes)
    for alpha in range(nset):
        hamiltonian[alpha, alpha] += sOP("n", 0) + 0.2 * sOP("n", 1)
    hamiltonian[0, 1] += 0.3
    hamiltonian[1, 0] += 0.3
    hamiltonian[1, 2] += 0.3
    hamiltonian[2, 1] += 0.3
    topology = ntreeBuilder.mps_tree([4] * nmodes, chi_max)
    state = ms_ttn(nset, topology, dtype=np.complex128)
    coefficients = np.zeros(nset)
    coefficients[0] = 1.0
    configurations = [[0] * nmodes for _ in range(nset)]
    configurations[0] = [1, 0]
    state.set_state(coefficients, configurations)
    operator = ms_sop_operator(hamiltonian, state, modes)
    return state, operator


def _run(nthreads, nsteps=8, dt=0.05):
    # spawning_threshold/unoccupied_threshold are set AFTER construction,
    # matching normal usage - this ordering is exactly what triggers the bug
    # this test guards against.
    state, operator = _small_multiset_problem()
    sweep = tdvp(
        state, operator, expansion="subspace", krylov_dim=8,
        subspace_krylov_dim=4, nthreads=nthreads,
    )
    sweep.spawning_threshold = 1e-4
    sweep.unoccupied_threshold = 1e-5
    sweep.minimum_unoccupied = 1
    sweep.dt = dt
    sweep.coefficient = -1.0j
    for _ in range(nsteps):
        sweep.step(state, operator)
    # state.set_weights() works regardless of freeze_sets (unlike
    # sweep.current_set_weights, a freezing-diagnostics field only
    # populated when freeze_sets=True, which this test does not use).
    bonds = np.asarray(state.maximum_bond_dimension_per_set())
    weights = np.asarray(state.set_weights())
    return bonds, weights


def test_multithreaded_subspace_expansion_still_grows_bond_dimension():
    # The core regression: with nthreads>1 (so the worker-copy
    # dispatch path is actually exercised - nset=3 so 2 workers means a
    # genuine nworkers>1 dispatch, not the nworkers==1 serial fallback),
    # bond dimensions must still grow past their initial capacity once
    # spawning_threshold is configured, exactly as they do single-threaded.
    bonds, weights = _run(nthreads=2)
    assert np.isfinite(weights).all()
    np.testing.assert_allclose(np.sum(weights), 1.0, atol=1e-8)
    assert (bonds > 1).any(), (
        "multiset subspace expansion did not grow any set's bond dimension "
        "with nthreads=2 - the worker-copy dispatch path is not "
        "picking up policy properties (spawning_threshold etc.) set after "
        "construction."
    )


def test_single_and_multi_threaded_subspace_expansion_agree():
    bonds_1, weights_1 = _run(nthreads=1)
    bonds_2, weights_2 = _run(nthreads=2)
    bonds_3, weights_3 = _run(nthreads=3)

    # Every thread count should actually be growing bond dimension - a
    # config that silently never expands would otherwise pass a pure
    # "weights roughly agree" check by chance (small, static bond dimension
    # can still conserve norm).
    for bonds, label in ((bonds_1, "1"), (bonds_2, "2"), (bonds_3, "3")):
        assert (bonds > 1).any(), f"no bond growth with nthreads={label}"

    # The random directions probed for subspace expansion differ between
    # the serial (nthreads=1) and worker-parallel paths (each
    # worker's rng starts from a copy of the shared rng's current state
    # rather than advancing through it sequentially), so exact bond-by-bond
    # agreement isn't expected - but the physics being approximated is
    # identical, so aggregate per-set weights should still agree closely.
    np.testing.assert_allclose(weights_1, weights_2, atol=5e-3)
    np.testing.assert_allclose(weights_1, weights_3, atol=5e-3)
    for weights, label in ((weights_1, "1"), (weights_2, "2"), (weights_3, "3")):
        np.testing.assert_allclose(np.sum(weights), 1.0, atol=1e-8, err_msg=f"nthreads={label}")


def _fixed_chi_weights(state, operator, nsteps=6, dt=0.05, **kwargs):
    sweep = tdvp(state, operator, krylov_dim=8, **kwargs)
    sweep.dt = dt
    sweep.coefficient = -1.0j
    for _ in range(nsteps):
        sweep.step(state, operator)
    return np.asarray(state.set_weights())


def test_fixed_chi_thread_counts_agree():
    # one thread count covers the terms and the sets, so the deprecated pair no longer clashes
    state, operator = _small_multiset_problem()
    reference = _fixed_chi_weights(copy.deepcopy(state), operator, nthreads=1)
    np.testing.assert_allclose(_fixed_chi_weights(copy.deepcopy(state), operator, nthreads=4), reference, rtol=0, atol=1e-12)
    with pytest.warns(DeprecationWarning):
        weights = _fixed_chi_weights(copy.deepcopy(state), operator, num_threads=4)
    np.testing.assert_allclose(weights, reference, rtol=0, atol=1e-12)
    with pytest.warns(DeprecationWarning):
        weights = _fixed_chi_weights(copy.deepcopy(state), operator, num_threads=2, set_var_num_threads=3)
    np.testing.assert_allclose(weights, reference, rtol=0, atol=1e-12)
