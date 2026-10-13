"""The adaptive order of the lookahead that decides which sets of a multiset state are frozen.

A lookahead of fixed order k cannot see a set more than k couplings away from the populated sets: its predicted change there is
exactly zero, so the set is frozen at any tolerance, although one full step populates it.  The model is a ring of electronic
states with nearest neighbour hopping J = 1 started on one state: after one step of dt the states two couplings away hold
(dt^2 / 2)^2."""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import boson_mode, ms_sop_operator, ms_ttn, multiset_SOP, ntreeBuilder, sOP, system_modes, tdvp

N, NBOSE, DT, TOL = 8, 3, 0.05, 1e-8
C = N // 2


def _problem():
    modes = system_modes(N)
    for i in range(N):
        modes[i] = boson_mode(NBOSE)
    H = multiset_SOP(N, N)
    for i in range(N):
        j = (i + 1) % N
        H[i, j] += 1.0
        H[j, i] += 1.0
        for k in range(N):
            H[i, i] += 1.0 * sOP("n", k)
        H[i, i] += 0.7 * (sOP("adag", i) + sOP("a", i))
    dims = [NBOSE] * N
    A = ms_ttn(N, ntreeBuilder.mps_tree(dims, 2), ntreeBuilder.mps_tree(dims, 6), dtype=np.complex128)
    c = np.zeros(N)
    c[C] = 1
    A.set_state(c, [[0] * N for _ in range(N)])
    return A, ms_sop_operator(H, A, modes)


def _run(nsteps=1, **freeze):
    A, h = _problem()
    if freeze:
        freeze = dict(freeze_sets=True, freeze_weight_absolute_tolerance=TOL, freeze_predicted_absolute_tolerance=TOL, **freeze)
    sweep = tdvp(A, h, krylov_dim=8, expansion="subspace", subspace_krylov_dim=4, subspace_neigs=2, **freeze)
    sweep.spawning_threshold = 1e-5
    sweep.unoccupied_threshold = 1e-6
    sweep.minimum_unoccupied = 1
    sweep.expmv_tol = 1e-11
    sweep.dt = DT
    sweep.coefficient = -1.0j
    out = []
    for _ in range(nsteps):
        sweep.step(A, h)
        out.append(dict(weights=np.asarray(A.set_weights(), dtype=float),
                        frozen=np.asarray(sweep.frozen_set_mask, dtype=bool) if freeze else np.zeros(N, dtype=bool),
                        executed=int(sweep.estimator_actions_executed) if freeze else 0,
                        requested=int(sweep.estimator_actions_requested) if freeze else 0))
    return out


def test_a_fixed_order_freezes_the_sets_it_cannot_reach():
    exact = (DT ** 2 / 2) ** 2
    free = _run()[0]
    assert free["weights"][C + 2] == pytest.approx(exact, rel=1e-2)
    fixed = _run(freeze_estimator_actions=1)[0]
    assert fixed["executed"] == 1 and fixed["requested"] == 1
    assert fixed["frozen"][C + 2] and fixed["frozen"][C - 2]
    assert fixed["weights"][C + 2] == 0.0
    # two terms reach them
    two = _run(freeze_estimator_actions=2)[0]
    assert two["executed"] == 2 and not two["frozen"][C + 2]
    assert two["weights"][C + 2] == pytest.approx(exact, rel=1e-2)


def test_the_adaptive_order_reaches_every_set_above_the_tolerance():
    free = _run()[0]
    adaptive = _run(freeze_estimator_actions="adaptive")[0]
    assert adaptive["requested"] == 8
    assert 2 <= adaptive["executed"] <= 8
    assert not adaptive["frozen"][C + 2] and not adaptive["frozen"][C - 2]
    # whatever is still frozen holds less than the tolerance in the run without freezing
    assert np.all(free["weights"][adaptive["frozen"]] <= TOL)
    assert np.max(np.abs(adaptive["weights"] - free["weights"])) < 10 * TOL


def test_adaptive_is_the_integer_setting_with_a_larger_cap():
    a = _run(nsteps=3, freeze_estimator_actions="adaptive")
    b = _run(nsteps=3, freeze_estimator_actions=1, freeze_estimator_max_actions=8)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x["weights"], y["weights"], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(x["frozen"], y["frozen"])
        assert x["executed"] == y["executed"]
    # a cap that is not above the fixed order leaves the order fixed
    capped = _run(freeze_estimator_actions=2, freeze_estimator_max_actions=2)[0]
    fixed = _run(freeze_estimator_actions=2)[0]
    assert capped["executed"] == 2
    np.testing.assert_allclose(capped["weights"], fixed["weights"], rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        _run(freeze_estimator_actions="automatic")


def test_the_adaptive_order_keeps_frozen_sets_frozen_over_several_steps():
    free = _run(nsteps=12)
    adaptive = _run(nsteps=12, freeze_estimator_actions="adaptive")
    fixed = _run(nsteps=12, freeze_estimator_actions=1)
    assert any(step["frozen"].any() for step in adaptive)
    err = lambda run: max(np.max(np.abs(s["weights"] - f["weights"])) for s, f in zip(run, free))
    # what remains is the weight tolerance itself: a set frozen below a weight of TOL withholds an amplitude of its square root
    assert err(adaptive) < 1e-5
    assert err(adaptive) < 0.1 * err(fixed)
