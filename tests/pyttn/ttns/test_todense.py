import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import ms_ttn, ntreeBuilder, ttn

# Verification for ttn.todense()/ms_ttn.todense() (the new core-library dense-state contraction).
# Ground truth is a from-scratch, independent bottom-up contraction of the TTN into its full 2**N
# amplitude vector (_dense_state, a direct port of the C++ test's dense_subtree helper - kept
# separate from, not replaced by, todense() itself, since the two share the same underlying
# child-axis-contraction primitive and cross-checking todense() against itself would be circular).

N = 4
CHI = 4


def _dense_subtree(node):
    d = node.data()
    H = d.hrank(False)
    if node.is_leaf():
        F = d.dim(0, False)
        arr = np.array(d.as_matrix(), copy=True).reshape(F, H)
        return arr, F, H

    nch = len(node)
    bond = [d.dim(c, False) for c in range(nch)]
    total_bond = 1
    for b in bond:
        total_bond *= b
    R = np.array(d.as_matrix(), copy=True).reshape(total_bond, H)
    F = 1
    for c in range(nch):
        child_arr, child_F, _ = _dense_subtree(node[c])
        Bc = bond[c]
        rest = 1
        for cc in range(c + 1, nch):
            rest *= bond[cc]
        Rr = R.reshape(F, Bc, rest, H)
        newR = np.einsum("fbrh,pb->fprh", Rr, child_arr)
        R = newR.reshape(F * child_F * rest, H)
        F = F * child_F
    return R, F, H


def _dense_state(A):
    R, F, H = _dense_subtree(A.node(0))
    return R.reshape(F, H).sum(axis=1)


def _mps(seed):
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, CHI)
    A = ttn(topo, dtype=np.complex128)
    np.random.seed(seed)
    A.random()
    return A


def test_todense_matches_independent_reference():
    A = _mps(1)
    ref = _dense_state(A)
    state = np.asarray(A.todense())

    assert state.shape == (2**N,)
    np.testing.assert_allclose(state, ref, atol=1e-10)


def test_ms_ttn_todense_matches_per_set_reference():
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, CHI)
    sets = [_mps(10 + i) for i in range(3)]

    M = ms_ttn(3, topo, dtype=np.complex128)
    for i, A in enumerate(sets):
        M.assign_slice(i, A)

    mstate = np.asarray(M.todense())
    assert mstate.shape == (3, 2**N)

    for i, A in enumerate(sets):
        ref = _dense_state(A)
        np.testing.assert_allclose(mstate[i], ref, atol=1e-10)


@pytest.mark.parametrize("node, hrank", [(1, 1), (1, 3), (2, 1), (4, 1), (4, 3)])
def test_todense_raises_cleanly_on_mismatched_bond(node, hrank):
    # a node whose rank no longer matches its parent's axis makes the child factor contraction throw; the unwinding must not corrupt memory
    A = ttn(ntreeBuilder.mlmctdh_tree([2] * 8, 2, 4), dtype=np.complex128)
    A.random()
    dims = list(A[node].dims())
    A[node].set_tensor(np.ones(dims + [hrank], dtype=np.complex128))
    with pytest.raises(RuntimeError):
        A.todense()
    B = ttn(ntreeBuilder.mlmctdh_tree([2] * 8, 2, 4), dtype=np.complex128)
    B.random()
    assert np.isclose(np.linalg.norm(B.todense()), B.norm())
