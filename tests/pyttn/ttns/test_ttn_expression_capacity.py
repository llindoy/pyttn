import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import (
    SOP,
    ms_ttn,
    multiset_SOP,
    multiset_sop_operator,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)
from pyttn import ttnpp as tp

# Evaluating an expression into an existing result tree must keep that tree's spare bond capacity:
# the tree is sized to the result but its capacity is left alone, so an adaptive sweep started from
# the result still has room to grow its bonds.  A node is only resized, never reallocated, which
# grows a capacity that is too small and keeps one that is large enough; a fresh result tree starts
# from empty nodes and so still ends up allocated exactly to its result.

N = 6
DIMS = [2] * N
CHI0 = 2
CAP = 8


def _tree():
    return ttn(ntreeBuilder.mps_tree(DIMS, CHI0), ntreeBuilder.mps_tree(DIMS, CAP), dtype=np.complex128)


def _random(seed):
    A = _tree()
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _dense_state(A):
    def subtree(node):
        d = node.data()
        H = d.hrank(False)
        if node.is_leaf():
            F = d.dim(0, False)
            return np.array(d.as_matrix(), copy=True).reshape(F, H), F
        bond = [d.dim(c, False) for c in range(len(node))]
        R = np.array(d.as_matrix(), copy=True).reshape(int(np.prod(bond)), H)
        F = 1
        for c in range(len(node)):
            child, cF = subtree(node[c])
            rest = int(np.prod(bond[c + 1:])) if c + 1 < len(bond) else 1
            R = np.einsum("fbrh,pb->fprh", R.reshape(F, bond[c], rest, H), child).reshape(F * cF * rest, H)
            F *= cF
        return R, F

    R, F = subtree(A.node(0))
    return R.reshape(F, -1).sum(axis=1)


def _tfim():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _sum_into(r, B, C, mode):
    e = tp.ttnExpression_complex()
    e.mode = mode
    e.tol = 0.0
    e.nbond = 0
    e.minimum_truncated_bond = 1
    e += tp.ttn_scal_op_complex(B, 1.0 + 0.0j)
    e += tp.ttn_scal_op_complex(C, 0.5 + 0.0j)
    if r is None:
        return e.evaluate()
    e.evaluate(r)
    return r


def test_cbc_evaluation_keeps_the_result_tree_capacity():
    """A result tree that arrived with spare capacity keeps it, and an adaptive sweep from the result can still grow a bond."""
    A = _tree()
    A.set_state([0] * N)
    capacities = dict(A.bond_capacities())
    B, C = _random(11), _random(12)

    _sum_into(A, B, C, tp.eval_mode.cbc)

    assert dict(A.bond_capacities()) == capacities
    expected = _dense_state(B) + 0.5 * _dense_state(C)
    assert np.max(np.abs(_dense_state(A) - expected)) < 1e-12

    evaluated = A.maximum_bond_dimension()
    sysinf, H = _tfim()
    h = sop_operator(H, A, sysinf)
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=12, subspace_krylov_dim=12, subspace_neigs=6)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    for _ in range(10):
        sweep.step(A, h)
    assert A.maximum_bond_dimension() > evaluated


def test_fresh_result_tree_is_allocated_to_its_result():
    """A fresh result tree keeps allocating exactly what its result needs, with no capacity inherited from the operands."""
    B, C = _random(13), _random(14)
    r = _sum_into(None, B, C, tp.eval_mode.cbc)
    for i in range(r.ntensors()):
        d = r.node(i).data()
        assert d.max_hrank() == d.hrank(False)
        assert list(d.max_dims()) == list(d.dims())


def test_evaluate_into_saturated_tree_refreshes_frozen_state():
    """A result tree built fully saturated (hrank == capacity == true_dim everywhere, so
    freeze_saturated_nodes freezes every interior node from construction) must have its
    frozen flags recomputed, not left stale, when a lower-rank expression shrinks its
    bonds: after evaluate(), each node's is_frozen() must match a tree freshly built at
    the resulting (smaller) bond dimension, not the frozen-at-construction state."""
    A = ttn(ntreeBuilder.mps_tree(DIMS, CAP), dtype=np.complex128)
    A.set_state([0] * N)
    assert any(A.node(i).is_frozen() for i in range(A.ntensors()))

    small_chi = 2
    B, C = _random_small(small_chi, 31), _random_small(small_chi, 32)
    e = tp.ttnExpression_complex()
    e.mode = tp.eval_mode.cbc
    e.tol = 0.0
    e.nbond = small_chi
    e.minimum_truncated_bond = 1
    e += tp.ttn_scal_op_complex(B, 1.0 + 0.0j)
    e += tp.ttn_scal_op_complex(C, 0.5 + 0.0j)
    e.evaluate(A)

    ref = ttn(ntreeBuilder.mps_tree(DIMS, small_chi), dtype=np.complex128)
    ref.set_state([0] * N)

    for i in range(A.ntensors()):
        assert A.node(i).is_frozen() == ref.node(i).is_frozen(), i


def _random_small(chi, seed):
    A = ttn(ntreeBuilder.mps_tree(DIMS, chi), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def test_every_eval_mode_keeps_the_result_tree_capacity():
    """Each evaluation mode that writes a result tree keeps its capacity, growing only a bond the result does not fit in."""
    B, C = _random(15), _random(16)
    expected = _dense_state(B) + 0.5 * _dense_state(C)
    for mode in (tp.eval_mode.zipup, tp.eval_mode.cbc, tp.eval_mode.exact):
        A = _tree()
        A.set_state([0] * N)
        capacities = dict(A.bond_capacities())
        _sum_into(A, B, C, mode)
        bonds = dict(A.bond_dimensions())
        after = dict(A.bond_capacities())
        assert after == {k: max(capacities[k], bonds[k]) for k in capacities}, mode
        assert np.max(np.abs(_dense_state(A) - expected)) < 1e-12, mode


def test_multiset_als_evaluation_leaves_no_stale_frozen_flags():
    """msttnExpression's ALS branch writes each row by assigning into a slice, so it has to
    refresh the result's frozen flags itself: re-running the refresh afterwards must be a
    no-op, i.e. the flags left behind must already be the ones recomputed from scratch."""
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    Htfim = SOP(N)
    for i in range(N):
        Htfim += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        Htfim += -1.0 * sOP("sz", i) * sOP("sz", i + 1)

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += Htfim
    Hms[1, 1] += Htfim

    # a fully saturated trial: every interior node is frozen from construction
    A = ms_ttn(2, ntreeBuilder.mps_tree(DIMS, CAP), dtype=np.complex128)
    A.set_seed(5)
    A.random()
    msop = multiset_sop_operator(Hms, A, sysinf)
    contraction = tp.ms_sop_ttn_contraction_complex(msop, A)

    # als_guess=zipup with a small nbond rebuilds the result at a lower bond dimension, which
    # is exactly the resize that used to leave the one-way frozen flags stale
    res = ms_ttn(2, ntreeBuilder.mps_tree(DIMS, CAP), dtype=np.complex128)
    res.set_seed(6)
    res.random()
    assert any(res.node(i).is_frozen() for i in range(res.ntensors()))

    contraction.evaluate(res, tp.eval_mode.als, 2, 0.0, 2, tp.eval_mode.zipup)

    after = [res.node(i).is_frozen() for i in range(res.ntensors())]
    res.refresh_frozen_state()
    recomputed = [res.node(i).is_frozen() for i in range(res.ntensors())]
    assert after == recomputed
