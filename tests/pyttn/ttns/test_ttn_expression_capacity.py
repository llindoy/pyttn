import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import SOP, ntreeBuilder, sOP, sop_operator, system_modes, tdvp, tls_mode, ttn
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
