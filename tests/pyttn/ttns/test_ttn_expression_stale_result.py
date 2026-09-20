import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import SOP, boson_mode, ntreeBuilder, sOP, sop_operator, system_modes, ttn
from pyttn import ttnpp as tp

# Regression tests for ttnExpression::evaluate(r) where r is stale - it holds the tensors of an
# earlier result of different shape.  A reused result tree is how TEMPO's tree engine alternates
# two trees so that each contraction writes into the storage of the one from two steps ago.  The
# node's per-axis capacities and its maximum hierarchical rank both grow monotonically across
# evaluations, so a sequence of shapes whose axis maxima exceed every single shape (bonds [4,1,4,4]
# then [4,4,1,4] below: a node of shape (dims [4,4], hrank 1) then (dims [4,1], hrank 4)) leaves
# max_dimen*max_hrank larger than any shape the buffer has held.  Every consumer that reads a node
# through a capacity view - the orthogonality decomposition engine does, for every allocate_full
# tree - then asked for more elements than the buffer owned and the dynTensor capacity view threw.
#
# The reference for correctness is always the same expression evaluated into a FRESH tree.

DIMS = [4, 4, 4, 4]


def _bond_profile(bonds):
    return ntreeBuilder.mps_tree(list(DIMS), lambda depth: bonds[min(depth, len(bonds) - 1)])


def _state(bonds, seed):
    A = ttn(_bond_profile(bonds), dtype=np.complex128)
    np.random.seed(seed)
    A.random()
    return A


def _expression(nbond=0, tol=0.0):
    e = tp.ttnExpression_complex()
    e.mode = tp.eval_mode.zipup
    e.tol = tol
    e.nbond = nbond
    e.minimum_truncated_bond = 1
    return e


def _scal_op(A, r=None, nbond=0, tol=0.0):
    e = _expression(nbond, tol)
    e += tp.ttn_scal_op_complex(A, 1.0 + 0.0j)
    if r is None:
        return e.evaluate()
    e.evaluate(r)
    return r


def _sysinfo_and_sop():
    sysinf = system_modes(len(DIMS))
    for i in range(len(DIMS)):
        sysinf[i] = boson_mode(DIMS[i])
    H = SOP(len(DIMS))
    for i in range(len(DIMS)):
        H += -1.0 * sOP("n", i)
    for i in range(len(DIMS) - 1):
        H += 0.5 * sOP("a", i) * sOP("adag", i + 1)
        H += 0.5 * sOP("adag", i) * sOP("a", i + 1)
    return sysinf, H


def _contraction(A, r=None, nbond=0, tol=0.0):
    # the operator and the system information have to outlive the evaluation: the expression holds
    # references to them, so a temporary would leave it pointing at freed objects
    sysinf, H = _sysinfo_and_sop()
    op = sop_operator(H, A, sysinf)
    e = _expression(nbond, tol)
    e += tp.sop_ttn_contraction_complex(op, A)
    if r is None:
        out = e.evaluate()
    else:
        e.evaluate(r)
        out = r
    del e
    return out


def _node_stats(A):
    out = []
    for i in range(A.ntensors()):
        d = A.node(i).data()
        out.append((i, d.hrank(False), tuple(d.dims()), d.max_hrank(), tuple(d.max_dims()), d.capacity(), d.max_capacity()))
    return out


def _dense_state(A):
    def subtree(node):
        d = node.data()
        H = d.hrank(False)
        if node.is_leaf():
            F = d.dim(0, False)
            return np.array(d.as_matrix(), copy=True).reshape(F, H), F
        bond = [d.dim(c, False) for c in range(len(node))]
        total = int(np.prod(bond))
        R = np.array(d.as_matrix(), copy=True).reshape(total, H)
        F = 1
        for c in range(len(node)):
            child, cF = subtree(node[c])
            rest = int(np.prod(bond[c + 1:])) if c + 1 < len(bond) else 1
            R = np.einsum("fbrh,pb->fprh", R.reshape(F, bond[c], rest, H), child).reshape(F * cF * rest, H)
            F *= cF
        return R, F

    R, F = subtree(A.node(0))
    return R.reshape(F, -1).sum(axis=1)


def _orthogonalise(A):
    """Move the centre over the whole tree, which is what reads every node through a capacity view."""
    A.set_orthogonality_centre(0)
    A.set_orthogonality_centre(A.ntensors() - 1)
    A.set_orthogonality_centre(0)


# the pair of bond profiles whose per-axis maxima exceed either shape, which is what broke
STALE_PAIR = ([4, 1, 4, 4], [4, 4, 1, 4])

SEQUENCES = {
    "the_stale_pair": [[4, 1, 4, 4], [4, 4, 1, 4]],
    "and_back_again": [[4, 1, 4, 4], [4, 4, 1, 4], [4, 1, 4, 4], [4, 4, 1, 4]],
    "growing": [[1, 1, 1, 1], [2, 2, 2, 2], [4, 4, 4, 4]],
    "shrinking": [[4, 4, 4, 4], [2, 2, 2, 2], [1, 1, 1, 1]],
    "rank_one_nodes": [[4, 4, 1, 4], [1, 1, 1, 1], [4, 1, 4, 1], [1, 4, 1, 4]],
    "wandering_bond": [[2, 4, 2, 2], [4, 2, 4, 2], [2, 2, 4, 4], [4, 4, 2, 2]],
}


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_scal_op_into_a_stale_result_tree(name):
    """Evaluating into a reused tree matches evaluation into a fresh one and leaves every node's storage consistent."""
    r = tp.ttn_complex()
    for step, bonds in enumerate(SEQUENCES[name]):
        A = _state(bonds, seed=10 + step)
        reference = _dense_state(_scal_op(_state(bonds, seed=10 + step)))
        _scal_op(A, r)
        assert np.max(np.abs(_dense_state(r) - reference)) < 1e-13
    # the centre is moved once at the end: the tree's own orthogonality engine sizes itself from the
    # node capacities the first time it is used, by when the node shapes have been through the whole
    # sequence
    _orthogonalise(r)


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_contraction_into_a_stale_result_tree(name):
    """The same for a sum-of-products contraction, the expression TEMPO's tree engine applies."""
    r = tp.ttn_complex()
    for step, bonds in enumerate(SEQUENCES[name]):
        A = _state(bonds, seed=20 + step)
        reference = _dense_state(_contraction(_state(bonds, seed=20 + step)))
        _contraction(A, r)
        assert np.max(np.abs(_dense_state(r) - reference)) < 1e-13 * max(1.0, np.max(np.abs(reference)))
    _orthogonalise(r)


def test_stale_result_tree_can_be_orthogonalised():
    """The failure the tree engine hit: the stale result tree's own orthogonality engine sizes itself from the node capacities."""
    r = tp.ttn_complex()
    for step, bonds in enumerate(STALE_PAIR):
        _scal_op(_state(bonds, seed=30 + step), r)
    r.set_orthogonality_centre(0)
    r.set_orthogonality_centre(r.ntensors() - 1)


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_stale_result_tree_orthogonalised_at_every_step(name):
    """The same sequences with the centre moved between evaluations, so the engine is already sized when a shape changes."""
    r = tp.ttn_complex()
    for step, bonds in enumerate(SEQUENCES[name]):
        reference = _dense_state(_scal_op(_state(bonds, seed=60 + step)))
        _scal_op(_state(bonds, seed=60 + step), r)
        assert np.max(np.abs(_dense_state(r) - reference)) < 1e-13
        _orthogonalise(r)


def test_stale_result_tree_after_a_roll():
    """A roll permutes the tensors between nodes, so the shapes a node has held need not be its own."""
    r = tp.ttn_complex()
    _scal_op(_state([4, 4, 4, 4], seed=41), r)
    r.roll_nodes([(1, 2), (2, 1)])
    _scal_op(_state(STALE_PAIR[0], seed=42), r)
    _scal_op(_state(STALE_PAIR[1], seed=43), r)
    reference = _dense_state(_scal_op(_state(STALE_PAIR[1], seed=43)))
    assert np.max(np.abs(_dense_state(r) - reference)) < 1e-13
    r.set_orthogonality_centre(0)


def test_alternating_result_trees_stop_allocating():
    """Two trees alternated as the tree engine alternates them reach a steady state where no node's capacity grows."""
    trees = [tp.ttn_complex(), tp.ttn_complex()]
    profiles = [[4, 1, 4, 4], [4, 4, 1, 4], [2, 4, 2, 2], [4, 2, 4, 2]]
    history = []
    for step in range(12):
        r = trees[step % 2]
        _scal_op(_state(profiles[step % len(profiles)], seed=50 + step), r)
        history.append([row[5] for row in _node_stats(r)])
    # after one pass over the profiles each tree's capacities are fixed
    for step in range(8, 12):
        assert history[step] == history[step - len(profiles)]
