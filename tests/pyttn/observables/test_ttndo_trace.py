import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import ntree, site_operator, ttn, ttndo_trace

SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _two_leaf_ttndo():
    """root -> [standard leaf (dim 2), tilde leaf (dim 2)]."""
    topo = ntree("(1(2)(2))")
    capacity = ntree("(1(2)(2))")
    return ttn(topo, capacity, dtype=np.complex128, ttndo=True)


def _two_mode_ttndo():
    """root -> [standard branch (2 leaves), tilde branch (2 leaves)] - exercises the
    branch-node (not just leaf-node) contraction path."""
    root = ntree("1")
    branch = ntree("(2(2)(2))")
    root.root().insert(branch.root())
    root.root().insert(branch.root())

    root_cap = ntree("1")
    branch_cap = ntree("(4(2)(2))")
    root_cap.root().insert(branch_cap.root())
    root_cap.root().insert(branch_cap.root())
    return ttn(root, root_cap, dtype=np.complex128, collapse_bond_matrices=False, ttndo=True)


def test_ttn_ttndo_flag_and_tilde_index():
    A = _two_leaf_ttndo()
    assert A.is_ttndo()
    assert A.ttndo_tilde_index(0) == 1

    B = ttn(ntree("(1(2)(2))"), dtype=np.complex128)
    assert not B.is_ttndo()


def test_ttndo_tilde_index_requires_ttndo_flag():
    B = ttn(ntree("(1(2)(2))"), dtype=np.complex128)
    with pytest.raises(RuntimeError):
        B.ttndo_tilde_index(0)


@pytest.mark.parametrize(
    "std_state, tilde_state, expected_trace",
    [
        (0, 0, 1.0),
        (1, 1, 1.0),
        (1, 0, 0.0),
        (0, 1, 0.0),
    ],
)
def test_ttndo_trace_two_leaf(std_state, tilde_state, expected_trace):
    A = _two_leaf_ttndo()
    A.set_state([std_state, tilde_state])
    trc = ttndo_trace(A)
    assert np.real(trc(A)) == pytest.approx(expected_trace, abs=1e-10)


@pytest.mark.parametrize("state", [0, 1])
def test_ttndo_trace_expectation_value_two_leaf(state):
    A = _two_leaf_ttndo()
    A.set_state([state, state])
    trc = ttndo_trace(A)
    op = site_operator(SZ, optype="matrix", mode=0)
    expected = 1.0 if state == 0 else -1.0
    assert np.real(trc(op, A)) == pytest.approx(expected, abs=1e-10)
    assert np.real(trc(op, 0, A)) == pytest.approx(expected, abs=1e-10)


def test_ttndo_trace_branch_node_contraction():
    """Exercises compute_branch_ttndo (not just compute_leaf_ttndo) via a 2-mode-per-branch tree."""
    A = _two_mode_ttndo()
    op0 = site_operator(SZ, optype="matrix", mode=0)
    op1 = site_operator(SZ, optype="matrix", mode=1)

    A.set_state([0, 0, 0, 0])
    trc = ttndo_trace(A)
    assert np.real(trc(A)) == pytest.approx(1.0, abs=1e-10)
    assert np.real(trc(op0, A)) == pytest.approx(1.0, abs=1e-10)
    assert np.real(trc(op1, A)) == pytest.approx(1.0, abs=1e-10)

    A.set_state([1, 0, 1, 0])
    assert np.real(trc(A)) == pytest.approx(1.0, abs=1e-10)
    assert np.real(trc(op0, A)) == pytest.approx(-1.0, abs=1e-10)
    assert np.real(trc(op1, A)) == pytest.approx(1.0, abs=1e-10)

    A.set_state([1, 0, 0, 0])
    assert np.real(trc(A)) == pytest.approx(0.0, abs=1e-10)


def test_ttndo_trace_requires_ttndo_state():
    A = ttn(ntree("(1(2)(2))"), dtype=np.complex128)
    A.set_state([0, 0])
    with pytest.raises(RuntimeError):
        ttndo_trace(A)


def test_collapse_bond_matrices_true_breaks_ttndo_mirror_symmetry():
    """Regression test for the collapse_bond_matrices gotcha discovered this session: the
    default collapsing pass can asymmetrically restructure two otherwise-identical sibling
    branches, which ttndo_trace's contraction depends on staying exact mirrors."""
    root = ntree("1")
    branch = ntree("(2(2)(2))")
    root.root().insert(branch.root())
    root.root().insert(branch.root())
    root_cap = ntree("1")
    branch_cap = ntree("(4(2)(2))")
    root_cap.root().insert(branch_cap.root())
    root_cap.root().insert(branch_cap.root())

    collapsed = ttn(root, root_cap, dtype=np.complex128, ttndo=True)
    assert collapsed.ntensors() != 7

    uncollapsed = ttn(ntree(root), ntree(root_cap), dtype=np.complex128, collapse_bond_matrices=False, ttndo=True)
    assert uncollapsed.ntensors() == 7
