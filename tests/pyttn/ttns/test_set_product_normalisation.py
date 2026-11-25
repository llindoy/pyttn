"""set_product with leaf vectors that are not of unit norm (a vectorised mixed density matrix): the leaves must still be
isometries and the recorded norm must be the state's, including on saturated leaves that orthogonalise never revisits."""

import numpy as np
import pytest

from pyttn import ms_ttn, ntreeBuilder, ttn


def _leaf_matrices(A):
    """The matrices of every leaf, walking the tree as pyttn.testing does (after every norm check, see its traversal)."""
    out = []

    def walk(node, path):
        if node.is_leaf():
            out.append(np.array(A.at(path).as_matrix()))
            return
        for c in range(node.data().nmodes()):
            walk(node.child(c), path + [c])

    walk(A.node(0), [])
    return out


@pytest.mark.parametrize("chi", [2, 16])
def test_a_non_unit_product_is_canonical(chi):
    """A saturated 16 dimensional leaf holding a non-unit vector, next to unsaturated ones."""
    topo = ntreeBuilder.mlmctdh_tree([16, 4, 4], 2, chi)
    rng = np.random.default_rng(3)
    vecs = [rng.normal(size=d) + 1j * rng.normal(size=d) for d in (16, 4, 4)]
    vecs = [0.3 * v / np.linalg.norm(v) for v in vecs[:1]] + [2.0 * v / np.linalg.norm(v) for v in vecs[1:]]
    A = ttn(topo, dtype=np.complex128)
    A.set_product(vecs)
    dense = np.array(A.todense()).ravel()
    want = np.kron(np.kron(vecs[0], vecs[1]), vecs[2])
    assert abs(A.norm() - np.linalg.norm(want)) < 1e-12
    assert abs(np.linalg.norm(dense) - np.linalg.norm(want)) < 1e-12
    assert abs(abs(np.vdot(want, dense)) - np.linalg.norm(want) ** 2) < 1e-12
    leaves = _leaf_matrices(A)
    assert len(leaves) == 3
    for M in leaves:
        assert np.max(np.abs(M.conj().T @ M - np.eye(M.shape[1]))) < 1e-12


def test_a_multiset_non_unit_product_is_canonical():
    """The multiset set_product carries the leaf norms on the root together with the set coefficients."""
    topo = ntreeBuilder.mlmctdh_tree([16, 4], 2, 16)
    ps = [[0.4 * np.eye(16)[0] + 0.2 * np.eye(16)[5], 1.5 * np.eye(4)[1]], [np.eye(16)[2] * 0.7, np.eye(4)[3]]]
    coeff = np.array([0.6, 0.8j])
    A = ms_ttn(2, topo, dtype=np.complex128)
    A.set_product(coeff, ps)
    for s in range(2):
        want = coeff[s] * np.kron(ps[s][0], ps[s][1])
        got = np.array(ttn(A.slice(s)).todense()).ravel()
        assert np.linalg.norm(got - want) < 1e-12
    total = np.sqrt(sum(np.linalg.norm(coeff[s] * np.kron(ps[s][0], ps[s][1])) ** 2 for s in range(2)))
    assert abs(A.norm() - total) < 1e-12
