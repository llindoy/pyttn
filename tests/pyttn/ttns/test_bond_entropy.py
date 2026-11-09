import copy
import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import matrix_element, ms_ttn, ntreeBuilder, sOP, site_operator, system_modes, tls_mode, ttn
from pyttn import ttnpp

N = 6
DTYPES = [np.complex128] + ([np.float64] if hasattr(ttnpp, "ttn_real") else [])
TOPOLOGIES = {
    "mps": lambda: ntreeBuilder.mps_tree([2] * N, 4),
    "tree": lambda: ntreeBuilder.mlmctdh_tree([2] * N, 2, 4),
}


def structure(A):
    """The children of every node in depth first order, read from a copy so that the state is not traversed."""
    B = copy.deepcopy(A)

    def rec(node):
        return [rec(node[c]) for c in range(len(node))]

    return rec(B.node(0))


def leaf_modes(s, start):
    """The modes below the node of structure s whose first leaf is mode start, in order."""
    if not s:
        return [start]
    out = []
    for c in s:
        out += leaf_modes(c, start + len(out))
    return out


def exact_entropy(psi, modes):
    """The von Neumann entropy of the dense state psi across the bipartition of modes from the rest."""
    rest = [i for i in range(psi.ndim) if i not in modes]
    M = np.transpose(psi, list(modes) + rest).reshape(2 ** len(modes), -1)
    s = np.linalg.svd(M, compute_uv=False)
    p = s**2 / np.sum(s**2)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def random_state(topo, dtype, seed):
    A = ttn(topo, dtype=dtype)
    A.set_seed(seed)
    A.random()
    A.orthogonalise()
    A.set_orthogonality_centre(0)
    return A


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(TOPOLOGIES))
def test_bond_entropy_matches_dense_reference(name, dtype):
    """The entropy of every bond, seen from both of its nodes, equals that of the dense state."""
    A = random_state(TOPOLOGIES[name](), dtype, 7)
    assert A.orthogonality_centre() == 0
    psi = np.asarray(A.todense()).reshape([2] * N)
    exact = []

    def walk(s, first, root):
        up = 0 if root else 1
        start = first
        for k, c in enumerate(s):
            ref = exact_entropy(psi, leaf_modes(c, start))
            exact.append(ref)
            assert A.bond_entropy(k + up) == pytest.approx(ref, abs=1e-10)
            A.shift_orthogonality_centre(k + up)
            assert A.bond_entropy(0) == pytest.approx(ref, abs=1e-10)
            walk(c, start, False)
            A.shift_orthogonality_centre(0)
            start += len(leaf_modes(c, start))

    walk(structure(A), 0, True)
    assert max(exact) > 0.1
    assert A.compute_maximum_bond_entropy() == pytest.approx(max(exact), abs=1e-10)
    assert A.maximum_bond_entropy() == pytest.approx(max(exact), abs=1e-10)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(TOPOLOGIES))
def test_product_state_has_no_entropy(name, dtype):
    """Every bond of a product state has zero entropy."""
    A = ttn(TOPOLOGIES[name](), dtype=dtype)
    A.set_state([0, 1] * (N // 2))
    A.orthogonalise()
    A.set_orthogonality_centre(0)
    for i in range(len(structure(A))):
        assert A.bond_entropy(i) == pytest.approx(0.0, abs=1e-12)
    assert A.compute_maximum_bond_entropy() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_maximally_entangled_pair(dtype):
    """A maximally entangled pair of two level systems has entropy ln 2 across its bond."""
    A = random_state(ntreeBuilder.mlmctdh_tree([2, 2], 2, 2), dtype, 3)
    assert structure(A) == [[], []]
    A.at([]).set_matrix((np.eye(2) / np.sqrt(2)).reshape(4, 1).astype(dtype))
    assert A.bond_entropy(0) == pytest.approx(np.log(2), abs=1e-12)
    assert A.bond_entropy(1) == pytest.approx(np.log(2), abs=1e-12)
    assert A.compute_maximum_bond_entropy() == pytest.approx(np.log(2), abs=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_entropy_leaves_state_unchanged(dtype):
    """The entropy calls keep the norm, the orthogonality centre and the expectation values of the state."""
    A = random_state(TOPOLOGIES["tree"](), dtype, 11)
    A.shift_orthogonality_centre(0)
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    op = site_operator(sOP("sx", 2), sysinf, dtype=dtype)
    centre, norm, psi = A.orthogonality_centre(), A.norm(), np.asarray(A.todense()).copy()
    expect = matrix_element(A, nbuffers=1)(op, A)

    A.bond_entropy(0)
    A.bond_entropy(1)
    A.compute_maximum_bond_entropy()

    assert A.orthogonality_centre() == centre
    assert A.norm() == pytest.approx(norm, rel=1e-12)
    np.testing.assert_allclose(np.asarray(A.todense()), psi, rtol=0, atol=1e-14)
    assert matrix_element(A, nbuffers=1)(op, A) == pytest.approx(expect, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("dtype", DTYPES)
def test_multiset_bond_entropy_takes_the_sets_together(dtype):
    """The entropy of a multiset bond is that of the squared singular values of all of its sets normalised together."""
    topo = TOPOLOGIES["tree"]()
    sets = [random_state(topo, dtype, 20 + i) for i in range(2)]
    sets[1] *= 0.5
    M = ms_ttn(2, topo, dtype=dtype)
    for i, A in enumerate(sets):
        M.assign_slice(i, A)
    M.orthogonalise()
    s = structure(sets[0])
    psi = np.asarray(M.todense()).reshape([2] + [2] * N)
    start = 0
    for k, c in enumerate(s):
        modes = leaf_modes(c, start)
        rest = [i for i in range(N) if i not in modes]
        s2 = np.concatenate([np.linalg.svd(np.transpose(psi[j], modes + rest).reshape(2 ** len(modes), -1), compute_uv=False) ** 2 for j in range(2)])
        p = s2 / np.sum(s2)
        p = p[p > 1e-300]
        assert M.bond_entropy(k) == pytest.approx(float(-np.sum(p * np.log(p))), abs=1e-10)
        start += len(modes)
