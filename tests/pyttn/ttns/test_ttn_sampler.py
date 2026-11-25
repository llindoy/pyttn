import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import TTNSampler, matrix_element, ntreeBuilder, ttn, ttn_values


def _reference(A, topology_arg, indices):
    """The entries read one at a time through matrix_element, which is what TTNSampler replaces."""
    basis = ttn(topology_arg, dtype=np.complex128)
    mel = matrix_element(basis, nbuffers=1)
    out = []
    for row in indices:
        basis.set_state([int(i) for i in row])
        out.append(complex(mel(basis, A)))
    return np.array(out)


def _random_indices(dims, n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, d, size=n) for d in dims], axis=1)


@pytest.mark.parametrize("dims,chi", [([2] * 5, 4), ([2, 3, 4, 2], 5), ([3] * 6, 3), ([2] * 8, 2)])
def test_sampler_matches_matrix_element_on_chains(dims, chi):
    topo = ntreeBuilder.mps_tree(dims, chi)
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(3)
    A.random()

    idx = _random_indices(dims, 64, seed=1)
    got = TTNSampler(A)(idx)
    expected = _reference(A, ntreeBuilder.mps_tree(dims, chi), idx)

    assert np.max(np.abs(got - expected)) < 1e-12


def test_sampler_matches_matrix_element_on_a_branching_tree():
    # a genuinely branching topology, so the outer-product ordering of a node with more
    # than one non-leaf child is exercised rather than just the chain case
    TOPO = "(1(2(4))(3(2(3))(2(3)))(2(3)))"
    A = ttn(TOPO, dtype=np.complex128)
    A.set_seed(4)
    A.random()

    dims = [4, 3, 3, 3]
    idx = _random_indices(dims, 64, seed=2)
    sampler = TTNSampler(A)
    assert sampler.nmodes == len(dims)

    got = sampler(idx)
    expected = _reference(A, TOPO, idx)
    assert np.max(np.abs(got - expected)) < 1e-12


def test_sampler_recovers_a_product_state_exactly():
    # a product state has a known closed form, so this pins the leaf ordering down
    # independently of matrix_element
    dims = [2, 3, 2]
    A = ttn(ntreeBuilder.mps_tree(dims, 1), dtype=np.complex128)
    vecs = [np.array([0.6, -0.8], dtype=np.complex128),
            np.array([0.5, 0.5, np.sqrt(0.5)], dtype=np.complex128),
            np.array([1.0, 0.0], dtype=np.complex128)]
    A.set_product(vecs)

    idx = np.array([[i, j, k] for i in range(2) for j in range(3) for k in range(2)])
    got = TTNSampler(A)(idx)
    expected = np.array([vecs[0][i] * vecs[1][j] * vecs[2][k] for i, j, k in idx])
    assert np.max(np.abs(got - expected)) < 1e-12


def test_single_index_and_batch_agree():
    dims = [2] * 5
    A = ttn(ntreeBuilder.mps_tree(dims, 3), dtype=np.complex128)
    A.set_seed(7)
    A.random()

    sampler = TTNSampler(A)
    idx = _random_indices(dims, 16, seed=3)
    batch = sampler(idx)
    one_at_a_time = np.array([sampler(row)[0] for row in idx])
    assert np.max(np.abs(batch - one_at_a_time)) < 1e-14

    # a single multi-index still returns a length-1 array
    assert sampler(idx[0]).shape == (1,)


def test_ttn_values_wrapper_matches_sampler():
    dims = [2, 2, 3]
    A = ttn(ntreeBuilder.mps_tree(dims, 2), dtype=np.complex128)
    A.set_seed(11)
    A.random()

    idx = _random_indices(dims, 8, seed=4)
    assert np.max(np.abs(ttn_values(A, idx) - TTNSampler(A)(idx))) < 1e-14


def test_wrong_index_length_raises():
    A = ttn(ntreeBuilder.mps_tree([2, 2, 2], 2), dtype=np.complex128)
    A.set_seed(5)
    A.random()
    with pytest.raises(ValueError, match="trailing dimension 3"):
        TTNSampler(A)([[0, 1]])


def test_sampler_agrees_with_dense_tensor():
    # small enough to form densely, which checks the index convention end to end
    dims = [2, 3, 2]
    A = ttn(ntreeBuilder.mps_tree(dims, 4), dtype=np.complex128)
    A.set_seed(9)
    A.random()

    dense = np.array(A.todense()).reshape(dims)
    idx = np.array(list(np.ndindex(*dims)))
    got = TTNSampler(A)(idx).reshape(dims)
    assert np.max(np.abs(got - dense)) < 1e-12
