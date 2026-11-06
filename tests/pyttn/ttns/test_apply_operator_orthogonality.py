import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import (
    SOP,
    dmrg,
    matrix_element,
    ntreeBuilder,
    sOP,
    site_operator,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)

# Regression tests for a bug where applying a multi-term sop_operator to a ttn via matmul left
# the result without a valid orthogonality centre, causing .norm()/.normalise() to either raise
# ("Norm has not yet been implemented for non-orthogonalised TTNs") or - if the orthogonality
# centre flag was ever force-set without a resweep - silently return an arbitrarily wrong value.
# site_operator/product_operator application was already correct (apply_one_body_operator/
# apply_product_operator already maintain the orthogonality centre); only sop_operator's
# sop_ttn_contraction was missing this.


def _tfim_sysinfo_and_hamiltonian(N, J=0.3, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()

    H = SOP(N)
    for i in range(N):
        H += -1.0 * h * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _random_ttn(N):
    dims = [2] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, 4)
    A = ttn(topo, dtype=np.complex128)
    A.random()
    return A


def _adaptive_dmrg_ground_state(N, sysinf, H, seed):
    dims = [2] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, 4)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 2, 16)

    np.random.seed(seed)
    A = ttn(topo, capacity, dtype=np.complex128)
    A.random()

    h_op = sop_operator(H, A, sysinf)
    sweep = dmrg(
        A, h_op, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6
    )
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    for _ in range(10):
        sweep(A, h_op)
    A.orthogonalise()
    return A


def test_matmul_sop_operator_sets_orthogonality_centre():
    N = 6
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _random_ttn(N)
    A.orthogonalise()

    h_op = sop_operator(H, A, sysinf)
    B = A @ h_op

    assert B.has_orthogonality_centre()
    assert B.orthogonality_centre() == 0

    # independent cross-check: matrix_element performs a full tree contraction rather than
    # relying on the (just-fixed) orthogonality centre, so <B|B> here is an independent
    # confirmation that B.norm() (which *does* use the orthogonality centre) is correct.
    expected_norm2 = matrix_element(B)(B, B)

    assert np.real(B.norm()) ** 2 == pytest.approx(np.real(expected_norm2), abs=1e-8)


def test_imatmul_sop_operator_sets_orthogonality_centre():
    N = 6
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _random_ttn(N)
    A.orthogonalise()

    h_op = sop_operator(H, A, sysinf)
    B_check = A @ h_op
    expected_norm2 = matrix_element(B_check)(B_check, B_check)

    A @= h_op

    assert A.has_orthogonality_centre()
    assert A.orthogonality_centre() == 0
    assert np.real(A.norm()) ** 2 == pytest.approx(np.real(expected_norm2), abs=1e-8)


def test_rmatmul_sop_operator_sets_orthogonality_centre():
    N = 6
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _random_ttn(N)
    A.orthogonalise()

    h_op = sop_operator(H, A, sysinf)

    B = h_op @ A

    assert B.has_orthogonality_centre()
    expected_norm2 = matrix_element(B)(B, B)
    assert np.real(B.norm()) ** 2 == pytest.approx(np.real(expected_norm2), abs=1e-8)


@pytest.mark.parametrize("seed", range(5))
def test_matmul_sop_operator_on_adaptive_dmrg_state(seed):
    """Reproduces the originally reported scenario: a state prepared via adaptive-bond-dimension
    DMRG, with a sop_operator then applied via matmul - the result must have a valid orthogonality
    centre and a norm matching an independent evaluation (since the DMRG state is an eigenstate of
    H, ||H A|| == |E|).
    """
    N = 8
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _adaptive_dmrg_ground_state(N, sysinf, H, seed)

    h_op = sop_operator(H, A, sysinf)
    E = matrix_element(A)(h_op, A)

    B = A @ h_op
    assert B.has_orthogonality_centre()
    assert np.real(B.norm()) == pytest.approx(abs(np.real(E)), abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_imatmul_sop_operator_on_adaptive_dmrg_state(seed):
    N = 8
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _adaptive_dmrg_ground_state(N, sysinf, H, seed)

    h_op = sop_operator(H, A, sysinf)
    E = matrix_element(A)(h_op, A)

    A @= h_op
    assert A.has_orthogonality_centre()
    assert np.real(A.norm()) == pytest.approx(abs(np.real(E)), abs=1e-6)


def test_matmul_one_body_sop_operator_matches_site_operator():
    """A single-term sop_operator representation of a one-body operator should agree exactly with
    the (already-correct) site_operator application path.
    """
    N = 6
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _random_ttn(N)
    A.orthogonalise()

    OneBody = SOP(N)
    OneBody += 1.0 * sOP("sz", 2)
    onebody_sop = sop_operator(OneBody, A, sysinf)
    onebody_site = site_operator(sOP("sz", 2), sysinf)

    B_sop = A @ onebody_sop
    B_site = A @ onebody_site

    assert B_sop.has_orthogonality_centre()
    assert np.real(B_sop.norm()) == pytest.approx(np.real(B_site.norm()), abs=1e-10)


def test_matmul_sop_operator_no_longer_raises_on_norm():
    """Direct regression for the reported symptom: .norm() must not raise after applying a
    multi-term sop_operator via matmul.
    """
    N = 6
    sysinf, H = _tfim_sysinfo_and_hamiltonian(N)
    A = _random_ttn(N)
    A.orthogonalise()

    h_op = sop_operator(H, A, sysinf)
    B = A @ h_op
    # should not raise
    n = B.norm()
    assert n > 0


def _isometry_defect(A):
    """The largest deviation from an isometry of the nodes other than the orthogonality centre."""
    c = A.orthogonality_centre()
    out = 0.0
    for i in range(1, A.ntensors()):
        if i != c:
            M = np.array(A[i].as_matrix())
            out = max(out, np.linalg.norm(M.conj().T @ M - np.eye(M.shape[1])))
    return out


@pytest.mark.parametrize("shift", [True, False])
@pytest.mark.parametrize("method", ["orthogonalise", "orthogonalise_force", "truncate"])
def test_orthogonalise_decomposes_saturated_leaf_an_operator_acted_on(shift, method):
    # every leaf of the tree is saturated (frozen); a raising operator leaves the leaf it acts on non-isometric
    A = _random_ttn(6)
    A.orthogonalise()
    A.apply_one_body_operator(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128), 3, shift)
    ref = np.array(A.todense()).ravel()
    {"orthogonalise": lambda: A.orthogonalise(), "orthogonalise_force": lambda: A.orthogonalise(True), "truncate": lambda: A.truncate()}[method]()
    assert abs(A.norm() - np.linalg.norm(ref)) < 1e-12
    np.testing.assert_allclose(np.array(A.todense()).ravel(), ref, atol=1e-12)
    assert _isometry_defect(A) < 1e-12
