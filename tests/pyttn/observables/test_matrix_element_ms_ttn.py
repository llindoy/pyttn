import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import matrix_element

import pytest


@pytest.mark.parametrize(
    "state, expected_result",
    [("ms_ttn_1", 1), ("ms_ttn_2", 2), ("ms_ttn_3", 1), ("ms_ttn_4", 2)],
)
def test_matrix_element_norm(request, state, expected_result):
    A = request.getfixturevalue(state)
    mel = matrix_element(A, nbuffers=1)
    res = mel(A)

    assert res == pytest.approx(expected_result, abs=1e-8)


@pytest.mark.parametrize(
    "a, b, expected_result",
    [
        ("ms_ttn_1", "ms_ttn_1", 1),
        ("ms_ttn_2", "ms_ttn_1", 1 / np.sqrt(2)),
        ("ms_ttn_1", "ms_ttn_2", 1 / np.sqrt(2)),
        ("ms_ttn_2", "ms_ttn_2", 2),
    ],
)
def test_matrix_element_overlap(request, a, b, expected_result):
    A = request.getfixturevalue(a)
    B = request.getfixturevalue(b)
    mel = matrix_element(A, nbuffers=1)
    res = np.real(mel(A, B))

    assert res == pytest.approx(expected_result, abs=1e-8)


@pytest.mark.parametrize(
    "op, state, expected_result",
    [
        ("Sz0", "ms_ttn_1", 1),
        ("Sz0", "ms_ttn_2", 0),
        ("Sz0", "ms_ttn_3", 0),
        ("Sz6", "ms_ttn_1", 1),
        ("Sz6", "ms_ttn_2", 2),
        ("Sz6", "ms_ttn_3", 0),
        ("Sx0", "ms_ttn_1", 0),
        ("Sx0", "ms_ttn_2", 0),
        ("Sx6", "ms_ttn_1", 0),
        ("Sx6", "ms_ttn_2", 0),
    ],
)
def test_matrix_element_expect(request, op, state, expected_result):
    A = request.getfixturevalue(state)
    op = request.getfixturevalue(op)
    mel = matrix_element(A, nbuffers=1)
    res = np.real(mel(op, A))

    assert res == pytest.approx(expected_result, abs=1e-8)


def test_matrix_element_ms_slice(request):
    A = request.getfixturevalue("ms_ttn_4")
    mel = matrix_element(A, nbuffers=1)
    res = np.real(mel(A.slice(0), A.slice(1)))

    assert res == pytest.approx(1, abs=1e-8)


def test_matrix_element_expect_ms_dmrg(request):
    A, op, E = request.getfixturevalue("tfim_ms_ttn_H")
    mel = matrix_element(A, nbuffers=1)
    import copy

    B = copy.deepcopy(A)
    res = np.real(mel(op, A, B)) / 16
    res2 = np.real(mel(op, A)) / 16

    assert res == pytest.approx(-1.2510242438, abs=1e-8)
    assert res2 == pytest.approx(-1.2510242438, abs=1e-8)


def _ms_eshift_system(nrem=3):
    from pyttn import system_modes, tls_mode, ntreeBuilder, multiset_SOP, SOP, sOP

    sysinf = system_modes(nrem)
    for i in range(nrem):
        sysinf[i] = tls_mode()
    topo = ntreeBuilder.mlmctdh_tree([2] * nrem, 2, 4)

    # constants on both diagonal blocks, alongside operators so that the
    # constant-only fast path is not taken, plus an off-diagonal coupling
    H = multiset_SOP(2, nrem)
    H[0, 0] = SOP(nrem) + 0.7 + 1.0 * sOP("sz", 1)
    H[1, 1] = SOP(nrem) - 0.3 + 1.0 * sOP("sz", 1)
    H[0, 1] = SOP(nrem) + 0.5 * sOP("sx", 0)
    H[1, 0] = SOP(nrem) + 0.5 * sOP("sx", 0)
    return sysinf, topo, H


def _ms_eshift_evaluate(H, A, sysinf):
    from pyttn import multiset_sop_operator

    h = multiset_sop_operator(H, A, sysinf)
    mel = matrix_element(A, nbuffers=1)
    for i in range(2):
        mel(A.slice(i))
    return mel(h, A)


def test_matrix_element_ms_eshift_unpopulated_block():
    """A constant on a diagonal block the state has no weight in must contribute nothing:
    a root orthogonalised multiset state normalises the total state, not each slice, so
    the diagonal Eshift has to be weighted by that slice's squared norm."""
    from pyttn import ms_ttn

    sysinf, topo, H = _ms_eshift_system()
    A = ms_ttn(2, topo, dtype=np.complex128)
    A.set_state(1, [1, 0, 1])
    assert A.has_orthogonality_centre() and A.orthogonality_centre() == 0

    # slice 1 only: the -0.3 constant and <sz_1> on the |0> occupation of mode 1
    res = _ms_eshift_evaluate(H, A, sysinf)
    assert res == pytest.approx(-0.3 + 1.0, abs=1e-10)


def test_matrix_element_ms_eshift_matches_dense():
    """Random root orthogonalised multiset state with unequal slice weights against the
    dense (nset*D) representation of the same multiset operator."""
    from pyttn import ms_ttn, ttn

    sysinf, topo, H = _ms_eshift_system()
    A = ms_ttn(2, topo, dtype=np.complex128)
    A.set_seed(7)
    A.random()
    A.slice(1).assign(0.3 * ttn(A.slice(1)))
    A.orthogonalise()
    A.normalise()
    weights = A.set_weights()
    assert weights[0] != pytest.approx(weights[1], abs=1e-2)

    res = _ms_eshift_evaluate(H, A, sysinf)

    psi = np.asarray(A.todense()).reshape(-1)
    Hm = np.asarray(H.todense(sysinf, reshape=True)).reshape(psi.size, psi.size)
    ref = np.vdot(psi, Hm @ psi)
    assert res == pytest.approx(ref, abs=1e-10)
