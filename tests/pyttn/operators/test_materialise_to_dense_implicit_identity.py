import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import (
    SOP,
    boson_mode,
    dmrg,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    ttn,
)
from pyttn.ttnpp import materialise_to_dense, materialise_to_sparse, ms_materialise_to_dense, ms_materialise_to_sparse

# materialise_to_dense() / ms_materialise_to_dense() on ORDINARY autoSOP-built
# sparse Hamiltonians - i.e. ones whose products routinely omit children via
# implicit identity (a term like w0*n(j) acts on one child of its node and is
# the identity on all the others).  That is the overwhelmingly common shape for
# a sum-of-products Hamiltonian with several modes per node, and it used to be
# rejected outright.
#
# It is representable: autoSOP drops factor (d, ct) from a product exactly when
# the child term ct is that child's own identity term, so the conversion just
# fills those factors back in.  Building the SAME Hamiltonian with
# identity_opt=False (which never drops factors, so it was always
# convertible) is therefore the natural structural oracle, and
# materialise_to_sparse()/matrix_element/dmrg the numerical ones.


def _chain_hamiltonian(n, nbose):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(nbose)

    sop = SOP(n)
    for j in range(n):
        sop += 1.0 * sOP("n", j)
    for j in range(n):
        sop += 0.5 * (sOP("adag", j) + sOP("a", j))
    for j in range(n - 1):
        sop += -1.0 * sOP("adag", j) * sOP("a", j + 1)
        sop += -1.0 * sOP("a", j) * sOP("adag", j + 1)
    return sop, sysinf


def _chain_state(n, nbose, chi, seed=11):
    topology = ntreeBuilder.mps_tree([nbose] * n, chi)
    A = ttn(topology, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    return A


def _holstein_problem(nset=4, nbose=3, chi_max=4, g=0.5, w0=1.0, J=-1.0):
    """Byte-for-byte the model of tests/pyttn/algorithms/test_multiset_holstein_freezing.py."""
    modes = system_modes(nset)
    for i in range(nset):
        modes[i] = boson_mode(nbose)

    hamiltonian = multiset_SOP(nset, nset)
    for i in range(nset):
        j = (i + 1) % nset
        hamiltonian[i, j] += J
        hamiltonian[j, i] += J
    for i in range(nset):
        for j in range(nset):
            hamiltonian[i, i] += w0 * sOP("n", j)
    for i in range(nset):
        hamiltonian[i, i] += g * (sOP("adag", i) + sOP("a", i))

    topology = ntreeBuilder.mps_tree([nbose] * nset, chi_max)
    state = ms_ttn(nset, topology, dtype=np.complex128)
    coefficients = np.zeros(nset)
    coefficients[nset // 2] = 1.0
    configurations = [[0] * nset for _ in range(nset)]
    state.set_state(coefficients, configurations)
    operator = ms_sop_operator(hamiltonian, state, modes)
    return state, operator


def test_single_set_implicit_identity_converts_and_round_trips():
    """The single-set analogue of the motivating case: an ordinary chain
    Hamiltonian whose one- and two-site terms leave most children uncovered."""
    n, nbose = 5, 3
    sop, sysinf = _chain_hamiltonian(n, nbose)
    A = _chain_state(n, nbose, 6)

    H = sop_operator(sop, A, sysinf)
    H_dense = materialise_to_dense(H)
    H_round = materialise_to_sparse(H_dense)

    mel = matrix_element(A, nbuffers=1)
    e_sparse = mel(H, A)
    e_dense = mel(H_dense, A)
    e_round = mel(H_round, A)

    np.testing.assert_allclose(e_dense, e_sparse, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(e_round, e_sparse, atol=1e-12, rtol=1e-12)


def test_single_set_implicit_identity_matches_explicit_identity_build():
    """identity_opt=False builds the same Hamiltonian with every implicitly
    identity factor written out, so it was always convertible.  The two dense
    operators must be numerically indistinguishable."""
    n, nbose = 5, 3
    sop, sysinf = _chain_hamiltonian(n, nbose)
    A = _chain_state(n, nbose, 6)

    H = sop_operator(sop, A, sysinf)
    sop_ref, sysinf_ref = _chain_hamiltonian(n, nbose)
    H_ref = sop_operator(sop_ref, A, sysinf_ref, identity_opt=False)

    mel = matrix_element(A, nbuffers=1)
    np.testing.assert_allclose(mel(H_ref, A), mel(H, A), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        mel(materialise_to_dense(H), A), mel(materialise_to_dense(H_ref), A), atol=1e-12, rtol=1e-12
    )


def test_single_set_dmrg_on_converted_dense_operator():
    """A dense operator produced from implicit-identity input has to be usable,
    not merely constructible: converge DMRG on it and on its sparse oracle."""
    n, nbose = 4, 3
    sop, sysinf = _chain_hamiltonian(n, nbose)

    energies = []
    for build in (lambda H: H, materialise_to_dense, lambda H: materialise_to_sparse(materialise_to_dense(H))):
        A = _chain_state(n, nbose, 8, seed=7)
        H = build(sop_operator(sop, A, sysinf))
        sweep = dmrg(A, H, krylov_dim=12)
        for _ in range(6):
            sweep.step(A, H)
        mel = matrix_element(A, nbuffers=1)
        energies.append(np.real(mel(H, A)))

    np.testing.assert_allclose(energies[1], energies[0], atol=1e-8)
    np.testing.assert_allclose(energies[2], energies[0], atol=1e-8)


def test_single_set_dmrg_matches_exact_diagonalisation():
    """Independent oracle: exact diagonalisation of the same Hamiltonian."""
    n, nbose = 3, 3
    sop, sysinf = _chain_hamiltonian(n, nbose)

    A = _chain_state(n, nbose, nbose**n, seed=3)
    H = materialise_to_dense(sop_operator(sop, A, sysinf))
    sweep = dmrg(A, H, krylov_dim=12)
    for _ in range(8):
        sweep.step(A, H)
    mel = matrix_element(A, nbuffers=1)
    e = np.real(mel(H, A))

    exact = np.linalg.eigvalsh(np.asarray(sop.todense(sysinf)))[0]
    np.testing.assert_allclose(e, exact, atol=1e-8)


def test_multiset_holstein_materialise_to_dense():
    """The motivating case: the multiset Holstein Hamiltonian of
    test_multiset_holstein_freezing.py, whose w0*n(j) terms are implicit
    identities on every other child of their node."""
    state, operator = _holstein_problem()

    H_dense = ms_materialise_to_dense(operator)
    H_round = ms_materialise_to_sparse(H_dense)

    mel = matrix_element(state, nbuffers=1)
    e_sparse = mel(operator, state)
    np.testing.assert_allclose(mel(H_dense, state), e_sparse, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(mel(H_round, state), e_sparse, atol=1e-12, rtol=1e-12)


def test_multiset_holstein_dense_matches_across_random_states():
    """A product state only probes a few matrix elements; sweep a set of random
    states so the comparison covers the whole operator, not one entry of it."""
    state, operator = _holstein_problem()
    H_dense = ms_materialise_to_dense(operator)
    H_round = ms_materialise_to_sparse(H_dense)

    for seed in (1, 2, 3):
        psi = ms_ttn(state)
        psi.set_seed(seed)
        psi.random()
        mel = matrix_element(psi, nbuffers=1)
        e_sparse = mel(operator, psi)
        np.testing.assert_allclose(mel(H_dense, psi), e_sparse, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(mel(H_round, psi), e_sparse, atol=1e-12, rtol=1e-12)
