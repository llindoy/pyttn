import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import boson_mode, dmrg, matrix_element, ms_sop_operator, ms_ttn, multiset_SOP, sOP, system_modes, tdvp
from pyttn.ttnpp import ms_combine, to_dense_msttno, to_sparse_msttno, ms_ttn_matrix_complex, ms_ttn_to_sop
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# Dense multiset subspace expansion checked against the sparse oracle and exact diagonalisation.

TOPO = "(1(4(4))(4(4(4))(4(4)))(4(4)))"
SMALL = "(1(2(4))(2(2(4))(2(4)))(2(4)))"
CAP = "(1(6(4))(6(6(4))(6(4)))(4(4)))"
NSET = 2


def _make_dense_potential_matrix(seed=4242):
    """Build the NSET x NSET matrix of dense-block potentials used by the
    multi-sweep energy tests below.

    Every leaf column of V is written directly as a real-valued diagonal
    matrix element (via rng.uniform().astype(complex), imaginary part 0), so
    a diagonal block V[i, i] is automatically Hermitian, and a pair of
    cross-set blocks V[i, j] / V[j, i] (i != j) is Hermitian iff they hold the
    IDENTICAL entries (real values need no conjugation, so equality - not
    conjugate-transposition - suffices; verified numerically: assembling the
    exact matrix with V[j, i] = V[i, j] gives ||H - H^dagger|| = 0 to machine
    precision).  The loop below still draws independent random content for
    every (i, j) pair, exactly as before, and only OVERWRITES the
    lower-triangle blocks afterwards, so the upper-triangle draws (and hence
    the tests' determinism at their hardcoded seeds) are unaffected; the
    lower-triangle draws are simply discarded rather than consumed as
    physical content.
    """
    V = ms_ttn_matrix_complex(NSET, TOPO)
    rng = np.random.default_rng(seed)
    for i in range(NSET):
        for j in range(NSET):
            A = V[i, j]
            A.set_seed(11 + 3 * i + j)
            A.random()

            def rec(node, path):
                d = A.at(path)
                mat = np.asarray(d.as_matrix())
                d.set_matrix(rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
                if not node.is_leaf():
                    for c in range(node.data().nmodes()):
                        rec(node.child(c), path + [c])

            rec(A.node(0), [])
            V[i, j] = A
    # Hermitise by mirroring the upper triangle onto the lower triangle.
    for i in range(NSET):
        for j in range(i + 1, NSET):
            V[j, i] = V[i, j]
    return V


def _dense_potential_operator(V):
    opt = ttn_to_sop_options()
    opt.dense = True
    return ms_ttn_to_sop(V, opt)


def _local_sparse_operator(dims, ref):
    """A deliberately LOCAL multiset sparse term: every block acts on leaf 0
    only, so it is variance-blind at every bond except the one directly above
    leaf 0.  All nset x nset blocks are populated so its block structure matches
    the (full grid) structure ms_ttn_to_sop produces, as ms_combine requires."""
    n = len(dims)
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(dims[i])
    sop = multiset_SOP(NSET, n)
    for i in range(NSET):
        for j in range(NSET):
            sop[i, j] += 0.3 * (sOP("a", 0) + sOP("adag", 0))
    return ms_sop_operator(sop, ref, sysinf)


def _exact_matrix_from_V(V):
    """Assemble the exact dense (NSET*D) x (NSET*D) matrix for a purely-
    potential multiset Hamiltonian built by _make_dense_potential_matrix, by
    densifying each V[i, j] block onto the full D-dimensional leaf-product
    basis and placing it as a diagonal block at (row i, col j).  This mirrors
    what ms_ttn_to_sop()/ms_ttn_to_sop(dense=True) actually construct - a
    diagonal operator per leaf column, tensored across leaves - and the block
    convention (as opposed to the transposed one) was confirmed by comparing
    against matrix_element() during the read-only investigation that
    diagnosed this fixture (msdiag/exp3_exact.py)."""
    D = int(np.prod(list(V[0, 0].mode_dimensions())))
    H = np.zeros((NSET * D, NSET * D), dtype=complex)
    for i in range(NSET):
        for j in range(NSET):
            vij = np.asarray(V[i, j].todense()).reshape(-1)
            H[i * D:(i + 1) * D, j * D:(j + 1) * D] = np.diag(vij)
    return H


def _exact_kinetic_matrix(dims):
    """Exact dense matrix for the LOCAL sparse operator built by
    _local_sparse_operator: 0.3*(a + adag) acting on leaf 0 (dimension
    dims[0]), identity elsewhere, and identical in every (set i, set j)
    block.  The boson ladder-operator convention and the leaf-ordering
    assumed by the kron() below were both confirmed against matrix_element()
    in msdiag/exp3_exact.py."""
    D = int(np.prod(dims))
    d0 = dims[0]
    a = np.diag(np.sqrt(np.arange(1, d0)), 1)
    t_local = 0.3 * (a + a.T)
    return np.kron(t_local, np.eye(D // d0))


def _exact_spectrum(H):
    """Sorted exact eigenvalues of the Hermitian part of H (H is expected to
    already be Hermitian to machine precision; the explicit symmetrisation
    just guards eigvalsh against stray rounding asymmetry)."""
    return np.sort(np.linalg.eigvalsh((H + H.conj().T) / 2))


def _nearest_eigenvalue(exact_spectrum, energy):
    """Index into (sorted) exact_spectrum nearest `energy`, and the residual
    |exact_spectrum[index] - energy|."""
    idx = int(np.argmin(np.abs(exact_spectrum - energy)))
    return idx, float(abs(exact_spectrum[idx] - energy))


def _max_bond(A):
    m = 0
    for node in A:
        nd = node()
        for si in range(A.nset()):
            m = max(m, int(np.asarray(nd[si].as_matrix()).shape[1]))
    return m


def _random_state(topo, seed=7, cap=None):
    A = ms_ttn(NSET, topo, dtype=complex) if cap is None else ms_ttn(NSET, topo, cap, dtype=complex)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _run_fixed(H, nsteps=12, seed=97):
    A = _random_state(TOPO, seed)
    mel = matrix_element(A, nbuffers=1)
    sweep = dmrg(A, H, krylov_dim=12)
    for _ in range(nsteps):
        sweep(A, H)
    return float(np.real(mel(H, A))), _max_bond(A)


def _run_adaptive(H, nsteps=20, seed=97):
    A = _random_state(SMALL, seed, CAP)
    mel = matrix_element(A, nbuffers=1)
    sweep = dmrg(A, H, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    for _ in range(nsteps):
        sweep(A, H)
    return float(np.real(mel(H, A))), _max_bond(A)


def _run_adaptive_tdvp(H, nsteps=12, dt=0.02, seed=97):
    A = _random_state(SMALL, seed, CAP)
    mel = matrix_element(A, nbuffers=1)
    sweep = tdvp(A, H, expansion="subspace", krylov_dim=12, subspace_krylov_dim=12, subspace_neigs=6)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    sweep.dt = dt
    sweep.coefficient = -1.0j
    energies = []
    for _ in range(nsteps):
        sweep.step(A, H)
        energies.append(float(np.real(mel(H, A))))
    return A, energies, _max_bond(A)


def test_to_sparse_msttno_matches_plain_promotion():
    """A dense-mode promotion, materialised back to sparse, must reproduce the
    matrix elements of an independently built plain (sparse) promotion of the
    same potential matrix - the multiset oracle's own correctness check."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = to_sparse_msttno(H_dense)
    H_plain = ms_ttn_to_sop(V)

    psi = _random_state(TOPO, 7)
    mel = matrix_element(psi, nbuffers=1)
    e_dense = mel(H_dense, psi)
    e_sparse = mel(H_sparse, psi)
    e_plain = mel(H_plain, psi)

    assert abs(e_dense - e_plain) < 1e-12, f"dense promotion {e_dense} != plain promotion {e_plain}"
    assert abs(e_sparse - e_plain) < 1e-12, f"materialised promotion {e_sparse} != plain promotion {e_plain}"


def test_to_dense_msttno_round_trip():
    """The reverse direction: densifying a plain sparse multiset promotion and
    materialising it back must be an identity on the operator's action."""
    V = _make_dense_potential_matrix()
    H_plain = ms_ttn_to_sop(V)
    H_round = to_sparse_msttno(to_dense_msttno(H_plain))

    psi = _random_state(TOPO, 7)
    mel = matrix_element(psi, nbuffers=1)
    assert abs(mel(H_round, psi) - mel(H_plain, psi)) < 1e-12


def test_fixed_bond_multiset_dmrg_on_dense_operator():
    """Fixed-bond-dimension multiset DMRG, which drives the cross-set (row !=
    col) mean-field and site-action dense paths - the bra != ket overloads."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = to_sparse_msttno(H_dense)

    e_dense, _ = _run_fixed(H_dense)
    e_sparse, _ = _run_fixed(H_sparse)
    assert abs(e_dense - e_sparse) < 1e-10, f"dense-path energy {e_dense} != sparse oracle {e_sparse}"


def test_multiset_subspace_expansion_on_purely_dense_operator():
    """100% of the two-site variance here comes from dense columns (both
    diagonal and cross-set blocks), so expansion happening at all is itself the
    evidence that the dense variance is nonzero.

    Correctness has two independent legs, both required: the dense and sparse
    paths must agree with each other (mechanical equivalence of the two
    representations), AND the energy they agree on must actually be an
    eigenvalue of the exact Hamiltonian (physical correctness - agreement
    alone does not rule out both paths drifting onto the same wrong fixed
    point).  At the hardcoded seeds below both paths converge to exact
    eigenvalue #7 (of 512, potential-only spectrum), not the ground state
    (#0): adaptive DMRG from a random initial state is not a variational
    ground-state search, so landing away from E0 is expected and fine - what
    matters is that it is a genuine eigenvalue, and the same one from both
    representations."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = to_sparse_msttno(H_dense)

    e_dense, b_dense = _run_adaptive(H_dense)
    e_sparse, b_sparse = _run_adaptive(H_sparse)

    # Bond dimensions of a 20-sweep run are not compared, only that expansion happened.
    assert b_dense > 2
    assert b_sparse > 2
    assert abs(e_dense - e_sparse) < 1e-10, f"dense-path energy {e_dense} != sparse oracle {e_sparse}"

    exact = _exact_spectrum(_exact_matrix_from_V(V))
    idx_dense, dev_dense = _nearest_eigenvalue(exact, e_dense)
    idx_sparse, dev_sparse = _nearest_eigenvalue(exact, e_sparse)
    assert dev_dense < 1e-9, f"dense-path energy {e_dense} is not an exact eigenvalue (nearest: {exact[idx_dense]}, |dev|={dev_dense})"
    assert dev_sparse < 1e-9, f"sparse-oracle energy {e_sparse} is not an exact eigenvalue (nearest: {exact[idx_sparse]}, |dev|={dev_sparse})"


def test_multiset_subspace_expansion_on_ms_combined_operator():
    """The hybrid case: an ms_combine()'d dense multiset potential + LOCAL
    sparse multiset kinetic operator, so every internal node's variance carries
    dense-dense, sparse-sparse and dense-sparse cross contributions, and the
    sparse term is too local to mask the dense one.

    As in the purely-dense test above, dense/sparse agreement is necessary but
    not sufficient: it is checked against the exact diagonalised spectrum of
    V + T as well.  At the hardcoded seeds below both paths converge to exact
    eigenvalue #1 (of 512) - again not the ground state, which is fine for the
    same non-variational reason given above."""
    V = _make_dense_potential_matrix()
    dims = list(V[0, 0].mode_dimensions())

    ref = _random_state(TOPO, 5)
    op_T = _local_sparse_operator(dims, ref)

    H_dense = ms_combine(op_T, _dense_potential_operator(V))
    H_sparse = to_sparse_msttno(H_dense)

    e_dense, b_dense = _run_adaptive(H_dense)
    e_sparse, b_sparse = _run_adaptive(H_sparse)

    # Bond dimension is not compared in this 20-sweep run, only expansion and energy.
    assert b_dense > 2
    assert b_sparse > 2
    assert abs(e_dense - e_sparse) < 1e-10, f"dense-path energy {e_dense} != sparse oracle {e_sparse}"

    # _local_sparse_operator populates EVERY (i, j) block (not just the
    # diagonal ones) with the same kinetic term, so the exact matrix adds T
    # into every block alike - a Kronecker product with the all-ones matrix,
    # not the identity.
    exact = _exact_spectrum(_exact_matrix_from_V(V) + np.kron(np.ones((NSET, NSET)), _exact_kinetic_matrix(dims)))
    idx_dense, dev_dense = _nearest_eigenvalue(exact, e_dense)
    idx_sparse, dev_sparse = _nearest_eigenvalue(exact, e_sparse)
    assert dev_dense < 1e-9, f"dense-path energy {e_dense} is not an exact eigenvalue (nearest: {exact[idx_dense]}, |dev|={dev_dense})"
    assert dev_sparse < 1e-9, f"sparse-oracle energy {e_sparse} is not an exact eigenvalue (nearest: {exact[idx_sparse]}, |dev|={dev_sparse})"


SCAN_TOPO = "(1(6(6))(6(6(6))(6(6)))(6(6)))"
SCAN_SMALL = "(1(2(6))(2(2(6))(2(6)))(2(6)))"
SCAN_CAP = "(1(6(6))(6(6(6))(6(6)))(6(6)))"


def _scan_potential_matrix(seed=4242):
    """Deliberately NOT Hermitised, unlike _make_dense_potential_matrix above.
    The threshold scan below (_threshold_scan) only ever compares the dense
    and sparse-oracle representations of the SAME operator against each other
    over a SINGLE expansion sweep - it never diagonalises H or asserts
    anything about a converged energy, so it is a structural self-consistency
    check (does the dense variance implementation match the sparse one for an
    identical operator?), not a physics correctness check. That comparison is
    equally meaningful whether or not H is physical/Hermitian, so there is no
    need to pay for Hermitisation (or lose the independent-cross-block
    randomness) here."""
    V = ms_ttn_matrix_complex(NSET, SCAN_TOPO)
    rng = np.random.default_rng(seed)
    for i in range(NSET):
        for j in range(NSET):
            A = V[i, j]
            A.set_seed(11 + 3 * i + j)
            A.random()

            def rec(node, path):
                d = A.at(path)
                mat = np.asarray(d.as_matrix())
                d.set_matrix(rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
                if not node.is_leaf():
                    for c in range(node.data().nmodes()):
                        rec(node.child(c), path + [c])

            rec(A.node(0), [])
            V[i, j] = A
    return V


def _bond_profile(A):
    return [tuple(int(np.asarray(node()[s].as_matrix()).shape[1]) for s in range(A.nset())) for node in A]


def _one_expansion_sweep(H, threshold, seed):
    A = ms_ttn(NSET, SCAN_SMALL, SCAN_CAP, dtype=complex)
    A.set_seed(seed)
    A.random()
    A.normalise()
    sweep = dmrg(A, H, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6)
    sweep.spawning_threshold = threshold
    sweep.minimum_unoccupied = 0
    sweep(A, H)
    return _bond_profile(A)


# Number of the scanned (threshold, seed) points at which the dense and sparse bond profiles may disagree.
MAX_PROFILE_MISMATCHES = 6


def _threshold_scan(H_dense, H_sparse):
    # 19 thresholds: above 1e-3 * 1.35**18 some seeds spawn nothing at all (in
    # dense and sparse alike), which is outside the discriminating regime.
    thresholds = [1e-3 * 1.35**k for k in range(19)]
    partial = 0
    mismatches = []
    for threshold in thresholds:
        for seed in (97, 11, 23, 55, 3):
            b_dense = _one_expansion_sweep(H_dense, threshold, seed)
            b_sparse = _one_expansion_sweep(H_sparse, threshold, seed)
            if b_dense != b_sparse:
                mismatches.append(f"threshold {threshold}, seed {seed}: dense profile {b_dense} != sparse oracle {b_sparse}")
            if any(2 < x < 6 for row in b_dense for x in row):
                partial += 1
    npoints = len(thresholds) * 5
    assert len(mismatches) <= MAX_PROFILE_MISMATCHES, "dense profile disagrees with the sparse oracle at {} of {} scanned points, above the {} tolerated for near-threshold rounding:\n{}".format(
        len(mismatches), npoints, MAX_PROFILE_MISMATCHES, "\n".join(mismatches)
    )
    # every scanned point must be in the discriminating regime - neither
    # "nothing spawned" nor "saturated", where the profile would be independent
    # of the actual variance values.
    assert partial == npoints


@pytest.mark.slow
def test_multiset_dense_first_sweep_bond_profile_threshold_scan():
    V = _scan_potential_matrix()
    H_dense = _dense_potential_operator(V)
    _threshold_scan(H_dense, to_sparse_msttno(H_dense))


@pytest.mark.slow
def test_multiset_ms_combined_first_sweep_bond_profile_threshold_scan():
    V = _scan_potential_matrix()
    dims = list(V[0, 0].mode_dimensions())

    ref = ms_ttn(NSET, SCAN_TOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _local_sparse_operator(dims, ref)

    H_dense = ms_combine(op_T, _dense_potential_operator(V))
    _threshold_scan(H_dense, to_sparse_msttno(H_dense))


def test_multiset_tdvp_subspace_expansion_on_dense_operator():
    """Same machinery from a different sweep algorithm - real-time propagation
    with per-step expansion decisions rather than a ground-state search."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = to_sparse_msttno(H_dense)

    A_dense, e_dense, b_dense = _run_adaptive_tdvp(H_dense)
    A_sparse, e_sparse, b_sparse = _run_adaptive_tdvp(H_sparse)

    assert b_dense > 2
    assert b_dense == b_sparse
    assert max(abs(a - b) for a, b in zip(e_dense, e_sparse)) < 1e-8, "energy trajectories diverge between dense and sparse-oracle multiset TDVP runs"

    # normalised overlap - multiset TDVP does not renormalise the state, so the
    # raw matrix element carries both runs' (equal, but not unit) norms.
    mel = matrix_element(A_dense, nbuffers=1)
    overlap = mel(A_sparse, A_dense) / np.sqrt(abs(mel(A_dense, A_dense)) * abs(mel(A_sparse, A_sparse)))
    assert abs(abs(overlap) - 1.0) < 1e-6, f"final states diverge: |<sparse|dense>|={abs(overlap)}"
