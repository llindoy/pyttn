import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import SOP, boson_mode, dmrg, matrix_element, sOP, sop_operator, system_modes, tdvp, ttn
from pyttn.ttnpp import combine, materialise_to_sparse, ttn_to_sop
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# Subspace expansion (two_site_energy_variations.hpp) driven DIRECTLY by a
# sop_operator carrying a dense section - no materialise_to_sparse() round trip.
#
# The two-site variance is the bilinear form M = sum_r hcoeff[r] L_r (x) U_r and
# what expansion consumes is M^dagger M, so dense x sparse CROSS pairs are
# produced automatically by that double sum once a node's dense columns appear in
# the term list with their correct L_r (spf action, from the node's own dense
# block) and U_r (mean-field action, implied by the PARENT's dense block).  These
# tests check exactly that:
#
#   * the dense-driven run reproduces the materialise_to_sparse() oracle - which
#     goes entirely through the long-standing, independently verified sparse path
#     - in both converged energy AND the bond dimensions expansion grows to;
#   * expansion genuinely depends on the dense contributions, by using a sparse
#     operand that is variance-blind at almost every bond (a single local term),
#     so that without the dense section nothing spawns at all.  Without this
#     negative-control framing the check is masked: with a fully connected sparse
#     operand, expansion saturates the bond capacity from the sparse terms alone
#     and the result is identical whether or not the dense contributions are
#     counted.

TOPO = "(1(4(4))(4(4(4))(4(4)))(4(4)))"  # V's own (full rank) topology
SMALL = "(1(2(4))(2(2(4))(2(4)))(2(4)))"  # starting state: too small for the ground state
CAP = "(1(6(4))(6(6(4))(6(4)))(4(4)))"  # bond capacity expansion is allowed to grow into


def _make_dense_potential():
    V = ttn(TOPO, dtype=complex)
    V.set_seed(11)
    V.random()
    rng = np.random.default_rng(4242)

    def rec(node, path):
        d = V.at(path)
        mat = np.asarray(d.as_matrix())
        d.set_matrix(rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(V.node(0), [])
    return V


def _local_sparse_operator(dims, ref):
    """A deliberately LOCAL sparse operand: it acts on leaf 0 only, so every one
    of its terms has an identity mean field at every bond except the one directly
    above leaf 0, and therefore contributes no two-site variance there."""
    n = len(dims)
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(dims[i])
    sop = SOP(n)
    sop += 0.3 * (sOP("a", 0) + sOP("adag", 0))
    return sop_operator(sop, ref, sysinf)


def _max_bond(A):
    m = [0]

    def rec(node, path):
        m[0] = max(m[0], int(np.asarray(A.at(path).as_matrix()).shape[1]))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return m[0]


def _run_adaptive(H, nsteps=25):
    A = ttn(SMALL, CAP, dtype=complex)
    A.set_seed(97)
    A.random()
    A.normalise()
    mel = matrix_element(A, nbuffers=1)
    sweep = dmrg(A, H, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    for _ in range(nsteps):
        sweep(A, H)
    return float(np.real(mel(H, A))), _max_bond(A)


def _run_adaptive_tdvp(H, nsteps=15, dt=0.02, seed=97):
    """Same subspace-expansion machinery as _run_adaptive(), but driven by TDVP
    instead of DMRG - a genuinely different sweep algorithm (real-time stepping,
    not ground-state search) exercising the same two_site_energy_variations.hpp
    dense/sparse cross-term code from a different call pattern (per-step
    expansion decisions interleaved with Krylov time propagation, not just
    energy minimisation)."""
    A = ttn(SMALL, CAP, dtype=complex)
    A.set_seed(seed)
    A.random()
    A.normalise()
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


def _dense_potential_operator(V):
    opt = ttn_to_sop_options()
    opt.dense = True
    return ttn_to_sop(V, opt)


def test_subspace_expansion_on_purely_dense_operator():
    """100% of the two-site variance comes from dense-dense pairs here, so this
    isolates the dense spf/mf variance formulas from any sparse contribution."""
    V = _make_dense_potential()
    H_dense = _dense_potential_operator(V)
    H_sparse = materialise_to_sparse(H_dense)

    E_dense, b_dense = _run_adaptive(H_dense)
    E_sparse, b_sparse = _run_adaptive(H_sparse)

    # expansion actually happened (SMALL starts every bond at 2)
    assert b_dense > 2
    assert b_dense == b_sparse
    assert abs(E_dense - E_sparse) < 1e-10, f"dense-path energy {E_dense} != sparse oracle {E_sparse}"


def test_subspace_expansion_on_combined_dense_and_sparse_operator():
    """The genuinely hybrid case: a combine()'d dense potential + sparse kinetic
    operator, where every internal node's variance has dense-dense, sparse-sparse
    and dense-sparse cross contributions.  The sparse operand is local, so the
    expansion that happens here is driven by the dense section - see the module
    docstring on why a fully connected sparse operand masks this check."""
    V = _make_dense_potential()
    dims = list(V.mode_dimensions())

    ref = ttn(TOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _local_sparse_operator(dims, ref)

    H_dense = combine(op_T, _dense_potential_operator(V))
    H_sparse = materialise_to_sparse(H_dense)

    E_dense, b_dense = _run_adaptive(H_dense)
    E_sparse, b_sparse = _run_adaptive(H_sparse)

    assert b_dense > 2
    assert b_dense == b_sparse
    assert abs(E_dense - E_sparse) < 1e-10, f"dense-path energy {E_dense} != sparse oracle {E_sparse}"


def test_subspace_expansion_dense_matches_sparse_with_fully_connected_operand():
    """Same, with a fully connected sparse operand and a topology whose bonds do
    saturate - a weaker check on its own (expansion succeeds either way) but it
    exercises many more simultaneously active dense and sparse variance terms per
    bond, and pins the converged energy to exact diagonalisation."""
    vtopo = "(1(2(3))(2(2(3))(2(3)))(2(2)))"
    V = ttn(vtopo, dtype=complex)
    V.set_seed(11)
    V.random()
    rng = np.random.default_rng(4242)

    def rec(node, path):
        d = V.at(path)
        mat = np.asarray(d.as_matrix())
        d.set_matrix(rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(V.node(0), [])

    dims = list(V.mode_dimensions())
    n = len(dims)
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(dims[i])
    sopT = SOP(n)
    for i in range(n):
        sopT += 0.9 * (sOP("a", i) + sOP("adag", i))
        for j in range(i + 1, n):
            sopT += 0.6 * (sOP("a", i) * sOP("adag", j) + sOP("adag", i) * sOP("a", j))
    ref = ttn(vtopo, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = sop_operator(sopT, ref, sysinf)

    opt = ttn_to_sop_options()
    opt.dense = True
    H_dense = combine(op_T, ttn_to_sop(V, opt))
    H_sparse = materialise_to_sparse(H_dense)

    # exact diagonalisation reference, via the product basis
    total = int(np.prod(dims))

    def decode(flat):
        occ = []
        rem = flat
        for d in reversed(dims):
            occ.append(rem % d)
            rem //= d
        return occ[::-1]

    basis = []
    for f in range(total):
        b = ttn(vtopo, dtype=complex)
        b.set_state(decode(f))
        basis.append(b)
    mel = matrix_element(basis[0], nbuffers=1)
    M = np.zeros((total, total), dtype=complex)
    for j in range(total):
        for i in range(total):
            M[i, j] = mel(H_sparse, basis[i], basis[j])
    E0 = float(np.linalg.eigvalsh(M)[0])

    small = "(1(2(3))(2(2(3))(2(3)))(2(2)))"
    cap = "(1(3(3))(6(3(3))(3(3)))(2(2)))"

    def run(H):
        A = ttn(small, cap, dtype=complex)
        A.set_seed(97)
        A.random()
        A.normalise()
        m = matrix_element(A, nbuffers=1)
        sweep = dmrg(A, H, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6)
        sweep.spawning_threshold = 1e-6
        sweep.minimum_unoccupied = 0
        for _ in range(20):
            sweep(A, H)
        return float(np.real(m(H, A))), _max_bond(A)

    E_dense, b_dense = run(H_dense)
    E_sparse, b_sparse = run(H_sparse)

    assert b_dense > 2 and b_dense == b_sparse
    assert abs(E_dense - E0) < 1e-8, f"dense-path DMRG energy {E_dense} != exact {E0}"
    assert abs(E_dense - E_sparse) < 1e-10


# ---------------------------------------------------------------------------
# Same checks, driven by TDVP instead of DMRG - a genuinely different sweep
# algorithm (real-time Krylov propagation with expansion decisions made
# per-step during dynamics, not a ground-state search) exercising the same
# dense/sparse cross-term code in two_site_energy_variations.hpp from a
# different call pattern.
# ---------------------------------------------------------------------------


def test_tdvp_subspace_expansion_on_purely_dense_operator():
    V = _make_dense_potential()
    H_dense = _dense_potential_operator(V)
    H_sparse = materialise_to_sparse(H_dense)

    A_dense, E_dense, b_dense = _run_adaptive_tdvp(H_dense)
    A_sparse, E_sparse, b_sparse = _run_adaptive_tdvp(H_sparse)

    assert b_dense > 2
    assert b_dense == b_sparse
    assert max(abs(a - b) for a, b in zip(E_dense, E_sparse)) < 1e-8, "energy trajectories diverge between dense and sparse-oracle TDVP runs"

    overlap = matrix_element(A_dense, nbuffers=1)(A_sparse, A_dense)
    assert abs(abs(overlap) - 1.0) < 1e-6, f"final states diverge: |<sparse|dense>|={abs(overlap)}"


def test_tdvp_subspace_expansion_on_combined_dense_and_sparse_operator():
    """The hybrid case, via TDVP: combine()'d dense potential + LOCAL sparse
    kinetic term (variance-blind at almost every bond, so - per the module
    docstring - expansion here is genuinely driven by the dense contributions,
    not masked by a fully connected sparse operand)."""
    V = _make_dense_potential()
    dims = list(V.mode_dimensions())

    ref = ttn(TOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _local_sparse_operator(dims, ref)

    H_dense = combine(op_T, _dense_potential_operator(V))
    H_sparse = materialise_to_sparse(H_dense)

    A_dense, E_dense, b_dense = _run_adaptive_tdvp(H_dense)
    A_sparse, E_sparse, b_sparse = _run_adaptive_tdvp(H_sparse)

    assert b_dense > 2
    assert b_dense == b_sparse
    assert max(abs(a - b) for a, b in zip(E_dense, E_sparse)) < 1e-8, "energy trajectories diverge between dense and sparse-oracle TDVP runs"

    overlap = matrix_element(A_dense, nbuffers=1)(A_sparse, A_dense)
    assert abs(abs(overlap) - 1.0) < 1e-6, f"final states diverge: |<sparse|dense>|={abs(overlap)}"
