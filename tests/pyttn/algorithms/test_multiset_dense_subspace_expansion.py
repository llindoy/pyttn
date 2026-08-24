import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import boson_mode, dmrg, matrix_element, ms_sop_operator, ms_ttn, multiset_SOP, sOP, system_modes, tdvp
from pyttn.ttnpp import ms_combine, ms_materialise_to_dense, ms_materialise_to_sparse, ms_ttn_matrix_complex, ms_ttn_to_sop
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# Multiset counterpart of tests/pyttn/algorithms/test_dense_subspace_expansion.py.
#
# A multiset_sop_operator is a matrix of independent single-set blocks, and a
# dense-mode ms_ttn_to_sop() promotion puts a dense section in EVERY block -
# including the cross-set (row != col) ones.  Those cross-set blocks are exactly
# what routes through the bra != ket overloads of mean_field_operator.hpp and
# sop_environment_traits.hpp, so these tests cover both the multiset dense
# consumers and (via the same functions) the bra != ket dense generalisation ALS
# depends on.
#
# Everything is oracle-compared against ms_materialise_to_sparse(), which goes
# entirely through the long-standing sparse path, and - for the promotion itself
# - against an independently built plain (dense=False) ms_ttn_to_sop().
#
# Negative-control framing, per the single-set module's docstring: the purely
# dense tests are non-vacuous because 100% of the two-site variance there comes
# from dense columns, so a dense variance that silently evaluated to zero would
# leave the bond dimension at its starting value.  The hybrid test uses a
# deliberately LOCAL sparse operand (one leaf, so variance-blind at almost every
# bond) so it cannot mask the dense contribution either.
#
# The sharpest check here is test_*_first_sweep_bond_profile_threshold_scan: it
# compares the FULL per-node/per-set bond profile after exactly ONE expansion
# sweep, over a geometric scan of spawning thresholds chosen so every profile is
# partially expanded (strictly between the starting and maximum bond dimension).
# Since the number of survivors at each bond is the count of variance singular
# values above the threshold, scanning the threshold is effectively comparing
# the two variance spectra, not just "did anything spawn".
#
# (That scan tolerates a handful of isolated near-threshold disagreements out of
# the 110 points it compares; see MAX_PROFILE_MISMATCHES for the measured
# rounding-noise floor that bound is derived from.)
#
# It is deliberately ONE sweep.  Multiset subspace expansion is genuinely
# chaotic across sweeps: perturbing the initial state of a purely SPARSE
# multiset run by 1e-13 already changes its bond profile from sweep 2 onwards,
# because a single differing spawn decision changes the random-orthogonal vector
# stream and therefore everything after it.  So a multi-sweep bond-profile
# comparison measures that amplification rather than the dense implementation,
# which is why the multi-sweep tests below compare converged ENERGIES (which are
# insensitive to the expansion path once the bonds are large enough) and only
# the single-sweep test compares profiles.

TOPO = "(1(4(4))(4(4(4))(4(4)))(4(4)))"
SMALL = "(1(2(4))(2(2(4))(2(4)))(2(4)))"
CAP = "(1(6(4))(6(6(4))(6(4)))(4(4)))"
NSET = 2


def _make_dense_potential_matrix(seed=4242):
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
    return V


def _dense_potential_operator(V):
    opt = ttn_to_sop_options()
    opt.dense = True
    return ms_ttn_to_sop(V, opt)


def _local_sparse_operator(dims, ref):
    """A deliberately LOCAL multiset sparse operand: every block acts on leaf 0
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


def test_ms_materialise_to_sparse_matches_plain_promotion():
    """A dense-mode promotion, materialised back to sparse, must reproduce the
    matrix elements of an independently built plain (sparse) promotion of the
    same potential matrix - the multiset oracle's own correctness check."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = ms_materialise_to_sparse(H_dense)
    H_plain = ms_ttn_to_sop(V)

    psi = _random_state(TOPO, 7)
    mel = matrix_element(psi, nbuffers=1)
    e_dense = mel(H_dense, psi)
    e_sparse = mel(H_sparse, psi)
    e_plain = mel(H_plain, psi)

    assert abs(e_dense - e_plain) < 1e-12, f"dense promotion {e_dense} != plain promotion {e_plain}"
    assert abs(e_sparse - e_plain) < 1e-12, f"materialised promotion {e_sparse} != plain promotion {e_plain}"


def test_ms_materialise_to_dense_round_trip():
    """The reverse direction: densifying a plain sparse multiset promotion and
    materialising it back must be an identity on the operator's action."""
    V = _make_dense_potential_matrix()
    H_plain = ms_ttn_to_sop(V)
    H_round = ms_materialise_to_sparse(ms_materialise_to_dense(H_plain))

    psi = _random_state(TOPO, 7)
    mel = matrix_element(psi, nbuffers=1)
    assert abs(mel(H_round, psi) - mel(H_plain, psi)) < 1e-12


def test_fixed_bond_multiset_dmrg_on_dense_operator():
    """Fixed-bond-dimension multiset DMRG, which drives the cross-set (row !=
    col) mean-field and site-action dense paths - the bra != ket overloads."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = ms_materialise_to_sparse(H_dense)

    e_dense, _ = _run_fixed(H_dense)
    e_sparse, _ = _run_fixed(H_sparse)
    assert abs(e_dense - e_sparse) < 1e-10, f"dense-path energy {e_dense} != sparse oracle {e_sparse}"


def test_multiset_subspace_expansion_on_purely_dense_operator():
    """100% of the two-site variance here comes from dense columns (both
    diagonal and cross-set blocks), so expansion happening at all is itself the
    evidence that the dense variance is nonzero."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = ms_materialise_to_sparse(H_dense)

    e_dense, b_dense = _run_adaptive(H_dense)
    e_sparse, b_sparse = _run_adaptive(H_sparse)

    # Both paths must have expanded non-vacuously, and must converge to the same
    # energy.  We deliberately do NOT compare the final bond dimensions: this is
    # a 20-sweep run, i.e. exactly the multi-sweep regime the module docstring
    # above describes as chaotic, where a single ULP-level difference in one
    # spawn decision changes the random-orthogonal vector stream and hence every
    # bond dimension thereafter.  (Empirically: switching this build's BLAS
    # vendor, which only perturbs results at the ULP level, moves b_dense to 6
    # while b_sparse stays 4, with the two energies still agreeing to 2e-15.)
    # The energy check below is the real correctness guarantee - it confirms the
    # dense path is expanding the SAME physics, not a silently wrong operator.
    assert b_dense > 2
    assert b_sparse > 2
    assert abs(e_dense - e_sparse) < 1e-10, f"dense-path energy {e_dense} != sparse oracle {e_sparse}"


def test_multiset_subspace_expansion_on_ms_combined_operator():
    """The hybrid case: an ms_combine()'d dense multiset potential + LOCAL
    sparse multiset kinetic operator, so every internal node's variance carries
    dense-dense, sparse-sparse and dense-sparse cross contributions, and the
    sparse operand is too local to mask the dense one."""
    V = _make_dense_potential_matrix()
    dims = list(V[0, 0].mode_dimensions())

    ref = _random_state(TOPO, 5)
    op_T = _local_sparse_operator(dims, ref)

    H_dense = ms_combine(op_T, _dense_potential_operator(V))
    H_sparse = ms_materialise_to_sparse(H_dense)

    e_dense, b_dense = _run_adaptive(H_dense)
    e_sparse, b_sparse = _run_adaptive(H_sparse)

    # Same reasoning as the purely dense test above: 20 sweeps is the chaotic
    # regime, so only non-vacuity and the converged energy are compared.  (This
    # one happens to still match exactly on the current build, but it does so by
    # luck of the draw, not because the bond dimension is a robust observable.)
    assert b_dense > 2
    assert b_sparse > 2
    assert abs(e_dense - e_sparse) < 1e-10, f"dense-path energy {e_dense} != sparse oracle {e_sparse}"


SCAN_TOPO = "(1(6(6))(6(6(6))(6(6)))(6(6)))"
SCAN_SMALL = "(1(2(6))(2(2(6))(2(6)))(2(6)))"
SCAN_CAP = "(1(6(6))(6(6(6))(6(6)))(6(6)))"


def _scan_potential_matrix(seed=4242):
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


# Tolerated number of (threshold, seed) points, out of the 110 scanned, at which
# the dense and sparse-oracle bond profiles may disagree.
#
# A spawn decision is the count of variance singular values above the threshold,
# so a singular value that lands within a few ULP of the threshold is a genuine
# coin flip, and the dense and sparse paths evaluate the same operator in a
# different contraction order (they agree to ~5e-16 on <H>, measured).  Losing
# such a flip does not stay local either: the flipped count changes how many
# random orthogonal vectors are drawn, so the rest of the sweep sees a different
# random stream - the same amplification the module docstring describes across
# sweeps, here occurring within one sweep.
#
# The rate was measured directly rather than guessed.  Running this scan with
# the sparse oracle against an ULP-perturbed copy of ITSELF (the same operator
# round-tripped through ms_materialise_to_dense/_to_sparse, <H> agreeing to
# 4e-16, so the dense consumer path is not involved at all) mismatches at 3 of
# the 110 points - i.e. 3/110 is this scan's intrinsic rounding-noise floor,
# independent of the dense implementation.  The dense-vs-sparse comparison sits
# at or below that floor (1 of 110 on the current build), and at that one point
# the ULP-perturbed sparse oracle reproduces the DENSE answer, not its own.
#
# The bound below is twice the measured noise floor.  It stays far from vacuous:
# a genuine error in the dense variance (a wrong sign, a missing factor, a
# dropped cross-set block) rescales or reshapes the whole variance spectrum and
# so moves survivor counts at most of the 110 scanned points - every one of
# which is verified below to be in the discriminating regime - not at six.
MAX_PROFILE_MISMATCHES = 6


def _threshold_scan(H_dense, H_sparse):
    thresholds = [1e-3 * 1.35**k for k in range(22)]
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
    _threshold_scan(H_dense, ms_materialise_to_sparse(H_dense))


@pytest.mark.slow
def test_multiset_ms_combined_first_sweep_bond_profile_threshold_scan():
    V = _scan_potential_matrix()
    dims = list(V[0, 0].mode_dimensions())

    ref = ms_ttn(NSET, SCAN_TOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _local_sparse_operator(dims, ref)

    H_dense = ms_combine(op_T, _dense_potential_operator(V))
    _threshold_scan(H_dense, ms_materialise_to_sparse(H_dense))


def test_multiset_tdvp_subspace_expansion_on_dense_operator():
    """Same machinery from a different sweep algorithm - real-time propagation
    with per-step expansion decisions rather than a ground-state search."""
    V = _make_dense_potential_matrix()
    H_dense = _dense_potential_operator(V)
    H_sparse = ms_materialise_to_sparse(H_dense)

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
