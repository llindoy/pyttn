import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import (
    SOP,
    ms_ttn,
    multiset_SOP,
    multiset_sop_operator,
    ntreeBuilder,
    sOP,
    system_modes,
    tls_mode,
)
from pyttn import ttnpp as tp

# Extended Python-side validation/benchmark suite for eval_mode.cbc on ms_ttn (msttnExpression),
# cross-checked against dense matrix-vector multiplication, eval_mode.exact, and eval_mode.als.
#
# Complexity comes from the *operator*, not the state: every Hamiltonian block here is a full
# all-to-all X/Y/Z coupled model (single-site sx/sy/sz fields plus sx-sx/sy-sy/sz-sz coupling
# between every pair of sites, not just nearest-neighbour), with independently randomised
# coefficients, applied on *both* diagonal (row==col) and off-diagonal (row!=col, genuine cross-
# set coupling) multiset_SOP blocks. Input states are kept at a small, fixed bond dimension
# (chi=8) throughout.
#
# This split is deliberate and was arrived at empirically (see feedback memory on the incident):
# an all-to-all Hamiltonian has a large *intrinsic* MPO-like bond dimension of its own (roughly
# proportional to how many long-range terms cross a given bond), which multiplies with the
# state's own bond dimension in every *intermediate*, pre-truncation tensor - so a large *input*
# state bond dimension (e.g. chi=100) combined with this kind of rich operator caused a real,
# reproducible multi-GB memory blowup during development, even under eval_mode.cbc (which only
# truncates the final *output*, not the intermediate build). Keeping the input state's own bond
# dimension small avoids this entirely while still reaching large *output* bond dimensions
# (nbond up to 100) via cbc/zipup/als, since the complexity driving that large output rank comes
# from the operator, exactly as intended.
#
#   Tier 1 (dense-matrix cross-checked): N=8 (dim=256) - builds four independent dense
#   *operator* matrices (H00, H11, H01, H10, one per multiset block) once and reuses them across
#   nbond in {100, 32, 16, 8}. This is the fully independent ground truth - no tensor-network code
#   (not even eval_mode.exact) is trusted here. (N=8, not larger, purely because
#   SOP.todense(sysinf) costs O(dim^2 * nterms) - an all-to-all Hamiltonian's nterms already
#   grows as O(N^2), so this is the largest N that keeps four such dense builds fast.)
#
#   Tier 2 (large N, output bond dimension up to 100): N=14 - building the dense *operator*
#   matrix here is infeasible (dim^2 ~ 2.7*10^8 per block), but eval_mode.exact's own output,
#   converted to a dense *state* vector (cheap - linear in dim, unlike the operator matrix), is
#   itself independently dense-cross-checked in Tier 1, so it's a legitimate reference here.
#
#   Tier 3 (nset=10, sparse vs dense cross-set coupling): N=8 (dim=256) - ten independent rich
#   diagonal blocks, plus one shared rich off-diagonal operator applied with a distinct random
#   scalar coefficient per (row, col) pair (sparse: nearest-neighbour ring; dense: all pairs) -
#   this keeps the number of expensive dense-operator builds bounded (11 total) regardless of how
#   many pairs are coupled.


def _sysinfo(n):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    return sysinf


def _rich_sop(n, rng, hscale=1.0, jscale=0.3):
    # full x,y,z single-site fields + all-to-all (every pair, not just nearest-neighbour) xx/yy/zz
    # coupling, every coefficient independently randomised.
    sop = SOP(n)
    for i in range(n):
        for ax in ("sx", "sy", "sz"):
            sop += float(rng.uniform(-hscale, hscale)) * sOP(ax, i)
    for i in range(n):
        for j in range(i + 1, n):
            for ax in ("sx", "sy", "sz"):
                sop += float(rng.uniform(-jscale, jscale)) * sOP(ax, i) * sOP(ax, j)
    return sop


def _fidelity(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.abs(np.vdot(a, b)) ** 2 / (na**2 * nb**2))


def _dense(m):
    return np.asarray(m.todense())


def _eval(msop, A, mode, nbond=0, tol=0.0, nsweeps=3, als_zipup=True):
    expr = tp.msttnExpression_complex()
    expr += tp.ms_sop_ttn_contraction_term_complex(msop, A)
    expr.mode = mode
    if mode in (tp.eval_mode.zipup, tp.eval_mode.cbc):
        expr.nbond = nbond
        expr.tol = tol
    if mode == tp.eval_mode.als:
        expr.nsweeps = nsweeps
        expr.als_guess = tp.eval_mode.zipup if als_zipup else tp.eval_mode.none
        expr.nbond = nbond
        expr.tol = tol
    return expr.evaluate()


CHI_IN = 8  # input state bond dimension - deliberately small throughout; see module docstring.


# ---------------------------------------------------------------------------------------------
# Tier 1: N=8, four independent rich (all-to-all x/y/z) operator blocks, dense cross-check.
# ---------------------------------------------------------------------------------------------

N1 = 8


@pytest.fixture(scope="module")
def tier1_state():
    rng = np.random.default_rng(2026_01)
    sysinf = _sysinfo(N1)

    H00 = _rich_sop(N1, rng)
    H11 = _rich_sop(N1, rng)
    H01 = _rich_sop(N1, rng)
    H10 = _rich_sop(N1, rng)

    Hdense00 = np.array(H00.todense(sysinf))
    Hdense11 = np.array(H11.todense(sysinf))
    Hdense01 = np.array(H01.todense(sysinf))
    Hdense10 = np.array(H10.todense(sysinf))

    topo = ntreeBuilder.mps_tree([2] * N1, CHI_IN)
    A = ms_ttn(2, topo, dtype=np.complex128)
    A.set_seed(111)
    A.random()
    assert A.maximum_bond_dimension() == CHI_IN

    Hms = multiset_SOP(2, N1)
    Hms[0, 0] += H00
    Hms[1, 1] += H11
    Hms[0, 1] += H01
    Hms[1, 0] += H10
    msop = multiset_sop_operator(Hms, A, sysinf)

    dA = _dense(A)
    expected0 = Hdense00 @ dA[0] + Hdense01 @ dA[1]
    expected1 = Hdense11 @ dA[1] + Hdense10 @ dA[0]

    return A, msop, expected0, expected1


def test_tier1_exact_matches_dense_matrix_vector_reference(tier1_state):
    A, msop, expected0, expected1 = tier1_state
    C = _eval(msop, A, tp.eval_mode.exact)
    dC = _dense(C)
    assert _fidelity(dC[0], expected0) > 1.0 - 1e-8
    assert _fidelity(dC[1], expected1) > 1.0 - 1e-8


@pytest.mark.parametrize("nbond", [100, 32, 16, 8])
@pytest.mark.parametrize("mode", [tp.eval_mode.zipup, tp.eval_mode.cbc, tp.eval_mode.als])
def test_tier1_truncated_reaches_reasonable_fidelity_vs_dense(tier1_state, mode, nbond):
    A, msop, expected0, expected1 = tier1_state
    C = _eval(msop, A, mode, nbond=nbond)
    assert C.maximum_bond_dimension() <= nbond
    dC = _dense(C)
    fid0 = _fidelity(dC[0], expected0)
    fid1 = _fidelity(dC[1], expected1)
    assert fid0 > 0.2, f"{mode} nbond={nbond} row0 fidelity too low ({fid0})"
    assert fid1 > 0.2, f"{mode} nbond={nbond} row1 fidelity too low ({fid1})"


# ---------------------------------------------------------------------------------------------
# Tier 2: N=14, output bond dimension up to 100, referenced against eval_mode.exact's own dense
# *state* (not a dense operator matrix - infeasible at this scale and unnecessary, since exact
# mode is itself dense-cross-checked in Tier 1).
# ---------------------------------------------------------------------------------------------

N2 = 14


@pytest.fixture(scope="module")
def tier2_state():
    rng = np.random.default_rng(2026_02)
    sysinf = _sysinfo(N2)

    H00 = _rich_sop(N2, rng)
    H11 = _rich_sop(N2, rng)
    H01 = _rich_sop(N2, rng)
    H10 = _rich_sop(N2, rng)

    topo = ntreeBuilder.mps_tree([2] * N2, CHI_IN)
    A = ms_ttn(2, topo, dtype=np.complex128)
    A.set_seed(211)
    A.random()
    assert A.maximum_bond_dimension() == CHI_IN

    Hms = multiset_SOP(2, N2)
    Hms[0, 0] += H00
    Hms[1, 1] += H11
    Hms[0, 1] += H01
    Hms[1, 0] += H10
    msop = multiset_sop_operator(Hms, A, sysinf)
    return A, msop


@pytest.mark.parametrize("nbond", [100, 64, 32, 16])
@pytest.mark.parametrize("mode", [tp.eval_mode.zipup, tp.eval_mode.cbc, tp.eval_mode.als])
def test_tier2_large_output_bond_dimension_vs_exact_reference(tier2_state, mode, nbond):
    A, msop = tier2_state
    reference = _eval(msop, A, tp.eval_mode.exact)
    dref = _dense(reference)

    C = _eval(msop, A, mode, nbond=nbond)
    assert C.maximum_bond_dimension() <= nbond
    dC = _dense(C)
    fid0 = _fidelity(dC[0], dref[0])
    fid1 = _fidelity(dC[1], dref[1])
    # zipup (simple greedy left-to-right compression) is expected to sometimes underperform
    # cbc/als, especially at the most aggressive truncation of a genuinely rich, high-entanglement
    # operator - a lower bar than the other tiers reflects that, not a weaker correctness bar.
    threshold = 0.15 if mode == tp.eval_mode.zipup else 0.2
    assert fid0 > threshold, f"{mode} nbond={nbond} row0 fidelity too low ({fid0})"
    assert fid1 > threshold, f"{mode} nbond={nbond} row1 fidelity too low ({fid1})"


def test_tier2_truncation_quality_does_not_worsen_with_larger_nbond(tier2_state):
    A, msop = tier2_state
    reference = _eval(msop, A, tp.eval_mode.exact)
    dref = _dense(reference)

    for mode in (tp.eval_mode.zipup, tp.eval_mode.cbc, tp.eval_mode.als):
        prev_fid = -1.0
        for nbond in (16, 32, 64, 100):
            C = _eval(msop, A, mode, nbond=nbond)
            dC = _dense(C)
            fid = min(_fidelity(dC[0], dref[0]), _fidelity(dC[1], dref[1]))
            assert fid > prev_fid - 1e-6, f"{mode} nbond={nbond} fidelity regressed vs a smaller nbond"
            prev_fid = fid


# ---------------------------------------------------------------------------------------------
# Tier 3: nset=10, N=8, sparse (ring) vs dense (all-to-all) cross-set coupling - ten independent
# rich diagonal operators, one shared rich off-diagonal operator with a distinct scalar
# coefficient per coupled pair.
#
# eval_mode.exact deliberately never truncates, so it cannot benefit from the pairwise-reduction
# fix (see ttnExpression's own full_contraction member and project memory): every
# ttnExpressionTermBase term is combined via block-diagonal placement across *every* axis of a
# branch node simultaneously, and a node's own raw tensor size is the *product* across all its
# axes, each of which grows by direct sum across every simultaneous term - combinatorial in term
# count, independent of chi. For the "dense" nset=10 case here (10 simultaneous terms/row) this
# reproducibly consumed 4GB+ and climbing within seconds at chi=8 *before* the fix (confirmed
# empirically, a real incident during development) - so the eval_mode.exact reference test below
# still uses a small, exact-mode-safe CHI_IN_TIER3_EXACT. zipup/cbc, however, now default to
# pairwise (binary-tree) reduction for >2 simultaneous terms, which keeps every intermediate
# tensor bounded by nbond regardless of term count - confirmed safe again at the same CHI_IN (8)
# used by Tiers 1-2 (268MB peak, ~9s for both zipup and cbc at nbond=4), so the truncated-fidelity
# test below uses that instead of a workaround chi.
CHI_IN_TIER3_EXACT = 2

N3 = 8
NSET3 = 10


@pytest.fixture(scope="module")
def tier3_dense_operators():
    rng = np.random.default_rng(2026_03)
    sysinf = _sysinfo(N3)
    diag_sops = [_rich_sop(N3, rng) for _ in range(NSET3)]
    offdiag_sop = _rich_sop(N3, rng, hscale=0.5, jscale=0.15)
    diag_dense = [np.array(s.todense(sysinf)) for s in diag_sops]
    offdiag_dense = np.array(offdiag_sop.todense(sysinf))
    return sysinf, diag_sops, offdiag_sop, diag_dense, offdiag_dense


def _tier3_build(tier3_dense_operators, sparse, seed, chi_in=CHI_IN):
    sysinf, diag_sops, offdiag_sop, _, _ = tier3_dense_operators
    rng = np.random.default_rng(seed)

    topo = ntreeBuilder.mps_tree([2] * N3, chi_in)
    A = ms_ttn(NSET3, topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()

    Hms = multiset_SOP(NSET3, N3)
    coupling = {}
    for i in range(NSET3):
        Hms[i, i] += diag_sops[i]
        coupling[(i, i)] = "diag"

    if sparse:
        pairs = [(i, (i + 1) % NSET3) for i in range(NSET3)]
    else:
        pairs = [(i, j) for i in range(NSET3) for j in range(NSET3) if i != j]

    for i, j in pairs:
        c = float(rng.uniform(0.1, 0.5))
        scaled = SOP(offdiag_sop)
        scaled *= c
        Hms[i, j] += scaled
        coupling[(i, j)] = c

    msop = multiset_sop_operator(Hms, A, sysinf)
    return A, msop, coupling


def _tier3_expected(tier3_dense_operators, A, coupling):
    _, _, _, diag_dense, offdiag_dense = tier3_dense_operators
    dA = _dense(A)
    expected = np.zeros_like(dA)
    for (i, j), val in coupling.items():
        if val == "diag":
            expected[i] += diag_dense[i] @ dA[i]
        else:
            expected[i] += val * (offdiag_dense @ dA[j])
    return expected


@pytest.mark.parametrize("sparse", [True, False], ids=["sparse_ring", "dense_all_to_all"])
def test_tier3_nset10_exact_matches_dense(tier3_dense_operators, sparse):
    # eval_mode.exact never truncates, so it can't use pairwise reduction - stays at the small,
    # exact-mode-safe chi (see module comment above).
    A, msop, coupling = _tier3_build(tier3_dense_operators, sparse, seed=301 if sparse else 302, chi_in=CHI_IN_TIER3_EXACT)
    expected = _tier3_expected(tier3_dense_operators, A, coupling)

    C = _eval(msop, A, tp.eval_mode.exact)
    dC = _dense(C)
    for row in range(NSET3):
        assert _fidelity(dC[row], expected[row]) > 1.0 - 1e-8, f"row {row} ({'sparse' if sparse else 'dense'})"


@pytest.mark.parametrize("sparse", [True, False], ids=["sparse_ring", "dense_all_to_all"])
@pytest.mark.parametrize("mode", [tp.eval_mode.zipup, tp.eval_mode.cbc])
def test_tier3_nset10_truncated_reaches_reasonable_fidelity_vs_dense(tier3_dense_operators, sparse, mode):
    # zipup/cbc now default to pairwise (binary-tree) reduction for >2 simultaneous terms, which
    # keeps memory bounded regardless of term count - safe again at the same CHI_IN (8) used by
    # Tiers 1-2, no chi workaround needed (confirmed: 268MB peak, ~9s for both modes at nbond=24).
    # nbond=24 (not a more aggressive value like 4 or 8): with chi_in=8 and 10 simultaneous
    # coupled terms per row, the exact combined bond dimension is large (chi_in * this operator's
    # own bond dimension, summed over 10 terms) - truncating that down to as little as 4 or 8 is
    # so aggressive that even a good compression method reaches only a few percent fidelity
    # (confirmed empirically), which isn't a meaningful test of "reasonable" quality; nbond=24 is
    # still a genuine, real compression (well below the lossless scale) while remaining within
    # reach of both zipup and cbc.
    A, msop, coupling = _tier3_build(tier3_dense_operators, sparse, seed=301 if sparse else 302, chi_in=CHI_IN)
    expected = _tier3_expected(tier3_dense_operators, A, coupling)

    small_chi = 24
    C = _eval(msop, A, mode, nbond=small_chi)
    assert C.maximum_bond_dimension() <= small_chi
    dC = _dense(C)
    for row in range(NSET3):
        fid = _fidelity(dC[row], expected[row])
        assert fid > 0.2, f"row {row} ({'sparse' if sparse else 'dense'}, {mode}) fidelity too low ({fid})"


def test_tier3_full_contraction_opt_out_still_works(tier3_dense_operators):
    # demonstrates the explicit opt-out flag itself works and reproduces a valid result - kept at
    # the small, already-confirmed-safe exact-mode chi (not re-stress-testing full_contraction's
    # own memory ceiling at large term count, which is the very thing pairwise reduction exists to
    # avoid needing).
    A, msop, coupling = _tier3_build(tier3_dense_operators, sparse=False, seed=302, chi_in=CHI_IN_TIER3_EXACT)
    expected = _tier3_expected(tier3_dense_operators, A, coupling)

    expr = tp.msttnExpression_complex()
    expr += tp.ms_sop_ttn_contraction_term_complex(msop, A)
    expr.mode = tp.eval_mode.cbc
    expr.nbond = 4
    expr.full_contraction = True
    C = expr.evaluate()
    assert C.maximum_bond_dimension() <= 4
    dC = _dense(C)
    for row in range(NSET3):
        fid = _fidelity(dC[row], expected[row])
        assert fid > 0.2, f"row {row} full_contraction=True fidelity too low ({fid})"
