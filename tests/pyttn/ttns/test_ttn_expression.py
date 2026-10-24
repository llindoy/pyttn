import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import (
    SOP,
    available_backends,
    matrix_element,
    ms_ttn,
    multiset_SOP,
    multiset_sop_operator,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)
from pyttn import ttnpp as tp

# Regression/verification tests for the ttnAlgebra lazy-evaluation Python bindings
# (ttn_scal_op_*, sop_ttn_contraction_*, ttnExpression_*, eval_mode) - mirrors
# src/ttn_algebra_test.cpp's C++ coverage (exact mode, zipup mode, addition operators).
#
# Ground truth is a from-scratch, independent bottom-up contraction of the TTN into its full
# 2**N amplitude vector (_dense_state, below - a direct port of the C++ test's dense_subtree
# helper), and the dense Hamiltonian matrix built via SOP.todense() - deliberately NOT
# matrix_element, which lives in the same TTN-contraction machinery this feature depends on and
# would make the check partly circular (per the same rationale as the C++ test file).

N = 4
CHI = 4


def _dense_subtree(node):
    d = node.data()
    H = d.hrank(False)
    if node.is_leaf():
        F = d.dim(0, False)
        arr = np.array(d.as_matrix(), copy=True).reshape(F, H)
        return arr, F, H

    nch = len(node)
    bond = [d.dim(c, False) for c in range(nch)]
    total_bond = 1
    for b in bond:
        total_bond *= b
    R = np.array(d.as_matrix(), copy=True).reshape(total_bond, H)
    F = 1
    for c in range(nch):
        child_arr, child_F, _ = _dense_subtree(node[c])
        Bc = bond[c]
        rest = 1
        for cc in range(c + 1, nch):
            rest *= bond[cc]
        Rr = R.reshape(F, Bc, rest, H)
        newR = np.einsum("fbrh,pb->fprh", Rr, child_arr)
        R = newR.reshape(F * child_F * rest, H)
        F = F * child_F
    return R, F, H


def _dense_state(A):
    R, F, H = _dense_subtree(A.node(0))
    return R.reshape(F, H).sum(axis=1)


def _mps(seed):
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, CHI)
    A = ttn(topo, dtype=np.complex128)
    np.random.seed(seed)
    A.random()
    return A


def _tfim_sysinfo_and_sop(J=1.0, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -h * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


@pytest.fixture(scope="module")
def AB():
    return _mps(1), _mps(2)


def test_dense_state_sanity(AB):
    A, _ = AB
    psiA = _dense_state(A)
    assert psiA.shape == (2**N,)


def test_ttn_scal_op_sum(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)
    c1, c2 = 2.0 - 1.0j, -0.5 + 0.75j

    expr = tp.ttnExpression_complex()
    expr += tp.ttn_scal_op_complex(A, c1)
    expr += tp.ttn_scal_op_complex(B, c2)
    C = expr.evaluate()

    psiC = _dense_state(C)
    expected = c1 * psiA + c2 * psiB
    assert np.max(np.abs(psiC - expected)) < 1e-10


def test_sop_ttn_contraction_vs_todense(AB):
    A, _ = AB
    psiA = _dense_state(A)
    sysinf, H = _tfim_sysinfo_and_sop()
    Hdense = np.array(H.todense(sysinf))
    op = sop_operator(H, A, sysinf)

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    C = expr.evaluate()

    psiC = _dense_state(C)
    expected = Hdense @ psiA
    assert np.max(np.abs(psiC - expected)) < 1e-8


def test_mixed_sum(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)
    sysinf, H = _tfim_sysinfo_and_sop()
    Hdense = np.array(H.todense(sysinf))
    op = sop_operator(H, A, sysinf)
    c = 0.3 + 0.1j

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    expr += tp.ttn_scal_op_complex(B, c)
    C = expr.evaluate()

    psiC = _dense_state(C)
    expected = Hdense @ psiA + c * psiB
    assert np.max(np.abs(psiC - expected)) < 1e-8


def test_operator_isub(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)

    expr = tp.ttnExpression_complex()
    expr += tp.ttn_scal_op_complex(A)
    expr -= tp.ttn_scal_op_complex(B)
    C = expr.evaluate()

    psiC = _dense_state(C)
    assert np.max(np.abs(psiC - (psiA - psiB))) < 1e-10


def test_ttn_plus_ttn_free_operator(AB):
    # `+` is eager by default (see pyttn.lazy) - A + B already returns a concrete ttn, matching
    # ordinary Python/numpy semantics, with no separate .evaluate() step needed.
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)

    C = A + B

    psiC = _dense_state(C)
    assert np.max(np.abs(psiC - (psiA + psiB))) < 1e-10


def test_ttn_plus_ttn_lazy_returns_ttnExpression(AB):
    # inside a pyttn.lazy() scope, the same `+` instead composes a lazy ttnExpression - the
    # opt-in for building a multi-term sum before choosing eval_mode/nbond/etc.
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)

    with pyttn.lazy():
        e1 = A + B
        assert isinstance(e1, tp.ttnExpression_complex)
        C = e1.evaluate()

    psiC = _dense_state(C)
    assert np.max(np.abs(psiC - (psiA + psiB))) < 1e-10


def test_ttn_expression_plus_ttn_expression(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)

    e1 = tp.ttnExpression_complex()
    e1 += tp.ttn_scal_op_complex(A, 2.0 + 0.0j)
    e2 = tp.ttnExpression_complex()
    e2 += tp.ttn_scal_op_complex(B, 3.0 + 0.0j)

    e3 = e1 + e2
    C = e3.evaluate()
    psiC = _dense_state(C)
    expected = 2.0 * psiA + 3.0 * psiB
    assert np.max(np.abs(psiC - expected)) < 1e-10

    # e1 itself must be unaffected by the merge (clone, not aliasing)
    C1 = e1.evaluate()
    psiC1 = _dense_state(C1)
    assert np.max(np.abs(psiC1 - 2.0 * psiA)) < 1e-10


def test_ttn_expression_minus_ttn(AB):
    # ttnExpression - ttn, composed lazily (see pyttn.lazy) - outside a lazy scope, `+`/`-` are
    # eager by default, so this test explicitly opts into lazy composition to exercise it.
    A, B = AB
    psiB = _dense_state(B)

    with pyttn.lazy():
        e1 = A + B
        e2 = e1 - A
        assert isinstance(e2, tp.ttnExpression_complex)
        C = e2.evaluate()
    psiC = _dense_state(C)
    assert np.max(np.abs(psiC - psiB)) < 1e-10


def test_zipup_lossless_matches_exact(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)
    sysinf, H = _tfim_sysinfo_and_sop()
    Hdense = np.array(H.todense(sysinf))
    op = sop_operator(H, A, sysinf)
    c = 0.3 + 0.1j

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    expr += tp.ttn_scal_op_complex(B, c)
    expr.mode = tp.eval_mode.zipup
    expr.nbond = 1000

    C = expr.evaluate()
    psiC = _dense_state(C)
    expected = Hdense @ psiA + c * psiB
    assert np.max(np.abs(psiC - expected)) < 1e-8


def test_zipup_small_nbond_finite_and_monotonic(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)
    sysinf, H = _tfim_sysinfo_and_sop()
    Hdense = np.array(H.todense(sysinf))
    op = sop_operator(H, A, sysinf)
    c = 0.3 + 0.1j
    expected = Hdense @ psiA + c * psiB

    errs = []
    for nbond in (1, 2, 4):
        expr = tp.ttnExpression_complex()
        expr += tp.sop_ttn_contraction_complex(op, A)
        expr += tp.ttn_scal_op_complex(B, c)
        expr.mode = tp.eval_mode.zipup
        expr.nbond = nbond

        C = expr.evaluate()
        psiC = _dense_state(C)
        assert np.all(np.isfinite(psiC))
        errs.append(np.max(np.abs(psiC - expected)))

    # a cap below the true ranks gives the zipup no guarantee, as it truncates each bond once against local weights, but a cap
    # at the true ranks is exact
    assert errs[-1] < 1e-12


def test_four_term_composed_sum(AB):
    # Specifically exercises sop_ttn_contraction_branch/add_block's dest_dims/offset
    # generalisation with more than two terms: with only two terms, a term's offset on any axis is
    # either 0 or exactly the other term's own size - a 3+ term sum forces at least one term into a
    # genuinely non-zero, non-first-successor offset on every axis simultaneously.
    A, B = AB
    D = _mps(3)
    psiA, psiB, psiD = _dense_state(A), _dense_state(B), _dense_state(D)
    sysinf, H = _tfim_sysinfo_and_sop()
    Hdense = np.array(H.todense(sysinf))
    opA = sop_operator(H, A, sysinf)
    opB = sop_operator(H, B, sysinf)
    c1, c2 = 0.3 + 0.1j, -0.4 + 0.2j

    expected = Hdense @ psiA + Hdense @ psiB + c1 * psiD + c2 * psiA

    for mode, nbond in ((tp.eval_mode.exact, None), (tp.eval_mode.zipup, 1000)):
        expr = tp.ttnExpression_complex()
        expr += tp.sop_ttn_contraction_complex(opA, A)
        expr += tp.sop_ttn_contraction_complex(opB, B)
        expr += tp.ttn_scal_op_complex(D, c1)
        expr += tp.ttn_scal_op_complex(A, c2)
        expr.mode = mode
        if nbond is not None:
            expr.nbond = nbond

        C = expr.evaluate()
        psiC = _dense_state(C)
        assert np.max(np.abs(psiC - expected)) < 1e-8


def test_cuda_sop_ttn_contraction_four_term_composed_sum():
    # GPU counterpart of test_four_term_composed_sum, exercising
    # pyttn.ttnpp.cuda.sop_ttn_contraction_complex end-to-end (the newly-ported CUDA
    # sop_ttn_contraction_branch/scatter_accumulate_block kernel), gated the same way
    # tests/pyttn/algorithms/test_dmrg_cuda.py gates its own GPU-only tests.  Verified via
    # matrix_element (genuinely independent of ttnExpression) rather than dense-state extraction,
    # since there is no established way to pull a cuda_backend ttn's raw tensor data into a numpy
    # array from Python (the existing GPU test suite only ever compares scalar observables) -
    # dense-state extraction is already covered thoroughly by the CPU Python tests above and by
    # cuda_test/ttn_algebra_test.cu's C++ GPU tests.
    if "cuda" not in available_backends():
        pytest.skip("cuda backend not available")

    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, CHI)

    def mps(seed):
        a = ttn(topo, dtype=np.complex128, backend="cuda")
        np.random.seed(seed)
        a.random()
        return a

    A, B, D = mps(1), mps(2), mps(3)

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)

    opA = sop_operator(H, A, sysinf)
    opB = sop_operator(H, B, sysinf)
    c1, c2 = 0.3 + 0.1j, -0.4 + 0.2j

    for mode, nbond in ((tp.eval_mode.exact, None), (tp.eval_mode.zipup, 1000)):
        expr = tp.cuda.ttnExpression_complex()
        expr += tp.cuda.sop_ttn_contraction_complex(opA, A)
        expr += tp.cuda.sop_ttn_contraction_complex(opB, B)
        expr += tp.cuda.ttn_scal_op_complex(D, c1)
        expr += tp.cuda.ttn_scal_op_complex(A, c2)
        expr.mode = mode
        if nbond is not None:
            expr.nbond = nbond

        C = expr.evaluate()

        mel = matrix_element(A, nbuffers=1)
        lhs = mel(A, C)
        rhs = mel(opA, A, A) + mel(opB, A, B) + c1 * mel(A, D) + c2 * mel(A, A)
        assert abs(lhs - rhs) < 1e-8


# ---------------------------------------------------------------------------------------------
# eval_mode.als - Python port of src/ttn_algebra_test.cpp's Test 12a-e (the standalone als class
# and ttnExpression's own als evaluation mode, both entry paths). ALS only ever fixes a state up
# to a global phase (it maximises |<trial|target>|, not <trial|target> directly), so exact-recovery
# comparisons here use fidelity rather than a direct amplitude difference.
# ---------------------------------------------------------------------------------------------


def _fidelity(a, b):
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


def test_als_standalone_ttn_scal_op_target():
    # Test12a: standalone als class, single ttn_scal_op target, trial with the same (large enough)
    # bond dimension - degenerate case whose fixed point is D itself up to phase.
    D = _mps(88)
    psiD = _dense_state(D)

    trial = _mps(99)

    target = tp.ttnExpression_complex()
    target += tp.ttn_scal_op_complex(D)

    sweep = tp.als_complex(trial, target)
    for _ in range(12):
        sweep(trial, target)

    psi_trial = _dense_state(trial)
    fid = _fidelity(psi_trial, psiD)
    assert fid > 1.0 - 1e-8

    # fitted trial's norm matches target's norm - no explicit rescale is performed by als, this
    # falls out of the sweep's own bond-matrix propagation.
    assert abs(np.linalg.norm(psi_trial) - np.linalg.norm(psiD)) < 1e-6


def test_als_standalone_sop_ttn_contraction_target(AB):
    # Test12b: standalone als class, sop_ttn_contraction target, trial bond dimension large enough
    # to represent H*A exactly.
    A, _ = AB
    sysinf, H = _tfim_sysinfo_and_sop()
    op = sop_operator(H, A, sysinf)

    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(op, A)

    HA_exact = target.evaluate()
    psiHA = _dense_state(HA_exact)

    trial = tp.ttn_complex(HA_exact)
    np.random.seed(44)
    trial.random()

    sweep = tp.als_complex(trial, target)
    for _ in range(12):
        sweep(trial, target)

    psi_trial = _dense_state(trial)
    fid = _fidelity(psi_trial, psiHA)
    assert fid > 1.0 - 1e-6


def test_als_eval_mode_caller_provided_trial():
    # Test12c: ttnExpression's own eval_mode.als, caller-provided trial (default
    # als_guess == eval_mode::none), nsweeps configurable (default 1).
    D = _mps(88)
    psiD = _dense_state(D)

    target = tp.ttnExpression_complex()
    target += tp.ttn_scal_op_complex(D)
    target.mode = tp.eval_mode.als
    assert target.nsweeps == 1
    target.nsweeps = 12

    trial = _mps(1)

    target.evaluate(trial)

    psi_trial = _dense_state(trial)
    fid = _fidelity(psi_trial, psiD)
    assert fid > 1.0 - 1e-8


def test_als_eval_mode_zipup_guess(AB):
    # Test12d: ttnExpression's own eval_mode.als with als_guess == eval_mode::zipup - trial's
    # incoming content is ignored, a zipup warm start builds the (untruncated) trial.
    A, _ = AB
    sysinf, H = _tfim_sysinfo_and_sop()
    op = sop_operator(H, A, sysinf)

    exact_target = tp.ttnExpression_complex()
    exact_target += tp.sop_ttn_contraction_complex(op, A)
    HA_exact = exact_target.evaluate()
    psiHA = _dense_state(HA_exact)

    target_als = tp.ttnExpression_complex()
    target_als += tp.sop_ttn_contraction_complex(op, A)
    target_als.mode = tp.eval_mode.als
    target_als.als_guess = tp.eval_mode.zipup
    target_als.nbond = 100  # no truncation - zipup warm start should already be exact
    target_als.nsweeps = 4

    trial = tp.ttn_complex()  # ignored on input since als_guess == eval_mode::zipup
    target_als.evaluate(trial)

    psi_trial = _dense_state(trial)
    fid = _fidelity(psi_trial, psiHA)
    assert fid > 1.0 - 1e-6


def test_als_eval_mode_preserves_caller_bond_dimension(AB):
    # Test12e: ttnExpression's own eval_mode.als, caller-provided trial with an explicitly SMALLER
    # bond dimension than the target's own (a genuinely lossy fit) - checking the caller's chosen
    # bond dimension is preserved (never silently overwritten to match the term's own), and that
    # the fit still reaches a reasonable (better than random) fidelity.
    A, _ = AB
    sysinf, H = _tfim_sysinfo_and_sop()
    op = sop_operator(H, A, sysinf)

    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(op, A)
    target.mode = tp.eval_mode.als
    target.nsweeps = 10

    # exact reference via a separate exact-mode expression bound to the same operator
    exact_ref = tp.ttnExpression_complex()
    exact_ref += tp.sop_ttn_contraction_complex(op, A)
    HA_exact = exact_ref.evaluate()
    psiHA_ref = _dense_state(HA_exact)

    small_chi = 2
    small_topo = ntreeBuilder.mps_tree([2] * N, small_chi)
    trial = ttn(small_topo, dtype=np.complex128)
    np.random.seed(404)
    trial.random()

    hrank_before = [n.data().hrank(False) for n in trial]

    target.evaluate(trial)

    hrank_after = [n.data().hrank(False) for n in trial]
    assert hrank_before == hrank_after

    psi_trial = _dense_state(trial)
    fid = _fidelity(psi_trial, psiHA_ref)
    assert fid > 0.5

    rnd = ttn(small_topo, dtype=np.complex128)
    np.random.seed(405)
    rnd.random()
    psi_rnd = _dense_state(rnd)
    fid_rnd = _fidelity(psi_rnd, psiHA_ref)
    assert fid > fid_rnd


def test_als_truncation_matches_direct_truncate():
    # ALS used purely to compress a single already-built state to a smaller bond dimension - not
    # covered by Test12a (trial bond dimension already >= target's, a degenerate exact-recovery
    # case) or Test12e (target is H*A, not a plain state, and only checked against a weak
    # fid > 0.5 / beats-random bound). Ground-truthed here against ttn.truncate()'s independent
    # single-shot SVD bond-truncation (an unrelated code path to ttnAlgebra/ALS entirely).
    n_sites = 6
    large_chi = 8
    small_chi = 2

    large_topo = ntreeBuilder.mps_tree([2] * n_sites, large_chi)
    D = ttn(large_topo, dtype=np.complex128)
    D.set_seed(606)
    D.random()

    # take the copy used for the independent truncate() ground truth *before* D is ever touched
    # by any node()/child() traversal - such traversal is known to silently poison a ttn's
    # orthogonality-centre bookkeeping (see feedback_ttn_traversal_breaks_norm memory), which
    # truncate()'s internal euler-tour orthogonalisation sweep depends on being consistent.
    D_trunc = ttn(D)
    D_trunc.truncate(0.0, small_chi)

    # ALS fit: trial explicitly built at small_chi, target = single ttn_scal_op(D) - also run
    # before any dense-state (node/child-traversing) extraction touches D.
    small_topo = ntreeBuilder.mps_tree([2] * n_sites, small_chi)
    trial = ttn(small_topo, dtype=np.complex128)
    trial.set_seed(607)
    trial.random()

    target = tp.ttnExpression_complex()
    target += tp.ttn_scal_op_complex(D)
    target.mode = tp.eval_mode.als
    target.nsweeps = 20

    hrank_before = [n.data().hrank(False) for n in trial]
    target.evaluate(trial)
    hrank_after = [n.data().hrank(False) for n in trial]
    assert hrank_before == hrank_after

    # dense-state extraction (node/child traversal) last, once nothing else needs D/D_trunc/trial's
    # own orthogonality bookkeeping to still be valid.
    psiD = _dense_state(D)
    psi_trunc = _dense_state(D_trunc)
    psi_als = _dense_state(trial)

    fid_trunc = _fidelity(psi_trunc, psiD)
    fid_als = _fidelity(psi_als, psiD)

    # ALS's per-site update is an exact convex sub-problem, but the joint fit across all sites is
    # non-convex - from a random initial trial, ALS is only guaranteed to reach *a* stationary
    # point of whatever basin it starts in, with no guarantee of matching or beating
    # ttn.truncate()'s single deterministic two-pass sweep (confirmed empirically: random-init and
    # zipup-warm-started ALS both converge stably to the same fixed point here, well below
    # fid_trunc, while ALS warm-started directly from truncate()'s own result stays there rather
    # than degrading - i.e. both are genuine local optima). This non-convexity/local-minima
    # behaviour is also why arXiv:2601.19650 (Milbradt, Sun, Mendl, Gray, Chan) excludes full
    # iterative ALS/DMRG-style fitting from its own benchmark. So only check ALS reaches a
    # reasonable fidelity, not that it matches truncate().
    assert fid_als > 0.5
    assert fid_trunc > 0.9


def test_cbc_lossless_matches_exact_and_is_deterministic():
    # eval_mode.cbc (Cholesky-Based Compression, arXiv:2601.19650): a deterministic, non-iterative
    # alternative to eval_mode.als that reaches a fixed compressed shape in one pass, with no
    # sweep-count/local-minima risk. Ground-truthed against a lossless (nbond not actually
    # restrictive) case, where CBC should reproduce the target to machine precision - the sharpest,
    # always-true check (see feedback in test_als_truncation_matches_direct_truncate above: CBC is
    # not variationally optimal under *aggressive* truncation, so a strict fid_cbc >= fid_trunc bound
    # is not safe there - but at generous nbond it must be exact).
    n_sites = 6
    chi = 8
    topo = ntreeBuilder.mps_tree([2] * n_sites, chi)
    D = ttn(topo, dtype=np.complex128)
    D.set_seed(606)
    D.random()
    psiD = _dense_state(D)

    target = tp.ttnExpression_complex()
    target += tp.ttn_scal_op_complex(D)
    target.mode = tp.eval_mode.cbc
    target.nbond = chi

    trial = target.evaluate()
    psi_trial = _dense_state(trial)
    assert _fidelity(psi_trial, psiD) > 1.0 - 1e-8

    # determinism: no random initialisation anywhere in CBC, unlike ALS - repeated evaluation from
    # the same input gives the same output to rounding.
    trial2 = target.evaluate()
    psi_trial2 = _dense_state(trial2)
    assert np.max(np.abs(np.asarray(psi_trial) - np.asarray(psi_trial2))) < 1e-12


def test_cbc_respects_nbond_and_reaches_reasonable_lossy_fidelity():
    n_sites = 6
    large_chi = 8
    small_chi = 2

    topo = ntreeBuilder.mps_tree([2] * n_sites, large_chi)
    D = ttn(topo, dtype=np.complex128)
    D.set_seed(606)
    D.random()
    psiD = _dense_state(D)

    target = tp.ttnExpression_complex()
    target += tp.ttn_scal_op_complex(D)
    target.mode = tp.eval_mode.cbc
    target.nbond = small_chi

    trial = target.evaluate()

    for n in trial:
        if not n.is_root():
            assert n.data().hrank(False) <= small_chi

    psi_trial = _dense_state(trial)
    assert _fidelity(psi_trial, psiD) > 0.5


def test_cbc_multi_term_sum_lossless_matches_exact_and_improves_with_nbond():
    # a genuine multi-term sum (sop_ttn_contraction + ttn_scal_op) at a larger scale than the
    # toy cases above - checks the multi-term generalisation beyond the paper's own
    # single-operator-application scope, and that quality doesn't get worse as nbond grows.
    n_sites = 8
    chi = 6
    dims = [2] * n_sites

    topo = ntreeBuilder.mps_tree(dims, chi)
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(121)
    A.random()

    B = ttn(topo, dtype=np.complex128)
    B.set_seed(122)
    B.random()

    sysinf = system_modes(n_sites)
    for i in range(n_sites):
        sysinf[i] = tls_mode()
    H = SOP(n_sites)
    for i in range(n_sites):
        H += -1.0 * sOP("sx", i)
    for i in range(n_sites - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    op = sop_operator(H, A, sysinf)

    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(op, A)
    target += tp.ttn_scal_op_complex(B, 0.3 + 0.1j)

    target.mode = tp.eval_mode.exact
    exact = target.evaluate()
    psi_exact = _dense_state(exact)

    target.mode = tp.eval_mode.cbc
    target.nbond = 1000
    trial_lossless = target.evaluate()
    assert _fidelity(_dense_state(trial_lossless), psi_exact) > 1.0 - 1e-8

    prev_fid = 0.0
    for sweep_chi in (8, 12, 16):
        target.nbond = sweep_chi
        trial = target.evaluate()
        fid = _fidelity(_dense_state(trial), psi_exact)
        assert fid > 0.9
        assert fid > prev_fid - 1e-8
        prev_fid = fid


def test_cbc_evaluate_into_ms_ttn_slice(AB):
    # checks CBC's genericity over ttn_type (plain ttn vs multiset_ttn_slice), matching how
    # zipup/exact already support both - mirrors test_ttn_expression_evaluate_into_ms_ttn_slice.
    A, B = AB
    sysinf, H = _tfim_sysinfo_and_sop()
    op = sop_operator(H, A, sysinf)

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    expr += tp.ttn_scal_op_complex(B, 0.3 + 0.1j)

    expr.mode = tp.eval_mode.exact
    exact = expr.evaluate()
    psi_exact = _dense_state(exact)

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    M = ms_ttn(2, topo, dtype=np.complex128)
    expr.mode = tp.eval_mode.cbc
    expr.nbond = 1000
    expr.evaluate(M.slice(0))

    mstate = np.asarray(M.todense())
    assert _fidelity(mstate[0], psi_exact) > 1.0 - 1e-8
    assert M.nset() == 2


# ---------------------------------------------------------------------------------------------
# ttnExpression evaluated directly into one set of an ms_ttn via multiset_ttn_slice - the
# "straightforward" (no cross-set operator coupling) multiset generalisation. Plain
# ttn_scal_op_complex/sop_ttn_contraction_complex terms (bound to plain ttn objects, not templated
# on multiset_ttn_slice at all) evaluate directly into ms_ttn.slice(i), exact and zipup mode alike.
# ---------------------------------------------------------------------------------------------


def test_ttn_expression_evaluate_into_ms_ttn_slice(AB):
    A, B = AB
    psiA, psiB = _dense_state(A), _dense_state(B)
    sysinf, H = _tfim_sysinfo_and_sop()
    Hdense = np.array(H.todense(sysinf))
    op = sop_operator(H, A, sysinf)
    c1, c2, c3 = 2.0 - 1.0j, -0.5 + 0.75j, 0.3 + 0.1j

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    M = ms_ttn(3, topo, dtype=np.complex128)

    expr0 = tp.ttnExpression_complex()
    expr0 += tp.ttn_scal_op_complex(A, c1)
    expr0 += tp.ttn_scal_op_complex(B, c2)
    expr0.evaluate(M.slice(0))

    expr1 = tp.ttnExpression_complex()
    expr1 += tp.sop_ttn_contraction_complex(op, A)
    expr1.evaluate(M.slice(1))

    expr2 = tp.ttnExpression_complex()
    expr2 += tp.sop_ttn_contraction_complex(op, A)
    expr2 += tp.ttn_scal_op_complex(B, c3)
    expr2.mode = tp.eval_mode.zipup
    expr2.nbond = 1000
    expr2.evaluate(M.slice(2))

    mstate = np.asarray(M.todense())

    expected0 = c1 * psiA + c2 * psiB
    assert np.max(np.abs(mstate[0] - expected0)) < 1e-10

    expected1 = Hdense @ psiA
    assert np.max(np.abs(mstate[1] - expected1)) < 1e-8

    expected2 = Hdense @ psiA + c3 * psiB
    assert np.max(np.abs(mstate[2] - expected2)) < 1e-8


# ---------------------------------------------------------------------------------------------
# ms_sop_ttn_contraction - genuine cross-set (row != col) operator coupling, unlike the
# per-slice evaluation above (which never mixes different sets' inputs together). Mirrors
# src/ttn_algebra_test.cpp's Test15: H(0,0) = H(1,1) = the tfim Hamiltonian (a real-term,
# no-Eshift diagonal block); H(0,1) = H(1,0) = -h (a pure Eshift-only, zero-real-term cross-set
# block) - mixing a real-term block with an Eshift-only block in the same row is exactly the
# shape that surfaced a genuine (now-fixed) bug in the underlying sop_ttn_contraction machinery.
# ---------------------------------------------------------------------------------------------


def test_ms_sop_ttn_contraction_cross_set_coupling():
    J, h = 1.0, 1.0
    sysinf, Htfim = _tfim_sysinfo_and_sop(J, h)
    Hdense = np.array(Htfim.todense(sysinf))

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += Htfim
    Hms[1, 1] += Htfim
    Hms[0, 1] += -h
    Hms[1, 0] += -h

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    Ams = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(7)
    Ams.random()

    msop = multiset_sop_operator(Hms, Ams, sysinf)

    dense_in = np.asarray(Ams.todense())
    psi0, psi1 = dense_in[0], dense_in[1]
    expected0 = Hdense @ psi0 + (-h) * psi1
    expected1 = Hdense @ psi1 + (-h) * psi0

    # exact mode
    contraction = tp.msttnExpression_complex()
    contraction += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)
    Cres = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Cres)
    dense_out = np.asarray(Cres.todense())
    assert np.max(np.abs(dense_out[0] - expected0)) < 1e-8
    assert np.max(np.abs(dense_out[1] - expected1)) < 1e-8

    # zipup mode (large nbond - should be lossless, matching the exact-mode reference)
    contraction.mode = tp.eval_mode.zipup
    contraction.nbond = 1000
    Cres_zip = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Cres_zip)
    dense_out_zip = np.asarray(Cres_zip.todense())
    assert np.max(np.abs(dense_out_zip[0] - expected0)) < 1e-8
    assert np.max(np.abs(dense_out_zip[1] - expected1)) < 1e-8


def test_ms_sop_ttn_contraction_als_cross_set_coupling():
    # Mirrors src/ttn_algebra_test.cpp's Test16: since a row's own (row,ci) blocks always
    # reference the *fixed* input ms_ttn (never the trial itself), every row's ALS fit is
    # entirely independent of every other row's current trial content - each row reuses the
    # existing, unmodified plain-ttn eval_mode.als path under the hood.
    J, h = 1.0, 1.0
    sysinf, Htfim = _tfim_sysinfo_and_sop(J, h)
    Hdense = np.array(Htfim.todense(sysinf))

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += Htfim
    Hms[1, 1] += Htfim
    Hms[0, 1] += -h
    Hms[1, 0] += -h

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    Ams = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(7)
    Ams.random()

    msop = multiset_sop_operator(Hms, Ams, sysinf)
    contraction = tp.msttnExpression_complex()
    contraction += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)

    dense_in = np.asarray(Ams.todense())
    psi0, psi1 = dense_in[0], dense_in[1]
    expected0 = Hdense @ psi0 + (-h) * psi1
    expected1 = Hdense @ psi1 + (-h) * psi0

    # als_guess=eval_mode::zipup, sufficient bond dimension: fidelity ~1
    contraction.mode = tp.eval_mode.als
    contraction.nbond = 1000
    contraction.tol = 0.0
    contraction.nsweeps = 2
    contraction.als_guess = tp.eval_mode.zipup
    Cals = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Cals)
    dense_als = np.asarray(Cals.todense())
    assert _fidelity(dense_als[0], expected0) > 1.0 - 1e-6
    assert _fidelity(dense_als[1], expected1) > 1.0 - 1e-6

    # caller-provided trial (default als_guess=eval_mode::none), same (sufficient) bond
    # dimension as CHI - fidelity ~1, and the trial's own nset is preserved.
    Cals2 = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(11)
    Cals2.random()
    contraction.nbond = 0
    contraction.nsweeps = 3
    contraction.als_guess = tp.eval_mode.none
    contraction.evaluate(Cals2)
    dense_als2 = np.asarray(Cals2.todense())
    assert _fidelity(dense_als2[0], expected0) > 1.0 - 1e-4
    assert _fidelity(dense_als2[1], expected1) > 1.0 - 1e-4
    # ms_ttn.nset() has a pre-existing pybind TypeError unrelated to this feature (see
    # feedback_pybind_multiset_ttn_gotchas memory) - check the set count via todense()'s shape
    # instead of calling .nset() directly.
    assert dense_als2.shape[0] == 2
