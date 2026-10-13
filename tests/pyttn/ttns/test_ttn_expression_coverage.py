import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import (
    SOP,
    boson_mode,
    ms_ttn,
    multiset_SOP,
    multiset_sop_operator,
    ntreeBuilder,
    sOP,
    sPOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)
from pyttn import ttnpp as tp

# Expanded regression coverage for the ttnAlgebra lazy-evaluation framework
# (ttn_scal_op_*/sop_ttn_contraction_*/ttnExpression_*/ms_sop_ttn_contraction_*), added after the
# `identity_added` bug (see project memory) went undetected by the existing suite: that bug only
# misbehaved when a real-term operator (Eshift == 0) and a pure-Eshift/no-real-term operator were
# merged together in the *same* ttnExpression/row - a combination no prior test happened to build.
#
# This file is organised in two parts:
#   1. Operator "shape" coverage - systematically constructs every combination of
#      {Eshift present/absent} x {identity present/absent among real terms} x {no real terms at
#      all}, individually and pairwise-summed (the axis that actually caused the bug), for both
#      plain sop_ttn_contraction and ms_sop_ttn_contraction (cross-set).
#   2. Operator "complexity" coverage - varies what the *content* of an operator looks like
#      (longer-range/3-site products, bosonic modes, many terms, complex coefficients, a non-MPS
#      balanced-tree topology), independently of the shape axis above.
#
# Ground truth throughout is SOP.todense()/ttn.todense() (or ms_ttn.todense()) - the same
# dense-reference convention already established in test_ttn_expression.py/test_todense.py.

N = 4
CHI = 4


def _mps(seed, topo=None, dtype=np.complex128):
    if topo is None:
        topo = ntreeBuilder.mps_tree([2] * N, CHI)
    A = ttn(topo, dtype=dtype)
    np.random.seed(seed)
    A.random()
    return A


def _sysinfo(n=N):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    return sysinf


def _fidelity(a, b):
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---------------------------------------------------------------------------------------------
# Part 1: operator "shape" coverage - the axis that caused the identity_added bug.
#
# Each builder below returns a SOP(N) with a specific combination of:
#   - real (non-identity) terms present or absent
#   - an explicit identity *term* present among the real terms or not (sPOP() is the empty
#     product, i.e. the identity operator with coefficient 1 - a genuine real term, distinct from
#     Eshift; see project_pyttn_scalar_coeff_addition memory)
#   - a nonzero Eshift (a bare scalar addition, e.g. `sop += 0.4`) or not
# ---------------------------------------------------------------------------------------------


def _shape_eshift_only(n=N, val=0.4):
    # zero real terms, nonzero Eshift - m_includes_constant=True, node_has_identity==False at
    # every node (no real terms to search) - the exact shape of ms_sop_ttn_contraction's own
    # cross-set scalar-coupling blocks that first exercised this bug.
    sop = SOP(n)
    sop += val
    return sop


def _shape_real_no_identity(n=N, coeff=1.0):
    # real terms present, Eshift == 0, no identity among the real terms - m_includes_constant=False.
    sop = SOP(n)
    sop += coeff * sOP("sx", 0)
    sop += coeff * sOP("sz", 1) * sOP("sz", 2 % n)
    return sop


def _shape_real_no_identity_plus_eshift(n=N, coeff=1.0, val=0.3):
    # real terms (no identity) + nonzero Eshift - m_includes_constant=True, identity_added=False -
    # ophrank grows by exactly one augmented slot. This is the "half" of the bug's actual failure
    # mode that involves real terms at all.
    sop = _shape_real_no_identity(n, coeff)
    sop += val
    return sop


def _shape_real_with_identity(n=N, coeff=1.0):
    # real terms including an explicit identity term (empty sPOP), Eshift == 0.
    sop = _shape_real_no_identity(n, coeff)
    sop += coeff * sPOP()
    return sop


def _shape_real_with_identity_plus_eshift(n=N, coeff=1.0, val=0.3):
    # real terms including identity + nonzero Eshift - m_includes_constant=True,
    # identity_added=True - ophrank unchanged (no augmentation needed, the other "half" of the
    # bug's failure mode).
    sop = _shape_real_with_identity(n, coeff)
    sop += val
    return sop


SHAPES = {
    "eshift_only": _shape_eshift_only,
    "real_no_identity": _shape_real_no_identity,
    "real_no_identity_plus_eshift": _shape_real_no_identity_plus_eshift,
    "real_with_identity": _shape_real_with_identity,
    "real_with_identity_plus_eshift": _shape_real_with_identity_plus_eshift,
}


@pytest.fixture(scope="module")
def shape_fixture():
    sysinf = _sysinfo()
    A = _mps(101)
    psiA = np.asarray(A.todense())
    return sysinf, A, psiA


@pytest.mark.parametrize("shape_name", list(SHAPES.keys()))
def test_single_shape_exact_matches_dense(shape_fixture, shape_name):
    sysinf, A, psiA = shape_fixture
    sop = SHAPES[shape_name](N)
    Hdense = np.array(sop.todense(sysinf))
    op = sop_operator(sop, A, sysinf)

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    C = expr.evaluate()

    assert np.max(np.abs(np.asarray(C.todense()) - Hdense @ psiA)) < 1e-8


@pytest.mark.parametrize("shape_name", list(SHAPES.keys()))
def test_single_shape_zipup_matches_exact(shape_fixture, shape_name):
    sysinf, A, psiA = shape_fixture
    sop = SHAPES[shape_name](N)
    op = sop_operator(sop, A, sysinf)

    expr_exact = tp.ttnExpression_complex()
    expr_exact += tp.sop_ttn_contraction_complex(op, A)
    C_exact = expr_exact.evaluate()

    expr_zip = tp.ttnExpression_complex()
    expr_zip += tp.sop_ttn_contraction_complex(op, A)
    expr_zip.mode = tp.eval_mode.zipup
    expr_zip.nbond = 1000
    C_zip = expr_zip.evaluate()

    assert np.max(np.abs(np.asarray(C_zip.todense()) - np.asarray(C_exact.todense()))) < 1e-8


# every unordered pair of shapes (including a shape paired with itself, on a different reference
# ttn) summed into one ttnExpression - this is the actual combination that broke: two terms with
# different m_includes_constant values merged together.
_SHAPE_NAMES = list(SHAPES.keys())
_SHAPE_PAIRS = [(a, b) for i, a in enumerate(_SHAPE_NAMES) for b in _SHAPE_NAMES[i:]]


@pytest.mark.parametrize("shape_a,shape_b", _SHAPE_PAIRS)
def test_shape_pair_sum_exact_matches_dense(shape_fixture, shape_a, shape_b):
    sysinf, A, psiA = shape_fixture
    B = _mps(202)
    psiB = np.asarray(B.todense())

    sopA = SHAPES[shape_a](N)
    sopB = SHAPES[shape_b](N)
    HdenseA = np.array(sopA.todense(sysinf))
    HdenseB = np.array(sopB.todense(sysinf))
    opA = sop_operator(sopA, A, sysinf)
    opB = sop_operator(sopB, B, sysinf)

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(opA, A)
    expr += tp.sop_ttn_contraction_complex(opB, B)
    C = expr.evaluate()

    expected = HdenseA @ psiA + HdenseB @ psiB
    assert np.max(np.abs(np.asarray(C.todense()) - expected)) < 1e-8


@pytest.mark.parametrize("shape_a,shape_b", _SHAPE_PAIRS)
def test_shape_pair_sum_zipup_matches_exact(shape_fixture, shape_a, shape_b):
    sysinf, A, psiA = shape_fixture
    B = _mps(202)

    sopA = SHAPES[shape_a](N)
    sopB = SHAPES[shape_b](N)
    opA = sop_operator(sopA, A, sysinf)
    opB = sop_operator(sopB, B, sysinf)

    expr_exact = tp.ttnExpression_complex()
    expr_exact += tp.sop_ttn_contraction_complex(opA, A)
    expr_exact += tp.sop_ttn_contraction_complex(opB, B)
    C_exact = expr_exact.evaluate()

    expr_zip = tp.ttnExpression_complex()
    expr_zip += tp.sop_ttn_contraction_complex(opA, A)
    expr_zip += tp.sop_ttn_contraction_complex(opB, B)
    expr_zip.mode = tp.eval_mode.zipup
    expr_zip.nbond = 1000
    C_zip = expr_zip.evaluate()

    assert np.max(np.abs(np.asarray(C_zip.todense()) - np.asarray(C_exact.todense()))) < 1e-8


# a small subset run through eval_mode.als too (ALS is slower, so not the full pair matrix) -
# checks the ALS path merges differently-shaped terms correctly as well. This surfaced a genuine,
# distinct bug (now fixed) in kronecker_product_operator_helper.hpp's bra!=ket kron_prod overloads
# (used by ALS's single_particle_operator_engine/mean_field_operator_engine): they read spinds[0]
# unconditionally at the top of a loop bounded by A.nmodes(), rather than spinds.size() - but a
# term that is non-identity *overall* can still touch zero modes at one particular branch (all its
# real action lives elsewhere in the tree), leaving spinds genuinely empty there. See
# project_pyttn_als_gpu_and_multiset_slice_eval memory for the full derivation.
@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ("eshift_only", "real_no_identity"),
        ("real_no_identity_plus_eshift", "real_with_identity"),
        ("real_with_identity_plus_eshift", "eshift_only"),
    ],
)
def test_shape_pair_sum_als_reaches_high_fidelity(shape_fixture, shape_a, shape_b):
    sysinf, A, psiA = shape_fixture
    B = _mps(202)

    sopA = SHAPES[shape_a](N)
    sopB = SHAPES[shape_b](N)
    opA = sop_operator(sopA, A, sysinf)
    opB = sop_operator(sopB, B, sysinf)

    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(opA, A)
    target += tp.sop_ttn_contraction_complex(opB, B)
    target_exact = target.evaluate()
    psi_target = np.asarray(target_exact.todense())

    trial = ttn(target_exact)
    np.random.seed(303)
    trial.random()

    target.mode = tp.eval_mode.als
    target.nsweeps = 10
    target.evaluate(trial)

    fid = _fidelity(np.asarray(trial.todense()), psi_target)
    assert fid > 1.0 - 1e-6


# ---------------------------------------------------------------------------------------------
# Part 1b: the same shape axis, but for ms_sop_ttn_contraction (cross-set) - varying the
# *diagonal* block's shape while keeping the cross-set coupling as a proven scalar (Eshift-only)
# block, since that combination (one row's real-term diagonal block merged with its own
# Eshift-only cross-set block) is precisely what surfaced the bug in the first place.
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape_name", list(SHAPES.keys()))
def test_ms_sop_ttn_contraction_diagonal_shape_exact(shape_name):
    sysinf = _sysinfo()
    h = 0.6
    sop = SHAPES[shape_name](N)
    Hdense = np.array(sop.todense(sysinf))

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += sop
    Hms[1, 1] += sop
    Hms[0, 1] += -h
    Hms[1, 0] += -h

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    Ams = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(11)
    Ams.random()

    msop = multiset_sop_operator(Hms, Ams, sysinf)
    contraction = tp.msttnExpression_complex()
    contraction += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)
    Cres = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Cres)

    dense_in = np.asarray(Ams.todense())
    dense_out = np.asarray(Cres.todense())
    psi0, psi1 = dense_in[0], dense_in[1]
    expected0 = Hdense @ psi0 + (-h) * psi1
    expected1 = Hdense @ psi1 + (-h) * psi0

    assert np.max(np.abs(dense_out[0] - expected0)) < 1e-8
    assert np.max(np.abs(dense_out[1] - expected1)) < 1e-8


@pytest.mark.parametrize("shape_name", list(SHAPES.keys()))
def test_ms_sop_ttn_contraction_diagonal_shape_zipup_matches_exact(shape_name):
    sysinf = _sysinfo()
    h = 0.6
    sop = SHAPES[shape_name](N)

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += sop
    Hms[1, 1] += sop
    Hms[0, 1] += -h
    Hms[1, 0] += -h

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    Ams = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(11)
    Ams.random()

    msop = multiset_sop_operator(Hms, Ams, sysinf)
    contraction = tp.msttnExpression_complex()
    contraction += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)

    Cexact = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Cexact)

    contraction.mode = tp.eval_mode.zipup
    contraction.nbond = 1000
    Czip = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Czip)

    assert np.max(np.abs(np.asarray(Czip.todense()) - np.asarray(Cexact.todense()))) < 1e-8


def test_ms_sop_ttn_contraction_cbc_respects_nbond_and_reaches_reasonable_fidelity():
    # eval_mode.cbc on ms_ttn, via a single-term msttnExpression (mirroring the old standalone,
    # single-term-only ms_sop_ttn_contraction class this test originally exercised) - a genuinely
    # restrictive nbond, unlike test_ms_sop_ttn_contraction_diagonal_shape_zipup_matches_exact's own
    # nbond=1000 (lossless) check above, which would not have caught the real bug this regression
    # test was added for: nbond/tol previously never forwarded for eval_mode.cbc at all (only
    # eval_mode.zipup), silently ignoring both regardless of what the caller asked for - invisible
    # unless truncation is actually restrictive.
    sysinf = _sysinfo()
    h = 0.6
    sop = SHAPES["real_no_identity"](N)

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += sop
    Hms[1, 1] += sop
    Hms[0, 1] += -h
    Hms[1, 0] += -h

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    Ams = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(23)
    Ams.random()

    msop = multiset_sop_operator(Hms, Ams, sysinf)
    contraction = tp.msttnExpression_complex()
    contraction += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)

    Cexact = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Cexact)
    dense_exact = np.asarray(Cexact.todense())

    small_chi = 2
    contraction.mode = tp.eval_mode.cbc
    contraction.nbond = small_chi
    Ccbc = ms_ttn(2, topo, dtype=np.complex128)
    contraction.evaluate(Ccbc)

    assert Ccbc.maximum_bond_dimension() <= small_chi

    dense_cbc = np.asarray(Ccbc.todense())
    for row in range(2):
        fid = abs(np.vdot(dense_cbc[row], dense_exact[row])) / (
            np.linalg.norm(dense_cbc[row]) * np.linalg.norm(dense_exact[row])
        )
        assert fid > 0.5


def test_msttnExpression_cbc_respects_nbond_and_reaches_reasonable_fidelity():
    # same check as above, via the multi-term msttnExpression API - confirms the already-correct
    # nbond/tol plumbing there (it already handled eval_mode.cbc alongside eval_mode.zipup) under
    # genuine restriction too, not just the nbond=1000 lossless smoke test used elsewhere.
    sysinf = _sysinfo()
    h = 0.6
    sop = SHAPES["real_no_identity"](N)

    Hms = multiset_SOP(2, N)
    Hms[0, 0] += sop
    Hms[1, 1] += sop
    Hms[0, 1] += -h
    Hms[1, 0] += -h

    topo = ntreeBuilder.mps_tree([2] * N, CHI)
    Ams = ms_ttn(2, topo, dtype=np.complex128)
    np.random.seed(24)
    Ams.random()

    msop = multiset_sop_operator(Hms, Ams, sysinf)

    Cexact = ms_ttn(2, topo, dtype=np.complex128)
    _exact_ref = tp.msttnExpression_complex()
    _exact_ref += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)
    _exact_ref.evaluate(Cexact)
    dense_exact = np.asarray(Cexact.todense())

    small_chi = 2
    expr = tp.msttnExpression_complex()
    expr += tp.ms_sop_ttn_contraction_term_complex(msop, Ams)
    expr.mode = tp.eval_mode.cbc
    expr.nbond = small_chi

    Ccbc = expr.evaluate()
    assert Ccbc.maximum_bond_dimension() <= small_chi

    dense_cbc = np.asarray(Ccbc.todense())
    for row in range(2):
        fid = abs(np.vdot(dense_cbc[row], dense_exact[row])) / (
            np.linalg.norm(dense_cbc[row]) * np.linalg.norm(dense_exact[row])
        )
        assert fid > 0.5


# ---------------------------------------------------------------------------------------------
# Part 2: operator "complexity" coverage - independent of the shape axis, varying what the
# operator's *content* looks like: longer-range (3-site) products, many terms, bosonic (d>2)
# local dimension, complex coefficients, and a non-MPS (balanced binary tree) topology.
# ---------------------------------------------------------------------------------------------


def _complexity_long_range(n=6):
    # a 3-site product spanning non-adjacent sites, mixed with ordinary nearest-neighbour terms.
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    sop = SOP(n)
    sop += 0.5 * sOP("sz", 0) * sOP("sx", n // 2) * sOP("sz", n - 1)
    for i in range(n - 1):
        sop += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, sop


def _complexity_many_terms(n=5, nterms=15):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    rng = np.random.default_rng(7)
    sop = SOP(n)
    ops = ["sx", "sy", "sz"]
    for _ in range(nterms):
        i, j = rng.choice(n, size=2, replace=False)
        oi, oj = rng.choice(ops, size=2)
        c = float(rng.uniform(-1, 1))
        sop += c * sOP(str(oi), int(i)) * sOP(str(oj), int(j))
    return sysinf, sop


def _complexity_bosonic(n=3, d=4):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(d)
    sop = SOP(n)
    for i in range(n):
        sop += 0.8 * sOP("n", i)
    for i in range(n - 1):
        sop += 0.3 * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))
    return sysinf, sop


def _complexity_complex_coeffs(n=4):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    sop = SOP(n)
    sop += (0.3 + 0.7j) * sOP("sx", 0)
    for i in range(n - 1):
        sop += (0.5 - 0.2j) * sOP("sz", i) * sOP("sz", i + 1)
    sop += 0.15j
    return sysinf, sop


COMPLEXITY_CASES = {
    "long_range": lambda: _complexity_long_range(),
    "many_terms": lambda: _complexity_many_terms(),
    "bosonic": lambda: _complexity_bosonic(),
    "complex_coeffs": lambda: _complexity_complex_coeffs(),
}


@pytest.mark.parametrize("case_name", list(COMPLEXITY_CASES.keys()))
def test_complexity_case_exact_matches_dense(case_name):
    sysinf, sop = COMPLEXITY_CASES[case_name]()
    dims = sysinf.mode_dimensions()
    topo = ntreeBuilder.mps_tree(dims, CHI)
    A = ttn(topo, dtype=np.complex128)
    np.random.seed(55)
    A.random()
    psiA = np.asarray(A.todense())

    Hdense = np.array(sop.todense(sysinf))
    op = sop_operator(sop, A, sysinf)

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    C = expr.evaluate()

    assert np.max(np.abs(np.asarray(C.todense()) - Hdense @ psiA)) < 1e-6


@pytest.mark.parametrize("case_name", list(COMPLEXITY_CASES.keys()))
def test_complexity_case_zipup_matches_exact(case_name):
    sysinf, sop = COMPLEXITY_CASES[case_name]()
    dims = sysinf.mode_dimensions()
    topo = ntreeBuilder.mps_tree(dims, CHI)
    A = ttn(topo, dtype=np.complex128)
    np.random.seed(55)
    A.random()

    op = sop_operator(sop, A, sysinf)

    expr_exact = tp.ttnExpression_complex()
    expr_exact += tp.sop_ttn_contraction_complex(op, A)
    C_exact = expr_exact.evaluate()

    expr_zip = tp.ttnExpression_complex()
    expr_zip += tp.sop_ttn_contraction_complex(op, A)
    expr_zip.mode = tp.eval_mode.zipup
    expr_zip.nbond = 1000
    C_zip = expr_zip.evaluate()

    assert np.max(np.abs(np.asarray(C_zip.todense()) - np.asarray(C_exact.todense()))) < 1e-6


def test_complexity_deeper_topology_matches_dense():
    # a non-MPS (balanced binary tree) topology, mixed real-term + Eshift shape.
    n = 4
    sysinf = _sysinfo(n)
    dims = [2] * n
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, CHI)
    A = ttn(topo, dtype=np.complex128)
    np.random.seed(66)
    A.random()
    psiA = np.asarray(A.todense())

    sop = _shape_real_no_identity_plus_eshift(n)
    Hdense = np.array(sop.todense(sysinf))
    op = sop_operator(sop, A, sysinf)

    expr = tp.ttnExpression_complex()
    expr += tp.sop_ttn_contraction_complex(op, A)
    C = expr.evaluate()

    assert np.max(np.abs(np.asarray(C.todense()) - Hdense @ psiA)) < 1e-8
