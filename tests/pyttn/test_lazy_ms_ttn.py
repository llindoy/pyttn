import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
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

# Regression tests for pyttn.lazy's ms_ttn support (see pyttn/lazy.py): +, -, *, @ on a whole
# ms_ttn are eager by default, mirroring plain ttn (test_lazy.py) - but built entirely from
# scratch in Python, since ms_ttn has no pre-existing C++-bound whole-object algebra at all to
# wrap (unlike plain ttn's own __add__/__sub__).

N = 4
CHI = 4
NSET = 2


def _sysinfo(n=N):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    return sysinf


@pytest.fixture(scope="module")
def topo():
    return ntreeBuilder.mps_tree([2] * N, CHI)


@pytest.fixture(scope="module")
def AB(topo):
    A = ms_ttn(NSET, topo, dtype=np.complex128)
    A.set_seed(21)
    A.random()
    B = ms_ttn(NSET, topo, dtype=np.complex128)
    B.set_seed(22)
    B.random()
    return A, B


@pytest.fixture(scope="module")
def tfim_msop(topo, AB):
    A, _ = AB
    sysinf = _sysinfo()
    h = 0.6
    sop = SOP(N)
    for i in range(N):
        sop += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        sop += -1.0 * sOP("sz", i) * sOP("sz", i + 1)

    Hms = multiset_SOP(NSET, N)
    Hms[0, 0] += sop
    Hms[1, 1] += sop
    Hms[0, 1] += -h
    Hms[1, 0] += -h
    return multiset_sop_operator(Hms, A, sysinf)


def _dense(m):
    return np.asarray(m.todense())


def test_default_add_sub_are_eager(AB):
    A, B = AB
    C = A + B
    assert isinstance(C, type(A))
    D = C - B
    assert isinstance(D, type(A))
    dA, dB = _dense(A), _dense(B)
    assert np.max(np.abs(_dense(C) - (dA + dB))) < 1e-10
    assert np.max(np.abs(_dense(D) - dA)) < 1e-9


def test_default_mul_is_eager_and_correct(AB):
    A, _ = AB
    c = 2.0 - 1.0j
    C1 = c * A
    C2 = A * c
    assert isinstance(C1, type(A))
    assert isinstance(C2, type(A))
    dA = _dense(A)
    assert np.max(np.abs(_dense(C1) - c * dA)) < 1e-10
    assert np.max(np.abs(_dense(C2) - c * dA)) < 1e-10


def test_default_matmul_is_eager_and_correct(AB, tfim_msop):
    A, _ = AB
    C1 = tfim_msop @ A
    C2 = A @ tfim_msop
    assert isinstance(C1, type(A))
    assert isinstance(C2, type(A))
    manual = tp.ms_sop_ttn_contraction_complex(tfim_msop, A)
    expected = type(A)(A)
    manual.evaluate(expected)
    assert np.max(np.abs(_dense(C1) - _dense(expected))) < 1e-10
    assert np.max(np.abs(_dense(C2) - _dense(expected))) < 1e-10


def test_lazy_context_manager_returns_msttnExpression(AB, tfim_msop):
    A, B = AB
    with pyttn.lazy():
        e = tfim_msop @ A + 2.0 * B
        assert isinstance(e, tp.msttnExpression_complex)
        e.mode = tp.eval_mode.exact
        result = e.evaluate()

    manual = tp.msttnExpression_complex()
    manual += tp.ms_sop_ttn_contraction_term_complex(tfim_msop, A)
    manual += tp.ms_ttn_scal_op_complex(B, 2.0)
    expected = manual.evaluate()
    assert np.max(np.abs(_dense(result) - _dense(expected))) < 1e-10


def test_lazy_decorator_auto_evaluates_with_configured_settings(AB, tfim_msop):
    # msttnExpression's no-arg evaluate() (mirroring plain ttnExpression's own) auto-constructs
    # a correctly-shaped output ms_ttn from the expression's own first term, so the decorator's
    # auto-evaluate convenience works uniformly for both ttn and ms_ttn.
    A, B = AB

    @pyttn.lazy(mode=tp.eval_mode.exact)
    def compute(op_, A_, B_, c):
        return op_ @ A_ + c * B_

    result = compute(tfim_msop, A, B, 2.0)
    assert isinstance(result, type(A))

    manual = tp.msttnExpression_complex()
    manual += tp.ms_sop_ttn_contraction_term_complex(tfim_msop, A)
    manual += tp.ms_ttn_scal_op_complex(B, 2.0)
    expected = manual.evaluate()
    assert np.max(np.abs(_dense(result) - _dense(expected))) < 1e-10


def test_lazy_decorator_applies_nbond_for_lossy_compression(AB, tfim_msop):
    A, B = AB

    @pyttn.lazy(mode=tp.eval_mode.zipup, nbond=2)
    def compute(op_, A_, B_, c):
        return op_ @ A_ + c * B_

    result = compute(tfim_msop, A, B, 2.0)
    assert isinstance(result, type(A))
    assert result.maximum_bond_dimension() <= 2


def test_matmul_outside_lazy_scope_is_eager(AB, tfim_msop):
    # ms_ttn has no separate C++-bound __imatmul__ (unlike plain ttn, which does and keeps `@=`
    # eager unconditionally even inside a lazy scope) - `@=` here falls back to Python's own
    # __matmul__ protocol, so it is eager only when no lazy scope is active. This mirrors plain
    # ttn's own `+=`/`-=`, which have no separate C++ binding either and are lazy-scope-aware for
    # the same reason.
    A, _ = AB
    A_copy = type(A)(A)
    A_copy @= tfim_msop
    assert isinstance(A_copy, type(A))

    manual = tp.ms_sop_ttn_contraction_complex(tfim_msop, A)
    expected = type(A)(A)
    manual.evaluate(expected)
    assert np.max(np.abs(_dense(A_copy) - _dense(expected))) < 1e-10


def test_msttnExpression_no_arg_evaluate_infers_shape(AB, tfim_msop):
    A, B = AB
    expr = tp.msttnExpression_complex()
    expr += tp.ms_sop_ttn_contraction_term_complex(tfim_msop, A)
    expr += tp.ms_ttn_scal_op_complex(B, 0.5)

    result = expr.evaluate()
    assert isinstance(result, type(A))
    assert result.nset() == A.nset()

    expected = type(A)(A)
    expr.evaluate(expected)
    assert np.max(np.abs(_dense(result) - _dense(expected))) < 1e-10


def test_lazy_scope_does_not_leak_across_calls(AB):
    A, B = AB
    with pyttn.lazy():
        pass
    C = A + B
    assert isinstance(C, type(A))


def test_nested_lazy_scopes_compose_correctly(AB):
    # the C++-side lazy-active state is a depth counter (not a bool, shared with plain ttn) so
    # that leaving an inner `with pyttn.lazy():` block does not deactivate an outer one still in
    # scope.
    A, B = AB
    with pyttn.lazy():
        with pyttn.lazy():
            inner = A + B
            assert isinstance(inner, tp.msttnExpression_complex)
        outer = A + B
        assert isinstance(outer, tp.msttnExpression_complex)
    C = A + B
    assert isinstance(C, type(A))


def test_cross_set_coupling_matches_manual_reference(AB, tfim_msop):
    # confirms genuine row != col coupling survives the eager `@`/`+` path, not just the
    # degenerate diagonal-only case.
    A, B = AB
    result = tfim_msop @ A + 0.5 * B
    dA, dB = _dense(A), _dense(B)
    # build the same reference the C++/coverage tests use: per-row dense action
    sysinf = _sysinfo()
    h = 0.6
    sop = SOP(N)
    for i in range(N):
        sop += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        sop += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    Hdense = np.array(sop.todense(sysinf))
    expected0 = Hdense @ dA[0] + (-h) * dA[1] + 0.5 * dB[0]
    expected1 = Hdense @ dA[1] + (-h) * dA[0] + 0.5 * dB[1]
    dres = _dense(result)
    assert np.max(np.abs(dres[0] - expected0)) < 1e-8
    assert np.max(np.abs(dres[1] - expected1)) < 1e-8
