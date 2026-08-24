import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import SOP, ntreeBuilder, sOP, sop_operator, system_modes, tls_mode, ttn
from pyttn import ttnpp as tp

# Regression tests for pyttn.lazy (see pyttn/lazy.py): +, -, *, @ on a plain ttn are eager by
# default (matching ordinary Python/numpy semantics - no equivalent of C++'s operator= exists in
# Python to serve as a natural "materialise now" trigger), with pyttn.lazy(...) as the explicit
# opt-in (usable as either a decorator or a context manager, mirroring torch.no_grad()) for
# composing a lazy ttnExpression instead.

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


def _fidelity(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(np.vdot(a, b)) ** 2 / (np.linalg.norm(a) ** 2 * np.linalg.norm(b) ** 2))


@pytest.fixture(scope="module")
def AB():
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, CHI)
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(11)
    A.random()
    B = ttn(topo, dtype=np.complex128)
    B.set_seed(12)
    B.random()
    return A, B


@pytest.fixture(scope="module")
def tfim_op(AB):
    A, _ = AB
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    return sop_operator(H, A, sysinf)


def test_default_add_sub_are_eager(AB):
    A, B = AB
    C = A + B
    assert isinstance(C, type(A))
    D = C - B
    assert isinstance(D, type(A))
    psiA, psiB = _dense_state(A), _dense_state(B)
    assert np.max(np.abs(_dense_state(C) - (psiA + psiB))) < 1e-10
    assert np.max(np.abs(_dense_state(D) - psiA)) < 1e-9


def test_default_mul_is_eager_and_correct(AB):
    A, _ = AB
    c = 2.0 - 1.0j
    C1 = c * A
    C2 = A * c
    assert isinstance(C1, type(A))
    assert isinstance(C2, type(A))
    psiA = _dense_state(A)
    assert np.max(np.abs(_dense_state(C1) - c * psiA)) < 1e-10
    assert np.max(np.abs(_dense_state(C2) - c * psiA)) < 1e-10


def test_default_matmul_is_eager_and_correct(AB, tfim_op):
    A, _ = AB
    C1 = tfim_op @ A
    C2 = A @ tfim_op
    assert isinstance(C1, type(A))
    assert isinstance(C2, type(A))
    # cross-check against the manual lazy construction, forced to evaluate
    manual = tp.ttnExpression_complex()
    manual += tp.sop_ttn_contraction_complex(tfim_op, A)
    expected = manual.evaluate()
    assert np.max(np.abs(_dense_state(C1) - _dense_state(expected))) < 1e-10
    assert np.max(np.abs(_dense_state(C2) - _dense_state(expected))) < 1e-10


def test_lazy_context_manager_returns_ttnExpression(AB, tfim_op):
    A, B = AB
    with pyttn.lazy():
        e = tfim_op @ A + 2.0 * B
        assert isinstance(e, tp.ttnExpression_complex)
        e.mode = tp.eval_mode.exact
        result = e.evaluate()

    manual = tp.ttnExpression_complex()
    manual += tp.sop_ttn_contraction_complex(tfim_op, A)
    manual += tp.ttn_scal_op_complex(B, 2.0)
    expected = manual.evaluate()
    assert np.max(np.abs(_dense_state(result) - _dense_state(expected))) < 1e-10


def test_lazy_decorator_auto_evaluates_with_configured_settings(AB, tfim_op):
    A, B = AB

    @pyttn.lazy(mode=tp.eval_mode.exact)
    def compute(op_, A_, B_, c):
        return op_ @ A_ + c * B_

    result = compute(tfim_op, A, B, 2.0)
    assert isinstance(result, type(A))

    manual = tp.ttnExpression_complex()
    manual += tp.sop_ttn_contraction_complex(tfim_op, A)
    manual += tp.ttn_scal_op_complex(B, 2.0)
    expected = manual.evaluate()
    assert np.max(np.abs(_dense_state(result) - _dense_state(expected))) < 1e-10


def test_lazy_decorator_applies_nbond_for_lossy_compression(AB, tfim_op):
    A, B = AB

    @pyttn.lazy(mode=tp.eval_mode.zipup, nbond=2)
    def compute(op_, A_, B_, c):
        return op_ @ A_ + c * B_

    result = compute(tfim_op, A, B, 2.0)
    assert isinstance(result, type(A))
    for n in result:
        if not n.is_root():
            assert n.data().hrank(False) <= 2


def test_lazy_decorator_passthrough_for_non_expression_return(AB):
    A, _ = AB

    @pyttn.lazy()
    def not_an_expression(x):
        return x * 2

    assert not_an_expression(21) == 42


def test_inplace_matmul_stays_eager_inside_lazy_scope(AB, tfim_op):
    A, _ = AB
    with pyttn.lazy():
        A_copy = ttn(A)
        A_copy @= tfim_op
        assert isinstance(A_copy, type(A))

    manual = tp.ttnExpression_complex()
    manual += tp.sop_ttn_contraction_complex(tfim_op, A)
    expected = manual.evaluate()
    assert np.max(np.abs(_dense_state(A_copy) - _dense_state(expected))) < 1e-10


def test_lazy_scope_does_not_leak_across_calls(AB):
    # a lazy scope must not still be active after its own context manager/decorator has exited.
    A, B = AB
    with pyttn.lazy():
        pass
    C = A + B
    assert isinstance(C, type(A))


def test_nested_lazy_scopes_compose_correctly(AB):
    # the C++-side lazy-active state is a depth counter (not a bool) precisely so that leaving an
    # inner `with pyttn.lazy():` block does not deactivate an outer one still in scope.
    A, B = AB
    with pyttn.lazy():
        with pyttn.lazy():
            inner = A + B
            assert isinstance(inner, tp.ttnExpression_complex)
        # still inside the outer scope - must still be lazy
        outer = A + B
        assert isinstance(outer, tp.ttnExpression_complex)
    # both scopes have exited now
    C = A + B
    assert isinstance(C, type(A))
