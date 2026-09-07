import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import matrix_element, ntreeBuilder, site_operator, sOP, system_modes, ttn, tls_mode

# Regression coverage for Phase F unit U6(f): matrix_element::resize_to_fit and
# ttndo_trace::resize both guarded the per-node observable-buffer resize with
#
#     if (melsize[0] < A[ind].maxhrank() && melsize[1] < B[ind].maxhrank())
#
# which leaves the buffer's recorded (m_dim1, m_dim2) shape stale whenever a
# reused matrix_element grows in only ONE of its two state arguments (e.g. the
# bra grows but the ket does not).  The correct condition is `||`.
#
# On HEAD (before the fix) this could not be driven to a wrong *result* from
# any of the public Python entry points exercised below: every leaf/branch
# write in matrix_element_core.hpp calls `res()[r].resize(b.hrank(), k.hrank())`
# directly before writing, independent of the node's own bookkeeping, and the
# is_identity() shortcut that would have consumed the (also stale) identity
# buffer set up by store_identity() is never armed (nothing in the engine ever
# sets is_identity() to true).  So the buggy `&&` is dead as far as observable
# results go today, but it is still the wrong condition and would silently
# corrupt the node's shape bookkeeping the moment anything reads it (e.g. a
# future identity fast-path, or matrix_size() itself).  These tests exercise
# exactly the asymmetric-growth scenario the plan called out and assert
# equality against a freshly constructed matrix_element/ttndo_trace on the
# grown state, so they stand as a permanent regression guard either way.
#
# Also covers unit U6(e): matrix_element::resize_to_fit and ttndo_trace::resize
# now fold `use_capacity` through `A.allocate_full() (&& B.allocate_full())`
# before using it, so a lazily allocated state can never be sized as though it
# were fully allocated to its logical maximum - it re-resize_to_fit's on every
# evaluation as it grows, so nothing is lost by refusing use_capacity=True on
# it.  There is no Python-exposed accessor for the matrix_element's own
# internal buffer capacity (matrix_size()/matrix_capacity() are C++-only), so
# these tests check correctness - a lazy state must give the same answer as an
# otherwise-identical fully allocated one, with or without use_capacity=True.
#
# Also covers unit U6(g): matrix_element_buffer::get_capacity (and the unused
# two-state get_maximum_capacity(A, B) overload beside it) multiplied
# helper::contraction_capacity::evaluate(a, b) - which already folds
# max(a.max_dim(i), b.max_dim(i)) over every mode, per set, maxed over sets -
# by that identical per-mode product a SECOND time, so use_capacity=True asked
# the shared scratch buffer (matrix_element_buffer::m_buf, C++-only, no Python
# accessor) to reserve roughly capacity**2 elements instead of capacity.  Every
# buffer that reserve feeds is scratch (resized and overwritten before every
# read - see matrix_element_buffer's own comment to that effect), so the bug
# only ever changed how much memory was reserved, never a computed value; the
# fix (dropping the redundant re-multiplication) is a memory-only change and
# must leave every result bit for bit identical to before.  These tests are
# therefore a numerics-unchanged regression guard for the fix, not a detector
# of the original bug (which never showed up in a returned value) - the
# oversized reserve itself is exercised on the cluster gate instead, via
# PYTTN_WORKSPACE_RESERVE_FATAL=1.


N = 6
_DIMS = [2 for _ in range(N)]


def _make_ttn(chi, seed):
    topo = ntreeBuilder.mps_tree(_DIMS, chi)
    A = ttn(topo, dtype=np.complex128)
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        A.random()
    finally:
        np.random.set_state(rng_state)
    A.orthogonalise()
    return A


@pytest.fixture
def sz_op():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    return site_operator(sOP("sz", N // 2), sysinf)


@pytest.mark.parametrize("grow_bra", [True, False])
def test_matrix_element_reused_after_asymmetric_growth(grow_bra):
    """A matrix_element reused via resize()/__call__() after ONE of its two
    states grows in bond dimension (the other left unchanged) must agree with
    a freshly constructed matrix_element evaluated on the same pair."""
    chi_small, chi_large = 4, 8

    A0 = _make_ttn(chi_small, 1)
    B0 = _make_ttn(chi_small, 2)

    mel = matrix_element(A0, B0, nbuffers=1)
    # establish the buffers at the small size first
    baseline = mel(A0, B0)
    assert baseline == pytest.approx(mel(A0, B0), abs=1e-12)

    if grow_bra:
        A1 = _make_ttn(chi_large, 1)
        B1 = B0
    else:
        A1 = A0
        B1 = _make_ttn(chi_large, 2)

    reused_result = mel(A1, B1)

    fresh_mel = matrix_element(A1, B1, nbuffers=1)
    fresh_result = fresh_mel(A1, B1)

    assert reused_result == pytest.approx(fresh_result, abs=1e-12)


@pytest.mark.parametrize("grow_bra", [True, False])
def test_matrix_element_operator_reused_after_asymmetric_growth(grow_bra, sz_op):
    """Same asymmetric-growth scenario, but through the operator matrix
    element path (multi-buffer, use_sparsity default) rather than the raw
    overlap."""
    chi_small, chi_large = 4, 8

    A0 = _make_ttn(chi_small, 1)
    B0 = _make_ttn(chi_small, 2)

    mel = matrix_element(A0, B0, nbuffers=2)
    mel(sz_op, A0, B0)

    if grow_bra:
        A1 = _make_ttn(chi_large, 1)
        B1 = B0
    else:
        A1 = A0
        B1 = _make_ttn(chi_large, 2)

    reused_result = mel(sz_op, A1, B1)

    fresh_mel = matrix_element(A1, B1, nbuffers=2)
    fresh_result = fresh_mel(sz_op, A1, B1)

    assert reused_result == pytest.approx(fresh_result, abs=1e-12)


def test_matrix_element_use_capacity_reused_after_growth():
    """Same invariant with use_capacity=True and a state whose topology grows
    into pre-reserved headroom (the more realistic lazy/adaptive-growth
    shape)."""
    chi0, chi = 4, 12

    topoA = ntreeBuilder.mps_tree(_DIMS, chi0)
    capA = ntreeBuilder.mps_tree(_DIMS, chi)
    A0 = ttn(topoA, capA, dtype=np.complex128)
    np.random.seed(3)
    A0.random()
    A0.orthogonalise()

    topoB = ntreeBuilder.mps_tree(_DIMS, chi0)
    capB = ntreeBuilder.mps_tree(_DIMS, chi)
    B0 = ttn(topoB, capB, dtype=np.complex128)
    np.random.seed(4)
    B0.random()
    B0.orthogonalise()

    mel = matrix_element(A0, B0, nbuffers=1, use_capacity=True)
    mel(A0, B0)

    # grow only A, leaving B at its original bond dimension
    topoA_big = ntreeBuilder.mps_tree(_DIMS, chi)
    A1 = ttn(topoA_big, dtype=np.complex128)
    np.random.seed(3)
    A1.random()
    A1.orthogonalise()

    reused_result = mel(A1, B0)

    fresh_mel = matrix_element(A1, B0, nbuffers=1, use_capacity=True)
    fresh_result = fresh_mel(A1, B0)

    assert reused_result == pytest.approx(fresh_result, abs=1e-12)


def _make_lazy_and_full_pair(chi0, chi, states):
    """A (full, lazy) pair of ttns with IDENTICAL content - a deterministic
    product state, so there is no RNG-ordering ambiguity - differing only in
    allocation policy.  Both share the same (topology, capacity) trees, so the
    logical shape ``set_state``/``orthogonalise`` act on is identical; only the
    physical storage each node holds underneath differs."""
    topo = ntreeBuilder.mps_tree(_DIMS, chi0)
    capacity = ntreeBuilder.mps_tree(_DIMS, chi)

    full = ttn(topo, capacity, dtype=np.complex128, allocate_full=True)
    full.set_state(states)
    full.orthogonalise()

    lazy = ttn(topo, capacity, dtype=np.complex128, allocate_full=False)
    lazy.set_state(states)
    lazy.orthogonalise()

    assert full.allocate_full is True
    assert lazy.allocate_full is False
    return full, lazy


@pytest.mark.parametrize("use_capacity", [False, True])
def test_matrix_element_lazy_tree_matches_full_tree(use_capacity, sz_op):
    """A matrix_element on a lazily allocated state (allocate_full=False) must
    agree with one on an otherwise-identical fully allocated state, both for
    the raw overlap/norm and for an operator expectation value - regardless of
    the use_capacity flag requested, since U6(e) folds use_capacity through
    allocate_full() so a lazy state is never sized as though fully allocated."""
    chi0, chi = 4, 12
    states = [0, 1, 0, 1, 0, 1]

    full, lazy = _make_lazy_and_full_pair(chi0, chi, states)

    mel_full = matrix_element(full, nbuffers=1, use_capacity=use_capacity)
    mel_lazy = matrix_element(lazy, nbuffers=1, use_capacity=use_capacity)

    assert mel_lazy(lazy) == pytest.approx(mel_full(full), abs=1e-12)

    op_full = matrix_element(full, nbuffers=1, use_capacity=use_capacity)
    op_lazy = matrix_element(lazy, nbuffers=1, use_capacity=use_capacity)

    assert op_lazy(sz_op, lazy) == pytest.approx(op_full(sz_op, full), abs=1e-12)


def test_matrix_element_overlap_lazy_vs_full_states(sz_op):
    """The overlap/matrix element BETWEEN a lazy and a fully allocated state
    (as opposed to comparing two same-policy states) must also be correct -
    this is the two-state resize_to_fit path, exactly where U6(e)'s
    use_capacity &&= allocate_full() folding is applied per-argument."""
    chi0, chi = 4, 12
    states_a = [0, 1, 0, 1, 0, 1]
    states_b = [1, 0, 1, 0, 1, 0]

    full_a, lazy_a = _make_lazy_and_full_pair(chi0, chi, states_a)
    full_b, lazy_b = _make_lazy_and_full_pair(chi0, chi, states_b)

    reference = np.real(matrix_element(full_a, full_b, nbuffers=1)(full_a, full_b))

    # one lazy, one full
    mixed = np.real(
        matrix_element(lazy_a, full_b, nbuffers=1, use_capacity=True)(lazy_a, full_b)
    )
    assert mixed == pytest.approx(reference, abs=1e-12)

    # both lazy
    both_lazy = np.real(
        matrix_element(lazy_a, lazy_b, nbuffers=1, use_capacity=True)(lazy_a, lazy_b)
    )
    assert both_lazy == pytest.approx(reference, abs=1e-12)

    # sanity: the two states are orthogonal product states, so the overlap is zero
    assert reference == pytest.approx(0.0, abs=1e-12)


def test_matrix_element_get_capacity_use_capacity_matches_default(sz_op):
    """Regression for unit U6(g): matrix_element_buffer::get_capacity's
    use_capacity=True path must give bit for bit identical results to
    use_capacity=False, both through the two-state resize_to_fit(A, B, ...)
    overload (the raw overlap and an operator matrix element) and through the
    single-state resize_to_fit(A, ...) -> resize_to_fit(A, A, ...) overload
    (the norm), since fixing the capacity**2 double count only changes how
    large a scratch buffer is reserved, never what gets written into it."""
    chi = 6

    A = _make_ttn(chi, 21)
    B = _make_ttn(chi, 22)

    mel_default = matrix_element(A, B, nbuffers=2, use_capacity=False)
    mel_capacity = matrix_element(A, B, nbuffers=2, use_capacity=True)

    overlap_default = mel_default(A, B)
    overlap_capacity = mel_capacity(A, B)
    assert overlap_capacity == pytest.approx(overlap_default, abs=1e-12)

    op_default = mel_default(sz_op, A, B)
    op_capacity = mel_capacity(sz_op, A, B)
    assert op_capacity == pytest.approx(op_default, abs=1e-12)

    # single-state overload: resize_to_fit(A, numbuff, use_capacity) ->
    # resize_to_fit(A, A, numbuff, use_capacity), the sibling get_capacity call
    # site fixed alongside the two-state one above.
    mel_default_single = matrix_element(A, nbuffers=1, use_capacity=False)
    mel_capacity_single = matrix_element(A, nbuffers=1, use_capacity=True)

    norm_default = mel_default_single(A)
    norm_capacity = mel_capacity_single(A)
    assert norm_capacity == pytest.approx(norm_default, abs=1e-12)
