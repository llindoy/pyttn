# This files is part of the pyTTN package.
# (C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

"""Tests for ``pyttn._linalg_selftest.tensordot_check``.

This module wraps ``linalg::tensordot``'s runtime ``std::vector<int>`` index overloads
(see ttnpp/linalg/algebra/overloads/tensor_contractions.hpp and
ttnpp/linalg/algebra/expressions/contractions/tensor_dot.hpp), which contract two
``dynTensor``s over a runtime-sized set of index pairs and can only ever be assigned
into a ``dynTensor`` since the result rank is not known until the call is made.

The runtime semantics are exactly ``numpy.tensordot``'s: the result's axes are the
uncontracted axes of ``a`` in order, followed by the uncontracted axes of ``b`` in
order, and the contraction pairs axis ``ia[k]`` of ``a`` with axis ``ib[k]`` of ``b`` -
position for position, not by sorting or set membership.  So the oracle throughout is
``np.tensordot(a, b, axes=(ia, ib))`` (with ``a``/``b`` pre-conjugated as requested) and
there is no einsum anywhere in this file: an einsum oracle would only re-implement the
same pairing logic being tested, rather than checking it independently.

Like test_dyntensor.py, this whole module is skipped outright unless pyttn was built
with PYTTN_BUILD_SELFTEST=1.
"""

import numpy as np
import pytest

_linalg_selftest = pytest.importorskip(
    "pyttn._linalg_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

# See test_dyntensor.py: cuda tests gate on the selftest module's own build time flag
# and runtime device probe, not on pyttn.testing.requires_cuda, since a login node with
# no GPU attached would otherwise fail rather than skip.
_CUDA_BUILT = bool(getattr(_linalg_selftest, "cuda_built", False))


def _cuda_device_available() -> bool:
    """Whether this module can actually run its cuda arm here and now."""
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_linalg_selftest.cuda_device_available())
    except Exception:
        return False


_CUDA_RUNNABLE = _cuda_device_available()

requires_cuda_dyntensor = pytest.mark.skipif(
    not _CUDA_RUNNABLE,
    reason=(
        "the _linalg_selftest module has no cuda arm built into it"
        if not _CUDA_BUILT
        else "no usable cuda device on this host"
    ),
)

_RTOL = 1e-12
_ATOL = 1e-13


def _oracle(a, b, ia, ib, conj_a, conj_b):
    """The reference result: numpy tensordot of the (possibly conjugated) operands."""
    a_conj = np.conj(a) if conj_a else a
    b_conj = np.conj(b) if conj_b else b
    return np.tensordot(a_conj, b_conj, axes=(ia, ib))


def _assert_matches(got, expect):
    """Compare a `tensordot_check` result against numpy's, accounting for the one
    documented shape mismatch between them.

    A full contraction (every axis of both operands paired off) leaves numpy with a
    genuine 0-d array, but the module's dynamic tensordot format always stores that
    single element as a rank 1, length 1 tensor instead - see
    test_tensordot_check_full_contraction_shape below for why.  Every other case has
    identical shapes on both sides.
    """
    assert got.dtype == expect.dtype
    if expect.shape == ():
        assert got.shape == (1,)
        np.testing.assert_allclose(got.reshape(()), expect, rtol=_RTOL, atol=_ATOL)
    else:
        assert got.shape == expect.shape
        np.testing.assert_allclose(got, expect, rtol=_RTOL, atol=_ATOL)


def _random_data(shape, dtype, rng):
    if dtype == np.complex128:
        data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        data = rng.normal(size=shape)
    return data.astype(dtype)


def _random_indices(rank_a, rank_b, d, rng):
    """`d` distinct contracted axes of `a` paired - position for position - against `d`
    distinct, independently ordered contracted axes of `b`.

    The independent shuffle of `ib` (rather than reusing `ia`'s draw order) is what
    makes a pairing bug - e.g. one that sorts indices instead of pairing them by
    position - show up: see test_tensordot_pairing_order_matters below.
    """
    ia = rng.choice(rank_a, size=d, replace=False).tolist()
    ib = rng.choice(rank_b, size=d, replace=False)
    rng.shuffle(ib)
    ib = ib.tolist()
    return ia, ib


def _random_case(rank_a, rank_b, d, dtype, rng):
    """A random (a, b, ia, ib) case with `d` contracted axes of matching extent.

    Every axis extent (contracted or free) is drawn from 2..4; the two axes of a
    contracted pair are forced to the same extent after the fact.
    """
    shape_a = [int(rng.integers(2, 5)) for _ in range(rank_a)]
    shape_b = [int(rng.integers(2, 5)) for _ in range(rank_b)]
    ia, ib = _random_indices(rank_a, rank_b, d, rng)
    for k in range(d):
        shape_b[ib[k]] = shape_a[ia[k]]

    a = _random_data(tuple(shape_a), dtype, rng)
    b = _random_data(tuple(shape_b), dtype, rng)
    return a, b, ia, ib


def _base_cases():
    """(rank_a, rank_b, d, dtype) sweep: every rank pair in {1..5}^2, every d from 0
    (outer product) up to min(rank_a, rank_b) (full contraction of the smaller
    operand), both dtypes.  One random case is drawn per entry below, at test time,
    from the module level seeded rng - see _BASE_PARAMS.
    """
    cases = []
    for rank_a in range(1, 6):
        for rank_b in range(1, 6):
            for d in range(0, min(rank_a, rank_b) + 1):
                for dtype in (np.float64, np.complex128):
                    cases.append((rank_a, rank_b, d, dtype))
    return cases


_SEED = 20260905
_BASE_CASES = _base_cases()
_BASE_IDS = [
    f"rA{ra}-rB{rb}-d{d}-{np.dtype(dt).name}" for ra, rb, d, dt in _BASE_CASES
]


@pytest.mark.parametrize("rank_a,rank_b,d,dtype", _BASE_CASES, ids=_BASE_IDS)
def test_tensordot_check_blas(rank_a, rank_b, d, dtype):
    """`tensordot_check` must agree with `np.tensordot` across ranks/contraction
    depths/dtypes, with no conjugation, on the blas backend."""
    rng = np.random.default_rng((_SEED, rank_a, rank_b, d, np.dtype(dtype).num))
    a, b, ia, ib = _random_case(rank_a, rank_b, d, dtype, rng)
    expect = _oracle(a, b, ia, ib, False, False)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, "blas")

    _assert_matches(got, expect)


@requires_cuda_dyntensor
@pytest.mark.parametrize("rank_a,rank_b,d,dtype", _BASE_CASES, ids=_BASE_IDS)
def test_tensordot_check_cuda(rank_a, rank_b, d, dtype):
    rng = np.random.default_rng((_SEED, rank_a, rank_b, d, np.dtype(dtype).num))
    a, b, ia, ib = _random_case(rank_a, rank_b, d, dtype, rng)
    expect = _oracle(a, b, ia, ib, False, False)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, "cuda")

    _assert_matches(got, expect)


# ---------------------------------------------------------------------------------------
# conjugation: a subset of (rank, d) combinations, all four conj_a/conj_b combinations,
# both dtypes.  conj_a/conj_b are only meaningful for complex128 (conj is a no-op on
# real data), but they are exercised on float64 too, to confirm the real branch really
# is a no-op rather than, say, silently promoting to complex.
# ---------------------------------------------------------------------------------------
_CONJ_RANK_CASES = [
    (1, 1, 0),  # outer product of two vectors
    (1, 1, 1),  # full contraction of two vectors (inner product)
    (2, 2, 1),  # matrix product
    (2, 2, 2),  # full contraction of two matrices
    (3, 2, 1),  # mixed rank, partial contraction
    (4, 3, 2),  # mixed rank, partial contraction
    (5, 5, 3),  # high rank, partial contraction
    (5, 1, 1),  # high rank contracted down by a vector
]
_CONJ_FLAGS = [(False, False), (True, False), (False, True), (True, True)]
_CONJ_CASES = [
    (ra, rb, d, dtype, conj_a, conj_b)
    for ra, rb, d in _CONJ_RANK_CASES
    for dtype in (np.float64, np.complex128)
    for conj_a, conj_b in _CONJ_FLAGS
]
_CONJ_IDS = [
    f"rA{ra}-rB{rb}-d{d}-{np.dtype(dt).name}-ca{ca}-cb{cb}"
    for ra, rb, d, dt, ca, cb in _CONJ_CASES
]


@pytest.mark.parametrize("rank_a,rank_b,d,dtype,conj_a,conj_b", _CONJ_CASES, ids=_CONJ_IDS)
def test_tensordot_check_conjugation_blas(rank_a, rank_b, d, dtype, conj_a, conj_b):
    """All four conj_a/conj_b combinations, dispatched to the conj(...)-wrapped operand
    overloads of linalg::tensordot, must agree with conjugating in numpy first."""
    rng = np.random.default_rng(
        (_SEED, rank_a, rank_b, d, np.dtype(dtype).num, conj_a, conj_b)
    )
    a, b, ia, ib = _random_case(rank_a, rank_b, d, dtype, rng)
    expect = _oracle(a, b, ia, ib, conj_a, conj_b)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, conj_a, conj_b, "blas")

    _assert_matches(got, expect)


@requires_cuda_dyntensor
def test_tensordot_check_conjugation_cuda_smoke():
    """One conj_a=conj_b=True, complex128 case on the cuda backend, to confirm the
    conj(...)-wrapped overload path is exercised on the device too (the full conj
    sweep above stays blas-only to keep the suite's runtime small)."""
    rng = np.random.default_rng((_SEED, 90001))
    a, b, ia, ib = _random_case(4, 3, 2, np.complex128, rng)
    expect = _oracle(a, b, ia, ib, True, True)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, True, True, "cuda")

    _assert_matches(got, expect)


# ---------------------------------------------------------------------------------------
# explicit shape/ordering assertions
# ---------------------------------------------------------------------------------------
def test_tensordot_check_outer_product_shape():
    """d=0 (empty index lists) is an outer product: the result shape is simply `a`'s
    shape followed by `b`'s shape, with nothing contracted away."""
    rng = np.random.default_rng((_SEED, 90002))
    a = _random_data((3, 4), np.float64, rng)
    b = _random_data((5, 2), np.float64, rng)

    got = _linalg_selftest.tensordot_check(a, b, [], [], False, False, "blas")
    expect = _oracle(a, b, [], [], False, False)

    assert got.shape == (3, 4, 5, 2) == expect.shape
    np.testing.assert_allclose(got, expect, rtol=_RTOL, atol=_ATOL)


def test_tensordot_check_full_contraction_shape():
    """A full contraction (every axis of both operands paired off) leaves no free
    indices.  linalg::tensordot's dynamic format stores that single element as a
    rank 1, length 1 tensor - shape (1,) - rather than as a rank 0 object, since an
    empty dynTensor shape vector stores zero elements (see dyn_tensordot_expr_format::
    set_scalar_shape in ttnpp/linalg/algebra/expressions/contractions/tensor_dot.hpp).
    numpy's tensordot instead returns a genuine 0-d array for the same contraction, so
    the two are compared element-wise via reshape rather than by shape equality.
    """
    rng = np.random.default_rng((_SEED, 90003))
    a = _random_data((3, 4), np.float64, rng)
    b = _random_data((3, 4), np.float64, rng)

    got = _linalg_selftest.tensordot_check(a, b, [0, 1], [0, 1], False, False, "blas")
    expect = _oracle(a, b, [0, 1], [0, 1], False, False)

    assert got.shape == (1,)
    assert expect.shape == ()
    np.testing.assert_allclose(got.reshape(()), expect, rtol=_RTOL, atol=_ATOL)


def test_tensordot_check_pairing_order_matters():
    """The contraction pairs `ia[k]` with `ib[k]` position for position, not by sorted
    index value or set membership.

    Both operands are square here, so both `ib=[0,1]` (elementwise: sum_ij A[i,j]
    B[i,j]) and `ib=[1,0]` (trace-like: sum_ij A[i,j] B[j,i]) are shape-legal against
    the same `ia=[0,1]` - a bug that contracted "axes 0 and 1" in some canonical order
    regardless of `ib` would return the same number for both and could not be told
    apart by shape alone, so this checks the two disagree as well as each agreeing
    with numpy's own pairing.
    """
    rng = np.random.default_rng((_SEED, 90004))
    a = _random_data((2, 2), np.float64, rng)
    b = _random_data((2, 2), np.float64, rng)

    got_elementwise = _linalg_selftest.tensordot_check(a, b, [0, 1], [0, 1], False, False, "blas")
    expect_elementwise = _oracle(a, b, [0, 1], [0, 1], False, False)
    assert got_elementwise.shape == (1,)
    np.testing.assert_allclose(got_elementwise.reshape(()), expect_elementwise, rtol=_RTOL, atol=_ATOL)

    got_tracelike = _linalg_selftest.tensordot_check(a, b, [0, 1], [1, 0], False, False, "blas")
    expect_tracelike = _oracle(a, b, [0, 1], [1, 0], False, False)
    assert got_tracelike.shape == (1,)
    np.testing.assert_allclose(got_tracelike.reshape(()), expect_tracelike, rtol=_RTOL, atol=_ATOL)

    assert not np.allclose(got_elementwise, got_tracelike)


# ---------------------------------------------------------------------------------------
# unit D3: the cuda backend evaluates a tensordot as a single cutensorContract over the
# operands as they lie, with cuTENSOR's own alpha/beta carrying the scalar prefactor and
# the accumulation, its own operand operator carrying the conjugation, and its plan (and
# every descriptor it owns) coming from the cuda_environment's plan cache.  The checks
# below are the ones that would not be exercised by the plain-assignment sweeps above.
#
# Tolerances: cuTENSOR sums in a different order from the transpose+GEMM route the blas
# backend uses, so agreement with numpy is numerical, not bit-level.  1e-13 absolute /
# 1e-12 relative (the module defaults) is comfortably inside what a float64 contraction
# over these extents can drift by.
# ---------------------------------------------------------------------------------------
_ACCUM_CASES = [
    (2, 2, 1, np.float64),
    (2, 2, 1, np.complex128),
    (3, 2, 1, np.complex128),
    (4, 3, 2, np.float64),
    (4, 3, 2, np.complex128),
    (5, 5, 3, np.complex128),
    (3, 3, 0, np.float64),  # outer product: k == 1, nothing contracted
]
_ACCUM_IDS = [f"rA{ra}-rB{rb}-d{d}-{np.dtype(dt).name}" for ra, rb, d, dt in _ACCUM_CASES]

#: a stable per-mode seed contribution (``hash`` on str is salted per process, so it
#: cannot be used where the draw has to be reproducible from run to run)
_MODE_SEED = {"assign": 0, "add": 1, "sub": 2}


def _accumulate_oracle(a, b, ia, ib, c0, mode, scale):
    td = np.tensordot(a, b, axes=(ia, ib)) * scale
    if mode == "assign":
        return td
    if mode == "add":
        return c0 + td
    return c0 - td


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("mode", ["assign", "add", "sub"])
@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("rank_a,rank_b,d,dtype", _ACCUM_CASES, ids=_ACCUM_IDS)
def test_tensordot_accumulate_and_scale(backend, mode, scale, rank_a, rank_b, d, dtype):
    """``res = s*td``, ``res += s*td`` and ``res -= s*td`` must each agree with numpy.

    Each of the three is a single evaluation of the expression - one gemm, or on cuda one
    cuTENSOR contraction with alpha = s and beta = 0/+1 - rather than a contraction into a
    temporary followed by a second pass, so the accumulation and the prefactor are part of
    the contraction being tested and not of a separate step that could be checked
    elsewhere.  Note in particular that ``res -= expr`` must leave ``res - expr``, which
    is beta = +1 with a negated prefactor and not beta = -1.
    """
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng(
        (_SEED, 1, rank_a, rank_b, d, np.dtype(dtype).num, _MODE_SEED[mode], int(scale * 10))
    )
    a, b, ia, ib = _random_case(rank_a, rank_b, d, dtype, rng)
    c0 = _random_data(np.tensordot(a, b, axes=(ia, ib)).shape, dtype, rng)

    expect = _accumulate_oracle(a, b, ia, ib, c0, mode, scale)
    got = _linalg_selftest.tensordot_accumulate_check(
        a, b, ia, ib, c0, mode, scale, backend
    )

    assert got.shape == expect.shape
    np.testing.assert_allclose(got, expect, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("conj_a,conj_b", _CONJ_FLAGS)
@pytest.mark.parametrize("rank_a,rank_b,d", _CONJ_RANK_CASES)
def test_tensordot_conjugation_full_sweep(backend, conj_a, conj_b, rank_a, rank_b, d):
    """The full conj_a/conj_b sweep on complex128, on both backends.

    On cuda a conjugated operand is CUTENSOR_OP_CONJ on that operand's slot in the
    contraction descriptor - so it costs no extra pass and no conjugation workspace, and
    it is part of the plan cache key rather than of the launch.  That makes it worth
    sweeping on the device rather than smoke-testing one combination of it.
    """
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng((_SEED, 2, rank_a, rank_b, d, conj_a, conj_b))
    a, b, ia, ib = _random_case(rank_a, rank_b, d, np.complex128, rng)
    expect = _oracle(a, b, ia, ib, conj_a, conj_b)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, conj_a, conj_b, backend)

    _assert_matches(got, expect)


@requires_cuda_dyntensor
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("offset_a,offset_b", [(0, 0), (1, 0), (0, 1), (1, 3), (5, 7)])
def test_tensordot_unaligned_operands_cuda(dtype, offset_a, offset_b):
    """Operands read out of offset sub-buffers must still contract correctly.

    Every base device allocation is 256 byte aligned but this library routinely contracts
    a view starting part way into one, and cuTENSOR bakes an alignment guarantee into each
    tensor descriptor - it is entitled to emit vectorised accesses on the strength of it.
    So the descriptor has to declare the pointer's REAL alignment, which is also why the
    alignment is part of the plan cache key: a plan built for a 256 byte aligned operand
    must not be handed back for a 16 byte aligned one.
    """
    rng = np.random.default_rng((_SEED, 3, np.dtype(dtype).num, offset_a, offset_b))
    a = _random_data((4, 5), dtype, rng)
    b = _random_data((5, 3), dtype, rng)
    ia, ib = [1], [0]
    expect = np.tensordot(a, b, axes=(ia, ib))

    got = _linalg_selftest.tensordot_offset_check(
        a, b, ia, ib, offset_a, offset_b, "cuda"
    )

    assert got.shape == expect.shape
    np.testing.assert_allclose(got, expect, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("rank_a,rank_b,d,dtype", _ACCUM_CASES, ids=_ACCUM_IDS)
def test_tensordot_bound_workspace_matches_unbound(backend, rank_a, rank_b, d, dtype):
    """A contraction evaluated with a workspace bound to it must match the unbound one.

    ``working_size()`` is answerable before the expression has ever been evaluated - it
    follows from the operand shapes and the contraction indices alone - so a call site can
    size and bind a buffer up front.  On blas that buffer holds the permuted operand
    copies; on cuda it holds whatever the cuTENSOR plan asks for, which is usually nothing
    at all, and the two evaluations need not be bit-identical there because cuTENSOR may
    choose a different kernel for a different workspace size.
    """
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng((_SEED, 4, rank_a, rank_b, d, np.dtype(dtype).num))
    a, b, ia, ib = _random_case(rank_a, rank_b, d, dtype, rng)
    expect = _oracle(a, b, ia, ib, False, False)

    bound, ws, requires_ws = _linalg_selftest.tensordot_workspace_check(
        a, b, ia, ib, backend
    )
    unbound = _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, backend)

    assert requires_ws == (ws != 0)
    _assert_matches(bound, expect)
    np.testing.assert_allclose(bound, unbound, rtol=_RTOL, atol=_ATOL)


@requires_cuda_dyntensor
def test_cutensor_plan_cache_reuse_across_repeats():
    """Repeating the same contraction must build its cuTENSOR plan once, not once a call.

    The plan (and the four descriptor-ish objects it owns) depends only on the shape of
    the problem, so the cuda_environment caches it and every repeat of a shape is a hit.
    The counters are read directly rather than inferred from a timing.  Two distinct keys
    are expected at most: the contraction itself, and - because the destination is a fresh
    allocation each time - possibly a second alignment for it.  Nothing else in this
    process is contracting while the test runs, but transposes elsewhere share the cache,
    so the assertion is on the hit/miss split of THIS burst, taken after a reset.
    """
    rng = np.random.default_rng((_SEED, 5))
    a, b, ia, ib = _random_case(4, 3, 2, np.complex128, rng)

    # warm the cache, then measure a clean burst
    _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, "cuda")
    _linalg_selftest.reset_cutensor_plan_cache_stats()

    n = 8
    for _ in range(n):
        _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, "cuda")

    stats = _linalg_selftest.cutensor_plan_cache_stats()
    # each call also permutes nothing and contracts once, so at most a handful of distinct
    # (shape, alignment) keys can be built across the burst; everything else is reuse
    assert stats["misses"] <= 2, f"plan cache missed {stats['misses']} times over {n} identical contractions"
    assert stats["hits"] >= n - stats["misses"], stats
    assert stats["evictions"] == 0, stats


@requires_cuda_dyntensor
def test_cutensor_plan_cache_distinguishes_shapes():
    """Distinct contraction shapes must not share a plan.

    A cache keyed on too little would hand a plan built for one shape back for another,
    which is a silently wrong answer rather than a slow one - so the check is that
    distinct shapes each cost a miss, in the same burst in which repeats cost none.
    """
    rng = np.random.default_rng((_SEED, 6))
    cases = [
        _random_case(2, 2, 1, np.complex128, rng),
        _random_case(3, 2, 1, np.complex128, rng),
        _random_case(4, 3, 2, np.complex128, rng),
    ]
    for a, b, ia, ib in cases:
        _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, "cuda")

    _linalg_selftest.reset_cutensor_plan_cache_stats()
    before = _linalg_selftest.cutensor_plan_cache_stats()["size"]
    for a, b, ia, ib in cases:
        _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, "cuda")
    stats = _linalg_selftest.cutensor_plan_cache_stats()

    # every one of the three was already cached by the warm-up pass above
    assert stats["hits"] >= len(cases), stats
    assert stats["size"] >= before, stats
    assert before >= len(cases), f"three distinct shapes left only {before} entries in the cache"


def test_tensordot_check_rejects_unknown_backend():
    a = np.zeros((2, 3))
    b = np.zeros((3, 2))
    with pytest.raises(Exception):
        _linalg_selftest.tensordot_check(a, b, [1], [0], False, False, "not-a-backend")


# ---------------------------------------------------------------------------------------
# The batched gemm strategy.
#
# The general host route hands the contraction to a single GEMM over the composite
# contracted index, which means every operand whose contracted modes are not already a
# block at one end of its index list has to be copied out under a permutation first.  For
# one family of patterns that copy is pure overhead: when the contracted modes of BOTH
# operands split into a non-empty leading block and a non-empty trailing block, with the
# free modes contiguous in between, neither operand is a (free, k) matrix - so the general
# route copies both of them - but each one already IS a contiguous batch of row major
# (free x ktrail) matrices indexed by the leading block, and the contraction is the sum of
# the batch's individual products.  That is a loop of GEMMs into the same destination with
# no scratch at all.
#
# The rank 3 {0, 2} against rank 3 {0, 2} contraction is the instance that the mean field
# operator and the two site energy variations drive, once per Hamiltonian term per bond;
# rank 4 {0, 3} and rank 4 {0, 1, 3} are the same rule at higher rank.  The tests below
# check both that the route is SELECTED for those patterns (and only for those patterns),
# through tensordot_plan_check, and that it computes the same thing numpy does.
#
# The route is a host one.  On cuda the contraction is a single cutensorContract over the
# operands as they lie, which already handles an arbitrary mode order, so the strategy
# there is always the general one - which is what test_tensordot_strategy_cuda asserts.
# ---------------------------------------------------------------------------------------

#: (name, shape_a, ia, shape_b, ib) - patterns whose contracted modes split into a
#: non-empty leading and a non-empty trailing block on both operands, with the free modes
#: contiguous in between.  Extents are deliberately all different so that a mix-up of the
#: batch, the free or the trailing extent cannot go unnoticed.
_BATCHED_PATTERNS = [
    ("r3-02-r3-02", (2, 3, 4), [0, 2], (2, 5, 4), [0, 2]),
    ("r3-02-free1", (2, 1, 4), [0, 2], (2, 5, 4), [0, 2]),
    ("r3-pairorder", (2, 3, 4), [2, 0], (2, 5, 4), [2, 0]),
    ("r4-03-r4-03", (2, 3, 5, 4), [0, 3], (2, 6, 7, 4), [0, 3]),
    ("r4-013-r4-013", (2, 3, 5, 4), [0, 1, 3], (2, 3, 6, 4), [0, 1, 3]),
    ("r5-014-r4-013", (2, 3, 5, 7, 4), [0, 1, 4], (2, 3, 6, 4), [0, 1, 3]),
    ("r4-03-r3-02", (2, 3, 5, 4), [0, 3], (2, 6, 4), [0, 2]),
]

#: (name, shape_a, ia, shape_b, ib) - patterns the batched route must NOT claim, each for
#: a different reason: an end block that the general route can already use as it lies, a
#: pairing that joins a leading mode of one operand to a trailing mode of the other, a
#: single contracted mode (which cannot split at all), one operand elidable while the
#: other is not, and contracted modes that are interleaved with free ones.
_NON_BATCHED_PATTERNS = [
    ("front-block", (2, 3, 4), [0, 1], (2, 3, 5), [0, 1]),
    ("back-block", (2, 3, 4), [1, 2], (5, 3, 4), [1, 2]),
    ("lead-to-trail", (2, 3, 4), [0, 2], (4, 5, 2), [2, 0]),
    ("single-mode", (2, 3, 4), [1], (5, 3, 6), [1]),
    ("one-elidable", (2, 3, 4), [0, 2], (2, 4, 5), [0, 1]),
    ("interleaved", (2, 3, 4, 5, 6), [0, 2, 4], (2, 4, 6, 7), [0, 1, 2]),
]

_BATCHED_IDS = [c[0] for c in _BATCHED_PATTERNS]
_NON_BATCHED_IDS = [c[0] for c in _NON_BATCHED_PATTERNS]


def _pattern_case(shape_a, shape_b, dtype, rng):
    return _random_data(shape_a, dtype, rng), _random_data(shape_b, dtype, rng)


def _split_point(inds):
    """The size of the leading contracted block: the length of the run 0, 1, 2, ... in the
    sorted contracted modes.  The trailing block is whatever is left over."""
    srt = sorted(inds)
    p = 0
    while p < len(srt) and srt[p] == p:
        p += 1
    return p


@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _BATCHED_PATTERNS, ids=_BATCHED_IDS)
def test_tensordot_strategy_selected_blas(name, shape_a, ia, shape_b, ib):
    """The batched route must be chosen for the split-block patterns, and must then ask
    for no transposition scratch at all.

    The workspace figure is the point of the whole unit: the general route's requirement
    for these patterns is the size of BOTH operands, and a call site inside a sweep binds
    a buffer of exactly that size and pays two copies into it on every evaluation.
    """
    rng = np.random.default_rng((_SEED, 5, len(shape_a), len(shape_b)))
    a, b = _pattern_case(shape_a, shape_b, np.complex128, rng)

    plan = _linalg_selftest.tensordot_plan_check(a, b, ia, ib, False, False, "blas")

    assert plan["strategy"] == "batched_gemm", plan
    assert not plan["needs_transpose_a"]
    assert not plan["needs_transpose_b"]
    assert plan["gemm_transposition_working_size"] == 0, plan
    assert plan["working_size"] == 0, plan
    assert plan["bound_workspace_size"] == 0, plan
    assert not plan["requires_workspace"]

    # the batch and the trailing extent have to factor the composite contracted index, and
    # the two free extents have to be the operands' own free products
    assert plan["batch"] * plan["kbatch"] == plan["k"], plan
    assert plan["m"] * plan["k"] == a.size, plan
    assert plan["n"] * plan["k"] == b.size, plan
    p = _split_point(ia)
    q = len(ia) - p
    assert plan["batch"] == int(np.prod(shape_a[:p])), plan
    assert plan["kbatch"] == int(np.prod(shape_a[len(shape_a) - q:])), plan
    assert plan["m"] == int(np.prod(shape_a[p:len(shape_a) - q])), plan


@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _NON_BATCHED_PATTERNS, ids=_NON_BATCHED_IDS)
def test_tensordot_strategy_not_selected_blas(name, shape_a, ia, shape_b, ib):
    """Patterns outside the split-block family must keep the general route.

    In particular ``lead-to-trail`` contracts the same modes as ``r3-02-r3-02`` but pairs
    the leading mode of one operand with the trailing mode of the other, so the two
    operands do not agree on what the batch index is and the batch form does not apply.
    """
    rng = np.random.default_rng((_SEED, 6, len(shape_a), len(shape_b)))
    a, b = _pattern_case(shape_a, shape_b, np.complex128, rng)

    plan = _linalg_selftest.tensordot_plan_check(a, b, ia, ib, False, False, "blas")

    assert plan["strategy"] == "materialise_gemm", plan
    assert plan["batch"] == 0 and plan["kbatch"] == 0, plan


@requires_cuda_dyntensor
@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _BATCHED_PATTERNS, ids=_BATCHED_IDS)
def test_tensordot_strategy_cuda(name, shape_a, ia, shape_b, ib):
    """cuda never takes the batched route: cuTENSOR contracts the operands as they lie."""
    rng = np.random.default_rng((_SEED, 7, len(shape_a), len(shape_b)))
    a, b = _pattern_case(shape_a, shape_b, np.complex128, rng)

    plan = _linalg_selftest.tensordot_plan_check(a, b, ia, ib, False, False, "cuda")

    assert plan["strategy"] == "materialise_gemm", plan


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _BATCHED_PATTERNS, ids=_BATCHED_IDS)
def test_tensordot_batched_matches_numpy(backend, dtype, name, shape_a, ia, shape_b, ib):
    """The split-block patterns must give numpy's answer, on both backends and dtypes."""
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng((_SEED, 8, len(shape_a), len(shape_b), np.dtype(dtype).num))
    a, b = _pattern_case(shape_a, shape_b, dtype, rng)
    expect = _oracle(a, b, ia, ib, False, False)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, backend)

    _assert_matches(got, expect)


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("conj_a,conj_b", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _BATCHED_PATTERNS, ids=_BATCHED_IDS)
def test_tensordot_batched_conjugation(backend, conj_a, conj_b, name, shape_a, ia, shape_b, ib):
    """Conjugation on either operand, or both, on the batched route.

    The right operand is transposed into each gemm, so a conjugated right operand costs
    nothing - it is the op_h flag.  The left operand is not transposed, so a conjugated
    left operand is op_c, which the backends implement by conjugating that operand into a
    workspace first; that is the one case in which the batched route asks for scratch, and
    the size it asks for is the left operand's own size.
    """
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng((_SEED, 9, len(shape_a), len(shape_b), conj_a, conj_b))
    a, b = _pattern_case(shape_a, shape_b, np.complex128, rng)
    expect = _oracle(a, b, ia, ib, conj_a, conj_b)

    got = _linalg_selftest.tensordot_check(a, b, ia, ib, conj_a, conj_b, backend)

    _assert_matches(got, expect)

    if backend == "blas":
        plan = _linalg_selftest.tensordot_plan_check(a, b, ia, ib, conj_a, conj_b, "blas")
        assert plan["strategy"] == "batched_gemm", plan
        assert plan["gemm_transposition_working_size"] == 0, plan
        if conj_a:
            assert plan["conj_workspace"], plan
            assert plan["conj_workspace_on_a"], plan
            assert plan["conjugation_working_size"] == a.size, plan
            assert plan["bound_workspace_size"] == a.size, plan
        else:
            assert not plan["conj_workspace"], plan
            assert plan["bound_workspace_size"] == 0, plan


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("mode", ["assign", "add", "sub"])
@pytest.mark.parametrize("scale", [1.0, -2.5])
@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _BATCHED_PATTERNS, ids=_BATCHED_IDS)
def test_tensordot_batched_accumulate_and_scale(backend, mode, scale, name, shape_a, ia, shape_b, ib):
    """alpha and beta on the batched route.

    Only the FIRST gemm of the batch may see the caller's beta; every later one has to
    accumulate with beta = 1, or the destination's prior contents (and every earlier batch
    element) would be scaled once per batch element rather than once.  ``add`` and ``sub``
    with a non-unit scale are what would catch that.
    """
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng(
        (_SEED, 10, len(shape_a), len(shape_b), _MODE_SEED[mode], int(abs(scale) * 10), scale < 0)
    )
    a, b = _pattern_case(shape_a, shape_b, np.complex128, rng)
    c0 = _random_data(np.tensordot(a, b, axes=(ia, ib)).shape, np.complex128, rng)

    expect = _accumulate_oracle(a, b, ia, ib, c0, mode, scale)
    got = _linalg_selftest.tensordot_accumulate_check(a, b, ia, ib, c0, mode, scale, backend)

    assert got.shape == expect.shape
    np.testing.assert_allclose(got, expect, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("backend", ["blas", "cuda"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("name,shape_a,ia,shape_b,ib", _BATCHED_PATTERNS, ids=_BATCHED_IDS)
def test_tensordot_batched_bound_workspace(backend, dtype, name, shape_a, ia, shape_b, ib):
    """Binding a workspace of the advertised size must change nothing.

    For the batched route the advertised size is zero, so this is also the check that an
    expression which asks for nothing and is handed a (one element) buffer anyway does not
    quietly start using it.
    """
    if backend == "cuda" and not _CUDA_RUNNABLE:
        pytest.skip("no usable cuda device on this host")

    rng = np.random.default_rng((_SEED, 11, len(shape_a), len(shape_b), np.dtype(dtype).num))
    a, b = _pattern_case(shape_a, shape_b, dtype, rng)
    expect = _oracle(a, b, ia, ib, False, False)

    bound, ws, requires_ws = _linalg_selftest.tensordot_workspace_check(a, b, ia, ib, backend)
    unbound = _linalg_selftest.tensordot_check(a, b, ia, ib, False, False, backend)

    assert requires_ws == (ws != 0)
    if backend == "blas":
        assert ws == 0
    _assert_matches(bound, expect)
    np.testing.assert_allclose(bound, unbound, rtol=_RTOL, atol=_ATOL)
