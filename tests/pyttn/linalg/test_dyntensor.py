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

"""Tests for the opt-in ``pyttn._linalg_selftest`` module.

This module wraps the C++ selftest battery for the dynamic-rank tensor
(``linalg::dynTensor``) plus a small numpy transpose test hook.  It is only built
when pyttn is configured with ``PYTTN_BUILD_SELFTEST=1`` (see python/CMakeLists.txt
and setup.py) - a default build never produces it, so every test in this module is
skipped outright unless that flag was set at build time.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

_linalg_selftest = pytest.importorskip(
    "pyttn._linalg_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

# The literal sentinel `run_dyntensor_selftests`/`transpose_check` report for
# `backend="cuda"` when the selftest module itself was compiled without cuda support.
# dynTensor now has a cuda_backend specialisation (ttnpp/linalg/tensor/dense/dynamic/
# cuda/dyntensor.cuh), so a cuda build of the module does run a real cuda battery and
# this sentinel only appears in a host-only build.
_CUDA_NOT_BUILT = ["cuda backend not built"]

# `pyttn.testing.requires_cuda` answers a BUILD TIME question ("was ttnpp compiled with
# cuda support") via available_backends().  That is not enough here for two separate
# reasons:
#
#   * it speaks about the *ttnpp* extension, not about `_linalg_selftest`, which is a
#     separate shared object that could in principle have been configured differently;
#   * it is true on a login node with no GPU attached, where every cuda test in this
#     module would fail rather than skip.
#
# So the cuda tests below gate on the selftest module's own two answers instead: the
# build time `cuda_built` flag, and the runtime `cuda_device_available()` probe, which
# initialises the cuda environment, allocates nothing and never raises.  This mirrors
# how tests/pyttn/algorithms/test_heterogeneous_residency_cpp.py separates "cuda build"
# from "cuda device" - it asks the extension, not the marker.
_CUDA_BUILT = bool(getattr(_linalg_selftest, "cuda_built", False))


def _cuda_device_available() -> bool:
    """Whether this module can actually run its cuda battery here and now.

    False on a host-only build of the selftest module, and false on a cuda build
    running somewhere with no usable GPU.  Safe to call at collection time: it
    allocates nothing on the device and swallows every failure.
    """
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_linalg_selftest.cuda_device_available())
    except Exception:
        return False


_CUDA_RUNNABLE = _cuda_device_available()

#: Skip marker for the cuda arm of this module: needs both a cuda build of
#: ``_linalg_selftest`` and a usable device to run it on.
requires_cuda_dyntensor = pytest.mark.skipif(
    not _CUDA_RUNNABLE,
    reason=(
        "the _linalg_selftest module has no cuda arm built into it"
        if not _CUDA_BUILT
        else "no usable cuda device on this host"
    ),
)


def test_run_dyntensor_selftests_blas():
    """The full C++ selftest battery must report zero failures on the blas backend."""
    failures = _linalg_selftest.run_dyntensor_selftests("blas")
    assert failures == []


@requires_cuda_dyntensor
def test_run_dyntensor_selftests_cuda():
    """The cuda battery must report zero failures on a machine with a usable GPU.

    On top of the blas checks this covers cross backend (blas <-> cuda) copies in both
    directions and the residency preference the shared storage base carries across
    every path that replaces the allocation under the tensor.
    """
    failures = _linalg_selftest.run_dyntensor_selftests("cuda")
    assert failures != _CUDA_NOT_BUILT, (
        "the cuda arm reported itself unbuilt even though cuda_built is True"
    )
    assert failures == []


def _random_array(rank, dtype, rng):
    """A small array of the given rank/dtype, with a distinct size on every axis.

    Distinct axis lengths make a transpose bug that swaps two axes' *sizes* (rather
    than genuinely permuting the data) show up as a shape mismatch instead of
    silently matching by coincidence.
    """
    shape = tuple(int(2 + i) for i in range(rank))
    if dtype == np.complex128:
        data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        data = rng.normal(size=shape)
    return data.astype(dtype)


def _transpose_cases():
    """(rank, order, dtype) sweep covering every rank from 1 to 6."""
    rng = np.random.default_rng(20260905)
    cases = []
    for rank in range(1, 7):
        order = list(range(rank))
        rng.shuffle(order)
        for dtype in (np.float64, np.complex128):
            cases.append((rank, order, dtype))
    return cases


_TRANSPOSE_CASES = _transpose_cases()
_TRANSPOSE_IDS = [
    f"rank{rank}-{'x'.join(map(str, order))}-{np.dtype(dtype).name}"
    for rank, order, dtype in _TRANSPOSE_CASES
]


@pytest.mark.parametrize("rank,order,dtype", _TRANSPOSE_CASES, ids=_TRANSPOSE_IDS)
def test_transpose_check_blas(rank, order, dtype):
    """`transpose_check` must agree with `np.transpose` exactly - transpose is pure
    data movement, so there is no floating point tolerance to allow for."""
    rng = np.random.default_rng(1000 + rank)
    a = _random_array(rank, dtype, rng)
    expect = np.transpose(a, order)

    got = _linalg_selftest.transpose_check(a, order, "blas")

    assert got.dtype == expect.dtype
    assert got.shape == expect.shape
    assert np.array_equal(got, expect)


@requires_cuda_dyntensor
@pytest.mark.parametrize("rank,order,dtype", _TRANSPOSE_CASES, ids=_TRANSPOSE_IDS)
def test_transpose_check_cuda(rank, order, dtype):
    rng = np.random.default_rng(2000 + rank)
    a = _random_array(rank, dtype, rng)
    expect = np.transpose(a, order)

    got = _linalg_selftest.transpose_check(a, order, "cuda")

    assert got.dtype == expect.dtype
    assert got.shape == expect.shape
    assert np.array_equal(got, expect)


def test_run_dyntensor_selftests_rejects_unknown_backend():
    with pytest.raises(Exception):
        _linalg_selftest.run_dyntensor_selftests("not-a-backend")


def test_transpose_check_rejects_unknown_backend():
    with pytest.raises(Exception):
        _linalg_selftest.transpose_check(
            np.zeros((2, 3)), [1, 0], "not-a-backend"
        )


# ---------------------------------------------------------------------------------------
# cuTENSOR plan cache (unit D1)
# ---------------------------------------------------------------------------------------
# `linalg::cutensor::transpose` used to create - and destroy - two tensor descriptors, an
# operation descriptor, a plan preference and a plan on every single call.  It now takes a
# plan from the cache `linalg::cuda_environment` owns, keyed on the shape of the problem
# (extents, strides, modes, dtype, alignments, workspace limit) rather than on the data
# pointers.  These tests assert the reuse directly off the cache's own counters rather
# than inferring it from a timing.


@requires_cuda_dyntensor
def test_cutensor_plan_cache_reuses_one_plan_per_shape():
    """N transposes of one shape must build one plan; a second shape adds exactly one."""
    _linalg_selftest.clear_cutensor_plan_cache()
    _linalg_selftest.reset_cutensor_plan_cache_stats()

    n_repeats = 5
    order = [2, 0, 1]
    rng = np.random.default_rng(20260905)
    a = rng.normal(size=(3, 4, 5))
    expect = np.transpose(a, order)

    for _ in range(n_repeats):
        got = _linalg_selftest.transpose_check(a, order, "cuda")
        assert np.array_equal(got, expect)

    stats = _linalg_selftest.cutensor_plan_cache_stats()
    assert stats["misses"] == 1, (
        f"expected one plan build for one shape, got {stats}"
    )
    assert stats["hits"] == n_repeats - 1, (
        f"expected {n_repeats - 1} cache hits, got {stats}"
    )
    assert stats["evictions"] == 0
    assert stats["size"] == 1
    # the default workspace limit is 0, which is the value the permutation path
    # hard coded before the cache existed - so the plan chosen is the same one
    assert stats["bytes_workspace_limit"] == 0

    # a genuinely different shape is a different key, so exactly one more miss
    b = rng.normal(size=(3, 4, 6))
    expect_b = np.transpose(b, order)
    got_b = _linalg_selftest.transpose_check(b, order, "cuda")
    assert np.array_equal(got_b, expect_b)

    stats2 = _linalg_selftest.cutensor_plan_cache_stats()
    assert stats2["misses"] == 2, f"a new shape must build exactly one new plan: {stats2}"
    assert stats2["hits"] == stats["hits"], (
        f"a new shape must not register a hit: {stats2}"
    )
    assert stats2["size"] == 2


@requires_cuda_dyntensor
def test_cutensor_plan_cache_clear_and_reset():
    """`clear_cutensor_plan_cache` empties the cache; a repeat then misses again."""
    _linalg_selftest.clear_cutensor_plan_cache()
    _linalg_selftest.reset_cutensor_plan_cache_stats()

    order = [1, 2, 0]
    rng = np.random.default_rng(4242)
    a = rng.normal(size=(2, 5, 3))

    _linalg_selftest.transpose_check(a, order, "cuda")
    _linalg_selftest.transpose_check(a, order, "cuda")
    stats = _linalg_selftest.cutensor_plan_cache_stats()
    assert (stats["misses"], stats["hits"], stats["size"]) == (1, 1, 1)

    # clearing drops the plans but leaves the counters alone
    _linalg_selftest.clear_cutensor_plan_cache()
    after_clear = _linalg_selftest.cutensor_plan_cache_stats()
    assert after_clear["size"] == 0
    assert after_clear["misses"] == 1 and after_clear["hits"] == 1

    _linalg_selftest.transpose_check(a, order, "cuda")
    rebuilt = _linalg_selftest.cutensor_plan_cache_stats()
    assert rebuilt["misses"] == 2 and rebuilt["hits"] == 1 and rebuilt["size"] == 1

    # and resetting the counters leaves the (now populated) cache alone
    _linalg_selftest.reset_cutensor_plan_cache_stats()
    zeroed = _linalg_selftest.cutensor_plan_cache_stats()
    assert (zeroed["hits"], zeroed["misses"], zeroed["evictions"]) == (0, 0, 0)
    assert zeroed["size"] == 1
