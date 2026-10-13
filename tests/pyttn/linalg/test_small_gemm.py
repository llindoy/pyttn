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

"""The small matrix gemm fast path (MKL JIT kernels) against the standard gemm and numpy."""

import itertools

import numpy as np
import pytest

import pyttn
from pyttn import ttnpp

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
OPS = ["N", "T", "C"]


@pytest.fixture(autouse=True)
def restore_small_gemm():
    enabled, work = pyttn.get_small_gemm(), pyttn.get_small_gemm_max_work()
    yield
    pyttn.set_small_gemm(enabled)
    pyttn.set_small_gemm_max_work(work)


def _op(x, op):
    return x if op == "N" else (x.T if op == "T" else x.conj().T)


def _random(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1.0j * rng.standard_normal(shape)
    return np.asfortranarray(x.astype(dtype))


def _case(rng, dtype, opa, opb, m, n, k):
    A = _random(rng, (m, k) if opa == "N" else (k, m), dtype)
    B = _random(rng, (k, n) if opb == "N" else (n, k), dtype)
    C = _random(rng, (m, n), dtype)
    return A, B, C


# a product earns its JIT kernel once it has recurred this often
ADMIT = 32


def _gemm(opa, opb, alpha, A, B, beta, C, enable):
    pyttn.set_small_gemm(enable)
    if enable:
        ttnpp._blas_gemm(opa, opb, alpha, A, B, beta, np.zeros_like(C), ADMIT)
    out = C.copy(order="F")
    ttnpp._blas_gemm(opa, opb, alpha, A, B, beta, out)
    return out


def _tol(dtype):
    return 2e-5 if dtype in (np.float32, np.complex64) else 1e-13


def test_controls():
    pyttn.set_small_gemm_max_work(1234)
    assert pyttn.get_small_gemm_max_work() == 1234
    pyttn.set_small_gemm(True)
    assert pyttn.get_small_gemm() == pyttn.small_gemm_available()
    pyttn.set_small_gemm(False)
    assert not pyttn.get_small_gemm()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("opa,opb", list(itertools.product(OPS, OPS)))
def test_fast_path_matches_standard(dtype, opa, opb):
    rng = np.random.default_rng(7)
    cplx = np.issubdtype(dtype, np.complexfloating)
    alphas = [1.0, -1.0, 2.5] + ([0.3 + 0.7j] if cplx else [])
    betas = [0.0, 1.0, 0.5] + ([-0.2 + 0.4j] if cplx else [])
    # a gate inside the shape ladder, so both sides of it and the boundary are met
    pyttn.set_small_gemm_max_work(16 * 16 * 16)
    shapes = [(1, 1, 1), (2, 3, 4), (8, 8, 8), (4, 16, 16), (64, 8, 8), (16, 16, 16), (17, 16, 16), (256, 4, 4), (40, 24, 31)]
    shapes += [tuple(int(x) for x in rng.integers(1, 24, 3)) for _ in range(6)]
    for (m, n, k), alpha, beta in itertools.product(shapes, alphas, betas):
        A, B, C = _case(rng, dtype, opa, opb, m, n, k)
        ref = dtype(alpha) * (_op(A, opa) @ _op(B, opb)) + dtype(beta) * C
        slow = _gemm(opa, opb, alpha, A, B, beta, C, False)
        fast = _gemm(opa, opb, alpha, A, B, beta, C, True)
        scale = np.linalg.norm(ref) + np.linalg.norm(C) + 1e-300
        assert np.linalg.norm(slow - ref) <= 20 * _tol(dtype) * scale
        assert np.linalg.norm(fast - slow) <= _tol(dtype) * scale, (m, n, k, alpha, beta)
@pytest.mark.skipif(not pyttn.small_gemm_available(), reason="built without MKL")
def test_distinct_alphas_are_bounded():
    # more distinct coefficients than the cache accepts: the surplus falls back and stays correct
    rng = np.random.default_rng(5)
    A, B, C = _case(rng, np.float64, "N", "T", 6, 5, 4)
    nalpha = 2600
    for i in range(nalpha):
        alpha = 1.5 + 1e-3 * i
        fast = _gemm("N", "T", alpha, A, B, 1.0, C, True)
        if i % 97 == 0 or i > nalpha - 5:
            assert np.allclose(fast, alpha * (A @ B.T) + C, rtol=1e-13, atol=1e-13)
    # a unit alpha product is still served correctly afterwards
    assert np.allclose(_gemm("N", "T", 1.0, A, B, 0.0, C, True), A @ B.T, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not pyttn.small_gemm_available(), reason="built without MKL")
def test_full_cache_is_refilled():
    # fill the cache with distinct shapes, let its kernels pay for themselves, then present a new
    # shape: the cache is emptied and the new shape is still served correctly
    rng = np.random.default_rng(9)
    X = _random(rng, (16, 16), np.float32)
    pyttn.set_small_gemm(True)
    for m, n, k in itertools.product(range(1, 17), repeat=3):
        ttnpp._blas_gemm("N", "N", 1.0, X[:m, :k].copy(order="F"), X[:k, :n].copy(order="F"), 0.0, np.zeros((m, n), np.float32, order="F"), ADMIT + 1)
    one = np.ones((1, 1), np.float32, order="F")
    ttnpp._blas_gemm("N", "N", 1.0, one, one, 0.0, one.copy(order="F"), 1024 * 4096 + 64)
    A, B, C = _case(rng, np.float32, "N", "N", 17, 3, 5)
    fast = _gemm("N", "N", 1.0, A, B, 0.0, C, True)
    assert np.allclose(fast, A @ B, rtol=1e-5, atol=1e-5)
    fast = _gemm("N", "N", 1.0, A, B, 0.0, C, True)
    assert np.allclose(fast, A @ B, rtol=1e-5, atol=1e-5)
