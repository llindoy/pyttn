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

"""The grouped gemm of the pointer tables against numpy, on blas and cuda.

A grouped gemm runs groups, in order, of independent items: outputs C = alpha sum_p op(A_p) op(B_p) + beta C summing one or more
products of any shapes, and batches of equal-shaped gemms (the form the batched multiset actions record).  On cuda the small
items of a group go to one launch of the small-problem kernel and the rest to cuBLAS, under limits that the tests move so that
every item is met by the kernel alone, by cuBLAS alone, and by a mix.
"""

import itertools

import numpy as np
import pytest

from pyttn import ttnpp
from pyttn.testing import has_cuda

OPS = ["N", "T", "C"]
TOL = 1e-12

# the default limits, and the limits that send every product to the kernel, every product to cuBLAS, and some to each
LIMITS = {
    "default": (1 << 30, 1 << 21),
    "kernel": (1 << 30, 1 << 62),
    "cublas": (0, 0),
    "mixed": (40, 1 << 14),
}

BACKENDS = ["blas"] + (["cuda"] if has_cuda() else [])


def _probe(backend):
    return ttnpp._grouped_gemm if backend == "blas" else ttnpp.cuda._grouped_gemm


@pytest.fixture
def limits():
    """Set the cuda limits by name, restoring them afterwards (blas has none)."""
    saved = ttnpp.cuda.get_grouped_gemm_limits() if has_cuda() else None

    def set_limits(name):
        if has_cuda():
            max_dim, max_work = LIMITS[name]
            ttnpp.cuda.set_grouped_gemm_limits(max_dim=max_dim, max_work=max_work)

    yield set_limits
    if saved is not None:
        ttnpp.cuda.set_grouped_gemm_limits(max_dim=saved["max_dim"], max_work=saved["max_work"])


def _op(x, op):
    return x if op == "N" else (x.T if op == "T" else x.conj().T)


def _random(rng, n):
    return rng.standard_normal(n) + 1.0j * rng.standard_normal(n)


class _Case:
    """Buffers and items of a grouped gemm, with the numpy result of running them group by group."""

    def __init__(self, rng):
        self.rng = rng
        self.buffers = []
        self.groups = []

    def buffer(self, rows, cols, pad):
        """A new buffer holding a column major rows x cols matrix with leading dimension rows + pad."""
        ld = max(rows, 1) + pad
        self.buffers.append(_random(self.rng, max(ld * cols, 1)))
        return len(self.buffers) - 1, ld

    def view(self, bufs, i, rows, cols, ld):
        return bufs[i][: ld * cols].reshape((ld, cols), order="F")[:rows, :]

    def scalar(self, kind):
        if kind == "zero":
            return 0.0 + 0.0j
        if kind == "one":
            return 1.0 + 0.0j
        return complex(self.rng.standard_normal(), self.rng.standard_normal())

    def output(self, group, m, n, products, beta_kind):
        """An output of products [(k, opA, opB), ...]; a beta of zero leaves C as NaN to check that it is never read."""
        c, ldc = self.buffer(m, n, int(self.rng.integers(0, 3)))
        if beta_kind == "zero":
            self.buffers[c][:] = np.nan
        prods = []
        for k, opa, opb in products:
            a, lda = self.buffer(m if opa == "N" else k, k if opa == "N" else m, int(self.rng.integers(0, 3)))
            b, ldb = self.buffer(k if opb == "N" else n, n if opb == "N" else k, int(self.rng.integers(0, 3)))
            prods.append((a, b, k, lda, ldb, opa, opb))
        item = ("output", c, m, n, ldc, self.scalar("random"), self.scalar(beta_kind), prods)
        self.groups[group].append(item)
        return c

    def batch(self, group, opa, opb, m, n, k, count, beta_kind):
        members = []
        lda = (m if opa == "N" else k) + 1
        ldb = (k if opb == "N" else n) + 2
        ldc = m + 1
        for _ in range(count):
            a, _ = self.buffer(m if opa == "N" else k, k if opa == "N" else m, lda - (m if opa == "N" else k))
            b, _ = self.buffer(k if opb == "N" else n, n if opb == "N" else k, ldb - (k if opb == "N" else n))
            c, _ = self.buffer(m, n, 1)
            if beta_kind == "zero":
                self.buffers[c][:] = np.nan
            members.append((a, b, c))
        self.groups[group].append(("batch", opa, opb, m, n, k, lda, ldb, ldc, self.scalar("random"), self.scalar(beta_kind), members))

    def reference(self):
        bufs = [b.copy() for b in self.buffers]
        for group in self.groups:
            results = []
            for item in group:
                if item[0] == "output":
                    _, c, m, n, ldc, alpha, beta, prods = item
                    acc = np.zeros((m, n), dtype=complex)
                    for a, b, k, lda, ldb, opa, opb in prods:
                        A = self.view(bufs, a, m if opa == "N" else k, k if opa == "N" else m, lda)
                        B = self.view(bufs, b, k if opb == "N" else n, n if opb == "N" else k, ldb)
                        acc += _op(A, opa) @ _op(B, opb)
                    C = self.view(bufs, c, m, n, ldc)
                    results.append((c, m, n, ldc, alpha * acc + (beta * C if beta != 0 else 0.0)))
                else:
                    _, opa, opb, m, n, k, lda, ldb, ldc, alpha, beta, members = item
                    for a, b, c in members:
                        A = self.view(bufs, a, m if opa == "N" else k, k if opa == "N" else m, lda)
                        B = self.view(bufs, b, k if opb == "N" else n, n if opb == "N" else k, ldb)
                        C = self.view(bufs, c, m, n, ldc)
                        results.append((c, m, n, ldc, alpha * (_op(A, opa) @ _op(B, opb)) + (beta * C if beta != 0 else 0.0)))
            # the items of a group are independent, so each sees the buffers as they were before the group
            for c, m, n, ldc, value in results:
                self.view(bufs, c, m, n, ldc)[:, :] = value
        return bufs

    def run(self, backend):
        return _probe(backend)(self.groups, self.buffers)


def _check(case, backend):
    out, info = case.run(backend)
    ref = case.reference()
    assert len(out) == len(ref)
    for i, (got, exp) in enumerate(zip(out, ref)):
        written = ~np.isnan(exp)
        # padding and untouched NaN stay as they were, and nothing else is NaN
        assert np.array_equal(np.isnan(got), ~written), i
        scale = np.linalg.norm(exp[written]) + 1e-300
        assert np.linalg.norm(got[written] - exp[written]) <= TOL * scale, (i, np.linalg.norm(got[written] - exp[written]) / scale)
    return out, info


def _sizes(rng, n):
    return [int(x) for x in rng.integers(1, 81, n)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("route", list(LIMITS))
@pytest.mark.parametrize("opa,opb", list(itertools.product(OPS, OPS)))
def test_single_products_match_numpy(backend, route, opa, opb, limits):
    """One product per output, random sizes 1..80, beta zero, one and random, in two groups."""
    limits(route)
    rng = np.random.default_rng(100 * list(LIMITS).index(route) + 3 * OPS.index(opa) + OPS.index(opb))
    case = _Case(rng)
    case.groups = [[], []]
    for i, beta in enumerate(["zero", "one", "random"] * 4):
        m, n, k = _sizes(rng, 3)
        case.output(i % 2, m, n, [(k, opa, opb)], beta)
    _, info = _check(case, backend)
    if backend == "cuda":
        if route == "kernel":
            assert info["nlarge"] == 0 and info["nsmall"] == 12
        if route == "cublas":
            assert info["nsmall"] == 0 and info["nlarge"] == 12


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("route", list(LIMITS))
def test_accumulated_outputs_match_numpy(backend, route, limits):
    """Outputs summing up to five products of mixed transforms and contraction lengths."""
    limits(route)
    rng = np.random.default_rng(11)
    case = _Case(rng)
    case.groups = [[], [], []]
    for i in range(18):
        # every other output small enough for the kernel under every limit set but "cublas"
        top = 17 if i % 2 == 0 else 81
        m, n = (int(x) for x in rng.integers(1, top, 2))
        nprod = int(rng.integers(1, 6))
        prods = [(int(rng.integers(1, top)), OPS[int(rng.integers(0, 3))], OPS[int(rng.integers(0, 3))]) for _ in range(nprod)]
        case.output(i % 3, m, n, prods, ["zero", "one", "random"][(i // 2) % 3])
    _, info = _check(case, backend)
    if backend == "cuda" and route == "mixed":
        assert info["nsmall"] > 0 and info["nlarge"] > 0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("route", list(LIMITS))
@pytest.mark.parametrize("opa,opb", [("T", "T"), ("T", "N"), ("N", "T"), ("T", "C"), ("N", "N")])
def test_batches_match_numpy(backend, route, opa, opb, limits):
    """Equal-shaped batches (the form the multiset actions record), with counts either side of the looped threshold, mixed with outputs."""
    limits(route)
    rng = np.random.default_rng(23)
    case = _Case(rng)
    case.groups = [[], []]
    for i, count in enumerate([1, 3, 4, 9]):
        m, n, k = _sizes(rng, 3)
        case.batch(i % 2, opa, opb, m, n, k, count, ["zero", "one"][i % 2])
        m, n, k = _sizes(rng, 3)
        case.output(i % 2, m, n, [(k, opa, opb)], "random")
    _check(case, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("route", ["kernel", "cublas", "mixed"])
def test_groups_run_in_order(backend, route, limits):
    """A chain of groups each reading the previous group's outputs: the groups must run one after the other."""
    limits(route)
    rng = np.random.default_rng(5)
    case = _Case(rng)
    case.groups = [[], [], []]
    m, n, k = 17, 23, 9
    # C0 = A B, then C1 = C0 D, then C2 = alpha C1^H C1 + C2
    c0 = case.output(0, m, k, [(n, "N", "N")], "zero")
    ld0 = case.groups[0][0][4]
    d, ldd = case.buffer(k, n, 0)
    c1, _ = case.buffer(m, n, 0)
    case.buffers[c1][:] = np.nan
    case.groups[1].append(("output", c1, m, n, m, 1.0 + 0.0j, 0.0j, [(c0, d, k, ld0, ldd, "N", "N")]))
    c2, _ = case.buffer(n, n, 0)
    case.groups[2].append(("output", c2, n, n, n, 0.5 - 1.0j, 1.0 + 0.0j, [(c1, c1, m, m, m, "C", "N")]))
    _check(case, backend)


@pytest.mark.skipif(not has_cuda(), reason="cuda backend not available in this build")
def test_kernel_is_deterministic(limits):
    """The kernel sums in a fixed order with no atomics, so two runs agree bit for bit."""
    limits("kernel")
    rng = np.random.default_rng(3)
    case = _Case(rng)
    case.groups = [[]]
    for i in range(10):
        m, n = _sizes(rng, 2)
        prods = [(int(rng.integers(1, 81)), OPS[i % 3], OPS[(i + 1) % 3]) for _ in range(3)]
        case.output(0, m, n, prods, "random")
    first, _ = case.run("cuda")
    second, _ = case.run("cuda")
    for a, b in zip(first, second):
        assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.skipif(not has_cuda(), reason="cuda backend not available in this build")
def test_cuda_matches_blas(limits):
    """The cuda kernel and cuBLAS against the blas loop of gemms on the same items."""
    rng = np.random.default_rng(31)
    case = _Case(rng)
    case.groups = [[], []]
    for i in range(16):
        m, n = _sizes(rng, 2)
        prods = [(int(rng.integers(1, 81)), OPS[int(rng.integers(0, 3))], OPS[int(rng.integers(0, 3))]) for _ in range(int(rng.integers(1, 4)))]
        case.output(i % 2, m, n, prods, ["zero", "one", "random"][i % 3])
    blas, _ = case.run("blas")
    for route in ["kernel", "cublas", "mixed", "default"]:
        limits(route)
        gpu, _ = case.run("cuda")
        for a, b in zip(gpu, blas):
            ok = ~np.isnan(b)
            assert np.array_equal(np.isnan(a), ~ok)
            assert np.linalg.norm(a[ok] - b[ok]) <= TOL * (np.linalg.norm(b[ok]) + 1e-300), route
