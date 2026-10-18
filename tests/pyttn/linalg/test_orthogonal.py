import numpy as np
import os
import sys
os.environ["OMP_NUM_THREADS"] = "1"

from pyttn.linalg import vector, matrix
from pyttn.linalg import available_backends
from pyttn.linalg import random_engine
from pyttn.linalg import OrthogonalVector
import pytest

@pytest.mark.parametrize("M, N", [(2, 2), (8, 8), (12, 16), (3, 32)])
def test_fill_random(M, N) -> None:
    for backend in available_backends():

        def run_test(dtype) -> None:

            m2 = matrix(matrix(np.zeros((M, N)),dtype=dtype), dtype=dtype, backend=backend)
            rng = random_engine(backend)
            OrthogonalVector.fill_random(m2, rng)

            m1 = np.array(matrix(m2,dtype=dtype))
            for i in range(min(M, N)):
                for j in range(min(M, N)):
                    if i == j:
                        assert pytest.approx(np.abs(np.dot(np.conj(m1[i, :]), m1[j, :])), 1e-8) == 1
                    elif i != j:
                        assert pytest.approx(np.abs(np.dot(np.conj(m1[i, :]), m1[j, :])), 1e-8) == 0

        if backend == "blas":
            run_test(np.float64)
        run_test(np.complex128)


@pytest.mark.parametrize("M, N", [(2, 2), (8, 8), (11, 16), (12, 16), (3, 32)])
def test_pad_random(M, N) -> None:
    for backend in available_backends():

        def run_test(dtype) -> None:
            m2 = matrix(matrix(np.zeros((M, N)),dtype=dtype), dtype=dtype, backend=backend)
            rng = random_engine(backend)
            OrthogonalVector.fill_random(m2, rng)
            OrthogonalVector.pad_random(m2, 1, rng)

            m1 = np.array(matrix(m2,dtype=dtype))
            for i in range(min(M, N)):
                for j in range(min(M, N)):
                    if i == j:
                        assert pytest.approx(np.abs(np.dot(np.conj(m1[i, :]), m1[j, :])), 1e-8) == 1
                    elif i != j:
                        assert pytest.approx(np.abs(np.dot(np.conj(m1[i, :]), m1[j, :])), 1e-8) == 0

        if backend == "blas":
            run_test(np.float64)
        run_test(np.complex128)


@pytest.mark.parametrize("M, N", [(11, 16), (12, 31), (3,5)])
def test_generate(M, N) -> None:
    for backend in available_backends():

        def run_test(dtype) -> None:
            m2 = matrix(matrix(np.zeros((M, N)),dtype=dtype), dtype=dtype, backend=backend)
            rng = random_engine(backend)
            OrthogonalVector.fill_random(m2, rng)

            v = OrthogonalVector.generate(m2, rng)

            m1 = np.array(matrix(m2,dtype=dtype))
            v1 = np.array(vector(v,dtype=dtype))
            for i in range(min(M, N)):
                assert pytest.approx(np.abs(np.dot(np.conj(v1), m1[i, :])), 1e-8) == 0

        if backend == "blas":
            run_test(np.float64)
        run_test(np.complex128)


# The block generator: one random fill, block classical Gram-Schmidt against the existing rows and Cholesky QR, both twice, with
# modified Gram-Schmidt on the host for a block too close to dependent.

def _mat(a, dtype, backend):
    return matrix(matrix(np.asarray(a), dtype=dtype), dtype=dtype, backend=backend)


def _backends_dtypes():
    out = []
    for backend in available_backends():
        if backend == "blas":
            out.append((backend, np.float64))
        out.append((backend, np.complex128))
    return out


def _orthonormal_rows(k, d, dtype, seed):
    r = np.random.default_rng(seed)
    a = r.standard_normal((d, k))
    if np.iscomplexobj(np.zeros(1, dtype=dtype)):
        a = a + 1j * r.standard_normal((d, k))
    q, _ = np.linalg.qr(a)
    return np.ascontiguousarray(q.T).astype(dtype)


def _seeded(backend, seed):
    rng = random_engine(backend)
    rng.set_seed(seed)
    return rng


def _gram_errors(rows, basis):
    g = np.conj(rows) @ rows.T
    e_orth = np.max(np.abs(g - np.eye(rows.shape[0]))) if rows.shape[0] else 0.0
    e_basis = np.max(np.abs(np.conj(basis) @ rows.T)) if basis.shape[0] and rows.shape[0] else 0.0
    return e_orth, e_basis


@pytest.mark.parametrize("backend, dtype", _backends_dtypes())
@pytest.mark.parametrize("k, n, d", [(1, 15, 16), (5, 27, 64), (0, 40, 40), (63, 1, 64), (20, 100, 512)])
def test_block_pad_random_orthonormal(backend, dtype, k, n, d):
    rows = np.zeros((k + n, d), dtype=dtype)
    rows[:k] = _orthonormal_rows(k, d, dtype, 3) if k else rows[:k]
    m = _mat(rows, dtype, backend)
    OrthogonalVector.pad_random(m, k, _seeded(backend, 7))
    out = np.array(matrix(m, dtype=dtype))
    assert np.allclose(out[:k], rows[:k], atol=0.0)
    e_orth, _ = _gram_errors(out, out[:0])
    assert e_orth < 1e-12


@pytest.mark.parametrize("backend, dtype", _backends_dtypes())
def test_block_generate_orthogonal_to_basis(backend, dtype):
    basis = _orthonormal_rows(30, 64, dtype, 11)
    v = np.array(vector(OrthogonalVector.generate(_mat(basis, dtype, backend), _seeded(backend, 2)), dtype=dtype))
    assert abs(np.linalg.norm(v) - 1.0) < 1e-12
    assert np.max(np.abs(np.conj(basis) @ v)) < 1e-12


@pytest.mark.parametrize("backend, dtype", _backends_dtypes())
def test_block_generators_deterministic_per_seed(backend, dtype):
    def draw(seed):
        m = _mat(np.zeros((12, 40)), dtype, backend)
        rng = _seeded(backend, seed)
        OrthogonalVector.fill_random(m, rng)
        v = OrthogonalVector.generate(m, rng)
        return np.array(matrix(m, dtype=dtype)), np.array(vector(v, dtype=dtype))

    a, b, c = draw(5), draw(5), draw(6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.allclose(a[0], c[0])


@pytest.mark.parametrize("backend, dtype", _backends_dtypes())
def test_compact_full_rank_candidates(backend, dtype):
    d, k, n = 96, 10, 20
    basis = _orthonormal_rows(k, d, dtype, 1)
    r = np.random.default_rng(4)
    cand = r.standard_normal((n + 3, d)).astype(dtype)
    m = _mat(cand, dtype, backend)
    assert OrthogonalVector.orthogonalize_and_compact(_mat(basis, dtype, backend), m, n) == n
    out = np.array(matrix(m, dtype=dtype))
    e_orth, e_basis = _gram_errors(out[:n], basis)
    assert e_orth < 1e-12 and e_basis < 1e-12
    # rows past the requested ones are left alone, and row i spans the basis and candidates 0..i
    assert np.array_equal(out[n:], cand[n:])
    for i in range(n):
        span = np.vstack([basis, cand[: i + 1]])
        coeffs, *_ = np.linalg.lstsq(span.T, out[i], rcond=None)
        assert np.linalg.norm(span.T @ coeffs - out[i]) < 1e-10


@pytest.mark.parametrize("backend, dtype", _backends_dtypes())
def test_compact_rank_deficient_candidates(backend, dtype):
    """Dependent candidates (in the basis' span, repeated, or zero) are dropped, the rest compacted to the front in order."""
    d, k = 32, 6
    basis = _orthonormal_rows(k, d, dtype, 9)
    r = np.random.default_rng(8)
    g0, g1, g2 = (r.standard_normal(d).astype(dtype) for _ in range(3))
    in_span = (r.standard_normal(k) @ basis).astype(dtype)
    cand = np.array([g0, in_span, g1, 2.0 * g0 - 0.5 * g1, np.zeros(d), g2], dtype=dtype)
    m = _mat(cand, dtype, backend)
    assert OrthogonalVector.orthogonalize_and_compact(_mat(basis, dtype, backend), m, len(cand)) == 3
    out = np.array(matrix(m, dtype=dtype))
    e_orth, e_basis = _gram_errors(out[:3], basis)
    assert e_orth < 1e-12 and e_basis < 1e-12
    assert np.all(out[3:] == 0)
    # the kept rows are g0, g1, g2 in that order, orthonormalised
    for i, g in enumerate((g0, g1, g2)):
        span = np.vstack([basis, [g0, g1, g2][: i + 1]])
        coeffs, *_ = np.linalg.lstsq(span.T, out[i], rcond=None)
        assert np.linalg.norm(span.T @ coeffs - out[i]) < 1e-10


@pytest.mark.parametrize("backend, dtype", _backends_dtypes())
def test_compact_more_candidates_than_the_space_holds(backend, dtype):
    d, k, n = 16, 10, 9
    basis = _orthonormal_rows(k, d, dtype, 2)
    cand = np.random.default_rng(3).standard_normal((n, d)).astype(dtype)
    m = _mat(cand, dtype, backend)
    assert OrthogonalVector.orthogonalize_and_compact(_mat(basis, dtype, backend), m, n) == d - k
    out = np.array(matrix(m, dtype=dtype))
    e_orth, e_basis = _gram_errors(out[: d - k], basis)
    assert e_orth < 1e-12 and e_basis < 1e-12
    assert np.all(out[d - k:] == 0)
