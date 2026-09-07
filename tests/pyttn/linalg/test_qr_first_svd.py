"""Tests for the cuda QR-first tall skinny SVD (unit G-svd), through ``pyttn._svd_selftest``.

The cuda engine (``ttnpp/linalg/decompositions/singular_value_decomposition/
singular_value_decomposition_cuda.cuh``) factorises an eligible tall economy matrix
as ``A = Q R`` (Householder ``geqrf``), ``R = U_R S V^H`` (small SVD) and
``U = Q U_R`` (``ormqr``) instead of bidiagonalising the whole matrix with
``cusolverDn gesvd``; and in ``qr_only`` mode stops after the QR, returning ``Q``
in the ``U`` slot, ``R`` in the ``Vh`` slot and a norm preserving placeholder in
``S`` (``s_valid == False``).  These tests pin down, on random and on
ill-conditioned matrices (singular values spanning 1e-16..1):

* the orthogonality of ``U`` and ``V``, the reconstruction residual, and the
  agreement of the singular values with the whole-matrix ``gesvd`` path and with
  the exact spectrum the ill-conditioned matrices are built from;
* that ``qr_only`` returns an orthonormal ``Q`` with ``Q R == A`` and an upper
  triangular ``R``, and preserves ``sum(S**2) == ||A||_F**2``;
* that the request degrades correctly where it must (a wide matrix, a matrix
  below the aspect threshold, the blas backend).

The selftest module is opt-in (``PYTTN_BUILD_SELFTEST=1``); everything here is
skipped without it, and the cuda tests without a device.
"""

import numpy as np
import pytest

_svd = pytest.importorskip(
    "pyttn._svd_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

_CUDA_BUILT = bool(getattr(_svd, "cuda_built", False))


def _cuda_available():
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_svd.cuda_device_available())
    except Exception:
        return False


requires_cuda = pytest.mark.skipif(not _cuda_available(), reason="cuda backend not built or no cuda device")

# cusolver side shapes: the row major m x n input is what the orthogonality sweeps
# hand the engine (m = the node's dimen, n = its hrank)
SHAPES = [(1024, 16), (1024, 256), (65536, 16), (65536, 256)]
DTYPES = ["float64", "complex128"]


def _run(A, backend, mode, compute_full=False, reps=1):
    if np.iscomplexobj(A):
        return _svd.svd_run_complex(np.ascontiguousarray(A), backend, mode, compute_full, reps)
    return _svd.svd_run_real(np.ascontiguousarray(A), backend, mode, compute_full, reps)


def _random(m, n, dtype, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    if dtype == "complex128":
        A = A + 1j * rng.standard_normal((m, n))
    return A.astype(dtype)


def _ill_conditioned(m, n, dtype, seed):
    """A = Q1 diag(s) Q2^H with s log-spaced over [1e-16, 1]; returns (A, s)."""
    rng = np.random.default_rng(seed)
    G1 = rng.standard_normal((m, n))
    G2 = rng.standard_normal((n, n))
    if dtype == "complex128":
        G1 = G1 + 1j * rng.standard_normal((m, n))
        G2 = G2 + 1j * rng.standard_normal((n, n))
    Q1, _ = np.linalg.qr(G1)
    Q2, _ = np.linalg.qr(G2)
    s = np.logspace(-16, 0, n)[::-1]
    A = (Q1 * s) @ Q2.conj().T
    return A.astype(dtype), s


def _orth_err(X):
    """||X^H X - I||_2 for a matrix with orthonormal columns."""
    n = X.shape[1]
    return float(np.linalg.norm(X.conj().T @ X - np.eye(n), 2))


def _residual(A, U, S, Vh):
    return float(np.linalg.norm(A - (U * S) @ Vh) / np.linalg.norm(A))


def _check_svd(A, r, ref_s=None, exact_s=None):
    """The (U, S, Vh) triple is a valid economy SVD of A, agreeing with the references."""
    m, n = A.shape
    U, S, Vh = r["U"], r["S"], r["Vh"]
    assert r["s_valid"] is True
    assert U.shape == (m, n) and S.shape == (n,) and Vh.shape == (n, n)
    # the orthogonality error of a Householder QR followed by a small SVD grows like
    # sqrt(m) eps, as does gesvd's; 1e-13 covers both at every shape tested here
    assert _orth_err(U) < 1e-13, f"U orthogonality {_orth_err(U):.3e}"
    assert _orth_err(Vh.conj().T) < 1e-13, f"V orthogonality {_orth_err(Vh.conj().T):.3e}"
    assert _residual(A, U, S, Vh) < 1e-13, f"residual {_residual(A, U, S, Vh):.3e}"
    assert np.all(np.diff(S) <= 0), "singular values not descending"
    smax = S[0]
    if ref_s is not None:
        assert np.max(np.abs(S - ref_s)) < 1e-13 * smax, f"max |S - S_gesvd| = {np.max(np.abs(S - ref_s)):.3e}"
    if exact_s is not None:
        # every backward stable SVD perturbs A by ~eps ||A||, so a singular value is
        # only accurate to eps * smax in ABSOLUTE terms: relative 1e-8 is the most one
        # can ask of the values above 1e-6 smax, and the tail is checked absolutely
        assert np.max(np.abs(S - exact_s)) < 1e-13 * smax
        big = exact_s > 1e-6 * smax
        assert np.max(np.abs(S[big] - exact_s[big]) / exact_s[big]) < 1e-8


# ---------------------------------------------------------------------------
#  exactness of the QR-first SVD against gesvd and against the exact spectrum
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n", SHAPES)
def test_qr_first_matches_gesvd_random(m, n, dtype):
    A = _random(m, n, dtype, seed=m * 7 + n)
    ref = _run(A, "cuda", "gesvd")
    _check_svd(A, ref)
    qr = _run(A, "cuda", "qr_first")
    _check_svd(A, qr, ref_s=ref["S"])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n", SHAPES)
def test_qr_first_matches_gesvd_ill_conditioned(m, n, dtype):
    A, s_exact = _ill_conditioned(m, n, dtype, seed=m * 11 + n)
    ref = _run(A, "cuda", "gesvd")
    _check_svd(A, ref, exact_s=s_exact)
    qr = _run(A, "cuda", "qr_first")
    _check_svd(A, qr, ref_s=ref["S"], exact_s=s_exact)


# ---------------------------------------------------------------------------
#  the QR-only route
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n", SHAPES)
def test_qr_only_returns_q_and_r(m, n, dtype):
    A = _random(m, n, dtype, seed=m * 13 + n)
    r = _run(A, "cuda", "qr_only")
    Q, R, S = r["U"], r["Vh"], r["S"]
    assert r["s_valid"] is False
    assert Q.shape == (m, n) and R.shape == (n, n) and S.shape == (n,)
    assert _orth_err(Q) < 1e-13, f"Q orthogonality {_orth_err(Q):.3e}"
    assert np.linalg.norm(np.tril(R, -1)) == 0.0, "R is not upper triangular"
    rel = float(np.linalg.norm(A - Q @ R) / np.linalg.norm(A))
    assert rel < 1e-13, f"||A - Q R|| / ||A|| = {rel:.3e}"
    # the placeholder preserves the sum of squares - the one population statistic a
    # subspace expansion reads before checking the bond's capacity
    fro2 = float(np.linalg.norm(A) ** 2)
    assert abs(float(np.sum(S**2)) - fro2) < 1e-12 * fro2
    assert np.all(S > 0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_qr_only_ill_conditioned_keeps_small_directions(dtype):
    """Q R = A holds to full precision even when A's small singular values are at eps:
    the Householder QR does not lose them the way a Cholesky QR would."""
    m, n = 65536, 256
    A, s_exact = _ill_conditioned(m, n, dtype, seed=3)
    r = _run(A, "cuda", "qr_only")
    Q, R = r["U"], r["Vh"]
    assert _orth_err(Q) < 1e-13
    assert float(np.linalg.norm(A - Q @ R) / np.linalg.norm(A)) < 1e-13
    # the singular values of R are those of A
    sR = np.linalg.svd(R, compute_uv=False)
    assert np.max(np.abs(sR - s_exact)) < 1e-13 * s_exact[0]


# ---------------------------------------------------------------------------
#  where the request must degrade
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_qr_only_on_wide_matrix_degrades_to_full_svd(dtype):
    """A wide row major input puts Q in the RIGHT factor, so qr_only is refused and a
    full (QR-first) SVD with valid singular values is returned instead."""
    m, n = 256, 4096
    A = _random(m, n, dtype, seed=5)
    r = _run(A, "cuda", "qr_only")
    assert r["s_valid"] is True
    U, S, Vh = r["U"], r["S"], r["Vh"]
    assert U.shape == (m, m) and S.shape == (m,) and Vh.shape == (m, n)
    assert _orth_err(U) < 1e-13 and _orth_err(Vh.conj().T) < 1e-13
    assert _residual(A, U, S, Vh) < 1e-13
    ref = _run(A, "cuda", "gesvd")
    assert np.max(np.abs(S - ref["S"])) < 1e-13 * S[0]


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_square_matrix_below_aspect_threshold(dtype):
    """m == n is below the m >= 1.5 n threshold: every mode is the plain gesvd."""
    n = 256
    A = _random(n, n, dtype, seed=9)
    ref = _run(A, "cuda", "gesvd")
    for mode in ("qr_first", "qr_only"):
        r = _run(A, "cuda", mode)
        assert r["s_valid"] is True
        _check_svd(A, r, ref_s=ref["S"])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["gesvd", "qr_first", "qr_only"])
def test_blas_backend_ignores_mode(dtype, mode):
    """The blas engine has no mode aware entry: every mode is its LAPACK gesvd and the
    singular values are always valid."""
    m, n = 1024, 64
    A, s_exact = _ill_conditioned(m, n, dtype, seed=17)
    r = _run(A, "blas", mode)
    _check_svd(A, r, exact_s=s_exact)
