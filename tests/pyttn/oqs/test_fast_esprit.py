import numpy as np
import pytest

from pyttn.oqs.bath_fitting.ESPRIT import ESPRIT, fast_ESPRIT, _hankel_matvec_factory
from pyttn.oqs import ESPRITDecomposition


def _synthetic(t):
    zk = np.array([0.05 + 0.9j, 0.3 - 0.2j, 1.1 + 2.4j, 0.8 + 0.02j])
    dk = np.array([0.7, -0.4 + 0.2j, 0.15j, 0.3])
    return sum(d * np.exp(-z * t) for d, z in zip(dk, zk)), dk, zk


def test_hankel_matvecs_match_dense():
    import scipy.linalg

    rng = np.random.default_rng(0)
    ndata = 257
    c = rng.standard_normal(ndata) + 1j * rng.standard_normal(ndata)
    T = (ndata + 1) // 2
    m, n = T, ndata - T + 1
    Y = scipy.linalg.hankel(c[:T], c[T - 1 :])
    mv, rmv = _hankel_matvec_factory(c, m, n)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    y = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    assert np.allclose(mv(x), Y @ x, atol=1e-10)
    assert np.allclose(rmv(y), Y.conj().T @ y, atol=1e-10)


def test_fast_esprit_recovers_exact_poles():
    t = np.linspace(0, 50, 1201)
    C, dk_true, zk_true = _synthetic(t)
    dt = t[1] - t[0]
    w, nu, fit = fast_ESPRIT(C, 4)
    assert np.max(np.abs(fit - C)) < 1e-10
    assert np.allclose(np.sort_complex(nu / dt), np.sort_complex(zk_true), atol=1e-7)


def test_fast_matches_dense_on_generic_signal():
    # a signal that is NOT exactly a K-exponential sum: both methods must agree on
    # the extracted poles and residual, not merely on exactly-representable input
    t = np.linspace(0, 40, 1601)
    C = np.exp(-0.2 * t) / (1.0 + 0.3 * t) + 0.2j * np.exp(-0.05 * t) * np.cos(1.7 * t)
    wd, nud, fd = ESPRIT(C, 5)
    wf, nuf, ff = fast_ESPRIT(C, 5)
    assert np.max(np.abs(np.sort_complex(nud) - np.sort_complex(nuf))) < 1e-7
    rd, rf = np.max(np.abs(fd - C)), np.max(np.abs(ff - C))
    assert abs(rd - rf) < 1e-5 * max(rd, rf)


def test_decomposition_fast_flag_equivalent():
    t = np.linspace(0, 50, 801)
    C, _, _ = _synthetic(t)

    def Ct(x):
        Cv, _, _ = _synthetic(np.asarray(x))
        return Cv

    slow = ESPRITDecomposition(K=4, tmax=50.0, Nt=801)
    fast = ESPRITDecomposition(K=4, tmax=50.0, Nt=801, fast=True)
    dks, zks, _ = slow(Ct)
    dkf, zkf, _ = fast(Ct)
    assert np.allclose(np.sort_complex(np.ravel(zks)), np.sort_complex(np.ravel(zkf)), atol=1e-7)
    assert np.allclose(np.sort_complex(np.ravel(dks)), np.sort_complex(np.ravel(dkf)), atol=1e-7)


def test_fast_small_problem_fallback():
    # K >= min(shape) - 1 routes through the dense path
    t = np.linspace(0, 5, 13)
    C, _, zk_true = _synthetic(t)
    w, nu, fit = fast_ESPRIT(C, 4)
    assert np.max(np.abs(fit - C)) < 1e-8
