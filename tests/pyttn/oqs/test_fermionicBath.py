import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import oqs

import pytest


def gaussian_bath(beta):
    # negligible spectral weight outside the fitted window, so the fitted correlation function can match from t = 0
    return oqs.FermionicBath(lambda w: 0.5 * np.exp(-((w / 4.0) ** 2)), beta=beta)


def fit_error(bath, dk, zk, sigma, t):
    fit = (np.asarray(dk)[None, :] * np.exp(-np.outer(t, np.asarray(zk)))).sum(axis=1)
    return np.max(np.abs(bath.Ct(t, sigma=sigma) - fit))


@pytest.mark.parametrize("sigma", ["+", "-"])
@pytest.mark.parametrize("beta", [1.0, 10.0])
def test_AAA(sigma, beta):
    bath = gaussian_bath(beta)
    t = np.linspace(0, 10, 101)
    dk, zk = bath.expfit(oqs.AAADecomposition(tol=1e-8, K=60, wmin=-40.0, wmax=40.0, Naaa=2000), sigma=sigma)
    assert np.all(np.asarray(zk).real > 1e-6)
    assert fit_error(bath, dk, zk, sigma, t) < 5e-6


@pytest.mark.parametrize("sigma", ["+", "-"])
def test_AAA_tolerance_only(sigma):
    bath = gaussian_bath(1.0)
    t = np.linspace(0, 10, 101)
    dk, zk = bath.expfit(oqs.AAADecomposition(tol=1e-6, wmin=-40.0, wmax=40.0), sigma=sigma)
    assert fit_error(bath, dk, zk, sigma, t) < 5e-5


@pytest.mark.parametrize("sigma", ["+", "-"])
def test_ESPRIT(sigma):
    bath = gaussian_bath(10.0)
    t = np.linspace(0, 10, 101)
    dk, zk = bath.expfit(oqs.ESPRITDecomposition(K=12, tmax=20.0, Nt=2000), sigma=sigma)
    assert fit_error(bath, dk, zk, sigma, t) < 1e-8
