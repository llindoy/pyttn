import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np



from pyttn import oqs
from numba import jit

import pytest


@pytest.mark.parametrize("beta, expected_error", [(None, 0.0008), (1, 0.0008)])
def test_orthopol(beta, expected_error):
    dt = 0.005
    tmax = 10
    alpha = 0.1
    wc = 5
    s = 1
    Nb = 200
    Nw = 10

    nstep = int(tmax / dt) + 1
    t = np.arange(nstep + 1) * dt

    # setup the function for evaluating the exponential cutoff spectral density
    @jit(nopython=True)
    def J(w):
        return np.abs(
            np.pi / 2 * alpha * wc * np.power(w / wc, s) * np.exp(-np.abs(w / wc))
        ) * np.where(w > 0, 1.0, -1.0)

    # set up the open quantum system bath object
    bath = oqs.BosonicBath(J, beta=beta)

    g, w = bath.discretise(
        oqs.OrthopolDiscretisation(Nb, bath.find_wmin(Nw * wc), Nw * wc)
    )
    fitbath = oqs.DiscreteBosonicBath(g, w)
    res = np.abs(bath.Ct(t) - fitbath.Ct(t))
    maxerr = np.max(res)
    assert maxerr < expected_error


@pytest.mark.parametrize("beta, expected_error", [(None, 0.03)])
def test_density(beta, expected_error):
    dt = 0.005
    tmax = 10
    alpha = 0.1
    wc = 5
    s = 1
    Nb = 2000
    Nw = 10

    nstep = int(tmax / dt) + 1
    t = np.arange(nstep + 1) * dt

    # setup the function for evaluating the exponential cutoff spectral density
    @jit(nopython=True)
    def J(w):
        return np.abs(
            np.pi / 2 * alpha * wc * np.power(w / wc, s) * np.exp(-np.abs(w / wc))
        ) * np.where(w > 0, 1.0, -1.0)

    # set up the open quantum system bath object
    bath = oqs.BosonicBath(J, beta=beta)

    g, w = bath.discretise(
        oqs.DensityDiscretisation(Nb, bath.find_wmin(Nw * wc), Nw * wc)
    )
    fitbath = oqs.DiscreteBosonicBath(g, w)
    res = np.abs(bath.Ct(t) - fitbath.Ct(t))
    maxerr = np.max(res)
    assert maxerr < expected_error


@pytest.mark.parametrize("beta, expected_error", [(None, 0.0015), (1, 0.0007)])
def test_AAA(beta, expected_error):
    dt = 0.005
    tmax = 10
    alpha = 0.1
    wc = 5
    s = 1
    Nb = 30
    Nw = 10
    tol = 1e-13

    nstep = int(tmax / dt) + 1
    t = np.arange(nstep + 1) * dt

    # setup the function for evaluating the exponential cutoff spectral density
    @jit(nopython=True)
    def J(w):
        return np.abs(
            np.pi / 2 * alpha * wc * np.power(w / wc, s) * np.exp(-np.abs(w / wc))
        ) * np.where(w > 0, 1.0, -1.0)

    # set up the open quantum system bath object
    bath = oqs.BosonicBath(J, beta=beta)

    dk, zk = bath.expfit(
        oqs.AAADecomposition(tol=tol, K=Nb, wmin=-Nw * wc, wmax=Nw * wc)
    )
    fitbath = oqs.ExpFitBosonicBath(dk, zk)
    res = np.abs(bath.Ct(t) - fitbath.Ct(t))
    maxerr = np.max(res)
    assert maxerr < expected_error


@pytest.mark.parametrize("beta, expected_error", [(None, 2e-6), (1, 3e-6)])
def test_ESPRIT(beta, expected_error):
    dt = 0.01
    tmax = 5
    alpha = 0.1
    wc = 5
    s = 1
    Nb = 10

    nstep = int(tmax / dt) + 1
    t = np.arange(nstep + 1) * dt

    # setup the function for evaluating the exponential cutoff spectral density
    @jit(nopython=True)
    def J(w):
        return np.abs(
            np.pi / 2 * alpha * wc * np.power(w / wc, s) * np.exp(-np.abs(w / wc))
        ) * np.where(w > 0, 1.0, -1.0)

    # set up the open quantum system bath object
    bath = oqs.BosonicBath(J, beta=beta)

    dk, zk = bath.expfit(oqs.ESPRITDecomposition(K=Nb, tmax=nstep * dt, Nt=nstep))
    fitbath = oqs.ExpFitBosonicBath(dk, zk)
    res = np.abs(bath.Ct(t) - fitbath.Ct(t))
    maxerr = np.max(res)
    assert maxerr < expected_error


def test_reorganisation_energy_ohmic():
    # for J(w) = (pi/2)*alpha*wc*(w/wc)*exp(-w/wc), the reorganisation energy
    # lambda = (1/pi) int_0^inf J(w)/w dw has the closed form alpha*wc/2.
    alpha = 1.25
    wc = 5.0

    def J(w):
        return np.abs(np.pi / 2 * alpha * wc * (w / wc) * np.exp(-np.abs(w / wc))) * np.where(w > 0, 1.0, -1.0)

    bath = oqs.BosonicBath(J, beta=None)
    lam = bath.reorganisation_energy()
    assert np.abs(lam - alpha * wc / 2) < 1e-8


def test_reorganisation_energy_truncated_matches_bounds():
    alpha = 1.0
    wc = 5.0

    def J(w):
        return np.abs(np.pi / 2 * alpha * wc * (w / wc) * np.exp(-np.abs(w / wc))) * np.where(w > 0, 1.0, -1.0)

    bath = oqs.BosonicBath(J, beta=None)
    lam_full = bath.reorganisation_energy()
    lam_truncated = bath.reorganisation_energy(wmax=8 * wc)
    # truncating the integration range should give a slightly smaller, but close, value
    assert lam_truncated < lam_full
    assert np.abs(lam_truncated - lam_full) < 0.01 * lam_full


def test_reorganisation_energy_debye_shortcut():
    debye = oqs.DebyeSpectralDensity(Lambda=3.7, wc=5.0)
    bath = oqs.BosonicBath(debye, beta=None)
    assert bath.reorganisation_energy() == pytest.approx(3.7)


def _giant_atom_bath(tau=3 * np.pi, alpha=0.02, wc=5.0):
    return oqs.BosonicBath(lambda w: 2 * np.pi * alpha * np.abs(w) * np.exp(-np.abs(w) / wc) * (1 + np.cos(w * tau)) * np.where(w > 0, 1.0, 0.0), beta=None)


def _exact_Ct(bath, wmax, t, nodes=400001):
    w = np.linspace(0.0, wmax, nodes)
    Sw = bath.Sw(w)
    return np.array([np.trapezoid(Sw * np.exp(-1j * w * ti), w) for ti in t]) / np.pi


def test_stieltjes_oscillatory_density():
    """The density that hangs the moment based construction, integrated to well below the discrete recurrence."""
    bath = _giant_atom_bath()
    t = np.linspace(0, 24, 49)
    exact = _exact_Ct(bath, 15.0, t)
    g, w = bath.discretise(oqs.StieltjesDiscretisation(200, 0.0, 15.0))
    assert np.max(np.abs(oqs.DiscreteBosonicBath(g, w).Ct(t) - exact)) < 1e-8 * abs(exact[0])
    assert np.all(np.isfinite(g)) and np.all(np.diff(np.abs(w)) >= 0)


@pytest.mark.parametrize("beta, tol", [(None, 1e-3), (1, 3e-3)])
def test_stieltjes_matches_orthopol(beta, tol):
    wc = 5.0
    bath = oqs.BosonicBath(lambda w: np.abs(np.pi / 2 * 0.1 * wc * (w / wc) * np.exp(-np.abs(w / wc))) * np.where(w > 0, 1.0, -1.0), beta=beta)
    wmin = bath.find_wmin(10 * wc)
    t = np.linspace(0, 5, 51)
    a = oqs.DiscreteBosonicBath(*bath.discretise(oqs.OrthopolDiscretisation(100, wmin, 10 * wc))).Ct(t)
    b = oqs.DiscreteBosonicBath(*bath.discretise(oqs.StieltjesDiscretisation(100, wmin, 10 * wc))).Ct(t)
    assert np.max(np.abs(a - b)) < tol * abs(a[0])


@pytest.mark.parametrize("frequency", ["centre", "centroid"])
def test_uniform_conserves_total_weight_and_reaches_recurrence(frequency):
    bath = _giant_atom_bath()
    g, w = bath.discretise(oqs.UniformDiscretisation(240, 0.0, 15.0, frequency=frequency))
    t = np.linspace(0, 48, 97)
    exact = _exact_Ct(bath, 15.0, t)
    assert abs(np.sum(g**2) - exact[0].real) < 1e-10 * exact[0].real
    assert np.max(np.abs(oqs.DiscreteBosonicBath(g, w).Ct(t) - exact)) < 1e-2 * abs(exact[0])


def test_uniform_exact_recurrence_of_cell_centres():
    bath = _giant_atom_bath()
    g, w = bath.discretise(oqs.UniformDiscretisation(100, 0.0, 15.0))
    assert np.allclose(np.diff(np.sort(w)), 0.15)
    period = 2 * np.pi / 0.15
    disc = oqs.DiscreteBosonicBath(g, w)
    # with half-integer cell centres the correlation function changes sign after one period
    assert abs(disc.Ct(np.array([period]))[0] + disc.Ct(np.array([0.0]))[0]) < 1e-10
