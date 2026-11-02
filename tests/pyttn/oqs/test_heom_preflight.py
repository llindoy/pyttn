import warnings

import numpy as np
import pytest
from scipy.linalg import eigvals, expm

import pyttn
from pyttn import oqs, utils
from pyttn.oqs.heom import HEOMStabilityWarning, bosonic_heom_modes, heom_stability_preflight
from pyttn.simulation import InitialState
from pyttn.ttns.sop import SystemInfo
from pyttn.ttnpp import convert_to_dense

# the two oscillator poles of the Brownian oscillator at beta Lambda = 45, beta Omega = 1, gamma = Omega (bugs.md #18)
ZET = np.array([0.5 + 0.8660254037844386j, 0.5 - 0.8660254037844386j])


def _et_modes(c_scale=1.0):
    """Return the electron-transfer pole pair with c = c_scale c_b, up to the Matsubara folding of the second residue."""
    from_lscan = np.array([12.0805 + 5.97150j, 12.0805 - 5.97150j])
    diff = np.array([13.2037, -13.2037])
    d = from_lscan + diff / 2
    dbar = from_lscan - diff / 2
    c = c_scale * np.sqrt(np.abs(d + dbar) / 2)
    return [(ZET[m], c[m], d[m] / c[m], -dbar[m] / c[m]) for m in range(2)]


def _frozen(mode, dim, sl=1.0, sr=-1.0):
    z, low, rl, rr = mode
    n = np.arange(dim)
    up = np.sqrt(n[1:])
    return np.diag(-z * n) + np.diag(-1j * low * (sl - sr) * up, 1) + np.diag(-1j * (rl * sl + rr * sr) * up, -1)


def test_max_re_is_the_kronecker_sum_and_gauge_independent():
    dims = [14, 9]
    modes = _et_modes()
    mats = [_frozen(m, d) for m, d in zip(modes, dims)]
    full = np.kron(mats[0], np.eye(dims[1])) + np.kron(np.eye(dims[0]), mats[1])
    balanced = heom_stability_preflight(modes, dims, warn=False)
    assert balanced["max_re"] == pytest.approx(eigvals(full).real.max(), abs=1e-6)
    other = heom_stability_preflight(_et_modes(0.7), dims, warn=False)
    assert other["max_re"] == pytest.approx(balanced["max_re"], abs=1e-9)


def test_kappa_is_the_product_of_the_mode_gains():
    dims = [8, 8]
    modes = [(1.0 + 1.0j, 4.0, 0.5, -0.5), (1.0 - 1.0j, 4.0, 0.5, -0.5)]
    report = heom_stability_preflight(modes, dims, warn=False)
    mats = [_frozen(m, d) for m, d in zip(modes, dims)]
    direct = max(np.linalg.norm(expm(t * mats[0]), 2) * np.linalg.norm(expm(t * mats[1]), 2) for t in np.geomspace(1e-3, 10, 400))
    assert report["max_re"] < 0.0
    assert report["kappa"] > 10.0 and report["kappa"] == pytest.approx(direct, rel=0.5)
    assert heom_stability_preflight(modes, dims, y0_norm=10.0, warn=False)["kappa"] == pytest.approx(10.0 * report["kappa"])


def test_warns_on_the_unstable_truncation_of_bug_18():
    with pytest.warns(HEOMStabilityWarning, match="max Re eigenvalue"):
        report = heom_stability_preflight(_et_modes(3.6), [39, 21])
    assert report["max_re"] == pytest.approx(5.80, abs=0.1)


def test_warns_on_gain_only_when_the_gauge_is_bad():
    with pytest.warns(HEOMStabilityWarning, match="round-off gain"):
        heom_stability_preflight(_et_modes(3.6), [60, 60])
    with warnings.catch_warnings():
        warnings.simplefilter("error", HEOMStabilityWarning)
        heom_stability_preflight(_et_modes(1.0), [60, 60])


def test_warn_false_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error", HEOMStabilityWarning)
        heom_stability_preflight(_et_modes(3.6), [39, 21], warn=False)


def _model(eta):
    si = SystemInfo()
    si["q"] = pyttn.tls_mode()
    model = oqs.OQSModel(system_info=si, system_generator=0.0 * pyttn.op("sz", "q"))
    dk, zk = np.array([eta]), np.array([1.0 + 0j])

    class Fixed(oqs.BosonicBath):
        def expfit(self, engine, **kw):
            return dk, zk

    model.add_bath(Fixed(lambda w: w, beta=1.0), pyttn.op("sz", "q"), tag="B")
    return model


def _build(eta, L, **kw):
    opts = oqs.ExpFitOptions(oqs.ESPRITDecomposition(1, tmax=1.0, Nt=10), utils.DepthTruncation(L), degree=2, chi=(4, 4), **kw)
    return oqs.MethodBuilder(_model(eta), oqs.HEOM(opts)).build(chi=(4, 4), initial_state=InitialState.product({"q": 0}), backend="blas")


def test_builder_coefficients_match_the_generator():
    res = _build(30.0 + 0j, 3)
    raw = res.baths["B"]
    dense = np.array(convert_to_dense(res.generator, res.system_modes), dtype=complex)
    assert np.abs(eigvals(-1j * dense).real - raw.preflight["max_re"]).min() < 1e-6


def test_builder_silent_for_stable_and_can_be_disabled():
    with warnings.catch_warnings():
        warnings.simplefilter("error", HEOMStabilityWarning)
        assert "kappa" in _build(0.5 + 0j, 6).baths["B"].preflight
        res = _build(30.0 + 0j, 3, preflight=False)
    assert not hasattr(res.baths["B"], "preflight")


def test_preflight_leaves_the_generator_unchanged():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HEOMStabilityWarning)
        on = _build(30.0 + 0j, 3)
    off = _build(30.0 + 0j, 3, preflight=False)
    assert np.array_equal(np.array(convert_to_dense(on.generator, on.system_modes)), np.array(convert_to_dense(off.generator, off.system_modes)))


def test_bosonic_modes_real_exponent_uses_one_mode():
    modes = bosonic_heom_modes([[2.0 + 0j]], [[1.0 + 0j]], ado_scaling="none")
    assert modes == [(1.0 + 0j, 2.0 + 0j, 2.0 + 0j, -2.0 + 0j)]
