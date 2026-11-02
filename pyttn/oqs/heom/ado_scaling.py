# This files is part of the pyTTN package.
# (C) Copyright 2025 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

"""Scaling of the auxiliary density operator (ADO) basis in the HEOM generator.

The HEOM generator is strongly NON-NORMAL: the tier-lowering and tier-raising
couplings enter with coefficients of very different magnitude whenever the
correlation-function expansion has large weights :math:`|d_k|`.  A non-normal
generator can drive transient growth of :math:`\\|\\Psi\\|` even when every
eigenvalue has non-positive real part, and in a tensor-network representation
that growth is unbounded in practice: observables are ratios in which it
cancels until it exhausts double precision, at which point the dynamics are
destroyed with no prior warning in any recorded quantity.

The remedy is a rescaling of the ADO basis,

.. math::
    \\tilde\\rho_{\\mathbf n} = \\rho_{\\mathbf n} \\prod_k \\lambda_k^{-n_k},

which is a similarity (gauge) transformation of the equations of motion: it
leaves the spectrum of the generator unchanged, but redistributes weight
between the raising and lowering couplings so that the generator becomes
closer to normal.  In the second-quantised form used here it acts as

.. math::
    a_k \\to \\lambda_k a_k, \\qquad a_k^\\dagger \\to \\lambda_k^{-1} a_k^\\dagger,

which preserves :math:`[a_k, a_k^\\dagger] = 1`.

Strategies
----------
``"shi"``
    :math:`\\lambda_k = |d_k|^{p}` with ``power`` :math:`p` (default 1/2),
    the generalisation of the standard Shi rescaling
    :math:`\\rho_{\\mathbf n} / \\sqrt{\\prod_k n_k! |c_k|^{n_k}}` -- the
    :math:`n_k!` part is already carried by the :math:`\\sqrt{n}` matrix
    elements of :math:`a, a^\\dagger`, leaving the :math:`|c_k|^{n_k}` part to
    be supplied here.  Applied ONLY where :math:`|d_k| > threshold`: for
    coefficients of order unity the transformation is a no-op at best and can
    worsen conditioning at worst, and the instability is driven by the large
    weights.

``"balance"``
    :math:`\\lambda_k = (|d_k| / |z_k|)^{p}`, balancing the coupling against
    the tier energy rather than against unity.  Differs from ``"shi"`` where
    :math:`|z_k|` varies strongly across the expansion.  The default: of the rescalings it kept
    the strongly coupled sub-ohmic spin-boson HEOM stable where ``"shi"`` did not.

``"damping"``
    :math:`\\lambda_k = (|d_k| / |\\mathrm{Re}\\,z_k|)^{p}` -- the
    pseudomode-informed choice.  In the pseudomode
    representation of the same bath the damping of mode :math:`k` enters as a
    dissipator of rate :math:`g_k = \\mathrm{Re}\\,z_k`, so a mode driven at
    :math:`|d_k|` settles at a tier occupation of order :math:`|d_k|/g_k`;
    rescaling by that factor flattens the stationary tier profile, which is
    what makes the pseudomode form numerically stable where HEOM is not.

    Unlike the Bogoliubov transformation actually relating the two
    representations, this stays DIAGONAL in the mode index, so
    :math:`\\lambda_k^{n_k}` acts trivially on :math:`n_k = 0` and the physical
    density matrix -- hence :math:`\\mathrm{Tr}[\\rho]` -- is preserved
    identically.  Pseudomode's mode mixing is precisely what costs it trace
    conservation (measured: 31% loss by :math:`t = 40` where HEOM holds the
    trace to :math:`10^{-5}`), so the scale is borrowed without the mixing.

    Measured across the s-scan, :math:`\\max_k |d_k/\\mathrm{Re}\\,z_k|` separates
    every unstable case (:math:`\\gtrsim 10^2`) from every stable one
    (:math:`\\lesssim 2`), while :math:`\\max_k |d_k|` does not discriminate at
    all -- so it also serves as a cheap pre-flight diagnostic.

``"none"``
    No rescaling; the original equations of motion.

Only the magnitude is used: a phase in :math:`\\lambda_k` would rotate the
couplings without changing their relative size, and gains nothing.
"""


import time
import warnings

import numpy as np
from scipy.linalg import eigvals, expm

__all__ = ["ado_scaling_factors", "ADO_SCALING_STRATEGIES", "HEOMStabilityWarning", "bosonic_heom_modes", "heom_stability_preflight"]

ADO_SCALING_STRATEGIES = ("shi", "balance", "damping", "none")


def ado_scaling_factors(
    dks: np.ndarray,
    zks: np.ndarray,
    strategy: str = "balance",
    power: float = 0.5,
    threshold: float = 1.0,
    minimum: float = 1e-8,
    maximum: float = 1e8,
) -> list:
    """Per-mode ADO scaling factors :math:`\\lambda_k`.

    :param dks: Coefficients of the bath correlation function expansion, in the
        same nested (per-term) layout the generator receives.
    :type dks: np.ndarray
    :param zks: Exponents of the expansion, same layout as ``dks``.
    :type zks: np.ndarray
    :param strategy: Scaling strategy, one of ``"damping"``, ``"shi"``,
        ``"balance"``, ``"none"``; defaults to ``"balance"``.
    :type strategy: str, optional
    :param power: Exponent :math:`p` applied to the scaling ratio, defaults to
        0.5 (the standard square-root form).
    :type power: float, optional
    :param threshold: Only rescale modes with :math:`|d_k| >` this, defaults to
        1.0.  Modes at or below it get :math:`\\lambda_k = 1`.
    :type threshold: float, optional
    :param minimum: Floor on :math:`\\lambda_k`, guarding against a vanishing
        coefficient producing a singular transformation, defaults to 1e-8.
    :type minimum: float, optional
    :param maximum: Ceiling on :math:`\\lambda_k`, defaults to 1e8.
    :type maximum: float, optional
    :return: Nested list of scaling factors matching the layout of ``dks``.
    :rtype: list
    """
    if strategy not in ADO_SCALING_STRATEGIES:
        raise ValueError(
            f"Unknown ADO scaling strategy '{strategy}'; expected one of "
            f"{ADO_SCALING_STRATEGIES}."
        )

    out = []
    for dk, zk in zip(dks, zks):
        row = []
        for d, z in zip(np.atleast_1d(dk), np.atleast_1d(zk)):
            ad = abs(complex(d))
            az = abs(complex(z))
            if strategy == "none":
                row.append(1.0)
                continue
            # The threshold applies to the RATIO THE STRATEGY USES, not to
            # |d_k| in every case.  The mode that destabilises the small-s
            # finite-T fits has |d_k| ~ 0.8 (below any sensible |d| threshold)
            # but |z_k| ~ 7e-4, hence |d/z| ~ 1e3: keying the test on |d_k|
            # alone leaves precisely the offending mode unscaled.
            if strategy == "shi":
                ratio = ad
            elif strategy == "damping":
                rz = abs(complex(z).real)
                ratio = ad / rz if rz > 0 else ad / az if az > 0 else ad
            else:  # "balance"
                ratio = ad / az if az > 0 else ad
            if ratio <= threshold:
                row.append(1.0)
                continue
            lam = ratio ** power
            row.append(float(min(max(lam, minimum), maximum)))
        out.append(row)
    return out


class HEOMStabilityWarning(UserWarning):
    """Warning category of heom_stability_preflight."""


def bosonic_heom_modes(dks, zks, ado_scaling="balance", ado_scaling_power=0.5, ado_scaling_threshold=1.0, ado_scaling_maximum=1e8) -> list:
    """Return the (z, lowering, raising_left, raising_right) coefficients of each mode of add_bosonic_heom_bath_generator for a Hermitian coupling.

    :param dks: The nested per-term mode coefficients of the generator
    :type dks: list
    :param zks: The nested per-term mode exponents of the generator
    :type zks: list
    :param ado_scaling: The ADO rescaling strategy (Default: "balance")
    :type ado_scaling: str, optional
    :param ado_scaling_power: The exponent of the ADO rescaling (Default: 0.5)
    :type ado_scaling_power: float, optional
    :param ado_scaling_threshold: The ratio below which a mode is not rescaled (Default: 1.0)
    :type ado_scaling_threshold: float, optional
    :param ado_scaling_maximum: The largest ADO rescaling factor (Default: 1e8)
    :type ado_scaling_maximum: float, optional
    :return: One coefficient tuple per primitive mode, in generator order
    :rtype: list
    """
    lams = ado_scaling_factors(dks, zks, strategy=ado_scaling, power=ado_scaling_power, threshold=ado_scaling_threshold, maximum=ado_scaling_maximum)
    modes = []
    for dk, zk, lam in zip(dks, zks, lams):
        if len(dk) == 1:
            modes.append((zk[0], dk[0] * lam[0], dk[0] / lam[0], -np.conj(dk[0]) / lam[0]))
        else:
            modes.append((zk[0], dk[0] * lam[0], dk[0] / lam[0], 0.0))
            modes.append((zk[1], dk[1] * lam[1], 0.0, -dk[1] / lam[1]))
    return modes


def heom_stability_preflight(modes, dims, s_left=1.0, s_right=-1.0, y0_norm=1.0, gain_threshold=1.0, unit_roundoff=1e-16, warn=True) -> dict:
    """Estimate the instability and round-off gain of a truncated bosonic HEOM with the system frozen in one coherence, warning but changing nothing.

    :param modes: The (z, lowering, raising_left, raising_right) coefficients of each mode
    :type modes: list
    :param dims: The truncated dimension of each mode
    :type dims: list
    :param s_left: The coupling eigenvalue acting from the left (Default: 1.0)
    :type s_left: float, optional
    :param s_right: The coupling eigenvalue acting from the right (Default: -1.0)
    :type s_right: float, optional
    :param y0_norm: The norm of the initial ADO vector (Default: 1.0)
    :type y0_norm: float, optional
    :param gain_threshold: The value of kappa times unit_roundoff above which the gain warning is issued (Default: 1.0)
    :type gain_threshold: float, optional
    :param unit_roundoff: The relative round-off per step (Default: 1e-16)
    :type unit_roundoff: float, optional
    :param warn: Whether to issue HEOMStabilityWarning (Default: True)
    :type warn: bool, optional
    :return: The per-mode and total max Re eigenvalue, the gain kappa = y0_norm max_t ||exp(tA)||, and the wall time in seconds
    :rtype: dict
    """
    t0 = time.perf_counter()
    delta = s_left - s_right
    mats, balanced = [], []
    for (z, low, rl, rr), dim in zip(modes, dims):
        n = np.arange(dim)
        up = np.sqrt(n[1:])
        lower, raising = -1j * low * delta * up, -1j * (rl * s_left + rr * s_right) * up
        mats.append(np.diag(-z * n) + np.diag(lower, 1) + np.diag(raising, -1))
        # exactly the same spectrum with no dependence on the ADO gauge
        sym = np.sqrt(lower.astype(complex) * raising)
        balanced.append(np.diag(-z * n) + np.diag(sym, 1) + np.diag(sym, -1))
    # the frozen generator is a Kronecker sum: eigenvalues add over the modes and propagator norms multiply
    mode_max_re = np.array([eigvals(b).real.max() for b in balanced])
    max_re = float(mode_max_re.sum())
    tstart = 1.0 / max(np.abs(m).sum(axis=0).max() for m in mats)
    tend = 10.0 / min(abs(float(np.real(m[0]))) for m in modes)
    nt = int(np.clip(np.ceil(np.log2(tend / tstart)), 1, 40)) + 1
    log_norms = np.zeros((len(mats), nt))
    for i, m in enumerate(mats):
        prop, log_scale = expm(tstart * m), 0.0
        for j in range(nt):
            norm = max(np.linalg.norm(prop, 2), 1e-300)
            log_norms[i, j] = log_scale + np.log(norm)
            log_scale = 2.0 * log_norms[i, j]
            prop = prop / norm
            prop = prop @ prop
    kappa = float(y0_norm * np.exp(min(log_norms.sum(axis=0).max(), 700.0)))
    if warn and max_re > 1e-10 * max(abs(m[0]) for m in modes):
        warnings.warn(f"HEOM preflight: the truncated hierarchy has max Re eigenvalue {max_re:.3g} > 0 with the system frozen, dims {list(dims)}; ADO scaling cannot fix this, change the depth or the fit.", HEOMStabilityWarning, stacklevel=2)
    elif warn and kappa * unit_roundoff > gain_threshold:
        warnings.warn(f"HEOM preflight: round-off gain kappa = {kappa:.3g}, kappa eps = {kappa * unit_roundoff:.3g} > {gain_threshold:g}, dims {list(dims)}; a different ADO scaling may help.", HEOMStabilityWarning, stacklevel=2)
    return dict(mode_max_re=mode_max_re, max_re=max_re, mode_kappa=np.exp(np.minimum(log_norms.max(axis=1), 700.0)), kappa=kappa, wall=time.perf_counter() - t0)
