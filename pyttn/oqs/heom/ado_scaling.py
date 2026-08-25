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
    :math:`|z_k|` varies strongly across the expansion.

``"damping"``
    :math:`\\lambda_k = (|d_k| / |\\mathrm{Re}\\,z_k|)^{p}` -- the
    pseudomode-informed choice, and the default.  In the pseudomode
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


import numpy as np

__all__ = ["ado_scaling_factors", "ADO_SCALING_STRATEGIES"]

ADO_SCALING_STRATEGIES = ("shi", "balance", "damping", "none")


def ado_scaling_factors(
    dks: np.ndarray,
    zks: np.ndarray,
    strategy: str = "damping",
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
        ``"balance"``, ``"none"``; defaults to ``"damping"``.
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
