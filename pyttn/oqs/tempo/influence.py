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

"""Discretised influence functional coefficients for TEMPO, the double time integrals of the bath correlation function over the squares and triangles of a uniform time grid."""

from typing import Callable, Optional, Tuple, Union

import numpy as np

__all__ = ["influence_coefficients", "influence_coefficients_exponential"]

# below this |z dt| the closed forms below lose accuracy to cancellation and the series is used
_SMALL = 1e-4


def _eta0_exponential(z: np.ndarray, dt: float) -> np.ndarray:
    """The triangular self coefficient of a single exponential exp(-z u), per unit weight."""
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    small = np.abs(z * dt) < _SMALL
    zs = z[small] * dt
    # int_0^dt (dt - u) exp(-z u) du = dt^2 (1/2 - z dt/6 + (z dt)^2/24 - ...)
    out[small] = dt**2 * (0.5 - zs / 6.0 + zs**2 / 24.0)
    zl = z[~small]
    e = np.exp(-zl * dt)
    out[~small] = dt * (1.0 - e) / zl - (1.0 - e * (1.0 + zl * dt)) / zl**2
    return out


def _etak_exponential(z: np.ndarray, dt: float) -> np.ndarray:
    """The square coefficient of a single exponential, without its exp(-z k dt) factor."""
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    small = np.abs(z * dt) < _SMALL
    zs = z[small] * dt
    # 2 (cosh(z dt) - 1) / z^2 = dt^2 (1 + (z dt)^2/12 + ...)
    out[small] = dt**2 * (1.0 + zs**2 / 12.0)
    zl = z[~small]
    out[~small] = 2.0 * (np.cosh(zl * dt) - 1.0) / zl**2
    return out


def influence_coefficients_exponential(
    dk: np.ndarray, zk: np.ndarray, dt: float, nmemory: int
) -> np.ndarray:
    """Influence coefficients of a correlation function given as a sum of exponentials, evaluated in closed form.

    :param dk: The weights of the exponential fit of C(t).
    :type dk: np.ndarray
    :param zk: The exponents of the exponential fit, C(t) = sum_j dk[j] exp(-zk[j] t).
    :type zk: np.ndarray
    :param dt: The time step of the discretisation.
    :type dt: float
    :param nmemory: The largest memory distance to return a coefficient for.
    :type nmemory: int
    :return: The coefficients eta[0], ..., eta[nmemory].
    :rtype: np.ndarray
    """
    dk = np.atleast_1d(np.asarray(dk, dtype=complex))
    zk = np.atleast_1d(np.asarray(zk, dtype=complex))
    if dk.shape != zk.shape:
        raise ValueError("The exponential fit weights and exponents must have the same shape.")

    eta = np.zeros(nmemory + 1, dtype=complex)
    eta[0] = np.sum(dk * _eta0_exponential(zk, dt))
    square = _etak_exponential(zk, dt)
    for k in range(1, nmemory + 1):
        eta[k] = np.sum(dk * np.exp(-zk * k * dt) * square)
    return eta


def influence_coefficients(
    Ct: Callable[[np.ndarray], np.ndarray],
    dt: float,
    nmemory: int,
    npoints: int = 400,
) -> np.ndarray:
    """Influence coefficients of a correlation function given as a callable on a time grid, the fallback for a bath with no exponential fit.

    :param Ct: The bath correlation function, evaluated on an array of times.
    :type Ct: Callable
    :param dt: The time step of the discretisation.
    :type dt: float
    :param nmemory: The largest memory distance to return a coefficient for.
    :type nmemory: int
    :param npoints: The number of Simpson nodes used per coefficient. (Default: 400)
    :type npoints: int, optional
    :return: The coefficients eta[0], ..., eta[nmemory].
    :rtype: np.ndarray
    """
    from scipy.integrate import simpson

    if npoints % 2 == 0:
        npoints += 1

    eta = np.zeros(nmemory + 1, dtype=complex)

    u = np.linspace(0.0, dt, npoints)
    eta[0] = simpson((dt - u) * np.asarray(Ct(u)), x=u)

    for k in range(1, nmemory + 1):
        # int_0^dt ds int_0^dt ds' C(k dt + s - s') = int_{-dt}^{dt} (dt - |v|) C(k dt + v) dv
        v = np.linspace(-dt, dt, npoints)
        eta[k] = simpson((dt - np.abs(v)) * np.asarray(Ct(k * dt + v)), x=v)
    return eta
