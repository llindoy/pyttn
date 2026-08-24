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

"""
Detection and refinement of the slow classical poles of a sum-of-exponential
bath correlation function.  Identifies any near imaginary poles and makes them
purely imaginary refitting the rest of the C(t).
"""

from typing import Callable, Optional, Union

import numpy as np

__all__ = ["refine_poles", "classical_pole_mask"]


def classical_pole_mask(
    zk: np.ndarray,
    dks: Optional[np.ndarray] = None,
    imag_tol: float = 0.25,
    window: Optional[float] = None,
    weight_tol: Optional[float] = None,
) -> np.ndarray:
    """Select the slow classical poles of a decomposition.

    :param zk: Exponents of the sum-of-exponential decomposition.
    :type zk: np.ndarray
    :param dks: Coefficients, required only when ``weight_tol`` is given,
        defaults to None.
    :type dks: np.ndarray, optional
    :param imag_tol: Tolernace for determining if a pole is imaginary
    :type imag_tol: float, optional
    :param window: Propagation window
    :type window: float, optional
    :param weight_tol: A tolerance for weighting only poles that are problematic for HEOM
    :type weight_tol: float, optional
    :return: Boolean array, True where the pole is a slow classical one.
    :rtype: np.ndarray
    """
    zk = np.atleast_1d(np.asarray(zk))
    re = np.real(zk)
    im = np.imag(zk)
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = np.abs(im) <= imag_tol * np.abs(re)
    mask &= np.abs(re) > 0.0
    if window is not None:
        mask &= np.abs(re) * float(window) <= 1.0
    if weight_tol is not None:
        if dks is None:
            raise ValueError("weight_tol requires the coefficients dks")
        d = np.atleast_1d(np.asarray(dks))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.abs(d) / np.abs(re)
        mask &= np.nan_to_num(ratio, nan=0.0, posinf=np.inf) >= weight_tol
    return mask


def _fit_coefficients(zk: np.ndarray, t: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Least-squares coefficients for fixed exponents.

    With the exponents held fixed the model is LINEAR in the coefficients, so
    this is a single well-conditioned lstsq rather than an optimisation -- the
    step that repairs the fit after a pole has been moved onto the real axis.
    """
    A = np.exp(-np.outer(t, zk))
    d, *_ = np.linalg.lstsq(A, C, rcond=None)
    return d


def _max_error(dk: np.ndarray, zk: np.ndarray, t: np.ndarray, C: np.ndarray) -> float:
    return float(np.max(np.abs(np.exp(-np.outer(t, zk)) @ dk - C)))


def _joint_refit(dk, zk, mask, t, C):
    """Refit EVERY coefficient and EVERY exponent, with Re z constrained >= 0.
    """
    from scipy.optimize import least_squares

    n = len(dk)
    free = np.flatnonzero(~mask)          # poles allowed a complex exponent
    nf = len(free)
    imd = np.arange(n)

    def unpack(p):
        z = p[:n].astype(np.complex128)
        d = p[n:2 * n].astype(np.complex128)
        z[free] = z[free] + 1j * p[2 * n:2 * n + nf]
        d[imd] = d[imd] + 1j * p[2 * n + nf:]
        return d, z

    def pack(d, z):
        return np.concatenate([np.real(z), np.real(d),
                               np.imag(z[free]), np.imag(d[imd])])

    def resid(p):
        d, z = unpack(p)
        r = np.exp(-np.outer(t, z)) @ d - C
        return np.concatenate([r.real, r.imag])

    def jac(p):
        d, z = unpack(p)
        E = np.exp(-np.outer(t, z))                 # (Nt, n)
        dRz = -t[:, None] * d[None, :] * E          # d f / d Re z_k
        J = np.empty((2 * len(t), len(p)))
        blocks = [dRz, E, 1j * dRz[:, free], 1j * E[:, imd]]
        col = 0
        for B in blocks:
            w = B.shape[1]
            J[:len(t), col:col + w] = B.real
            J[len(t):, col:col + w] = B.imag
            col += w
        return J

    p0 = pack(dk, zk)
    lo = np.full(len(p0), -np.inf)
    lo[:n] = 0.0                                    # Re z_k >= 0, every pole
    p0[:n] = np.maximum(p0[:n], 0.0)

    sol = least_squares(resid, p0, jac=jac,
                        bounds=(lo, np.full(len(p0), np.inf)),
                        x_scale="jac", ftol=1e-15, xtol=1e-15, gtol=1e-15,
                        max_nfev=1000)
    return unpack(sol.x)


def refine_poles(
    dk: np.ndarray,
    zk: np.ndarray,
    Ct: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    t: Optional[np.ndarray] = None,
    imag_tol: float = 0.25,
    window: Optional[float] = None,
    weight_tol: Optional[float] = None,
    refine: str = "full",
    return_info: bool = False,
) -> Union[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, dict]]:
    """Force the slow classical poles of a decomposition real, and re-fit.

    :param dk: Coefficients of the sum-of-exponential decomposition.
    :type dk: np.ndarray
    :param zk: Exponents of the decomposition, convention
        :math:`C(t) = \\sum_k d_k e^{-z_k t}`.
    :type zk: np.ndarray
    :param Ct: The correlation function being represented, required for refinement (default to None)
    :type Ct: callable, optional
    :param t: Support points on which to refine.  Defaults to None, which uses a 2000 point grid
    :type t: np.ndarray, optional
    :param imag_tol: Relative imaginary-part threshold for detection, default to 0.25.
    :type imag_tol: float, optional
    :param window: Propagation window used for the slowness test and determining support points if not specified. Defaults to None.
    :type window: float, optional
    :param weight_tol: Optional weight based tolerance, defaults to None.
    :type weight_tol: float, optional
    :param refine: One of ``"none"`` (project only), ``"coefficients"`` (re-fit coefficient) or ``"full"`` (refit coefficients and poles, default).
    :type refine: str, optional
    :param return_info: Whether to also return a diagnostic dictionary, defaults to False.
    :type return_info: bool, optional
    :return: The refined ``(dk, zk)``
    :rtype: tuple[np.ndarray, np.ndarray] or tuple[np.ndarray, np.ndarray, dict]
    """
    if refine not in ("none", "coefficients", "full"):
        raise ValueError(f"unknown refine mode '{refine}'; expected "
                         "'none', 'coefficients' or 'full'")

    dk = np.atleast_1d(np.asarray(dk, dtype=np.complex128)).copy()
    zk = np.atleast_1d(np.asarray(zk, dtype=np.complex128)).copy()
    mask = classical_pole_mask(zk, dk, imag_tol=imag_tol, window=window,
                               weight_tol=weight_tol)

    info = {
        "mask": mask,
        "n_classical": int(mask.sum()),
        "n_growing": int(np.sum(np.real(zk) < 0)),
        "zk_before": zk.copy(),
        "dk_before": dk.copy(),
        "error_before": None,
        "error_after": None,
    }
    grid = None
    if Ct is not None and refine != "none":
        if t is not None:
            grid = np.asarray(t, dtype=float)
        elif window is not None:
            grid = np.linspace(0.0, float(window), 2000)
        else:
            raise ValueError("refinement needs support points: pass t, or "
                             "window, or refine='none'")
        C = np.asarray(Ct(grid), dtype=np.complex128)
        info["error_before"] = _max_error(dk, zk, grid, C)

    if not mask.any():
        info["error_after"] = info["error_before"]
        info["zk_after"] = zk.copy()
        info["dk_after"] = dk.copy()
        return (dk, zk, info) if return_info else (dk, zk)

    zk[mask] = np.real(zk[mask]) + 0.0j

    if grid is None:
        return (dk, zk, info) if return_info else (dk, zk)

    dk = _fit_coefficients(zk, grid, C)

    if refine == "full":
        dk, zk = _joint_refit(dk, zk, mask, grid, C)

    info["n_growing"] = int(np.sum(np.real(zk) < 0))
    info["error_after"] = _max_error(dk, zk, grid, C)
    info["zk_after"] = zk.copy()
    info["dk_after"] = dk.copy()
    return (dk, zk, info) if return_info else (dk, zk)
