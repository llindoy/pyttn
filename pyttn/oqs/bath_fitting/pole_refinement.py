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

"""Detection and refinement of the slow classical poles of a sum-of-exponential
bath correlation function.

A sub-ohmic bath at finite temperature carries a nearly static, nearly
non-oscillatory relaxation channel: the thermal weight piles up as
:math:`\\omega^{s-1}` near zero, so :math:`C(t)` retains a large real part far
beyond the correlation time of every other component.  A numerical fit
:math:`C(t) = \\sum_k d_k e^{-z_k t}` represents that channel as a pole with
:math:`\\mathrm{Re}\\,z_k` very small and :math:`\\mathrm{Im}\\,z_k` a small
fraction of it -- a *classical* pole, in the sense that it describes
relaxation rather than an oscillating system-bath exchange.

Left as fitted, such a pole is a spurious weakly-oscillating mode rather than
the real relaxation it approximates.  Two consequences follow, and both hurt:

* Downstream the pole is expanded into a forward/backward pair carrying
  :math:`z_k` and :math:`\\bar z_k` (see
  :class:`~pyttn.oqs.baths.exponential_fit_bath.ExpFitBosonicBath`, whose
  ``combine_real`` path fires only for an exactly real exponent).  For a pole
  whose imaginary part is a rounding-level artefact this doubles the
  representation of the worst-conditioned mode into two nearly degenerate
  ladders.
* In HEOM the tier ladder of a pole is damped at :math:`n_k \\mathrm{Re}\\,z_k`.
  A pole with :math:`|d_k / \\mathrm{Re}\\,z_k| \\gg 1` has an effectively
  undamped ladder that fills until the hierarchy truncation saturates, which is
  measurable as unbounded growth of the propagated state's 2-norm.

This module detects those poles, forces their EXPONENTS to be exactly real,
and then re-fits so that the decomposition remains an accurate representation
of :math:`C(t)` after the perturbation.

Only the exponent is projected; the coefficient :math:`d_k` stays complex, and
there is deliberately no option to force it real.  It is the exponent that
describes oscillation, not the weight: :math:`C(t)` is complex, its real part
carrying the fluctuation (:math:`\\coth`) term and its imaginary part the
dissipation term, so a mode with a purely real decay rate still needs a complex
:math:`d_k` to carry both.  Forcing :math:`d_k` real does not remove that
imaginary weight, it merely displaces it: the refit puts it onto whatever other
small-:math:`\\mathrm{Re}\\,z` modes remain, recreating the very pathology the
refinement exists to remove.  The HEOM generator assumes complex weights in any
case -- its single-mode branch is :math:`(d_k S^- - \\bar d_k S^+)a^\\dagger`,
whose two halves are distinguished only by the phase of :math:`d_k`.

The convention throughout is :math:`C(t) = \\sum_k d_k e^{-z_k t}`, so a
decaying mode has :math:`\\mathrm{Re}\\,z_k > 0`.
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
    """Boolean mask selecting the slow classical poles of a decomposition.

    :param zk: Exponents of the sum-of-exponential decomposition.
    :type zk: np.ndarray
    :param dks: Coefficients, required only when ``weight_tol`` is given,
        defaults to None.
    :type dks: np.ndarray, optional
    :param imag_tol: A pole counts as non-oscillatory when
        :math:`|\\mathrm{Im}\\,z_k| \\le` ``imag_tol``
        :math:`\\times |\\mathrm{Re}\\,z_k|`, defaults to 0.25.  The test is
        RELATIVE: an absolute threshold cannot separate a slow real pole
        (:math:`\\mathrm{Im}\\,z \\sim 10^{-5}`) from a fast physical one, since
        both are small in absolute terms.
    :type imag_tol: float, optional
    :param window: Propagation window; when given, a pole additionally has to
        satisfy :math:`\\mathrm{Re}\\,z_k \\times` ``window`` :math:`\\le 1`,
        i.e. it must not decay appreciably over the times being simulated.
        Defaults to None (no slowness requirement).
    :type window: float, optional
    :param weight_tol: When given, a pole additionally has to satisfy
        :math:`|d_k / \\mathrm{Re}\\,z_k| \\ge` ``weight_tol``; this is the
        quantity that discriminates the unstable HEOM fits, so it selects
        specifically the poles that cause trouble rather than every slow one.
        Defaults to None.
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

    Two things make this the load-bearing step rather than a polish.

    First, the non-classical poles are not innocent: they were fit by ESPRIT in
    the presence of the near-DC mode, so they carry its error.  Relaxing only
    the classical exponents caps the achievable accuracy no matter how free the
    coefficients are -- measured, that cap is ~1e-5 against a raw fit of 1e-13.

    Second, the bound Re z_k >= 0 applies to ALL poles, not just the ones being
    forced real.  Nothing in an unconstrained exponential fit prevents a pole
    from landing on the negative real axis; in HEOM such a pole is an ADO
    ladder that AMPLIFIES rather than damps, which is a worse defect than the
    spurious oscillation this module exists to remove.

    NOTE the bound is not free: a pole that wants to be negative is pinned at
    Re z = 0 instead, where |d/Re z| diverges -- an ADO ladder with no damping
    at all.  Measured, this makes the conditioning WORSE than the unrefined fit
    (2.3e3 -> 2.6e3 at beta=1).  A strictly positive floor is the fix; see the
    caller's discussion of the minimum decay rate.

    The classical poles stay exactly real: their imaginary parts are not
    parameters at all, rather than being penalised towards zero.
    """
    from scipy.optimize import least_squares

    n = len(dk)
    free = np.flatnonzero(~mask)          # poles allowed a complex exponent
    nf = len(free)

    # parameter layout: [Re z (n)] [Re d (n)] [Im z (nf)] [Im d (n)].
    # EVERY coefficient keeps its imaginary part -- see the module docstring.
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
    # x_scale="jac" is not optional here.  The exponents span six orders of
    # magnitude (5e-4 to 3e2) and the coefficients thirteen, so an unscaled
    # trust region sizes its steps for the largest parameter and effectively
    # never moves the smallest -- which is the slow pole this whole module is
    # about.  Left unscaled the solve does not converge in ten minutes at full
    # CPU; scaled it takes seconds.
    #
    # max_nfev is a safety valve, not the stopping rule: at 400 the solver
    # exited on the cap with optimality still at 4e-5 and the fit at 1e-6,
    # which looked like a convergence floor but was purely the budget.  1000
    # gives it room without letting a pathological fit stall a bath build --
    # this runs once per run, and a fit that has not converged by then is not
    # going to be rescued by a deeper search.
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

    The detected poles have their EXPONENTS projected onto the real axis; the
    coefficients stay complex (see the module docstring).  That projection
    perturbs the fit, so unless ``refine="none"`` the decomposition is then
    re-fitted against the correlation function to absorb the perturbation --
    with the exponents fixed this is a linear least-squares problem, and
    ``refine="full"`` additionally relaxes the real exponents themselves.

    :param dk: Coefficients of the sum-of-exponential decomposition.
    :type dk: np.ndarray
    :param zk: Exponents of the decomposition, convention
        :math:`C(t) = \\sum_k d_k e^{-z_k t}`.
    :type zk: np.ndarray
    :param Ct: The correlation function being represented; required for any
        refinement, defaults to None.
    :type Ct: callable, optional
    :param t: Support points on which to refine.  Defaults to None, in which
        case a 2000-point uniform grid over ``window`` is used.
    :type t: np.ndarray, optional
    :param imag_tol: Relative imaginary-part threshold for detection, defaults
        to 0.25.  See :func:`classical_pole_mask`.
    :type imag_tol: float, optional
    :param window: Propagation window used both for the slowness test and, if
        ``t`` is not given, to build the refinement grid.  Defaults to None.
    :type window: float, optional
    :param weight_tol: Optional :math:`|d_k/\\mathrm{Re}\\,z_k|` floor for
        detection, defaults to None.
    :type weight_tol: float, optional
    :param refine: One of ``"none"`` (project only), ``"coefficients"``
        (re-fit all coefficients at fixed exponents, the default) or
        ``"full"`` (additionally relax the real exponents by nonlinear least
        squares).
    :type refine: str, optional
    :param return_info: Whether to also return a diagnostic dictionary,
        defaults to False.
    :type return_info: bool, optional
    :return: The refined ``(dk, zk)``, and the info dictionary when
        ``return_info`` is set.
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

    # nothing classified: the decomposition is returned untouched, but the
    # info still reports the (unchanged) error so callers can log uniformly
    if not mask.any():
        info["error_after"] = info["error_before"]
        info["zk_after"] = zk.copy()
        info["dk_after"] = dk.copy()
        return (dk, zk, info) if return_info else (dk, zk)

    zk[mask] = np.real(zk[mask]) + 0.0j

    if grid is None:
        return (dk, zk, info) if return_info else (dk, zk)

    # Fixed exponents => the model is linear in the coefficients.  Cheap, and
    # a good starting point for the joint solve below.
    dk = _fit_coefficients(zk, grid, C)

    if refine == "full":
        dk, zk = _joint_refit(dk, zk, mask, grid, C)

    info["n_growing"] = int(np.sum(np.real(zk) < 0))
    info["error_after"] = _max_error(dk, zk, grid, C)
    info["zk_after"] = zk.copy()
    info["dk_after"] = dk.copy()
    return (dk, zk, info) if return_info else (dk, zk)
