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

import copy
from typing import Callable, Optional, Union

import numpy as np
import scipy as sp


from ..bath_fitting import (
    BathDiscretisation,
    CtExpFitDecomposition,
    ExpFitDecomposition,
    PoleDecomposition,
    SwExpFitDecomposition,
)
from .bath import Bath


def evaluate_bosonic_bath_correlation_function(
    Sw: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
    wmin: float,
    wmax: float,
    t: Union[np.ndarray, float],
    epsabs: float = 1.49e-12,
    epsrel: float = 1.49e-12,
    limit: int = 2000,
    epsomega: float = 1e-6,
    singular_points: Optional[list] = None,
) -> Union[np.ndarray, float]:
    # Integrable algebraic divergences of Sw (at finite temperature, w=0 for a
    # sub-ohmic bath) are not resolvable by the fixed +-epsomega split below:
    # measured against four independent routes the result is 7.9e-2 low at
    # s=0.1, beta=1 with no low-frequency cutoff.  Where such points are
    # supplied, the neighbourhood of each is peeled off and integrated after a
    # change of variable that removes the singularity exactly; the remainder
    # goes through the usual oscillatory-weighted path unchanged.
    if singular_points:
        return _bath_correlation_with_singularities(
            Sw, wmin, wmax, t, singular_points, epsabs=epsabs, epsrel=epsrel,
            limit=limit, epsomega=epsomega)
    Ctr = np.zeros(t.shape, dtype=np.complex128)
    Cti = np.zeros(t.shape, dtype=np.complex128)

    wc = epsomega
    # if wmin > wc we don't span zero
    if wmin >= wc:
        # if wmax is infinite then we do a standard integral
        if wmax == np.inf:
            Ctr = sp.integrate.quad_vec(lambda x: Sw(x) * np.cos(x * t), wmin, wmax, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
            Cti = sp.integrate.quad_vec(lambda x: Sw(x) * np.sin(x * t), wmin, wmax, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
        # otherwise we can make use of the weight function
        else:
            for ti in range(t.shape[0]):
                Ctr[ti] = sp.integrate.quad(Sw, wmin, wmax, weight="cos", wvar=t[ti], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                Cti[ti] = sp.integrate.quad(Sw, wmin, wmax, weight="sin", wvar=t[ti], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
    # if wmin < wc then we need to split the integral
    else:
        # if wmin is negative we will split it into either two or three regions
        # depending on the value of wmin and -wc.
        # Handle the region [wc, wmax]
        if wmax == np.inf:
            Ctr += sp.integrate.quad_vec(lambda x: Sw(x) * np.cos(x * t), wc, wmax, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
            Cti += sp.integrate.quad_vec(lambda x: Sw(x) * np.sin(x * t), wc, wmax, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
        # otherwise we can make use of the weight function
        else:
            for ti in range(t.shape[0]):
                Ctr[ti] += sp.integrate.quad(Sw, wc, wmax, weight="cos", wvar=t[ti], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                Cti[ti] += sp.integrate.quad(Sw, wc, wmax, weight="sin", wvar=t[ti], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]

        # Handle the two regions [wmin, -wc], (-wc, wc)
        if wmin < -wc:
            if wmin == -np.inf:
                Ctr += sp.integrate.quad_vec(lambda x: Sw(x) * np.cos(x * t), wmin, -wc, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                Cti += sp.integrate.quad_vec(lambda x: Sw(x) * np.sin(x * t), wmin, -wc, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
            # otherwise we can make use of the weight function
            else:
                for ti in range(t.shape[0]):
                    Ctr[ti] += sp.integrate.quad(Sw, wmin, -wc, weight="cos", wvar=t[ti], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                    Cti[ti] += sp.integrate.quad(Sw, wmin, -wc, weight="sin", wvar=t[ti], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]

                Ctr += sp.integrate.quad_vec(lambda x: Sw(x) * np.cos(x * t), -wc, wc, points=[0], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                Cti += sp.integrate.quad_vec(lambda x: Sw(x) * np.sin(x * t), -wc, wc, points=[0], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]

        # Handle the regions (wmin, wc)
        else:
            if wmin <= 0:
                Ctr += sp.integrate.quad_vec(lambda x: Sw(x) * np.cos(x * t), wmin, wc, points=[0], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                Cti += sp.integrate.quad_vec(lambda x: Sw(x) * np.sin(x * t), wmin, wc, points=[0], epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
            else:
                Ctr += sp.integrate.quad_vec(lambda x: Sw(x) * np.cos(x * t), wmin, wc, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
                Cti += sp.integrate.quad_vec(lambda x: Sw(x) * np.sin(x * t), wmin, wc, epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
    # NB: this return belongs to the function, not to the else-branch above --
    # previously the wmin >= wc case fell off the end and returned None.
    return (Ctr - 1.0j * Cti) / np.pi



def _singular_exponent(f, x0, direction, hmax, nsamp=14):
    """Local power law of |f| approaching x0, from a geometric probe ladder.

    Returns 0.0 (i.e. "regular") if too few usable samples are obtained, so a
    failed estimate can only fall back to ordinary quadrature.
    """
    lh, lf = [], []
    for i in range(nsamp):
        h = hmax * 10.0 ** (-i)
        try:
            v = abs(float(f(x0 + direction * h)))
        except Exception:
            break
        if not np.isfinite(v):
            break
        if v <= 0.0:
            # f vanishes arbitrarily close to x0, so it is bounded there and
            # there is nothing to remove.  This is what a low-frequency cutoff
            # on J looks like: the sampled window still shows the w^(s-1) slope,
            # so reading the exponent off it would wrongly report a singularity
            # and transform a perfectly regular integral.
            return 0.0
        lh.append(np.log(h))
        lf.append(np.log(v))
    if len(lh) < 4:
        return 0.0
    sl = [(lf[i + 1] - lf[i]) / (lh[i + 1] - lh[i]) for i in range(len(lh) - 1)]
    return float(np.median(sl[-3:]))


def _regular_region(Sw, a, b, ts, epsabs, epsrel, limit):
    """Oscillatory-weighted quadrature over an interval free of singularities.

    Written out rather than delegating to
    evaluate_bosonic_bath_correlation_function, whose region logic assumes the
    interval straddles or sits above the origin and so cannot be applied to a
    purely negative stretch.
    """
    r = np.zeros(ts.shape, dtype=float)
    i = np.zeros(ts.shape, dtype=float)
    for k in range(ts.shape[0]):
        r[k] = sp.integrate.quad(Sw, a, b, weight="cos", wvar=ts[k],
                                 epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
        i[k] = sp.integrate.quad(Sw, a, b, weight="sin", wvar=ts[k],
                                 epsabs=epsabs, epsrel=epsrel, limit=limit)[0]
    return (r - 1.0j * i) / np.pi


def _bath_correlation_with_singularities(
    Sw, wmin, wmax, t, singular_points, epsabs=1.49e-12, epsrel=1.49e-12,
    limit=2000, epsomega=1e-6):
    """C(t) with integrable algebraic singularities removed by substitution.

    A neighbourhood of half-width delta is peeled off each singular point and
    mapped by w = w0 +- delta u^q with q = 1/(1+p), which flattens |w-w0|^p
    exactly.  delta is chosen so the phase across the peeled region stays below
    ~0.1 rad at the largest time requested, so exp(-i w t) is smooth there and
    the oscillatory rule is not needed.  Everything outside is integrated by the
    ordinary weighted quadrature.
    """
    ts = np.asarray(t, dtype=float)
    tmax = max(float(np.max(np.abs(ts))), 1.0)

    # Finite caps for infinite bounds.  With b = inf the weighted quad switches
    # to the infinite-interval cycle-summation algorithm (QAWF), whose failure
    # mode is not an exception but a garbage value ~ DBL_MAX returned for an
    # isolated time point (observed: C(t) samples of exactly DBL_MAX/pi at
    # s = 0.3, beta = 10, poisoning the ESPRIT fit with ~1e163 coefficients).
    # The integrand decays exponentially, so cap where |Sw| has underflowed to
    # irrelevance and use the robust finite-interval algorithm instead.
    def _finite_cap(sign, start):
        w = max(abs(start), 1.0)
        for _ in range(200):
            if abs(float(np.asarray(Sw(np.array([sign * w]))).ravel()[0])) < 1e-3 * epsabs:
                return sign * w
            w *= 1.5
        return sign * w
    if not np.isfinite(wmax):
        wmax = _finite_cap(+1.0, 1.0)
    if not np.isfinite(wmin):
        wmin = _finite_cap(-1.0, 1.0)

    pts = sorted(x for x in singular_points if wmin < x < wmax)
    if not pts:
        return evaluate_bosonic_bath_correlation_function(
            Sw, wmin, wmax, ts, epsabs, epsrel, limit, epsomega)

    delta = min(0.1 / tmax, 1e-2 * (wmax - wmin))

    # Measure every side first.  If nothing is actually singular, hand the whole
    # integral back to the ordinary implementation untouched rather than
    # imposing this decomposition on it: the peeled window is far wider than
    # features such as a low-frequency cutoff on J, which the ordinary +-epsomega
    # split isolates correctly and this one would smear over.
    def sample(w):
        return float(np.asarray(Sw(np.array([w]))).ravel()[0])
    exponents = {}
    for x0 in pts:
        lo, hi = max(x0 - delta, wmin), min(x0 + delta, wmax)
        for direction, (a, b) in ((-1.0, (lo, x0)), (1.0, (x0, hi))):
            if b > a:
                exponents[(x0, direction)] = _singular_exponent(
                    sample, x0, direction, (b - a) * 1e-2)
    if all(p >= -0.05 for p in exponents.values()):
        return evaluate_bosonic_bath_correlation_function(
            Sw, wmin, wmax, ts, epsabs, epsrel, limit, epsomega)

    out = np.zeros(ts.shape, dtype=np.complex128)
    edges = [wmin]
    for x0 in pts:
        lo, hi = max(x0 - delta, wmin), min(x0 + delta, wmax)
        for direction, (a, b) in ((-1.0, (lo, x0)), (1.0, (x0, hi))):
            if b <= a:
                continue
            h = b - a
            p = exponents[(x0, direction)]
            q = 1.0 / (1.0 + max(min(p, 0.0), -0.999))

            def integrand(u, _x0=x0, _d=direction, _h=h, _q=q):
                w = _x0 + _d * _h * u ** _q
                jac = _h * _q * u ** (_q - 1.0)
                sw = float(np.asarray(Sw(np.array([w]))).ravel()[0])
                return sw * jac * np.exp(-1j * w * ts)

            out += sp.integrate.quad_vec(
                integrand, 0.0, 1.0, epsabs=epsabs, epsrel=epsrel,
                limit=limit)[0] / np.pi
        edges += [lo, hi]
    edges.append(wmax)

    for a, b in zip(edges[::2], edges[1::2]):
        if b > a:
            out += _regular_region(Sw, a, b, ts, epsabs, epsrel, limit)
    return out



def evaluate_bosonic_spectral_function(Jw : Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]], w : Union[np.ndarray, float], beta : Optional[float]  = None) -> Union[np.ndarray, float]:
    """Returns the non-interacting bath spectral function at w

    :param Jw: The bath spectral density
    :type Jw: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
    :param w: frequency
    :type w: Union[np.ndarray, float]
    :return: The bath correlation function
    :rtype: Union[np.ndarray, float]
    """
    if beta is None:
        if isinstance(w, np.ndarray):
            return Jw(np.abs(w)) * np.where(w > 0, 1.0, 0.0)
        else:
            if w > 0:
                return Jw(np.abs(w)) 
            else:
                return 0.0
    else:
        if isinstance(w, np.ndarray):
            return (np.where(w > 0, Jw(w), -Jw(-w))* 0.5 * (1.0 + 1.0 / np.tanh(beta * w / 2.0)))
        else:
            if w > 0:
                return  Jw(w) * 0.5 * (1.0 + 1.0 / np.tanh(beta * w / 2.0))
            else:
                nw = -1.0*w
                return  -Jw(nw) * 0.5 * (1.0 + 1.0 / np.tanh(beta * w / 2.0))

class BosonicBath(Bath):
    """A class for managing a continuous bosonic gaussian bath.  This provides
    functions for computing non-interacting bath correlation functions, as well as
    decomposing the correlation function into a linear combination of
    complex valued exponentials (expfit) or oscillator terms (discretise)

    :param Jw: The bath spectral function defining the non-interacting correlation function
    :type Jw: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]]
    :param beta: The inverse temperature of the bath, defaults to None
    :type beta: float, optional
    :param wmax: the maximum frequency bound, defaults to np.inf
    :type wmax: float, optional
    :param wmin: the minimum frequency bound, defaults to None
    :type wmin: float, optional
    """

    def __init__(
        self,
        Jw: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
        beta: Optional[float] = None,
        wmax: float = np.inf,
        wmin: Optional[float] = None,
    ):
        self.Jw = Jw
        self.beta = beta
        if wmin is None:
            wmin = self.find_wmin(wmax)

        self.wmin = wmin
        self.wmax = wmax

    def find_wmin(self, wmax: float, npoints: int = 1000, tol: float = 1e-6) -> float:
        """Computes an estimate of the minimum frequency used for discretising a bath.
        Here this is done by finding the most negative frequency in the range [-wmax, 0] whose spectral
        weight is at least tol times the largest weight of the bath.

        :param wmax: the maximum frequency bound, defaults to self.wmax
        :type wmax: float, optional
        :param npoints: The number of points of the search grids. (Default: 1000)
        :type npoints: int, optional
        :param tol: The spectral weight kept, relative to the largest weight. (Default: 1e-6)
        :type tol: float, optional
        :return: the maximum and minimum frequency bounds
        :rtype: float, float
        """
        if self.beta is None:
            return 0
        else:
            if wmax == np.inf:
                return -np.inf
            else:
                wrange = np.linspace(-wmax, 0, npoints, endpoint=False)
                Swmin = self.Sw(wrange)
                largest = max(np.max(Swmin), np.max(self.Sw(np.linspace(wmax / npoints, wmax, npoints))))
                kept = Swmin >= tol * largest
                return wrange[np.argmax(kept)] if np.any(kept) else 0

    def estimate_bounds(self, wmax: Optional[float] = None) -> tuple[float, float]:
        """Returns estimates for the upper and lower bounds of the spectral density to be used for the
        discretisation function

        :param wmax: the maximum frequency bound, defaults to self.wmax
        :type wmax: float, optional
        :return: the maximum and minimum frequency bounds
        :rtype: float, float
        """
        if wmax is None:
            wmax = self.wmax
        wmax = np.abs(wmax)
        wmin = self.find_wmin(wmax)

        return wmin, wmax

    def Ct(
        self,
        t: Union[np.ndarray, float],
        epsabs: float = 1.49e-12,
        epsrel: float = 1.49e-12,
        limit: int = 2000,
        epsomega: float = 1e-6,
    ) -> Union[np.ndarray, complex]:
        """Returns the value of the non-interacting bath correlation function evaluated at the time points t,
        defined by:

        .. math::
            C(t) = \\frac{1}{2\\pi}\\int_{\\omega_{\\mathrm{min}}}^{\\omega_{\\mathrm{max}}} J(\\omega) (\\coth(\\beta\\omega/2)+1) \\exp(- i \\omega t)

        For array valued t the function returns an array containing the bath correlation function at all points. 
        For scalar valued t the function returns the complex valued correlation function at that point.

        :param t: time
        :type t: Union[np.ndarray, float]
        :param epsabs: absolute error tolerance.  (Default: 1.49e-12)
        :type epsabs: float or int, optional
        :param epsrel: relative error tolerance.  (Default: 1.49e-12)
        :type epsrel: float or int, optional
        :param limit: Upper bound on the number of subintervals used in the integration scheme used to evaluate the correlation function.  (Default: 2000)
        :type limit: float or int, optional
        :param epsomega: A bound used to split the integral to avoid singularities at zero that may occur due to the bose function.  (Default: 1e-6)
        :type epsomega: float or int, optional
        :return: The bath correlation function
        :rtype: Union[np.ndarray, complex]
        """
        wmin = self.wmin
        wmax = self.wmax

        if self.beta is None and wmin < 0:
            wmin = 0

        return_scalar=False
        if isinstance(t, (float, int)):
            t = np.array([t])
            return_scalar = True

        Ctv = evaluate_bosonic_bath_correlation_function(
            self.Sw,
            wmin,
            wmax,
            t,
            epsabs=epsabs,
            epsrel=epsrel,
            limit=limit,
            epsomega=epsomega,
            singular_points=self.singular_points,
        )
        if return_scalar:
            return Ctv[0]
        else:
            return Ctv

    def Ctexp(t: Union[np.ndarray, float], dk: np.ndarray, zk: np.ndarray) -> Union[np.ndarray, complex]:
        """Returns the value of the non-interacting bath correlation function evaluated
        at the time points t using the results of discretisation or expfit:

        :param t: time
        :type t: np.ndarray
        :param dk: the weights of each term in the fit
        :type dk: np.ndarray
        :param zk: the (complex) frequencies of each term in the fit
        :type zk: np.ndarray
        :return: The bath correlation function
        :rtype: np.ndarray
        """
        return_scalar=False
        if isinstance(t, (float, int)):
            t = np.array([t])
            return_scalar = True

        ret = np.zeros(t.shape, dtype=np.complex128)
        for i in range(len(dk)):
            ret += dk[i] * np.exp(-1.0j * zk[i] * t)

        if return_scalar:
            return ret[0]
        else:
            return ret


    def Sw(self, w: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
        """Returns the non-interacting bath spectral function at w
        .. math::

           S(\\omega) = J(\\omega) \\frac{(\\coth(\\beta\\omega/2)+1)}{2}

        :param w: frequency
        :type w: Union[np.ndarray, float]

        :return: The bath correlation function
        :rtype: Union[np.ndarray, float]
        """
        return evaluate_bosonic_spectral_function(self.Jw, w, beta=self.beta)

    def reorganisation_energy(self, wmin: Optional[float] = None, wmax: Optional[float] = None, **kwargs) -> float:
        """Return the bath reorganisation energy.  Evaluates

        .. math::
            \\lambda = \\frac{1}{\\pi}\\int_{0}^{\\infty} \\frac{J(\\omega)}{\\omega} \\mathrm{d}\\omega

        over the positive-frequency branch of the spectral density. If the spectral density provides a ``Lambda`` attribute, that value is returned directly.

        :param wmin: lower integration bound, defaults to ``max(self.wmin, 0)``
        :type wmin: float, optional
        :param wmax: upper integration bound, defaults to ``self.wmax``
        :type wmax: float, optional
        :param `**kwargs`: Additional keyword arguments forwarded to ``scipy.integrate.quad``
        :return: The bath reorganisation energy
        :rtype: float
        """
        if hasattr(self.Jw, "Lambda"):
            return float(self.Jw.Lambda)

        lo = wmin if wmin is not None else max(self.wmin, 0.0)
        hi = wmax if wmax is not None else self.wmax

        result = sp.integrate.quad(lambda w: self.Jw(w) / w, lo, hi, **kwargs)[0]
        return result / np.pi

    @property
    def singular_points(self) -> list:
        """Locations at which the spectral function has an integrable divergence

        At finite temperature :math:`S(\\omega) = J(\\omega)(\\coth(\\beta\\omega/2)+1)/2`
        behaves as :math:`J(\\omega)/(\\beta\\omega)` near the origin, so it diverges
        for any sub-ohmic bath.  The divergence is integrable and the moments
        exist, but an adaptive quadrature cannot resolve it by subdivision
        alone, so the location is advertised here for discretisation engines
        that are able to remove it by a change of variable.

        Only the location is reported: the exponent is measured from the
        integrand itself, which is necessary because the same point carries
        different exponents for different modified moments.  Consequently
        :math:`\\omega=0` is reported for every finite-temperature bath, and a
        bath that does not actually diverge there (ohmic or super-ohmic) simply
        measures as regular and follows the ordinary quadrature path.

        :return: The frequencies at which S(w) diverges
        :rtype: list
        """
        return [] if self.beta is None else [0.0]

    def discretise(
        self, discretisation_engine: BathDiscretisation, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the coupling constants and frequencies associated with a discretised representation of the bath

        :param discretisation_engine: An object defining how to discretise a continuous bath
        :type discretisation_engine: np.ndarray
        :param `**kwargs`: Additional dictionary arguments that are currently not used by this function

        :return: Discrete system bath coupling constants :math:`g_k`and bath frequencies :math:`\\omega_k`
        :rtype: np.ndarray, np.ndarray
        """

        # unset bounds are filled in on a copy, so an engine shared between baths or channels is never changed
        if discretisation_engine.wmin is None or discretisation_engine.wmax is None:
            discretisation_engine = copy.copy(discretisation_engine)
        if discretisation_engine.wmin is None:
            discretisation_engine.wmin = -self.wmax if self.wmin is None else self.wmin
        if discretisation_engine.wmax is None:
            discretisation_engine.wmax = self.wmax
        # tell the engine where S(w) diverges, unless the caller has already
        # said so explicitly.  Without this a finite-temperature sub-ohmic bath
        # fails outright in the orthogonal-polynomial construction.
        if hasattr(discretisation_engine, "singular_points") and not discretisation_engine.singular_points:
            discretisation_engine.singular_points = self.singular_points
        # a spectral function vanishing exactly on a node can evaluate to a small negative value, whose coupling would be NaN
        return discretisation_engine(lambda w: np.maximum(self.Sw(w), 0.0))

    def expfit(
        self, fitting_engine: ExpFitDecomposition,
        **kwargs
    ) -> tuple[np.ndarray, np.ndarray, Optional[complex]]:
        """Returns the coefficients and decay rates associated with a sum-of-exponential decomposition of the bath correlation function

        :param fitting_engine: An object defining how to decompose a correlation function for a continuous bath into a sum-of-exponential decomposition
        :type fitting_engine: np.ndarray
        :param `**kwargs`: Additional dictionary arguments used in the evaluation of the bath correlation if using a CtExpFitDecomposition

        :return: Discrete system bath coupling constants :math:`g_k` and bath frequencies :math:`\\omega_k` and matsubara truncation term
        :rtype: np.ndarray, np.ndarray, Optional[complex]
        """

        dk = None
        zk = None
        deltak = None
        if isinstance(fitting_engine, SwExpFitDecomposition):
            if fitting_engine.wmin is None or fitting_engine.wmax is None:
                fitting_engine = copy.copy(fitting_engine)
            if fitting_engine.wmax is None:
                fitting_engine.wmax = 2 * self.wmax
            if fitting_engine.wmin is None:
                if self.wmin is None or np.abs(self.wmin) < 1e-12:
                    fitting_engine.wmin = -2 * self.wmax
                else:
                    fitting_engine.wmin = 2 * self.wmin
            dk, zk, _ = fitting_engine(self.Sw)

        elif isinstance(fitting_engine, CtExpFitDecomposition):
            dk, zk, _ = fitting_engine(lambda x: self.Ct(x,**kwargs))

        elif isinstance(fitting_engine, PoleDecomposition):
            if self.beta is None:
                raise RuntimeError("Failed to fit Bosonic Bath.  Pole decomposition requires finite temperature.")
            dk, zk, deltak = fitting_engine.bosonic(self.Jw, self.beta)

        else:
            raise RuntimeError(
                "Failed to fit Bosonic bath. Invalid fitting engine object."
            )
    
        if deltak is None:
            return dk, zk
        else:
            return dk, zk, deltak
