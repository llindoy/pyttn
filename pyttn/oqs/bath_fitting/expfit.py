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

import abc
from typing import Callable, Optional, Union

import numpy as np

from ..spectral_density.rational_function_spectral_density import (
    RationalFunctionSpectralDensity,
)
from .aaa import AAA_algorithm
from .ESPRIT import ESPRIT, ESPRIT_frequencies
from .softmspace import softmspace

from .pole_refinement import refine_poles

try:
    from scipy.interpolate import AAA

    def AAA_algorithm_scipy(
        func: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, complex, np.complex128]],
        Z: np.ndarray,
        tol: float = 1e-13,
        K: int = 100,
        *args,
        **kwargs,
    ) -> tuple[
        Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, complex, np.complex128]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """A wrapper for scipy.interpolate.AAA that includes evaluation of the function at the support points

        :param F: The function to be fit
        :type F: callable
        :param Z: The set of support points used for interpolating the function
        :type Z: np.ndarray
        :param tol: The convergence tolerance for the AAA algorithm. (default: 1e-13)
        :type tol: float, optional
        :param K: The maximum number of poles to fit. (default: 100)
        :type K: int or None, optional
        :param nmax: The maximum number of poles to use in the AAA fit. (default: 100)
        :type nmax: int, optional
        :param `*args`: Variable length argument list to be passed to the F function
        :param `**kwargs`: Arbitrary keyword arguments to be passed to the F function

        :returns:
            - func - A function defining the rational function approximation
            - poles(np.ndarray) - The poles of the rational function
            - residues(np.ndarray) - The residues of the rational function decomposition
            - zeros(np.ndarray) - The zeros of the rational function
        """
        Fz = np.array(func(Z, *args, **kwargs), dtype=np.complex128)
        Z = np.array(Z, dtype=np.complex128)

        func1 = AAA(Z, Fz, rtol=tol, max_terms=K)
        return func1, func1.poles(), func1.residues(), func1.roots()

    use_scipy_AAA = True
except ImportError:
    use_scipy_AAA = False


class ExpFitDecomposition(metaclass=abc.ABCMeta):
    """Base class for exponential fit decompositions"""

    @abc.abstractmethod
    def __init__(self):
        pass


class SwExpFitDecomposition(ExpFitDecomposition):
    """Abstract base class for exponential fitting decomposition schemes that take the bath spectral function as input"""

    def __init__(self):
        pass

    @abc.abstractmethod
    def __call__(
        self, S
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[Union[np.ndarray, float]], Union[np.ndarray, np.complex128, complex]],
    ]:
        pass


class PoleDecomposition(ExpFitDecomposition):
    def __init__(self):
        pass

    @abc.abstractmethod
    def bosonic(self, J: RationalFunctionSpectralDensity, beta: float):
        pass

    @abc.abstractmethod
    def fermionic(self, J: RationalFunctionSpectralDensity, beta: float):
        pass

class CtExpFitDecomposition(ExpFitDecomposition):
    """Abstract base class for exponential fitting decomposition schemes that take the bath correlation function as input"""

    def __init__(self):
        pass

    @abc.abstractmethod
    def __call__(
        self, S
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[Union[np.ndarray, float]], Union[np.ndarray, np.complex128, complex]],
    ]:
        pass


def ESPRIT_support_points(
    t: Union[str, list, np.ndarray] = "linear",
    tmax: Optional[float] = None,
    Nt: Optional[int] = 1000,
):
    """A function for automatically generating support points to be used within the ESPRIT algorithm.

    :param t: Either the support points or a key word used to generate the support points. (Default: "linear") This parameter can be either a

        - Union[list, np.ndarray]: In this case the function simply returns these points as the support points ignoring all other inputs
        - str: In this case the function generates points according to a rule using the user specified tmax, and Nt. Possible options for this argument are

            - linear: Use a linear set of grid points between wmin and wmax

    :type t: str or np.ndarray or list, optional
    :param tmax: The maximum allowed time. (Default: None)
    :type tmax: float or None, optional
    :param Nt: The number of time points to use with the ESPRIT algorithm. (Default: 1000)
    :type Nt: int or None, optional
    """
    if isinstance(t, (list, np.ndarray)):
        return np.asarray(t)
    else:
        if tmax is None:
            raise RuntimeError("Invalid tmax.")
        return np.linspace(0, np.abs(tmax), Nt)


class ESPRITDecomposition(CtExpFitDecomposition):
    """A class providing an easy to use interface for applying the ESPRIT decomposition to
    construct a sum-of-exponential approximation for a bath correlation function

    Constructor arguments:

    :param K: The number of terms in the sum-of-exponential decomposition
    :type K: int
    :param t: Either the support points orr a key word used to generate the support points.  For details see the ESPRIT_support_points function.  (Default: "linear")
    :type t: str or np.ndarray or list, optional
    :param refine_poles: Options for the constrained pole refinement applied after the fit, defaults to None
    :type refine_poles: dict, optional
    :param fast: Whether to extract the signal subspace with the fast partial-SVD ESPRIT (FFT-accelerated Hankel products and a Lanczos partial SVD, after Potts and Tasche); identical output at a fraction of the cost for large numbers of support points, defaults to True.  Set False for the dense-SVD reference path.
    :type fast: bool, optional
    :param `**kwargs`: Keyword arguments to pass to ESPRIT_support_points

    Callable arguments:

    :param Ct: The non-interacting bath correlation function to be decomposed.
    :type Ct: callable
    :returns:
        - dk (np.ndarray) - The coefficients in the sum-of-exponential decomposition of the bath correlation function
        - zk (np.ndarray) - The exponents in the sum-of-exponential decomposition of the bath correlation function
        - Ctres (callable) - The ESPRIT fit of the bath correlation function

    """

    def __init__(self, K: int, t: Union[str, list, np.ndarray] = "linear",
                 refine_poles: Optional[dict] = None, fast: bool = True, **kwargs):
        self.t = ESPRIT_support_points(t=t, **kwargs)
        self.K = K
        self.refine_poles = refine_poles
        self.refine_info = None
        self.fast = fast

    def __call__(
        self, Ct: Callable[[np.ndarray], np.ndarray]
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        dt = self.t[1] - self.t[0]
        C = Ct(self.t)
        if self.fast:
            from .ESPRIT import fast_ESPRIT

            dk, zk, Ctres = fast_ESPRIT(C, self.K)
        else:
            dk, zk, Ctres = ESPRIT(C, self.K)
        zk = zk / dt
        if self.refine_poles is not None:
            # refine on the SAME support points the fit was made on, so the
            # refinement cannot improve the fit where it was never tested
            opts = dict(self.refine_poles)
            opts.setdefault("window", float(np.abs(self.t[-1])))
            dk, zk, self.refine_info = refine_poles(
                dk, zk, Ct=Ct, t=self.t, return_info=True, **opts)
        return dk, zk, Ctres

    def fit_correlated(
        self,
        Ct: Callable[[np.ndarray], np.ndarray],
        scalar_func: Callable[[np.ndarray], np.ndarray],
        N: int,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        """Function for fitting a correlated spectral density object using the density discretisation approach

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :param scalar_func: The scalar function used to fit density, defaults to None
        :type scalar_func: Callable[ [ Union[np.ndarray, float]], Union[np.ndarray, float]]
        :param N: The number of correlated degrees of freedom
        :type N: int
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray, None]
        """
        dt = self.t[1] - self.t[0]
        Ct1 = scalar_func(self.t)

        # extract the frequencies in the signal using ESPRIT
        if self.fast:
            from .ESPRIT import fast_ESPRIT_frequencies

            expnu = fast_ESPRIT_frequencies(Ct1, self.K)
        else:
            expnu = ESPRIT_frequencies(Ct1, self.K)

        # construct the time dependence of each of the frequency signals
        ENU, Kn = np.meshgrid(expnu, np.arange(Ct1.shape[0]))
        A = np.power(ENU, Kn)
        zk = -np.log(expnu) / dt

        dk = np.zeros((self.K, N, N), dtype=np.complex128)
        Ctv = Ct(self.t)

        for i in range(N):
            for j in range(N):
                dk[:, i, j] = np.linalg.lstsq(A, Ctv[i, j, :], rcond=None)[0]

        return dk, zk, None


def __generate_grid_points(N, wc, wmin=1e-9):
    Z1 = softmspace(wmin, wc, N // 2)
    nZ1 = -np.flip(Z1)
    Z = np.concatenate((nZ1, Z1))
    return Z


def AAA_support_points(
    w: Union[list, np.ndarray, str] = "linear",
    wmin: Optional[float] = None,
    wmax: Optional[float] = None,
    Naaa: Optional[int] = 1000,
) -> np.ndarray:
    """A function for automatically generating support points to be used within the AAA algorithm.

    :param w: Either the support points orr a key word used to generate the support points. (Default: "linear") This parameter can be either a

        - list/np.ndarray: In this case the function simply returns these points as the support points ignoring all other inputs
        - str: In this case the function generates points according to a rule using the user specified wmin, wmax, Naaa. Possible options for this argument are

            - linear: Use a linear set of grid points between wmin and wmax
            - softm: Use a softmspace (interpolates between linear and logarithmic) for positive frequencies and a mirrored set of points for negative frequencies

    :type w: str or np.ndarray or list, optional
    :param wmin: The minimum allowed frequency. (Default: None)
    :type wmin: float or None, optional
    :param wmax: The maximum allowed frequency. (Default: None)
    :type wmax: float or None, optional
    :param Naaa: The number of support points used by the AAA algorithm. (Default: 1000)
    :type Naaa: int or None, optional

    :returns: The AAA support points
    :rtype: np.ndarray
    """
    if isinstance(w, (list, np.ndarray)):
        if isinstance(w, list):
            return np.array(w)
        else:
            return w

    elif w == "softm":
        if wmax is None:
            wmax = 1

        if wmin is None or wmin <= 0:
            wmin = 1e-8

        return __generate_grid_points(Naaa, wmax, wmin=wmin)

    elif w == "linear":
        if wmax is None:
            wmax = 1
        if wmin is None:
            wmin = -1

        return np.linspace(wmin, wmax, Naaa)

    else:
        raise RuntimeError("Invalid AAA support points.")


class AAADecomposition(SwExpFitDecomposition):
    """A class providing an easy to use interface for applying the AAA based rational function
    decomposition to approximate a bath spectral density.  This class includes tools used for
    automatic generation of support points, as well as manually specified support points to
    allow for both easy general use and flexibility when handling more complex spectral densities.

    Constructor arguments:

    :param tol: The tolerance used within the AAA algorithm. (Default: 1e-4)
    :type tol: float, optional
    :param K: The maximum number of terms of the AAA rational approximation, of which only the poles giving decaying exponentials are kept, roughly half. (default: None, meaning 100)
    :type K: int or None, optional
    :param w: Either the support points or a key word used to generate the support points.  For details see the AAA_support_points function.  (Default: "linear")
    :type w: str or np.ndarray or list, optional
    :param coeff: A coefficient to go in front of the frequency terms. (Default: 1)
    :type coeff: float, optional
    :param wmin: The minimum allowed frequency. (Default: None)
    :type wmin: float or None, optional
    :param wmax: The maximum allowed frequency. (Default: None)
    :type wmax: float or None, optional
    :param Naaa: The number of support points used by the AAA algorithm. (Default: 1000)
    :type Naaa: int or None, optional
    :param use_scipy: Whether or not to use the scipy version of the AAA algorithm, default to use_scipy_AAA
    :type use_scipy: bool
    """

    def __init__(
        self,
        tol: Optional[float] = 1e-4,
        K: Optional[int] = None,
        w: Union[list, np.ndarray, str] = "linear",
        coeff: Optional[float] = 1.0,
        wmin: Optional[float] = None,
        wmax: Optional[float] = None,
        Naaa: Optional[int] = 1000,
        use_scipy: bool = use_scipy_AAA,
    ) -> None:
        self.Z1 = None
        self.w = w
        self.wmin = wmin
        self.wmax = wmax
        self.Naaa = Naaa

        self.coeff = coeff
        self.aaa_tol = tol
        self.K = K
        self.use_scipy = use_scipy

    def __AAA_to_HEOM(p, r, coeff=1.0):
        """Convert the poles and residues from the AAA algorithm into the coefficients and frequencies needed
        for the HEOM algorithms

        :param p: The poles extracted from the AAA algorithm
        :type p: np.ndarray
        :param r: The residues extracted from the AAA algorithm
        :type r: np.ndarray
        :param coeff: A coefficient to go in front of the frequency terms. (Default: 1)
        :type coeff: float, optional
        """
        pp = coeff * p * 1.0j
        rr = -1.0j * r / (np.pi)
        # Froissart doublets AAA leaves on the real axis where the function is negligible would be undamped modes: keep only decaying exponentials
        inds = pp.real > np.sqrt(np.finfo(float).eps) * np.max(np.abs(pp))
        pp = pp[inds]
        rr = rr[inds]
        return rr, pp

    def __call__(
        self, S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, complex, np.complex128]]
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[Union[np.ndarray, float]], Union[np.ndarray, np.complex128, complex]],
    ]:
        """Perform the AAA decomposition on the function S.

        :param S: The spectral density function to be decomposed.
        :type S: callable

        :returns:
            - dk (np.ndarray) - The coefficients in the sum-of-exponential decomposition of the bath correlation function
            - zk (np.ndarray) - The exponents in the sum-of-exponential decomposition of the bath correlation function
            - func (callable) - The AAA rational function fit of the spectral density
        """
        # generate the support points for the AAA decomposition
        if not isinstance(self.Z1, (np.ndarray, list)):
            self.Z1 = AAA_support_points(
                w=self.w, wmin=self.wmin, wmax=self.wmax, Naaa=self.Naaa
            )

        K = 100 if self.K is None else self.K
        if self.use_scipy:
            # first compute the aaa decomposition of the spectral function
            func1, p, r, _ = AAA_algorithm_scipy(S, self.Z1, tol=self.aaa_tol, K=K)
            r = r * 2 * np.pi
        else:
            # first compute the aaa decomposition of the spectral function
            func1, p, r, _ = AAA_algorithm(S, self.Z1, tol=self.aaa_tol, K=K)

        # and convert that to the heom correlation function coefficients
        dk, zk = AAADecomposition.__AAA_to_HEOM(p, r, coeff=self.coeff)

        # sort the arguments based on largest abs of the poles
        dk = dk[np.argsort(np.abs(zk))]
        zk = zk[np.argsort(np.abs(zk))]

        # return the function for optional plotting as well as the coefficients
        return dk, zk, func1

    def fit_correlated(
        self,
        Sw: Callable[[np.ndarray], np.ndarray],
        scalar_func: Callable[[np.ndarray], np.ndarray],
        N: int,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        """Function for fitting a correlated spectral density object using the density discretisation approach

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :param scalar_func: The scalar function used to fit density, defaults to None
        :type scalar_func: Callable[ [ Union[np.ndarray, float]], Union[np.ndarray, float]]
        :param N: The number of correlated degrees of freedom
        :type N: int
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray, None]
        """
        raise RuntimeError("Matrix Valued AAA is currently not supported.")
