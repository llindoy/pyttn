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
from scipy.linalg import eigh_tridiagonal

from pyttn.ttnpp.utils import density_discretisation, orthopol_discretisation


class BathDiscretisation(metaclass=abc.ABCMeta):
    """Base class for bath discretisations

    :param Nb: The number of discrete points to find
    :type Nb: int
    :param wmin: The minimum allowed frequency.
    :type wmin: float
    :param wmax: The maximum allowed frequency.
    :type wmax: float
    """

    def __init__(self, Nb: int, wmin: float, wmax: float):
        self.Nb = Nb
        self.wmin = wmin
        self.wmax = wmax

    @abc.abstractmethod
    def __call__(
        self, S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """base class for fitting the function call

        :param S:  The spectral density function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]8]
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        pass

    @abc.abstractmethod
    def fit_correlated(
        self, S: Callable[[Union[np.ndarray, float]], np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """base class for fitting the function call

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        pass

class DensityDiscretisation(BathDiscretisation):
    """A class wrapping the density based discretisation approach.  Selects frequencies from a density of frequencies :math:`\\rho(\\omega)`
    according to the expression

    .. math::
        \\int_{\\omega_{\\mathrm{min}}}^{\\omega_k} \\rho(\\omega)\\mathrm{d} \\omega = k,

    with coupling constants then determined by

    .. math::
        g_k^2 = \\frac{1}{\\pi} \\frac{S(\\omega_k)}{\\rho(\\omega_k)}.

    Constructor arguments

    :param Nb: The number of discrete points to find
    :type Nb: int
    :param wmin: The minimum allowed frequency.
    :type wmin: float
    :param wmax: The maximum allowed frequency.
    :type wmax: float
    :param rho: The density of frequencies to use in the discretisation process. (Default: None)
    :type rho: callable or None, optional
    :param atol: Absolute tolerance to use in the evaluation of integrals within the discretisation process.  (Default: 0)
    :type atol: float, optional
    :param rtol: Relative tolerance to use in the evaluation of integrals within the discretisation process.  (Default: 1e-10)
    :type rtol: float, optional
    :param nquad: The degree of the gauss-Legendre polynomial based quadrature scheme used in the evaluation of integrals.  (Default: 100)
    :type nquad: int, optional
    :param wtol: Frequency tolerance used in Newton's method step for finding frequencies.  (Default: 1e-10)
    :type wtol: float, optional
    :param ftol: Error tolerance used in Newton's method step for finding frequencies.  (Default: 1e-10)
    :type ftol: float, optional
    :param niters: The maximum number of Newton's method iterations used to find frequencies.  (Default: 100)
    :type niters: int, optional
    :param wcut: A lower bound on the frequency to cutoff the 1/w.  (Default: 1e-8)
    :type wcut: float, optional
    :param average_coupling: Whether or not to average the coupling constant over a small region, defaults to True
    :type averag_coupling: bool
    """

    def __init__(
        self,
        Nb: int,
        wmin: float,
        wmax: float,
        rho: Optional[
            Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]]
        ] = None,
        atol: float = 0,
        rtol: float = 1e-10,
        nquad: int = 100,
        wtol: float = 1e-10,
        ftol: float = 1e-10,
        niters: float = 100,
        wcut: float = 1e-8,
        average_coupling: bool = True
    ):
        BathDiscretisation.__init__(self, Nb, wmin, wmax)
        self.rho = rho
        self.wcut = wcut
        self.atol = atol
        self.rtol = rtol
        self.nquad = nquad
        self.wtol = wtol
        self.ftol = ftol
        self.niters = niters
        self.average_coupling = average_coupling

    # discretise a bosonic bath using the density algorithm.  Here we allow for specification of the density of frequencies (rho), if this isn't specified we use a density of frequencies
    # that is given by S(w)/w for np.abs(w) > 1e-12 and S(w)/1e-12 for np.abs(w) < 1e-12.
    # this currently doesn't seem to work
    def __call__(
        self, S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit the bath spectral function using the density discretisation approach

        :param S:  The spectral density function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]8]
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        g = None
        w = None

        if self.rho is None:
            def rhofunc(w):
                return S(w) 

            g, w = density_discretisation.discretise(S, rhofunc, self.wmin, self.wmax, self.Nb, atol=self.atol, rtol=self.rtol, nquad=self.nquad, wtol=self.wtol, ftol=self.ftol, niters=self.niters)

        else:
            g, w = density_discretisation.discretise(S, self.rho, self.wmin, self.wmax, self.Nb, atol=self.atol, rtol=self.rtol, nquad=self.nquad, wtol=self.wtol, ftol=self.ftol, niters=self.niters)

        return np.array(g), np.array(w)

    def fit_correlated(
        self,
        S: Callable[[Union[np.ndarray, float]], np.ndarray],
        scalar_func: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
        N: int 
        
    ) -> tuple[np.ndarray, np.ndarray]:
        """Function for fitting a correlated spectral density object using the density discretisation approach

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :param scalar_func: The scalar function used to fit density, defaults to None
        :type scalar_func: Callable[ [ Union[np.ndarray, float]], Union[np.ndarray, float]]
        :param N: The number of correlated degrees of freedom
        :type N: int 
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        g = None
        w = None

        #perform the density discretisation on the scalar function argument
        if self.rho is None:
            def rhofunc(w):
                return scalar_func(w) / np.where(np.abs(w) < self.wcut, self.wcut, np.abs(w))

            g, w = density_discretisation.discretise(scalar_func, rhofunc, self.wmin, self.wmax, self.Nb, atol=self.atol, rtol=self.rtol, nquad=self.nquad, wtol=self.wtol, ftol=self.ftol, niters=self.niters)

        else:
            g, w = density_discretisation.discretise(scalar_func, self.rho, self.wmin, self.wmax, self.Nb, atol=self.atol, rtol=self.rtol, nquad=self.nquad, wtol=self.wtol, ftol=self.ftol, niters=self.niters)

        #now compute spectral function matrix for each frequencys
        w = np.array(w)
        Sw = S(w)

        gp = np.zeros((Sw.shape[2], Sw.shape[0], Sw.shape[1]), dtype=np.complex128)

        for i in range(len(w)):
            M = Sw[:, :, i]
            if not np.allclose(M, M.conj().T):
                raise RuntimeError("Failed to fit correlated bath.  The spectral density matrix is not hermitian.")
            u, v = np.linalg.eigh(M)
            sqrtM = v @ np.diag(np.sqrt(u)) @ v.conj().T

            gp[i, :, :] = sqrtM * g[i] / np.sqrt(scalar_func(w[i]))

        return gp, np.array(w)


class OrthopolDiscretisation:
    """A class wrapping the orthonormal polynomial based discretisation scheme.  This scheme constructs a set of orthonormal polynomials
    satisfying the orthogonality constraint

    .. math::
        \\int_{\\omega_{\\mathrm{min}}}^{\\omega_\\mathrm{max}} S(\\omega) \\pi_i(\\omega) \\pi_j(\\omega) \\mathrm{d}\\omega = \\delta_{ij}.

    The coupling constants and frequencies are then obtained from the weights and nodes, respectively, of the Gaussian quadrature rule associated
    with these orthonormal polynomials.

    Constructor arguments

    :param Nb: The number of discrete points to find
    :type Nb: int
    :param wmin: The minimum allowed frequency.
    :type wmin: float
    :param wmax: The maximum allowed frequency.
    :type wmax: float
    :param moment_scaling: A parameter to scale the frequency coordinate by in order to avoid over/underflows. (Default: None)
    :type moment_scaling: float or None, optional
    :param atol: Absolute tolerance to use in the evaluation of integrals within the discretisation process.  (Default: 0)
    :type atol: float, optional
    :param rtol: Relative tolerance to use in the evaluation of integrals within the discretisation process.  (Default: 1e-10)
    :type rtol: float, optional
    :param minbound: A parameter for early bailout of the moment scaling step due to underflows. (Default: 1e-25)
    :type minbound: float, optional
    :param maxbound: A parameter for early bailout of the moment scaling step due to overflows. (Default: 1e-25)
    :type maxbound: float, optional
    :param moment_scaling_steps: The number of iterations of moment scaling to perform. (Default: 4)
    :type moment_scaling_steps: int, optional
    :param nquad: The degree of the gauss-Legendre polynomial based quadrature scheme used in the evaluation of integrals.  (Default: 100)
    :type nquad: int, optional
    :param alpha: The alpha order of the jacobi polynomial used for the left boundary.  (Default: 1)
    :type alpha: float, optional
    :param beta: The beta order of the jacobi polynomial used for the right boundary.  (Default: 0)
    :type beta: float, optional
    """

    def __init__(
        self,
        Nb: int,
        wmin: float,
        wmax: float,
        moment_scaling: Optional[float] = None,
        atol: float = 0,
        rtol: float = 1e-10,
        minbound: float = 1e-25,
        maxbound: float = 1e25,
        moment_scaling_steps: float = 4,
        nquad: int = 100,
        alpha: float = 1,
        beta: float = 0,
        singular_points: Optional[list] = None,
    ):
        BathDiscretisation.__init__(self, Nb, wmin, wmax)
        self.moment_scaling = moment_scaling
        self.atol = atol
        self.rtol = rtol
        self.minbound = minbound
        self.maxbound = maxbound
        self.moment_scaling_steps = moment_scaling_steps
        self.nquad = nquad
        self.alpha = alpha
        self.beta = beta
        # Locations of integrable algebraic divergences of S(w).  The exponent
        # at each is measured from the integrand, so only the position is
        # needed.  Required for finite-temperature baths, where
        # S(w) = J(w)(coth(bw/2)+1)/2 diverges as w^(s-1) at the origin: without
        # it the adaptive quadrature exhausts its subdivision budget and the
        # discretisation fails outright for small s.
        self.singular_points = [] if singular_points is None else list(singular_points)

    def find_moment_scaling_factor(
        S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]],
        wmin: float,
        wmax: float,
        Nb: int,
        atol: float = 0,
        rtol: float = 1e-10,
        minbound: float = 1e-30,
        maxbound: float = 1e30,
        Nsteps: int = 5,
        nquad: int = 100,
        alpha: float = 1,
        beta: float = 0,
        singular_points: Optional[list] = None,
    ) -> float:
        """Finds a constant to scale the frequency axis by in order to ensure well defined scaling of the modified moments as we go to very high moments.
        here this is done by computing the modified moments up to varying orders (with early termination if the values leave some min and max bounds)
        and fitting the resultant decay or growth to an exponential function.  Based on this fitting we extract a constant that aims to minimise the
        decay or growth, and repeats this process with growing orders (up to the maximum order we need for the discretisation) until it reaches a
        point that the moment decay does not leave the early termination bounds.  This may not always be optimal if the Nsteps variable is too large
        and in this case either try reducing Nsteps.

        :param S: The spectral density function to be decomposed.
        :type S: callable
        :param wmin: The minimum allowed frequency.
        :type wmin: float
        :param wmax: The maximum allowed frequency.
        :type wmax: float
        :param Nb: The number of discrete points to find
        :type Nb: int
        :param atol: Absolute tolerance to use in the evaluation of integrals within the discretisation process.  (Default: 0)
        :type atol: float, optional
        :param rtol: Relative tolerance to use in the evaluation of integrals within the discretisation process.  (Default: 1e-10)
        :type rtol: float, optional
        :param minbound: A parameter for early bailout of the moment scaling step due to underflows. (Default: 1e-25)
        :type minbound: float, optional
        :param maxbound: A parameter for early bailout of the moment scaling step due to overflows. (Default: 1e-25)
        :type maxbound: float, optional
        :param Nsteps: The number of iterations of moment scaling to perform. (Default: 4)
        :type Nsteps: int, optional
        :param nquad: The degree of the gauss-Legendre polynomial based quadrature scheme used in the evaluation of integrals.  (Default: 100)
        :type nquad: int, optional
        :param alpha: The alpha order of the jacobi polynomial used for the left boundary.  (Default: 1)
        :type alpha: float, optional
        :param beta: The beta order of the jacobi polynomial used for the right boundary.  (Default: 0)
        :type beta: float, optional

        """
        Nbs = (np.arange(Nsteps) + 1) * (Nb // (Nsteps + 1))
        ms = 1
        for Nbi in Nbs:
            Nbi = max(2, Nbi)
            moments = np.array(
                orthopol_discretisation.moments(S, wmin, wmax, Nbi, moment_scaling=ms, atol=atol, rtol=rtol, minbound=minbound, maxbound=maxbound, nquad=nquad, alpha=alpha, beta=beta, singular_points=[] if singular_points is None else list(singular_points))
            )
            nm = np.polyfit(np.arange(moments.shape[0]), np.log(np.abs(moments)), 1)[0]
            ms = ms * np.exp(-nm)
            # if this hasn't exited early then we return at this point
            if moments.shape[0] == Nbi * 2:
                return ms
        return ms

    def __call__(
        self, S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit the bath spectral function using the orthopol discretisation approach

        :param S:  The spectral density function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]8]
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        g = None
        w = None

        # if the moment scaling parameter is not zero set its value
        if self.moment_scaling is None:
            self.moment_scaling = OrthopolDiscretisation.find_moment_scaling_factor(S, self.wmin, self.wmax, self.Nb, atol=self.atol, rtol=self.rtol, minbound=self.minbound, maxbound=self.maxbound, Nsteps=self.moment_scaling_steps, nquad=self.nquad, alpha=self.alpha, beta=self.beta, singular_points=self.singular_points)

        g, w = orthopol_discretisation.discretise(S, self.wmin, self.wmax, self.Nb, moment_scaling=self.moment_scaling, atol=self.atol, rtol=self.rtol, nquad=self.nquad, alpha=self.alpha, beta=self.beta, singular_points=self.singular_points)
        return np.array(g), np.array(w)

    def fit_correlated(
        self,
        S: Callable[[Union[np.ndarray, float]], np.ndarray],
        scalar_func: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
        N: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Function for fitting a correlated spectral density object using the orthopol discretisation approach

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :param scalar_func: The scalar function used to fit density, defaults to None
        :type scalar_func: Callable[ [ Union[np.ndarray, float]], Union[np.ndarray, float]]
            :param N: The number of correlated degrees of freedom
        :type N: int 
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        g = None
        w = None

        # if the moment scaling parameter is not zero set its value
        if self.moment_scaling is None:
            self.moment_scaling = OrthopolDiscretisation.find_moment_scaling_factor(scalar_func, self.wmin, self.wmax, self.Nb, atol=self.atol, rtol=self.rtol, minbound=self.minbound, maxbound=self.maxbound, Nsteps=self.moment_scaling_steps, nquad=self.nquad, alpha=self.alpha, beta=self.beta)

        g, w = orthopol_discretisation.discretise(scalar_func, self.wmin, self.wmax, self.Nb, moment_scaling=self.moment_scaling, atol=self.atol, rtol=self.rtol, nquad=self.nquad, alpha=self.alpha, beta=self.beta)

        #now compute spectral function matrix for each frequencys
        w = np.array(w)
        Sw = S(w)

        gp = np.zeros((Sw.shape[2], Sw.shape[0], Sw.shape[1]), dtype=np.complex128)

        for i in range(len(w)):
            M = Sw[:, :, i]
            if not np.allclose(M, M.conj().T):
                raise RuntimeError("Failed to fit correlated bath.  The spectral density matrix is not hermitian.")
            
            u, v = np.linalg.eigh(M)
            sqrtM = v @ np.diag(np.sqrt(u)) @ v.conj().T
            gp[i, :, :] = sqrtM * g[i] / np.sqrt(scalar_func(w[i]))

        return gp, np.array(w)

def _composite_gauss_measure(S, wmin, wmax, npanels, nquad, singular_points=()):
    """The points and weights of a composite Gauss-Legendre rule for S(w)/pi, with panels graded towards each integrable singularity of S."""
    edges = [np.linspace(wmin, wmax, npanels + 1)]
    width = (wmax - wmin) / npanels
    for s in singular_points:
        if wmin <= s <= wmax:
            offsets = width * 0.5 ** np.arange(0, 41)
            edges.append(np.concatenate(([s], s - offsets, s + offsets)))
    edges = np.unique(np.concatenate(edges))
    edges = edges[(edges >= wmin) & (edges <= wmax)]

    nodes, weights = np.polynomial.legendre.leggauss(nquad)
    half = 0.5 * np.diff(edges)[:, np.newaxis]
    x = (0.5 * (edges[1:] + edges[:-1])[:, np.newaxis] + half * nodes).ravel()
    w = (half * weights).ravel()

    values = np.asarray(S(x), dtype=float)
    if values.shape != x.shape:
        values = np.array([S(xi) for xi in x], dtype=float)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("The spectral function is not finite on the quadrature grid: pass its divergences as singular_points.")
    return x, w * np.maximum(values, 0.0) / np.pi


def _sorted_modes(g, w):
    """Order discrete modes by increasing frequency magnitude, as the other discretisations do."""
    order = np.argsort(np.abs(w), kind="stable")
    return g[order], w[order]


def _correlated_couplings(S, scalar_func, g, w):
    """Turn the couplings of a discretised scalar function into those of a spectral density matrix."""
    Sw = S(w)
    gp = np.zeros((Sw.shape[2], Sw.shape[0], Sw.shape[1]), dtype=np.complex128)
    for i in range(len(w)):
        M = Sw[:, :, i]
        if not np.allclose(M, M.conj().T):
            raise RuntimeError("Failed to fit correlated bath.  The spectral density matrix is not hermitian.")
        u, v = np.linalg.eigh(M)
        gp[i, :, :] = v @ np.diag(np.sqrt(np.maximum(u, 0.0))) @ v.conj().T * g[i] / np.sqrt(scalar_func(w[i]))
    return gp, w


class StieltjesDiscretisation(BathDiscretisation):
    """A Gaussian quadrature discretisation built by the discretised Stieltjes procedure: a Lanczos tridiagonalisation of the frequency on a fine quadrature of S(w).

    This gives the nodes and weights of :class:`OrthopolDiscretisation` without evaluating moments, so it also works for a strongly oscillating spectral function.
    The discrete correlation function is essentially exact up to a sharp time, and wrong after it.

    :param Nb: The number of discrete points to find
    :type Nb: int
    :param wmin: The minimum allowed frequency.
    :type wmin: float
    :param wmax: The maximum allowed frequency.
    :type wmax: float
    :param npanels: The number of quadrature panels, which must resolve the structure of S(w). (Default: 4 Nb)
    :type npanels: int, optional
    :param nquad: The number of Gauss-Legendre points in each panel. (Default: 16)
    :type nquad: int, optional
    :param singular_points: Locations of integrable divergences of S(w). (Default: None)
    :type singular_points: list or None, optional
    """

    def __init__(self, Nb: int, wmin: float, wmax: float, npanels: Optional[int] = None, nquad: int = 16, singular_points: Optional[list] = None):
        BathDiscretisation.__init__(self, Nb, wmin, wmax)
        self.npanels = npanels
        self.nquad = nquad
        self.singular_points = [] if singular_points is None else list(singular_points)

    def __call__(
        self, S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit the bath spectral function using the discretised Stieltjes procedure

        :param S:  The spectral density function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]8]
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        npanels = self.npanels if self.npanels is not None else 4 * self.Nb
        x, weights = _composite_gauss_measure(S, self.wmin, self.wmax, npanels, self.nquad, self.singular_points)
        keep = weights > 0
        x, weights = x[keep], weights[keep]
        if len(x) < self.Nb:
            raise RuntimeError("The quadrature grid has fewer points than the requested number of modes: increase npanels.")

        # scaling the frequency keeps the recurrence coefficients of order one
        scale = max(abs(self.wmin), abs(self.wmax))
        xs = x / scale
        total = np.sum(weights)
        Q = np.zeros((self.Nb, len(x)))
        alpha = np.zeros(self.Nb)
        beta = np.zeros(self.Nb - 1)
        q = np.sqrt(weights / total)
        for k in range(self.Nb):
            Q[k] = q
            v = xs * q
            alpha[k] = q @ v
            # orthogonalising twice stops converged Ritz values reappearing as copies
            for _ in range(2):
                v -= Q[: k + 1].T @ (Q[: k + 1] @ v)
            if k < self.Nb - 1:
                beta[k] = np.linalg.norm(v)
                if beta[k] < 1e-12:
                    raise RuntimeError("The Stieltjes procedure broke down: the quadrature grid does not support the requested number of modes.")
                q = v / beta[k]

        nodes, vectors = eigh_tridiagonal(alpha, beta)
        return _sorted_modes(np.sqrt(total) * np.abs(vectors[0]), nodes * scale)

    def fit_correlated(
        self,
        S: Callable[[Union[np.ndarray, float]], np.ndarray],
        scalar_func: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
        N: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Function for fitting a correlated spectral density object using the discretised Stieltjes procedure

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :param scalar_func: The scalar function used to fit the nodes
        :type scalar_func: Callable[ [ Union[np.ndarray, float]], Union[np.ndarray, float]]
        :param N: The number of correlated degrees of freedom
        :type N: int
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        g, w = self(scalar_func)
        return _correlated_couplings(S, scalar_func, g, w)


class UniformDiscretisation(BathDiscretisation):
    """A discretisation into Nb equal frequency cells, each coupling holding the integral of S(w) over its cell.

    Modes at the cell centres recur exactly at 2 pi / dw, which reaches about twice as far per mode as a Gaussian rule, at lower accuracy before then.

    :param Nb: The number of discrete points to find
    :type Nb: int
    :param wmin: The minimum allowed frequency.
    :type wmin: float
    :param wmax: The maximum allowed frequency.
    :type wmax: float
    :param frequency: The frequency of each mode: the cell "centre", or the "centroid" of S(w) over the cell, which matches the first moment but breaks the exact recurrence. (Default: "centre")
    :type frequency: {"centre", "centroid"}, optional
    :param npanels: The number of quadrature panels per cell. (Default: 4)
    :type npanels: int, optional
    :param nquad: The number of Gauss-Legendre points in each panel. (Default: 8)
    :type nquad: int, optional
    :param singular_points: Locations of integrable divergences of S(w). (Default: None)
    :type singular_points: list or None, optional
    """

    def __init__(self, Nb: int, wmin: float, wmax: float, frequency: str = "centre", npanels: int = 4, nquad: int = 8, singular_points: Optional[list] = None):
        BathDiscretisation.__init__(self, Nb, wmin, wmax)
        if frequency not in ("centre", "centroid"):
            raise ValueError("frequency must be 'centre' or 'centroid'")
        self.frequency = frequency
        self.npanels = npanels
        self.nquad = nquad
        self.singular_points = [] if singular_points is None else list(singular_points)

    def __call__(
        self, S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit the bath spectral function using cell integrated couplings

        :param S:  The spectral density function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float, np.complex128]8]
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        x, weights = _composite_gauss_measure(S, self.wmin, self.wmax, self.Nb * self.npanels, self.nquad, self.singular_points)
        dw = (self.wmax - self.wmin) / self.Nb
        cell = np.minimum(((x - self.wmin) / dw).astype(int), self.Nb - 1)
        cell_weight = np.bincount(cell, weights=weights, minlength=self.Nb)
        w = self.wmin + (np.arange(self.Nb) + 0.5) * dw
        if self.frequency == "centroid":
            occupied = cell_weight > 0
            w[occupied] = np.bincount(cell, weights=weights * x, minlength=self.Nb)[occupied] / cell_weight[occupied]
        return _sorted_modes(np.sqrt(cell_weight), w)

    def fit_correlated(
        self,
        S: Callable[[Union[np.ndarray, float]], np.ndarray],
        scalar_func: Callable[[Union[np.ndarray, float]], Union[np.ndarray, float]],
        N: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Function for fitting a correlated spectral density object using cell integrated couplings

        :param S:  The spectral function to be decomposed.
        :type S: Callable[[Union[np.ndarray, float]], np.ndarray]
        :param scalar_func: The scalar function used to fit the cells
        :type scalar_func: Callable[ [ Union[np.ndarray, float]], Union[np.ndarray, float]]
        :param N: The number of correlated degrees of freedom
        :type N: int
        :return: The coupling constants and frequencies of the discrete bath modes
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        g, w = self(scalar_func)
        return _correlated_couplings(S, scalar_func, g, w)
