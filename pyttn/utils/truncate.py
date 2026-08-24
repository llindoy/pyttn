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

import numpy as np


class TruncationBase:
    """Base class for local Hilbert space mode decomposition"""

    def __init__(self) -> None:
        return


class DepthTruncation(TruncationBase):
    """A class for truncating system modes to a fixed number of levels

    Constructor arguments

    :param Lmax: The number of states to include in the local Hilbert space (default:2)
    :type Lmax: int, optional


    Callable arguments

    :param gk: The interaction strength
    :type gk: np.ndarray
    :param wk: The mode frequency
    :type wk: np.ndarray
    :param is_fermion: Whether or not the modes to be truncated are fermionic
    :type is_fermion: bool

    :returns: A list containing the local Hilbert space dimension of each mode
    :rtype: list
    """

    def __init__(self, Lmax: int = 2) -> None:
        self.Lmax = Lmax

    def __call__(self, gk: np.ndarray, wk: np.ndarray, is_fermion: bool) -> list[int]:
        if is_fermion:
            return [2 for i in range(len(wk))]
        else:
            return [self.Lmax for i in range(len(wk))]


class DisplacementTruncation(TruncationBase):
    """A class for truncating bosonic modes by the displacement they actually reach

    Assigns each mode the number of levels its occupation requires within a
    finite propagation window, rather than by mode energy alone.  A bath mode
    :math:`(g_k, \\omega_k)` switched on at :math:`t=0` behaves as a displaced
    oscillator reaching

    .. math::
        n_k(t) = \\left(\\frac{g_k}{\\omega_k}\\right)^2 2 (1 - \\cos\\omega_k t)

    so a quasi-static mode (:math:`\\omega_k t \\ll 1`) never reaches its
    asymptotic displacement :math:`(g_k/\\omega_k)^2` but only
    :math:`(g_k t)^2`.  :class:`EnergyTruncation` assigns
    :math:`\\lfloor E_{\\mathrm{cut}}/\\omega_k \\rfloor`, which is blind to
    both the coupling and the propagation window, so it over-serves weakly
    coupled low-frequency modes and can under-serve strongly coupled ones.
    That distinction matters most for finite-temperature (thermofield) baths,
    where the extended spectral function piles weight up as
    :math:`\\omega^{s-1}` near zero.

    The dimension is :math:`n + n_\\sigma \\sqrt{n} + 1`, the Poissonian tail
    of a coherent state of mean occupation :math:`n`, clipped to
    :math:`[L_{\\mathrm{min}}, L_{\\mathrm{max}}]`.

    The occupation is a leading-order estimate: it treats the system operator
    as a c-number, whereas a mode coupled to a driven system sees a fluctuating
    rather than a static force, so the true occupation can exceed it.  The
    ``safety`` factor multiplies :math:`n` before sizing to guard against that.
    It is applied to the mean, so the retained tail widens with it as
    :math:`\\sqrt{n}`; ``safety=1`` is the bare estimate.  It defaults to 5,
    which is cheap because the rule is self-limiting: raising it only enlarges
    the handful of modes that are actually strongly displaced, unlike an energy
    cut, where a larger cap inflates every low-frequency mode.

    This estimate is specific to a STAR geometry, where each mode is displaced
    independently by the system.  It does not apply to a chain (TEDOPA)
    mapping, in which only the first site couples to the system and excitations
    propagate along the chain; use :class:`EnergyTruncation` there.

    Constructor arguments

    :param tmax: The propagation time the truncation should be valid over
    :type tmax: float
    :param nsigma: Number of standard deviations of the occupation distribution to retain (default: 5)
    :type nsigma: float, optional
    :param safety: Factor applied to the estimated occupation before sizing (default: 5)
    :type safety: float, optional
    :param scale: Prefactor applied to the coupling, for system operators normalised differently from :math:`\\sigma_z` (default: 1)
    :type scale: float, optional
    :param Lmax: The maximum number of states to include in the local Hilbert space (default: 2)
    :type Lmax: int, optional
    :param Lmin: The minimum number of states to include in the local Hilbert space (default: 1)
    :type Lmin: int, optional

    Callable arguments

    :param gk: The interaction strength
    :type gk: np.ndarray
    :param wk: The mode frequency
    :type wk: np.ndarray
    :param is_fermion: Whether or not the modes to be truncated are fermionic
    :type is_fermion: bool

    :returns: A list containing the local Hilbert space dimension of each mode
    :rtype: list
    """

    def __init__(
        self, tmax: float, nsigma: float = 5.0, scale: float = 1.0,
        safety: float = 5.0, Lmax: int = 2, Lmin: int = 1
    ) -> None:
        self.tmax = tmax
        self.nsigma = nsigma
        self.scale = scale
        self.safety = safety
        self.Lmax = Lmax
        self.Lmin = Lmin

    def occupation(self, gk: np.ndarray, wk: np.ndarray) -> np.ndarray:
        """The mean occupation each mode reaches within the propagation window

        :param gk: The interaction strength
        :type gk: np.ndarray
        :param wk: The mode frequency
        :type wk: np.ndarray

        :returns: The mean occupation of each mode at tmax
        :rtype: np.ndarray
        """
        g = self.scale * np.abs(np.asarray(gk, dtype=float))
        w = np.abs(np.asarray(wk, dtype=float))
        # 2(1-cos(w t))/w^2 -> t^2 as w -> 0, evaluated in the stable form
        # 4 sin^2(w t/2)/w^2 = t^2 sinc^2(w t / 2pi) to avoid 0/0
        return (g * self.tmax) ** 2 * np.sinc(w * self.tmax / (2 * np.pi)) ** 2

    def truncate_bosonic(self, gk: np.ndarray, wk: np.ndarray) -> list[int]:
        """Truncate a bosonic mode using coupling constants and frequencies

        :param gk: The interaction strength
        :type gk: np.ndarray
        :param wk: The mode frequency
        :type wk: np.ndarray

        :returns: A list containing the local Hilbert space dimension of each mode
        :rtype: list
        """
        # occupation() stays the bare physical estimate so it remains usable as
        # a diagnostic; the safety factor is applied here, at sizing time
        n = self.safety * self.occupation(gk, wk)
        d = np.ceil(n + self.nsigma * np.sqrt(n)) + 1
        d = np.clip(d, self.Lmin, self.Lmax)
        return [int(v) for v in d]

    def __call__(self, gk: np.ndarray, wk: np.ndarray, is_fermion: bool) -> list[int]:
        if is_fermion:
            return [2 for i in range(len(wk))]
        else:
            return self.truncate_bosonic(gk, wk)


class EnergyTruncation(TruncationBase):
    """A class for truncating system modes to a fixed number of levels

    Constructor arguments

    :param ecut: The maximum energy to include in the problem (defaul: 0)
    :type ecut: float, optional
    :param Lmax: The maximum number of states to include in the local Hilbert space (default:2)
    :type Lmax: int, optional
    :param Lmin: The minimum number of states to include in the local Hilbert space (default:1)
    :type Lmin: int, optional
    :param func: Whether to use the absolute value or real part of the frequency. (default: "abs")
    :type func: {"abs", "real"}, optional


    Callable arguments

    :param gk: The interaction strength
    :type gk: np.ndarray
    :param wk: The mode frequency
    :type wk: np.ndarray
    :param is_fermion: Whether or not the modes to be truncated are fermionic
    :type is_fermion: bool

    :returns: A list containing the local Hilbert space dimension of each mode
    :rtype: list
    """

    def __init__(
        self, ecut: float = 0, Lmax: int = 2, Lmin: int = 1, func: str = "abs"
    ):
        self.ecut = ecut
        self.Lmax = Lmax
        self.Lmin = Lmin
        self.func = func

    def truncate_bosonic(self, gk: np.ndarray, wk: np.ndarray) -> list[int]:
        """Truncate a bosonic mode using coupling constants and frequencies

        :param gk: The interaction strength
        :type gk: np.ndarray
        :param wk: The mode frequency
        :type wk: np.ndarray

        :returns: A list containing the local Hilbert space dimension of each mode
        :rtype: list
        """
        _wk = np.zeros(wk.shape, dtype=float)
        if self.func == "abs":
            for i in range(len(wk)):
                _wk[i] = np.abs(wk[i])
        else:
            for i in range(len(wk)):
                _wk[i] = np.real(wk[i])

        Nb = []
        for i in range(len(wk)):
            nbose = self.Lmax
            if self.ecut is not None:
                nbose = int(self.ecut / np.real(_wk[i]))
            if nbose < self.Lmin:
                nbose = self.Lmin

            if nbose > self.Lmax:
                nbose = self.Lmax
            Nb.append(nbose)
        return Nb

    def __call__(self, gk: np.ndarray, wk: np.ndarray, is_fermion: bool) -> list[int]:
        if is_fermion:
            return [2 for i in range(len(wk))]
        else:
            return self.truncate_bosonic(gk, wk)
