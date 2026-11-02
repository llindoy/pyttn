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

from pyttn import (
    SOP,
    OPBase,
    boson_mode,
    fermion_mode,
    ntreeBuilder,
    ntreeNode,
    sSOP,
    system_modes,
)
from pyttn.utils.mode_combination import ModeCombination
from pyttn.utils.truncate import DepthTruncation, TruncationBase  #

from ..heom import add_bosonic_bath_generator, add_fermionic_bath_generator, bosonic_heom_modes


class ExpFitBath(metaclass=abc.ABCMeta):
    """The base class for handling a generic bath representing an exponential fit to a bath correlation function."""

    @abc.abstractmethod
    def __init__(self):
        pass

    def add_bath_tree(
        self,
        node: ntreeNode,
        degree: int,
        chi: Union[int , list[int] , Callable[[int], int]],
        lhd: Optional[Union[int , list[int] , Callable[[int], int]]] = None,
    ) -> list[list[int]]:
        """Append a tree as a child of node that represents the modes represented by this expfit bath object.

        :param node: The node where the subtree should be added
        :type node: ntreeNode
        :param degree: The degree of the tree.  If degree = 1 this appends an MPS subtree otherwise it adds a balanced degree-ary tree.
        :type degree: int
        :param chi: The bond dimension to insert throughout the tree.  This can accept all types supported by the ntreeBuilder objects
        :type chi: int | list[int] | Callable[int, int])
        :param lhd: The dimension of local Hilbert space transformation nodes.  This can accept all types supported by the ntreeBuilder objects. (Default: None)
        :type lhd: int, list[int], (callable(int)), optional

        :return: The indices of leaf nodes added to the tree
        :rtype: list[list[int]]
        """

        nelem = node.size()

        lmode_dims = self._sysinf.mode_dimensions()

        if len(lmode_dims) == 0:
            return []

        nindex = node.index()

        if degree == 1:
            if isinstance(lhd, list) or lhd is not None:
                ntreeBuilder.mps_subtree(node, lmode_dims, chi, lhd)
            else:
                ntreeBuilder.mps_subtree(node, lmode_dims, chi)
        elif degree > 1:
            # ntreeBuilder.mlmctdh_subtree roots the degree-ary tree at the node it is
            # given (appending `degree` children to it), so insert a dedicated child to
            # root the bath subtree at - preserving this method's append-as-child
            # contract and keeping multi-channel baths on separate branches.
            if callable(chi):
                node.insert(chi(0))
            elif isinstance(chi, list):
                node.insert(chi[0])
            else:
                node.insert(chi)
            sub = node[nelem]
            if isinstance(lhd, list) or lhd is not None:
                ntreeBuilder.mlmctdh_subtree(sub, lmode_dims, degree, chi, lhd)
            else:
                ntreeBuilder.mlmctdh_subtree(sub, lmode_dims, degree, chi)
        else:
            raise RuntimeError("Cannot add tree with Degree < 1.")

        linds = node[nelem].leaf_indices()
        indices = [nindex + li for li in linds]
        return indices
    
    def identity_product_state(self, method: str = "heom") -> list[np.ndarray]:
        """Set up arrays necessary to construct the identity state used for trace evaluation with na
        expfit bath object.
        For method = "heom", this corresponds to the vacuum state of the  bath
        For method = "pseudomode", this corresponds to a flattened identity operator

        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}

        :return: A list of numpy arrays that are used to set the identity operator for the bath modes.
        :rtype: list[np.ndarray]
        """
        lmode_dims = self._sysinf.mode_dimensions()

        res = []
        if method == "heom":
            for dim in lmode_dims:
                state_vec = np.zeros(dim, dtype=np.complex128)
                state_vec[0] = 1
                res.append(state_vec)
        elif method == "pseudomode":
            for dim in lmode_dims:
                sqdim = int(np.sqrt(dim))
                if not (sqdim * sqdim == dim):
                    raise RuntimeError(
                        "Failed to set up bath identity product state.  Invalid mode dimensions (must be a square number)."
                    )
                state_vec = np.identity(sqdim, dtype=np.complex128).flatten()
                res.append(state_vec)
        else:
            raise RuntimeError(
                "Failed to set up bath identity product state.  Unknown method argument."
            )
        return res

    def vacuum_state(self) -> list[int]:
        """Return the a list representing the vacuum state associated with the exponential fit bath object
        
        :return: A list containing the basis indices for each mode that correspond to the vacuum state
        :rtype: list[int]
        """
        lmode_dims = self._sysinf.mode_dimensions()
        return [0 for i in range(lmode_dims)]

class ExpFitOQSBath(ExpFitBath):
    """The base class for handling a bath representing an exponential fit to a bath correlation function
    of the form

    .. math::
        C(t) = \\sum_k d_{k} \\exp(-z_k t)

    :param dk: The coefficient in the exponential decomposition
    :type dk: np.ndarray
    :param zk: The decay rates in the exponential decomposition
    :type zk: np.ndarray
    :param fermionic: Whether or not the bath is a fermionic bath (default False)
    :type fermionic: bool, optional
    :param combine_real: Whether or not to combine real frequency modes (default False)
    :type combine_real: bool, optional
    :param tol: The tolerance used to determine if a mode is a real frequency mode (default 1e-12)
    :type tol: float, optional
    """

    def __init__(
        self,
        dk: np.ndarray,
        zk: np.ndarray,
        fermionic: bool = False,
        combine_real: bool = False,
        tol: float = 1e-12,
    ) -> None:
        if len(dk) != len(zk):
            raise RuntimeError("Invalid bath decomposition")

        self._ck = dk
        self._wk = zk
        self._real_mode = []
        self._composite_modes = []

        _dk = []
        _zk = []

        counter = 0
        for i in range(len(dk)):
            if combine_real and np.abs(np.imag(zk[i])) < tol:
                _zk.append(zk[i])  # set the mode frequency
                _dk.append(np.sqrt(dk[i]))  # set the mode coupling constant
                # flag that this is a real valued mode
                self._real_mode.append(True)

                # set up the information that will be used for additional mode combination.
                self._composite_modes.append([counter])
                counter = counter + 1

            # otherwise we add on separate modes for forward and backward paths
            else:
                # handle the forward path object
                _zk.append(zk[i])
                _dk.append(np.sqrt(dk[i]))
                self._real_mode.append(False)

                # handle the backward path object
                _zk.append(np.conj(zk[i]))
                _dk.append(np.sqrt(np.conj(dk[i])))
                self._real_mode.append(False)

                # now set up the information that will be used for attempting additional mode combination
                self._composite_modes.append([counter, counter + 1])
                counter = counter + 2

        self._dk = np.array(_dk, dtype=np.complex128)
        self._zk = np.array(_zk, dtype=np.complex128)

        self._fermion = fermionic
        self._mode_dims = []
        self._sysinf = None

    def is_fermionic(self) -> bool:
        """Returns whether or not the bath is fermionic
        :rtype: bool
        """
        return self._fermion

    def Ct(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """Returns the value of the non-interacting bath correlation function evaluated at the time points t,
        defined by:

        .. math::
            C(t) = \\sum_k d_{k} \\exp(-z_k t)

        :param t: time
        :type t: np.ndarray
        :return: The bath correlation function
        :rtype: np.ndarray

        """
        return_scalar = False
        if isinstance(t, (float, int)):
            t = np.array([t])
            return_scalar = True

        ret = np.zeros(t.shape, dtype=np.complex128)
        for k in range(len(self._ck)):
            ret += self._ck[k] * np.exp(-self._wk[k] * t)

        if return_scalar:
            return ret[0]
        else:
            return ret

    def _get_composite_params(
        self,
    ) -> tuple[list[list[np.complex128]], list[list[np.complex128]]]:
        zks = [[self._zk[x] for x in cmode] for cmode in self._composite_modes]
        dks = [[self._dk[x] for x in cmode] for cmode in self._composite_modes]
        return dks, zks

    @property
    def mode_dims(self) -> list[int]:
        """An array containing the dimensionality of each of the modes"""
        return self._mode_dims

    @property
    def dk(self) -> np.ndarray:
        """An array containing the bath decomposition coefficients"""
        return self._dk

    @property
    def zk(self) -> np.ndarray:
        """An array containing the bath decomposition decay rates"""
        return self._zk


class ExpFitBosonicBath(ExpFitOQSBath):
    """A class for handling a bosonic bath representing an exponential fit to a bath correlation function
    of the form

    .. math::
        C(t) = \\sum_k d_{k} \\exp(-z_k t)

    :param dk: The coefficient in the exponential decomposition
    :type dk: np.ndarray
    :param zk: The decay rates in the exponential decomposition
    :type zk: np.ndarray
    :param combine_real: Whether or not to combine real frequency modes (default False)
    :type combine_real: bool, optional
    :param tol: The tolerance used to determine if a mode is a real frequency mode (default 1e-12)
    :type tol: float, optional
    """

    def __init__(
        self,
        dk: np.ndarray,
        zk: np.ndarray,
        combine_real: bool = False,
        tol: float = 1e-12,
    ) -> None:
        ExpFitOQSBath.__init__(
            self, dk, zk, fermionic=False, combine_real=combine_real, tol=tol
        )
        self.truncate_modes()

    def heom_modes(self, **ado_kwargs) -> list:
        """Return the (z, lowering, raising_left, raising_right) coefficients of each HEOM mode."""
        return bosonic_heom_modes(*self._get_composite_params(), **ado_kwargs)

    def truncate_modes(self, truncation: Optional[TruncationBase] = None) -> None:
        """Determines the local Hilbert space dimension (stored in mode_dims) of each of the bosonic bath modes
        using the truncation rule defined in the truncation object.

        :param truncation: The truncation rule used to determine the potentially frequency and coupling strength dependent local Hilbert space dimension for each mode in the bath. (Default DepthTruncation(8))
        :type truncation: TruncationBase, optional

        """
        if truncation is None:
            truncation = DepthTruncation(8)
        self._mode_dims = truncation(self._dk, self._zk, False)

    def system_information(
        self, mode_comb: Optional[ModeCombination] = None, force_evaluate: bool = False
    ) -> system_modes:
        """Constructs and returns a system_modes object suitable for handling the bath degrees of freedom described by this object.

        :param mode_comb: A mode combination object to apply to the system information class.  (Default: None)
        :type mode_comb: ModeCombination, optional
        :param force_evaluate: Forces evaluation of the system_modes object regardless of whether or not one has already been formed. (Default: False)
        :type force_evaluation: bool, optional

        :return: Bath system information
        :rtype: system_modes
        """

        if self._sysinf is None or force_evaluate:
            if not len(self._mode_dims) == len(self._zk):
                raise RuntimeError(
                    "Failed to compute system information object.  The bath object has not not been truncated."
                )

            self._sysinf = system_modes(len(self._composite_modes))
            for ind, cmode in enumerate(self._composite_modes):
                self._sysinf[ind] = [boson_mode(self._mode_dims[x]) for x in cmode]

            if mode_comb is not None:
                self._sysinf = mode_comb(self._sysinf)
        return self._sysinf

    def __str__(self) -> str:
        return (
            "bosonic bath: \n "
            + "\n \alpha "
            + str(self._ck)
            + "\n \nu "
            + str(self._wk)
            + "\n modes "
            + str(self._mode_dims)
            + "\n composite "
            + str(self._composite_modes)
        )

    def add_system_bath_generator(
        self,
        H: Union[sSOP, SOP],
        Sp: OPBase,
        Sm: Optional[OPBase] = None,
        method: str = "heom",
        binds: Optional[list[int]] = None,
        bskip: Optional[int] = 2,
        ado_scaling: str = "balance",
        ado_scaling_power: float = 0.5,
        ado_scaling_threshold: float = 1.0,
        ado_scaling_maximum: float = 1e8,
    ) -> Union[sSOP, SOP]:
        """Attach the bath and system bath coupling Generators associated with this bath object to an existing SOP Generator

        :param H: The total Generator
        :type H: sSOP | SOP
        :param Sp: A list containing the left and right acting operators that couples to the bath annihilation operator terms
        :type Sp: OPBase
        :param Sm: A list containing the left and right operator that couples to the bath creation operator terms.  If set to None then, we consider coupling of the form Sp(:math:`a^\\dagger` + a) (Default: None)
        :type Sm: OPBase, optional
        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds: list[int], optional
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: int, optional

        :return: The total Generator now including the system bath terms
        :rtype: sSOP | SOP
        """

        dks, zks = super()._get_composite_params()

        H = add_bosonic_bath_generator(
            H, Sp, dks, zks, Sm=Sm, binds=binds, bskip=bskip, method=method,
            ado_scaling=ado_scaling, ado_scaling_power=ado_scaling_power,
            ado_scaling_threshold=ado_scaling_threshold,
            ado_scaling_maximum=ado_scaling_maximum,
        )
        return H

    def system_bath_generator(
        self,
        Sp: OPBase,
        Sm: Optional[OPBase] = None,
        method: str = "heom",
        binds: Optional[list[int]] = None,
        bskip: Optional[int] = 2,
        dtype: Union[np.float64, np.complex128, float, complex] = np.complex128,
        ado_scaling: str = "balance",
        ado_scaling_power: float = 0.5,
        ado_scaling_threshold: float = 1.0,
        ado_scaling_maximum: float = 1e8,
    ) -> sSOP:
        """Construct a sSOP containing the system bath Generator of the object.

        :param Sp: A list containing the left and right acting operators that couples to the bath annihilation operator terms
        :type Sp: OPBase
        :param Sm: A list containing the left and right operator that couples to the bath creation operator terms.  If set to None then, we consider coupling of the form Sp(a^\\dagger + a) (Default: None)
        :type Sm: OPBase, optional
        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds: list, optional
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: int, optional
        :param ado_scaling: Strategy for rescaling the ADO basis (HEOM only); see
            :mod:`pyttn.oqs.heom.ado_scaling`.  Defaults to "balance".
        :type ado_scaling: str, optional
        :param ado_scaling_power: Exponent applied to the scaling ratio, defaults to 0.5
        :type ado_scaling_power: float, optional
        :param ado_scaling_threshold: Only rescale modes with ratio above this, defaults to 1.0
        :type ado_scaling_threshold: float, optional
        :param ado_scaling_maximum: Cap on the scaling factors, defaults to 1e8
        :type ado_scaling_maximum: float, optional

        :return: The total Generator now including the system bath terms
        :rtype: sSOP
        """

        dks, zks = super()._get_composite_params()

        H = sSOP(dtype=dtype)

        H = add_bosonic_bath_generator(
            H, Sp, dks, zks, Sm=Sm, binds=binds, bskip=bskip, method=method,
            ado_scaling=ado_scaling, ado_scaling_power=ado_scaling_power,
            ado_scaling_threshold=ado_scaling_threshold,
            ado_scaling_maximum=ado_scaling_maximum,
        )
        return H


class _ExpFitFermionicBath(ExpFitOQSBath):
    """A class for handling a simple fermionic bath representing an exponential fit to a bath correlation function
    of the form

    .. math::
        C(t) = \\sum_k d_{k} \\exp(-z_k t)

    :param dk: The coefficient in the exponential decomposition
    :type dk: np.ndarray
    :param zk: The decay rates in the exponential decomposition
    :type zk: np.ndarray
    :param sigma: The bath channel this fit describes ("+" filled or "-" empty),
        either a single label for every composite or one label per composite (default "+")
    :type sigma: str or list, optional
    :param combine_real: Whether or not to combine real frequency modes (default False)
    :type combine_real: bool, optional
    :param tol: The tolerance used to determine if a mode is a real frequency mode (default 1e-12)
    :type tol: float, optional
    """

    def __init__(self, dk, zk, sigma="+", combine_real=False, tol=1e-12):
        ExpFitOQSBath.__init__(
            self, dk, zk, fermionic=True, combine_real=combine_real, tol=tol
        )
        self._sigma = sigma
        self.truncate_modes()

    def truncate_modes(self, truncation: Optional[TruncationBase] = None):
        """Determines the local Hilbert space dimension (stored in mode_dims) of each of the fermionic bath modes
        using the truncation rule defined in the truncation object.

        :param truncation: The truncation rule used to determine the potentially frequency and coupling strength dependent local Hilbert space dimension for each mode in the bath. (Default DepthTruncation(2))
        :type truncation: TruncationBase, optional
        """
        if truncation is None:
            truncation = DepthTruncation(2)
        self._mode_dims = truncation(self._dk, self._zk, True)

    def __str__(self):
        return (
            "fermionic bath channel: "
            + "\n \alpha "
            + str(self._ck)
            + "\n \nu "
            + str(self._wk)
            + "\n modes "
            + str(self._mode_dims)
            + "\n composite "
            + str(self._composite_modes)
        )

    def system_information(self, mode_comb: Optional[ModeCombination] = None, force_evaluate: bool = False) -> system_modes:
        """Constructs and returns a system_modes object suitable for handling the bath degrees of freedom described by this object.

        :param mode_comb: A mode combination object to apply to the system information class.  (Default: None)
        :type mode_comb: ModeCombination, optional
        :param force_evaluate: Forces evaluation of the system_modes object regardless of whether or not one has already been formed. (Default: False)
        :type force_evaluation: bool, optional

        :return: Bath system information
        :rtype: system_modes
        """

        if self._sysinf is None or force_evaluate:
            self._sysinf = system_modes(len(self._composite_modes))
            for ind, cmode in enumerate(self._composite_modes):
                self._sysinf[ind] = [fermion_mode() for x in cmode]

            if mode_comb is not None:
                self._sysinf = mode_comb(self._sysinf)
        return self._sysinf

    def identity_product_state(self, method: str = "heom") -> list[np.ndarray]:
        """Per-leaf trace-state vectors for a fermionic exponential-fit bath.

        For ``method="heom"`` this is the auxiliary-mode vacuum on every leaf.
        For ``method="pseudomode"`` each composite leaf holds a pseudomode and
        its tilde partner in the superfermion (Dzhioev-Kosov) vectorisation, so
        the trace vector is the phased pairing state ``(1, 0, 0, -i)`` per
        (mode, tilde) pair rather than a flattened identity.

        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}

        :return: A list of numpy arrays, one per composite leaf.
        :rtype: list[np.ndarray]
        """
        if method == "heom":
            return super().identity_product_state(method=method)
        if method != "pseudomode":
            raise RuntimeError(
                "Failed to set up bath identity product state.  Unknown method argument."
            )
        pair = np.array([1.0, 0.0, 0.0, -1.0j], dtype=np.complex128)
        res = []
        for dim in self._sysinf.mode_dimensions():
            vec = np.array([1.0], dtype=np.complex128)
            rem = dim
            while rem > 1:
                if rem % 4 != 0:
                    raise RuntimeError(
                        "Failed to set up fermionic pseudomode identity product "
                        "state.  Composite leaves must consist of (mode, tilde) pairs."
                    )
                vec = np.kron(vec, pair)
                rem //= 4
            res.append(vec)
        return res

    def _composite_sigmas(self) -> list[str]:
        """The channel label of each composite mode, as a list."""
        if isinstance(self._sigma, str):
            return [self._sigma] * len(self._composite_modes)
        return list(self._sigma)

    def initial_product_state(self, method: str = "pseudomode") -> list[np.ndarray]:
        """Per-leaf initial-state vectors for a fermionic exponential-fit bath.

        For ``method="heom"`` every auxiliary mode starts in its vacuum.  For
        ``method="pseudomode"`` an empty-channel pseudomode starts unoccupied
        (``vec(|0><0|) = (1,0,0,0)``) while a filled-channel one starts occupied,
        which in the superfermion vectorisation is the phased ``(0,0,0,-i)``.

        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}

        :return: A list of numpy arrays, one per composite leaf.
        :rtype: list[np.ndarray]
        """
        if method == "heom":
            return super().identity_product_state(method="heom")
        if method != "pseudomode":
            raise RuntimeError(
                "Failed to set up bath initial product state.  Unknown method argument."
            )
        empty = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        filled = np.array([0.0, 0.0, 0.0, -1.0j], dtype=np.complex128)
        res = []
        for dim, s in zip(self._sysinf.mode_dimensions(), self._composite_sigmas()):
            if dim != 4:
                raise RuntimeError(
                    "Failed to set up fermionic pseudomode initial product "
                    "state.  Composite leaves must consist of a single (mode, tilde) pair."
                )
            res.append(filled.copy() if s == "+" else empty.copy())
        return res

    def add_system_bath_generator(
        self,
        H: Union[SOP, sSOP],
        Sp: OPBase,
        Sm: OPBase,
        method: str = "heom",
        binds: Optional[list[int]] = None,
        bskip: Optional[int] = 2,
        **ado_scaling_kwargs,
    ) -> Union[SOP, sSOP]:
        """Attach the bath and system bath coupling Generators associated with this bath object to an existing SOP Generator

        :param H: The total Generator
        :type H: sSOP | SOP
        :param Sp: A list containing the left and right acting operators that couples to the bath annihilation operator terms
        :type Sp: OPBase
        :param Sm: A list containing the left and right operator that couples to the bath creation operator terms.  If set to None then, we consider coupling of the form Sp(a^\\dagger + a) (Default: None)
        :type Sm: OPBase, optional
        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds: list[int], optional
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: int, optional
        :param ado_scaling_kwargs: ADO-rescaling options forwarded to the HEOM
            generator (ignored by the pseudomode generator)
        :type ado_scaling_kwargs: dict, optional

        :return: The total Generator now including the system bath terms
        :rtype: type(H)
        """

        dks, zks = super()._get_composite_params()

        if method != "heom" and ado_scaling_kwargs:
            ado_scaling_kwargs = {}
        H = add_fermionic_bath_generator(
            H, Sp, Sm, dks, zks, sigma=self._composite_sigmas(), binds=binds,
            bskip=bskip, method=method, **ado_scaling_kwargs
        )
        return H


class SplitExpFitFermionicBath:
    """A class for handling a fermionic bath representing an exponential fit to a bath correlation function
    of the form in which we split the bath into two coupling points associated with filled and unfilled channels

    The two channels can be laid out in the tree in one of two ways:

    - ``attachment="branch"`` (the physically-motivated default): two independent subtrees for filled and unfilled bath.
    - ``attachment="merge"``: both baths are merged into a single subtree

    :param dkp: Coefficients for the filled (``sigma="+"``) channel
    :type dkp: np.ndarray
    :param zkp: Exponents for the filled (`sigma="+"``) channel
    :type zkp: np.ndarray
    :param dkm: Coefficients for the empty (``sigma="-"``) channel
    :type dkm: np.ndarray
    :param zkm: Exponents for the empty (``sigma="-"``) channel
    :type zkm: np.ndarray
    :param attachment: How to attach the two channels to the tree. (Default "branch")
    :type attachment: {"branch", "merge"}, optional
    :param ordering:  Ordering of filled and empty modes when ``attachment="merge"``. Defaults to ``"filled_first"``
    :type ordering: {"filled_first", "interleaved"} or list[tuple[str, int]], optional
    """

    def __init__(self, dkp: np.ndarray, zkp: np.ndarray, dkm: np.ndarray, zkm: np.ndarray, attachment: str = "branch", ordering: Union[str, list] = "filled_first"):
        if attachment not in ("branch", "merge"):
            raise ValueError(f"Unknown attachment '{attachment}'; expected 'branch' or 'merge'.")
        self._filled = _ExpFitFermionicBath(dkp, zkp, sigma="+")
        self._empty = _ExpFitFermionicBath(dkm, zkm, sigma="-")
        self._attachment = attachment
        self._ordering = ordering
        self._leaf_source: Optional[list] = None

    def is_fermionic(self) -> bool:
        """Returns True: a split bath is always fermionic."""
        return True

    def truncate_modes(self, truncation: Optional[TruncationBase] = None):
        """Apply the same truncation rule to both channels.

        :param truncation: The truncation rule used to determine the potentially frequency and coupling strength dependent local Hilbert space dimension for each mode in the bath. (Default DepthTruncation(2))
        :type truncation: TruncationBase, optional
        """
        self._filled.truncate_modes(truncation)
        self._empty.truncate_modes(truncation)

    def system_information(self, mode_comb=None, force_evaluate=False):
        """Force both channels to evaluate their own internal system_modes objects; see :meth:`_ExpFitFermionicBath.system_information`."""
        self._filled.system_information(mode_comb=mode_comb, force_evaluate=force_evaluate)
        self._empty.system_information(mode_comb=mode_comb, force_evaluate=force_evaluate)

    def _resolve_merge_order(self) -> list:
        nf, ne = len(self._filled._composite_modes), len(self._empty._composite_modes)
        full = [("filled", i) for i in range(nf)] + [("empty", i) for i in range(ne)]
        if self._ordering == "filled_first":
            return full
        if self._ordering == "interleaved":
            order = []
            for i in range(max(nf, ne)):
                if i < nf:
                    order.append(("filled", i))
                if i < ne:
                    order.append(("empty", i))
            return order
        if isinstance(self._ordering, list):
            if sorted(self._ordering) != sorted(full):
                raise ValueError(f"Custom ordering must contain each of {full} exactly once.")
            return list(self._ordering)
        raise ValueError(f"Unknown ordering '{self._ordering}'; expected 'filled_first', 'interleaved', or an explicit list of ('filled'|'empty', index) tuples.")

    def add_bath_tree(self, node: ntreeNode, degree: int, chi, lhd=None) -> list:
        """Attach both channels under ``node``, per ``attachment``/``ordering``; see the class docstring."""
        if self._attachment == "branch":
            # each call appends its own subtree as a new child of node - DFS leaf
            # order therefore visits every filled composite before any empty composite.
            self._filled.add_bath_tree(node, degree, chi, lhd)
            self._empty.add_bath_tree(node, degree, chi, lhd)
            self._leaf_source = [("filled", i) for i in range(len(self._filled._composite_modes))] + [("empty", i) for i in range(len(self._empty._composite_modes))]
        else:
            order = self._resolve_merge_order()
            fdk, fzk = self._filled.dk, self._filled.zk
            edk, ezk = self._empty.dk, self._empty.zk
            f_comp, e_comp = self._filled._composite_modes, self._empty._composite_modes
            dk = []
            zk = []
            for ch, i in order:
                comp = f_comp[i] if ch == "filled" else e_comp[i]
                src_dk, src_zk = (fdk, fzk) if ch == "filled" else (edk, ezk)
                dk.append([src_dk[x] for x in comp])
                zk.append([src_zk[x] for x in comp])
            flat_dk = [x for group in dk for x in group]
            flat_zk = [x for group in zk for x in group]
            merged_sigmas = ["+" if ch == "filled" else "-" for ch, _ in order]
            self._merged = _ExpFitFermionicBath(np.array(flat_dk, dtype=np.complex128), np.array(flat_zk, dtype=np.complex128), sigma=merged_sigmas, combine_real=False)
            # The flat inputs are the channels' already-processed (square-rooted,
            # conjugate-paired) values, which the constructor would process a
            # second time - restore them directly, along with composite
            # groupings matching the original (already-paired) structure.
            self._merged._dk = np.array(flat_dk, dtype=np.complex128)
            self._merged._zk = np.array(flat_zk, dtype=np.complex128)
            offset = 0
            merged_composites = []
            for group in dk:
                merged_composites.append(list(range(offset, offset + len(group))))
                offset += len(group)
            self._merged._composite_modes = merged_composites
            self._merged.truncate_modes()
            self._merged.system_information()
            self._merged.add_bath_tree(node, degree, chi, lhd)
            self._leaf_source = order
        return []

    @property
    def _composite_modes(self) -> list:
        """Composite-mode raw-index groupings, in the same order the leaves ended up in
        the tree built by :meth:`add_bath_tree` (which must be called first), using a
        combined raw-index numbering spanning both channels (filled channel's own raw
        indices first, then empty channel's shifted to continue immediately after)."""
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before _composite_modes is available.")
        if self._attachment == "merge":
            return self._merged._composite_modes
        offset = len(self._filled.mode_dims)
        result = []
        for ch, i in self._leaf_source:
            if ch == "filled":
                result.append(list(self._filled._composite_modes[i]))
            else:
                result.append([x + offset for x in self._empty._composite_modes[i]])
        return result

    @property
    def mode_dims(self) -> list[int]:
        """The local Hilbert space dimension of each raw mode, in the combined
        (filled-then-empty) numbering used by :attr:`_composite_modes`."""
        if self._attachment == "merge":
            return self._merged.mode_dims
        return list(self._filled.mode_dims) + list(self._empty.mode_dims)

    def identity_product_state(self, method: str = "pseudomode") -> list[np.ndarray]:
        """Per-leaf identity-state arrays (one per composite leaf, in the same order as
        :meth:`add_bath_tree`'s resulting tree leaves), delegating to each channel's own
        :meth:`ExpFitBath.identity_product_state`. See that method for the ``method``
        argument's meaning.

        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}

        :return: A list of numpy arrays, one per composite leaf.
        :rtype: list[np.ndarray]
        """
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before identity_product_state is available.")
        if self._attachment == "merge":
            return self._merged.identity_product_state(method=method)
        filled_states = iter(self._filled.identity_product_state(method=method))
        empty_states = iter(self._empty.identity_product_state(method=method))
        return [next(filled_states) if ch == "filled" else next(empty_states) for ch, _ in self._leaf_source]

    def initial_product_state(self, method: str = "pseudomode") -> list[np.ndarray]:
        """Per-leaf initial-state arrays (one per composite leaf, in the same order as
        :meth:`add_bath_tree`'s resulting tree leaves), delegating to each channel's own
        :meth:`_ExpFitFermionicBath.initial_product_state` - filled-channel pseudomodes
        start occupied, empty-channel ones start unoccupied, HEOM auxiliary modes start
        in their vacuum.

        :param method: The method used to represent the bath.
        :type method: {"heom", "pseudomode"}

        :return: A list of numpy arrays, one per composite leaf.
        :rtype: list[np.ndarray]
        """
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before initial_product_state is available.")
        if self._attachment == "merge":
            return self._merged.initial_product_state(method=method)
        filled_states = iter(self._filled.initial_product_state(method=method))
        empty_states = iter(self._empty.initial_product_state(method=method))
        return [next(filled_states) if ch == "filled" else next(empty_states) for ch, _ in self._leaf_source]

    def add_system_bath_generator(self, H, Sp, Sm, method="pseudomode", binds=None, bskip=2, **ado_scaling_kwargs):
        """Add both channels' system-bath coupling generators to ``H``, splitting ``binds``
        between channels according to the tree layout chosen by :meth:`add_bath_tree`
        (which must be called first). See :meth:`_ExpFitFermionicBath.add_system_bath_generator`
        for parameter meanings - identical here, just applied once per channel, using the
        same ``Sp``/``Sm`` for both (each channel's generator selects the appropriate
        left/right slots from its own ``sigma``)."""
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before add_system_bath_generator.")
        if binds is None:
            nb = sum(len(c) for c in self._composite_modes)
            binds = list(range(bskip, bskip + nb))
        if self._attachment == "merge":
            return self._merged.add_system_bath_generator(H, Sp, Sm, method=method, binds=binds, **ado_scaling_kwargs)
        # binds is flat over composite-groups in _leaf_source order; expand per-group to raw-mode binds
        composite_binds = []
        idx = 0
        for ch, i in self._leaf_source:
            n = len(self._filled._composite_modes[i]) if ch == "filled" else len(self._empty._composite_modes[i])
            composite_binds.append(binds[idx:idx + n])
            idx += n
        binds_filled = [b for (ch, _), bs in zip(self._leaf_source, composite_binds) if ch == "filled" for b in bs]
        binds_empty = [b for (ch, _), bs in zip(self._leaf_source, composite_binds) if ch == "empty" for b in bs]
        H = self._filled.add_system_bath_generator(H, Sp, Sm, method=method, binds=binds_filled, **ado_scaling_kwargs)
        H = self._empty.add_system_bath_generator(H, Sp, Sm, method=method, binds=binds_empty, **ado_scaling_kwargs)
        return H
