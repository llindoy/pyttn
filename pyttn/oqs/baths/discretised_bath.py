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


from typing import Callable, Optional, Union
import numpy as np
import abc

from pyttn.utils.truncate import DepthTruncation, TruncationBase
from pyttn.utils.mode_combination import ModeCombination
from pyttn import (
    system_modes,
    boson_mode,
    fermion_mode,
    ntreeBuilder,
    ntreeNode,
    OPBase,
    sSOP,
    SOP,
)

from ..unitary import add_fermionic_bath_hamiltonian, add_bosonic_bath_hamiltonian

class DiscreteBath(metaclass=abc.ABCMeta):
    """The base class for handling a generic bath representing a discrete fit to a bath correlation function."""

    @abc.abstractmethod
    def __init__(self):
        pass

    def add_bath_tree(
        self,
        node: ntreeNode,
        degree: int,
        chi: Union[int, list[int], Callable[[int], int]],
        lhd: Optional[Union[int, list[int], Callable[[int], int]]] = None,
    ) -> list[list[int]]:
        """Append a tree as a child of node that represents the modes represented by this discrete bath object.

        :param node: The node where the subtree should be added
        :type node: ntreeNode
        :param degree: The degree of the tree.  If degree = 1 this appends an MPS subtree otherwise it adds a balanced degree-ary tree.
        :type degree: int
        :param chi: The bond dimension to insert throughout the tree.  This can accept all types supported by the ntreeBuilder objects
        :type chi: int, list[int], (callable(int))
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


class DiscreteOQSBath(DiscreteBath):
    """The base class for handling a bath representing a Discrete bath correlation function
    of the form

    .. math::
        C(t) = \\sum_k g_{k}^2 \\exp(-1.0j w_k t)

    :param gk: The coefficient in the exponential decomposition
    :type gk: np.ndarray
    :param wk: The decay rates in the exponential decomposition
    :type wk: np.ndarray
    :param fermionic: Whether or not the bath is a fermionic bath (default False)
    :type fermionic: bool, optional
    :param tol: The tolerance used to determine if a mode is a real frequency mode (default 1e-12)
    :type tol: float, optional
    """

    def __init__(
        self,
        gk: np.ndarray,
        wk: np.ndarray,
        fermionic: bool = False,
        tol: float = 1e-12,
    ) -> None:
        if len(gk) != len(wk):
            raise RuntimeError("Invalid bath decomposition")

        self._gk = np.array(gk)
        self._wk = np.array(wk)
        self._composite_modes = []

        self._fermion = fermionic
        self._mode_dims = []
        self._sysinf = None

    def is_fermionic(self) -> bool:
        """Returns whether or not the bath is fermionic
        :rtype: bool
        """
        return self._fermion

    def Ct(self, t: Union[float, np.ndarray]) -> Union[complex, np.complex128, np.ndarray]:
        """Returns the value of the non-interacting bath correlation function evaluated at the time points t,
        defined by:

        .. math::
            C(t) = \\sum_k g_{k}^2 \\exp(-1.0j*w_k t)

        :param t: time
        :type t: float | np.ndarray
        :return: The bath correlation function
        :rtype: np.complex128 | np.ndarray
        """

        return_scalar = False
        if isinstance(t, (float, int)):
            t = np.array([t])
            return_scalar = True
        ret = np.zeros(t.shape, dtype=np.complex128)
        for k in range(len(self._gk)):
            ret += np.abs(self._gk[k]) ** 2 * np.exp(-1.0j * self._wk[k] * t)

        if return_scalar:
            return ret[0]
        else:
            return ret

    @property
    def primitive_mode_dims(self):
        """An array containing the dimensionality of each of the modes"""
        return self._mode_dims

    @property
    def gk(self):
        """An array containing the bath decomposition coefficients"""
        return self._gk

    @property
    def wk(self):
        """An array containing the bath decomposition decay rates"""
        return self._wk


class DiscreteBosonicBath(DiscreteOQSBath):
    """A class for handling a bosonic bath representing a Discrete bath correlation function
    of the form

    .. math::
        C(t) = \\sum_k g_{k}^2 \\exp(-1.0j w_k t)

    :param gk: The coefficient in the exponential decomposition
    :type gk: np.ndarray
    :param wk: The decay rates in the exponential decomposition
    :type wk: np.ndarray
    :param tol: The tolerance used to determine if a mode is a real frequency mode (default 1e-12)
    :type tol: float, optional
    """

    def __init__(self, gk: np.ndarray, wk: np.ndarray, tol: float = 1e-12):
        DiscreteOQSBath.__init__(self, gk, wk, fermionic=False, tol=tol)
        self._gk_trunc = gk
        self._wk_trunc = wk
        self.truncate_modes()

    def truncate_modes(self, truncation: Optional[TruncationBase] = None):
        """Determines the local Hilbert space dimension (stored in mode_dims) of each of the bosonic bath modes
        using the truncation rule defined in the truncation object.

        :param truncation: The truncation rule used to determine the potentially frequency and coupling strength dependent local Hilbert space dimension for each mode in the bath. (Default DepthTruncation(8))
        :type truncation: TruncationBase

        """
        if truncation is None:
            truncation = DepthTruncation(8)
        self._mode_dims = truncation(self._gk_trunc, self._wk_trunc, False)

    def system_information(
        self, mode_comb: Optional[ModeCombination] = None, force_evaluate: bool = False
    ) -> system_modes:
        """Constructs and returns a system_modes object suitable for handling the bath degrees of freedom described by this object.

        :param mode_comb: A mode combination object to apply to the system information class.  (Default: None)
        :type mode_comb: Optional[ModeCombination]
        :param force_evaluate: Forces evaluation of the system_modes object regardless of whether or not one has already been formed. (Default: False)
        :type force_evaluation: bool, optional

        :return: Bath system information
        :rtype: system_modes
        """

        if self._sysinf is None or force_evaluate:
            if not len(self._mode_dims) == len(self._wk):
                raise RuntimeError(
                    "Failed to compute system information object.  The bath object has not not been truncated."
                )

            self._sysinf = system_modes(len(self._mode_dims))
            for ind in range(len(self._mode_dims)):
                self._sysinf[ind] = boson_mode(self._mode_dims[ind])

            if mode_comb is not None:
                self._sysinf = mode_comb(self._sysinf)
        return self._sysinf

    def __str__(self):
        return (
            "bosonic bath: \n "
            + "\n \alpha "
            + str(self._gk)
            + "\n \nu "
            + str(self._wk)
            + "\n modes "
            + str(self._mode_dims)
            + "\n composite "
            + str(self._composite_modes)
        )

    def add_system_bath_hamiltonian(
        self,
        H: Union[sSOP, SOP],
        Sp: OPBase,
        Sm: Optional[OPBase] = None,
        geom: str = "star",
        binds: Optional[list[int]] = None,
        bskip: Optional[int] = 1,
    ) ->  Union[sSOP, SOP]:
        """Attach the bath and system bath coupling Hamiltonians associated with this bath object to an existing SOP Hamiltonian

        :param H: The total Hamiltonian
        :type H: sSOP | SOP
        :param Sp: An operator that couples to the bath annihilation operator terms
        :type Sp: OPBase
        :param Sm: An operator that couples to the bath creation operator terms.  If set to None then, we consider coupling of the form Sp(:math:`a^\\dagger` + a) (Default: None)
        :type Sm: Optional[OPBase]
        :param geom: The geometry of the bath to use
        :type geom: {"star", "chain", "ipchain"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds: Optional[list[int]]
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: Optional[int]

        :return: The total Hamiltonian now including the system bath terms
        :rtype: sSOP | SOP
        """

        H, freq = add_bosonic_bath_hamiltonian(H, Sp, self._gk, self._wk, Sm=Sm, binds=binds, geom=geom, bskip=bskip, return_frequencies=True,)
        self._wk_trunc = freq
        return H

    def system_bath_hamiltonian(
        self,
        Sp: OPBase,
        Sm: Optional[OPBase] = None,
        geom: str = "star",
        binds: Optional[list[int]] = None,
        bskip: Optional[int] = 1,
    ) -> sSOP:
        """Construct a sSOP containing the system bath Hamiltonian of the object.

        :param H: The total Hamiltonian
        :type H: sSOP | SOP
        :param Sp: An operator that couples to the bath annihilation operator terms
        :type Sp: OPBase
        :param Sm: An operator that couples to the bath creation operator terms.  If set to None then, we consider coupling of the form Sp(:math:`a^\\dagger + a`) (Default: None)
        :type Sm: Optional[OPBase]
        :param geom: The geometry of the bath to use
        :type geom: {"star", "chain", "ipchain"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds:  Optional[list[int]]
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: Optional[int]

        :return: The total Hamiltonian now including the system bath terms
        :rtype: sSOP
        """
        H = sSOP()

        H, freq = add_bosonic_bath_hamiltonian(H, Sp, self._gk, self._wk, Sm=Sm, binds=binds, geom=geom, bskip=bskip, return_frequencies=True)
        self._wk_trunc = freq
        return H


class DiscreteFermionicBath(DiscreteOQSBath):
    """A class for handling a fermionic bath representing an exponential fit to a bath correlation function
    of the form

    .. math::
        C(t) = \\sum_k g_{k}^2 \\exp(-1.0j w_k t)

    :param gk: The coefficient in the exponential decomposition
    :type gk: np.ndarray
    :param wk: The decay rates in the exponential decomposition
    :type wk: np.ndarray
    :param tol: The tolerance used to determine if a mode is a real frequency mode (default 1e-12)
    :type tol: float, optional

    """

    def __init__(self, dk, zk, tol=1e-12):
        DiscreteOQSBath.__init__(
            self, dk, zk, fermionic=True, tol=tol
        )
        self.truncate_modes()

    def truncate_modes(self, truncation: Optional[TruncationBase] = None):
        """Determines the local Hilbert space dimension (stored in mode_dims) of each of the bosonic bath modes
        using the truncation rule defined in the truncation object.

        :param truncation: The truncation rule used to determine the potentially frequency and coupling strength dependent local Hilbert space dimension for each mode in the bath. (Default DepthTruncation(2))
        :type truncation: TruncationBase, optional

        """
        if truncation is None:
            truncation = DepthTruncation(2)
        self._mode_dims = truncation(self._gk, self._wk, True)

    def __str__(self):
        return (
            "fermionic bath: "
            + "\n \alpha "
            + str(self._gk)
            + "\n \nu "
            + str(self._wk)
            + "\n modes "
            + str(self._mode_dims)
            + "\n composite "
            + str(self._composite_modes)
        )

    def system_information(self, mode_comb=None, force_evaluate=False):
        """Constructs and returns a system_modes object suitable for handling the bath degrees of freedom described by this object.

        :param mode_comb: A mode combination object to apply to the system information class.  (Default: None)
        :type mode_comb: ModeCombination, optional
        :param force_evaluate: Forces evaluation of the system_modes object regardless of whether or not one has already been formed. (Default: False)
        :type force_evaluation: bool, optional

        :return: Bath system information
        :rtype: system_modes

        """
        if self._sysinf is None or force_evaluate:
            self._sysinf = system_modes(len(self._mode_dims))
            for ind in range(len(self._mode_dims)):
                self._sysinf[ind] = fermion_mode()

            if mode_comb is not None:
                self._sysinf = mode_comb(self._sysinf)
        return self._sysinf

    def add_system_bath_hamiltonian(self, H, Sp, Sm, geom="star", binds=None, bskip=1):
        """Attach the bath and system bath coupling Hamiltonians associated with this bath object to an existing SOP Hamiltonian

        :param H: The total Hamiltonian
        :type H: SOP
        :param Sp: An operator that couples to the bath annihilation operator terms
        :type Sp: sOP or sPOP or sNBO or sSOP
        :param Sm: An operator that couples to the bath creation operator terms.
        :type Sm: sOP or sPOP or sNBO or sSOP
        :param geom: The geometry of the bath to use
        :type geom: {"star", "chain", "ipchain"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds: list, optional
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: int, optional

        :return: The total Hamiltonian now including the system bath terms
        :rtype: type(H)
        """

        H = add_fermionic_bath_hamiltonian(
            H, Sp, Sm, self._gk, self._wk, binds=binds, geom=geom, bskip=bskip
        )
        return H

    def system_bath_hamiltonian(self, Sp, Sm, geom="star", binds=None, bskip=1):
        """Construct a sSOP containing the system bath Hamiltonian of the object.

        :param H: The total Hamiltonian
        :type H: SOP
        :param Sp: An operator that couples to the bath annihilation operator terms
        :type Sp: sOP or sPOP or sNBO or sSOP
        :param Sm: An operator that couples to the bath creation operator terms.
        :type Sm: sOP or sPOP or sNBO or sSOP
        :param geom: The geometry of the bath to use
        :type geom: {"star", "chain", "ipchain"}
        :param binds: A list containing the indices of the bath modes. If this is set to None, the bath modes will be placed in a contiguous block starting at index bskip (Default: None)
        :type binds: list, optional
        :param bskip: The index to start the contiguous block of bath indices.  This object is ignored if the binds parameter is specified. (Default: 1)
        :type bskip: int, optional

        :return: The total Hamiltonian now including the system bath terms
        :rtype: sSOP
        """
        H = sSOP()

        H = add_fermionic_bath_hamiltonian(
            H, Sp, self._gk, self._wk, Sm=Sm, binds=binds, geom=geom, bskip=bskip
        )
        return H


class SplitDiscreteFermionicBath:
    """A fermionic bath split into two independently discretised channels - occupied
    ("filled") and unoccupied ("empty") orbitals, typically produced via
    ``FermionicBath.discretise(decomposition, Ef=..., sigma="+")`` and
    ``sigma="-"`` respectively - attached to the tree as a single unit under one
    attachment node.

    The two channels can be laid out in the tree in one of two ways:

    - ``attachment="branch"`` (the physically-motivated default, matching a
      hand-built occupied/empty tree): two independent subtrees are inserted as
      children of the attachment node, one per channel.
    - ``attachment="merge"``: both channels' modes are combined into a single
      subtree, in an order controlled by ``ordering``.

    :param gf: Coupling coefficients for the filled (occupied) channel
    :type gf: np.ndarray
    :param wf: Frequencies for the filled (occupied) channel
    :type wf: np.ndarray
    :param ge: Coupling coefficients for the empty (unoccupied) channel
    :type ge: np.ndarray
    :param we: Frequencies for the empty (unoccupied) channel
    :type we: np.ndarray
    :param attachment: How to attach the two channels to the tree. (Default "branch")
    :type attachment: {"branch", "merge"}, optional
    :param ordering: Only used when ``attachment="merge"``: ``"filled_first"``
        concatenates all filled modes then all empty modes; ``"interleaved"``
        alternates between them; or an explicit list of ``("filled"|"empty", local
        index)`` tuples (each filled/empty index appearing exactly once) for a fully
        user-specified order. (Default "filled_first")
    :type ordering: {"filled_first", "interleaved"} or list[tuple[str, int]], optional
    """

    def __init__(self, gf: np.ndarray, wf: np.ndarray, ge: np.ndarray, we: np.ndarray, attachment: str = "branch", ordering: Union[str, list] = "filled_first"):
        if attachment not in ("branch", "merge"):
            raise ValueError(f"Unknown attachment '{attachment}'; expected 'branch' or 'merge'.")
        self._filled = DiscreteFermionicBath(gf, wf)
        self._empty = DiscreteFermionicBath(ge, we)
        self._attachment = attachment
        self._ordering = ordering
        self._leaf_source: Optional[list] = None

    def is_fermionic(self) -> bool:
        """Returns True: a split bath is always fermionic."""
        return True

    def truncate_modes(self, truncation: Optional[TruncationBase] = None):
        """Apply the same truncation rule to both channels.

        :param truncation: The truncation rule, forwarded to both channels' own
            ``truncate_modes``. (Default DepthTruncation(2), per channel)
        :type truncation: TruncationBase, optional
        """
        self._filled.truncate_modes(truncation)
        self._empty.truncate_modes(truncation)

    def system_information(self, mode_comb=None, force_evaluate=False):
        """Force both channels to evaluate their own internal system_modes objects; see :meth:`DiscreteFermionicBath.system_information`."""
        self._filled.system_information(mode_comb=mode_comb, force_evaluate=force_evaluate)
        self._empty.system_information(mode_comb=mode_comb, force_evaluate=force_evaluate)

    def _resolve_merge_order(self) -> list:
        nf, ne = len(self._filled.primitive_mode_dims), len(self._empty.primitive_mode_dims)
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
        """Attach both channels under ``node``, per ``attachment``/``ordering``; see the class docstring. Return value mirrors :meth:`DiscreteBath.add_bath_tree` but is not used by callers (they re-derive leaf information from ``node`` itself, exactly as for a plain single-channel bath)."""
        if self._attachment == "branch":
            # each call appends its own subtree as a new child of node - DFS leaf
            # order therefore visits every filled leaf before any empty leaf.
            self._filled.add_bath_tree(node, degree, chi, lhd)
            self._empty.add_bath_tree(node, degree, chi, lhd)
            self._leaf_source = [("filled", i) for i in range(len(self._filled.primitive_mode_dims))] + [("empty", i) for i in range(len(self._empty.primitive_mode_dims))]
        else:
            order = self._resolve_merge_order()
            g = np.array([self._filled.gk[i] if ch == "filled" else self._empty.gk[i] for ch, i in order])
            w = np.array([self._filled.wk[i] if ch == "filled" else self._empty.wk[i] for ch, i in order])
            self._merged = DiscreteFermionicBath(g, w)
            self._merged.system_information()
            self._merged.add_bath_tree(node, degree, chi, lhd)
            self._leaf_source = order
        return []

    @property
    def primitive_mode_dims(self):
        """The local Hilbert space dimension of each mode, in the same order the leaves ended up in the tree built by :meth:`add_bath_tree` (which must be called first)."""
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before primitive_mode_dims is available.")
        return [self._filled.primitive_mode_dims[i] if ch == "filled" else self._empty.primitive_mode_dims[i] for ch, i in self._leaf_source]

    def initial_product_state(self, method: str = "liouville_unitary") -> list[np.ndarray]:
        """Per-leaf initial-state vectors for a split discretised fermionic bath: the zero
        temperature Fermi sea, with every orbital of the filled channel occupied and every orbital
        of the empty channel unoccupied, in whichever representation ``method`` propagates.

        For the Hilbert-space methods (``"unitary"``, ``"tedopa"``) each leaf is a single fermionic
        mode, so the vectors are the length-2 basis states ``(1, 0)`` and ``(0, 1)``.  For
        ``"liouville_unitary"`` each leaf holds a mode together with its tilde partner, so the
        vectors are the length-4 vectorised density matrices ``vec(|0><0|) = (1, 0, 0, 0)`` and
        ``vec(|1><1|) = (0, 0, 0, 1)``.  Note that these are deliberately *unphased*, unlike the
        superfermion vectors :meth:`SplitExpFitFermionicBath.initial_product_state` returns: a
        discretised bath is promoted to Liouville space with the plain vectorisation, whose trace
        vector is the flattened identity ``(1, 0, 0, 1)`` rather than the phased ``(1, 0, 0, -i)``.

        A chain geometry needs no special treatment, since a completely filled (or completely
        empty) channel is invariant under the star-to-chain orbital rotation.

        :param method: The method used to represent the bath.
        :type method: {"unitary", "tedopa", "liouville_unitary"}

        :return: A list of numpy arrays, one per leaf, in the order :meth:`add_bath_tree` (which
            must be called first) laid them out in the tree.
        :rtype: list[np.ndarray]
        """
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before initial_product_state is available.")
        if method in ("unitary", "tedopa"):
            empty = np.array([1.0, 0.0], dtype=np.complex128)
            filled = np.array([0.0, 1.0], dtype=np.complex128)
        elif method == "liouville_unitary":
            empty = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
            filled = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)
        else:
            raise RuntimeError("Failed to set up bath initial product state.  Unknown method argument.")
        for dim in self.primitive_mode_dims:
            if dim != 2:
                raise RuntimeError("Failed to set up discretised fermionic bath initial product state.  Each leaf must be a single fermionic mode.")
        return [filled.copy() if ch == "filled" else empty.copy() for ch, _ in self._leaf_source]

    def add_system_bath_hamiltonian(self, H, Sp, Sm, geom="star", binds=None, bskip=1):
        """Add both channels' system-bath coupling Hamiltonians to ``H``, splitting ``binds`` between channels according to the tree layout chosen by :meth:`add_bath_tree` (which must be called first). See :meth:`DiscreteFermionicBath.add_system_bath_hamiltonian` for parameter meanings - identical here, just applied once per channel."""
        if self._leaf_source is None:
            raise RuntimeError("add_bath_tree must be called before add_system_bath_hamiltonian.")
        if binds is None:
            binds = list(range(bskip, bskip + len(self._leaf_source)))
        binds_filled = [b for b, (ch, _) in zip(binds, self._leaf_source) if ch == "filled"]
        binds_empty = [b for b, (ch, _) in zip(binds, self._leaf_source) if ch == "empty"]
        H = self._filled.add_system_bath_hamiltonian(H, Sp, Sm, geom=geom, binds=binds_filled)
        H = self._empty.add_system_bath_hamiltonian(H, Sp, Sm, geom=geom, binds=binds_empty)
        return H
