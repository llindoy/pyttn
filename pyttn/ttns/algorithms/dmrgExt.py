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

from abc import ABCMeta, abstractmethod
from typing import Union, Optional

from pyttn.ttnpp import eigenvalue_target
from pyttn._bound_classes import engine_table, register
from pyttn.ttns.algorithms._state_kind import select_engine
from pyttn.ttns.algorithms._subspace_expansion_kwargs import SUBSPACE_EXPANSION_DEFAULTS, reject_subspace_expansion_kwargs
from pyttn.ttns.operators.mssopOperatorExt import ms_sop_operator
from pyttn.ttns.operators.sopOperatorExt import sop_operator
from pyttn.ttns.ttns.msttnExt import ms_ttn
from pyttn.ttns.ttns.ttnExt import ttn

_ONE_SITE_DMRG = engine_table("one_site_dmrg")
_SUBSPACE_DMRG = engine_table("adaptive_one_site_dmrg")
_SHIFT_INVERT_DMRG = engine_table("one_site_shift_invert_dmrg")
_SUBSPACE_SHIFT_INVERT_DMRG = engine_table("adaptive_one_site_shift_invert_dmrg")
_cuda_import = ("dense", "cuda") in _ONE_SITE_DMRG


def _check_backends(A, H):
    """Raise unless A and H share a backend that this build supports."""
    if not (A.backend() == H.backend() == "blas" or (_cuda_import and A.backend() == H.backend() == "cuda")):
        raise RuntimeError("Invalid backend arguments.")


def _target(target):
    """The eigenvalue_target given by itself or by its name."""
    return getattr(eigenvalue_target, target) if isinstance(target, str) else target


def _one_site_dmrg(A, H, target="smallest_real", **kwargs):
    reject_subspace_expansion_kwargs(kwargs, "onesite")
    _check_backends(A, H)
    return select_engine(_ONE_SITE_DMRG, A, H, "Invalid inputs for one site dmrg")(A, H, target=_target(target), **kwargs)


def _subspace_dmrg(A, H, target="smallest_real", **kwargs):
    if not (A.backend() == "blas" or (_cuda_import and A.backend() == "cuda")):
        raise RuntimeError("Backend not recognised.")
    return select_engine(_SUBSPACE_DMRG, A, H, "Invalid inputs for one site dmrg")(A, H, target=_target(target), **{**SUBSPACE_EXPANSION_DEFAULTS, **kwargs})


def _shift_invert_dmrg(A, H, **kwargs):
    reject_subspace_expansion_kwargs(kwargs, "onesite")
    _check_backends(A, H)
    return select_engine(_SHIFT_INVERT_DMRG, A, H, "Invalid inputs for one site shift invert dmrg")(A, H, **kwargs)


def _subspace_shift_invert_dmrg(A, H, **kwargs):
    _check_backends(A, H)
    return select_engine(
        _SUBSPACE_SHIFT_INVERT_DMRG, A, H, "Invalid inputs for subspace expansion shift invert dmrg.  Only single set ttns are supported."
    )(A, H, **{**SUBSPACE_EXPANSION_DEFAULTS, **kwargs})


class DMRG(metaclass=ABCMeta):
    """The base class for all Density Matrix Renormalisation Group implementations."""

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        expansion: str = "onesite",
        **kwargs,
    ) -> "DMRG":
        """Construct a single or multiset DMRG engine, chosen by the types of A and H.

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: ttn | ms_ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator | ms_sop_operator
        :param expansion: A string determining the type of bond dimension expansion to be used.  Either no subspace expansion ('onesite') or energy variance based ('subspace').  (Default: 'onesite')
        :type expansion: {'onesite', 'subspace'}, optional
        :param `**kwargs`: Keyword arguments to pass to the tdvp engine constructor. The allowed values depend on the choice of expansion:
    
            - **krylov_dim** (int, optional): The krylov subspace dimension used for the eigensolver steps. (Default: 16)
            - **target** (eigenvalue_target | str, optional): Which eigenvalue of the local effective operator each update targets: "smallest_real" (the ground state of a Hermitian operator), "largest_real" (e.g. the zero eigenvalue of a generator whose other eigenvalues decay) or "largest_magnitude". (Default: "smallest_real")
            - **nthreads** (int, optional): The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
            - **subspace_krylov_dim** (int, optional): Only when expansion="subspace". The subspace expansion based krylov subspace dimension. This is only used if expansion="subspace". (Default: 6)
            - **subspace_neigs** (int, optional): Only when expansion="subspace".The number of eigenvalues to evaluate when performing the subspace steps. This is only used if expansion="subspace". (Default: 2)
            - **spawning_threshold** (float, optional): Only when expansion="subspace". The singular value threshold used to decide whether to spawn a new basis vector from the two-site energy variance criterion; raises ValueError if given with any other expansion. (Default: 1e-6)
            - **unoccupied_threshold** (float, optional): Only when expansion="subspace". The threshold used to decide whether to spawn a new basis vector based on occupancy of the existing ones; raises ValueError if given with any other expansion. (Default: 1e-5)
            - **minimum_unoccupied** (int, optional): Only when expansion="subspace". The minimum number of unoccupied basis vectors required at each subspace expansion step; raises ValueError if given with any other expansion. (Default: 1)
            - **subspace_eigensolver_tol**, **subspace_eigensolver_reltol**, **subspace_weighting_factor**, **only_apply_when_no_unoccupied**, **eval_but_dont_apply**, **maximum_bond_dimension**, **truncation_mode**: Only when expansion="subspace". Further subspace-expansion engine properties, forwarded unchanged and left at the engine's own default when omitted; raises ValueError if given with any other expansion.
            - **num_threads**, **set_var_num_threads** (int, optional): Deprecated aliases of nthreads; raise a DeprecationWarning.
            - **allocate_full** (bool, optional): Whether the scratch buffers this object owns are sized at the maximum bond dimension up front (True) or from A's current bond dimension, growing at expansion events (False); None follows A's own allocate_full. (Default: None)
            - Any other settable property of the engine (for example **restarts**, **eigensolver_tol**, **freeze_saturated_nodes**), set after construction, so that one dictionary of keywords can hold every setting.

        .. note::
           On the cuda backend each node runs on the host or the device by the `gpu_threshold`/`gpu_return_threshold` set on the ttn/ms_ttn before the engine is constructed; passing them here raises `TypeError`.

        .. note::
           A numpy view from a node's `as_matrix()` is invalidated by any bond growth, so re-fetch it after any operation that can grow the tree.

        :returns: The DMRG evaluation object
        :rtype: DMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        if expansion == "onesite":
            return _one_site_dmrg(A, H, **kwargs)
        elif expansion == "subspace":
            return _subspace_dmrg(A, H, **kwargs)
        else:
            raise RuntimeError("Invalid input types for DMRG.")

    @abstractmethod
    def assign(self, o: "DMRG"):
        """Assign the value of the DMRG engine from another

        :param o: The DMRG object to copy into this one
        :type o: DMRG
        """
        pass

    @abstractmethod
    def __copy__(self):
        """Function implementing shallow copy of the DMRG object"""
        pass

    @abstractmethod
    def __deepcopy__(self, memo):
        """Function implementing deep copy of the DMRG object"""
        pass

    @abstractmethod
    def E(self) -> Union[float, complex]:
        """Return the energy computed in the last sweep of the algorithm

        :return: Energy
        :rtype: Union[float, complex]
        """
        pass

    @property
    @abstractmethod
    def restarts(self) -> int:
        """The number of restarts to use in the krylov subspace eigensolver."""
        pass

    @property
    @abstractmethod
    def eigensolver_tol(self) -> float:
        """The absolute tolerance of the krylov subspace eigensolver"""

    @property
    @abstractmethod
    def eigensolver_reltol(self) -> float:
        """The relative tolerance of the krylov subspace eigensolver"""

    @abstractmethod
    def clear(self):
        """Clear and deallocate all internal buffers of the DMRG object"""
        pass

    @abstractmethod
    def step(self, A: ttn, H: sop_operator, update_env: bool = False):
        """Performs a single step of the single site DMRG algorithm

        :param A: The Tree Tensor Network Object that will be optimised using the DMRG algorithm
        :type A: ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator
        :param update_env: Whether or not to force an update of all environment tensor at the start of the update scheme.  (Default: False)
        :type update_env: bool, optional
        """
        pass

    @abstractmethod
    def __call__(self, A: ttn, H: sop_operator, update_env: bool = False):
        """Performs a single step of the single site DMRG algorithm

        :param A: The Tree Tensor Network Object that will be optimised using the DMRG algorithm
        :type A: ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator
        :param update_env: Whether or not to force an update of all environment tensor at the start of the update scheme.  (Default: False)
        :type update_env: bool, optional
        """
        pass

    @abstractmethod
    def prepare_environment(
        self, A: ttn, H: sop_operator, attempt_expansion: bool = False
    ):
        """Update all Single Particle Function environment tensors to prepare the system for performing a DMRG sweep.

        :param A: The Tree Tensor Network Object that will be optimised using the DMRG algorithm
        :type A: ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator
        :param attempt_expansion: Whether or not attempt to expand bond dimensions throughout this step.  (Default: False)
        :type attempt_expansion: bool, optional
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the DMRG

        :return: The backend type of the object
        :rtype: str
        """
        pass


class OneSiteDMRG(DMRG):
    """The base class for all one-site DMRG algorithm implementations."""

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        nthreads: Optional[int] = None,
        set_var_num_threads: Optional[int] = None,
        num_threads: Optional[int] = None,
        target: Union[eigenvalue_target, str] = "smallest_real",
        **kwargs,
    ) -> "OneSiteDMRG":
        """A factory method for constructing an object used for performing single set DMRG calculations

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional
        :param set_var_num_threads: Deprecated alias of nthreads. (Default: None)
        :type set_var_num_threads: int, optional
        :param num_threads: Deprecated alias of nthreads. (Default: None)
        :type num_threads: int, optional
        :param target: Which eigenvalue of the local effective operator each update targets: "smallest_real", "largest_real" or "largest_magnitude". (Default: "smallest_real")
        :type target: eigenvalue_target | str, optional
        :param kwargs: Any other settable property of the engine, set after construction, so that one dictionary of keywords can hold every setting.
        :returns: The DMRG evaluation object
        :rtype: OneSiteDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        # the subspace-expansion keywords are as unknown here as any other, so they raise a TypeError
        reject_subspace_expansion_kwargs(kwargs, "onesite", TypeError)
        return _one_site_dmrg(A, H, target=target, krylov_dim=krylov_dim, nthreads=nthreads, num_threads=num_threads, set_var_num_threads=set_var_num_threads, **kwargs)

    def initialise(
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        nthreads: Optional[int] = None,
    ) -> "OneSiteDMRG":
        """Initialise the internal buffers of the DMRG object needed to perform DMRG on a Tree Tensor Network A, with Hamiltonian H.

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional

        :returns: The DMRG evaluation object
        :rtype: OneSiteDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _one_site_dmrg(A, H, krylov_dim=krylov_dim, nthreads=nthreads)


register(OneSiteDMRG, _ONE_SITE_DMRG)


class SubspaceExpansionDMRG(DMRG):
    """The base class of the subspace expansion DMRG engines, which grow the bond dimensions adaptively using two metrics.

    :Two-site Energy Variance:
        Expand the one-site tensors along the dominant directions of the two-site energy variance outside the current one-site manifold whose weight exceeds a tolerance.

    :One-site Natural Population:
        Spawn new random basis functions when fewer than a set number of basis functions are unoccupied.
    """

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 4,
        subspace_neigs: int = 2,
        nthreads: Optional[int] = None,
        spawning_threshold: float = SUBSPACE_EXPANSION_DEFAULTS["spawning_threshold"],
        unoccupied_threshold: float = SUBSPACE_EXPANSION_DEFAULTS["unoccupied_threshold"],
        minimum_unoccupied: int = SUBSPACE_EXPANSION_DEFAULTS["minimum_unoccupied"],
        num_threads: Optional[int] = None,
        target: Union[eigenvalue_target, str] = "smallest_real",
        **kwargs,
    ) -> "SubspaceExpansionDMRG":
        """A factory method for constructing an object used for performing single set DMRG calculations

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: ttn | ms_ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator | ms_sop_operator
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param subspace_krylov_dim: The subspace expansion based krylov subspace dimension. This is only used if expansion="subspace". (Default: 6)
        :type subspace_krylov_dim: int, optional
        :param subspace_neigs: The number of eigenvalues to evaluate when performing the subspace steps. This is only used if expansion="subspace". (Default: 2)
        :type subspace_neigs: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional
        :param spawning_threshold: The singular value threshold used to spawn a new basis vector from the two-site energy variance criterion. (Default: 1e-6)
        :type spawning_threshold: float, optional
        :param unoccupied_threshold: The threshold used to spawn a new basis vector based on occupancy of the existing ones. (Default: 1e-5)
        :type unoccupied_threshold: float, optional
        :param minimum_unoccupied: The minimum number of unoccupied basis vectors required at each subspace expansion step. (Default: 1)
        :type minimum_unoccupied: int, optional
        :param target: Which eigenvalue of the local effective operator each update targets: "smallest_real", "largest_real" or "largest_magnitude". (Default: "smallest_real")
        :type target: eigenvalue_target | str, optional
        :param kwargs: Any other settable property of the engine, set after construction, so that one dictionary of keywords can hold every setting.

        :returns: The DMRG evaluation object
        :rtype: SubspaceExpansionDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _subspace_dmrg(
            A,
            H,
            krylov_dim=krylov_dim,
            subspace_krylov_dim=subspace_krylov_dim,
            subspace_neigs=subspace_neigs,
            nthreads=nthreads,
            num_threads=num_threads,
            spawning_threshold=spawning_threshold,
            unoccupied_threshold=unoccupied_threshold,
            minimum_unoccupied=minimum_unoccupied,
            target=target,
            **kwargs,
        )

    def initialise(
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 4,
        subspace_neigs: int = 2,
        nthreads: Optional[int] = None,
    ) -> "SubspaceExpansionDMRG":
        """ Initialise adaptive one-site DMRG object initialising all buffers needed to perform DMRG on a Tree Tensor Network A, with Hamiltonian H.

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: ttn | ms_ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator | ms_sop_operator
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param subspace_krylov_dim: The subspace expansion based krylov subspace dimension. This is only used if expansion="subspace". (Default: 6)
        :type subspace_krylov_dim: int, optional
        :param subspace_neigs: The number of eigenvalues to evaluate when performing the subspace steps. This is only used if expansion="subspace". (Default: 2)
        :type subspace_neigs: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional
        """

    @property
    def subspace_eigensolver_tol(self) -> float:
        """The absolute tolerance of the krylov subspace eigensolver used for subspace expansion"""
        pass

    @property
    def subspace_eigensolver_reltol(self) -> float:
        """The relative tolerance of the krylov subspace eigensolver used for subspace expansion"""
        pass

    @property
    def spawning_threshold(self) -> float:
        """The threshold variable used to determine whether or not to spawn a new 
        basis vector using the two-site energy variance criteria
        """
        pass

    @property
    def unoccupied_threshold(self) -> float:
        """The threshold variable used to determine whether or not to spawn a new 
        basis vector using the spawning critea
        """
        pass

    @property
    def subspace_weighting_factor(self) -> float:
        """A coefficient used to weight the importance of the second order contributions.  Taken as 1 for the DMRG algorithm"""
        pass

    @property
    def only_apply_when_no_unoccupied(self) -> bool:
        """A flag to set whether or not to apply the subspace expansion scheme at all times or only when there are no unoccupied vectors """
        pass

    @property 
    def eval_but_dont_apply(self) -> bool:
        """A flag to evaluate the subspace expansion metric without applying it, only for timing the subspace expansion scheme."""
        pass

    @property
    def minimum_unoccupied(self) -> int:
        """The minimum number of unoccupied vectors at each subspace expansion step, vectors being added when fewer are found."""
        pass

    @property
    def maximum_bond_dimension(self) -> int:
        """The maximum bond dimension we can expand to through a subspace expansion step."""
        pass

register(SubspaceExpansionDMRG, _SUBSPACE_DMRG)


class ShiftInvertDMRG(DMRG):
    """The  shift-invert DMRG targetting interior eigenvalues of the Hamiltonian.
    """

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        nthreads: Optional[int] = None,
        set_var_num_threads: Optional[int] = None,
        num_threads: Optional[int] = None,
        **kwargs,
    ) -> "ShiftInvertDMRG":
        """A factory method for shift-invert DMRG objects

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional
        :param set_var_num_threads: Deprecated alias of nthreads. (Default: None)
        :type set_var_num_threads: int, optional
        :param num_threads: Deprecated alias of nthreads. (Default: None)
        :type num_threads: int, optional
        :param `**kwargs`: Allocation kwargs and any settable property of the engine, forwarded to the constructed engine - see :class:`DMRG` for the full semantics:

            - **allocate_full** (bool, optional): Which capacity the environment/Krylov/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front; False sizes from A's current physical bond dimension and grows at expansion events; None (the default) follows A's own allocate_full. (Default: None)

        :returns: The shift-invert DMRG evaluation object
        :rtype: ShiftInvertDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _shift_invert_dmrg(A, H, krylov_dim=krylov_dim, nthreads=nthreads, num_threads=num_threads, set_var_num_threads=set_var_num_threads, **kwargs)


register(ShiftInvertDMRG, _SHIFT_INVERT_DMRG)


class SubspaceExpansionShiftInvertDMRG(DMRG):
    """Shift-invert DMRG with subspace-expansion based bond dimension adaptation.
    """

    def __new__(
        cls,
        A: ttn,
        H: sop_operator,
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 6,
        subspace_neigs: int = 2,
        nthreads: Optional[int] = None,
        set_var_num_threads: Optional[int] = None,
        num_threads: Optional[int] = None,
        **kwargs,
    ) -> "SubspaceExpansionShiftInvertDMRG":
        """A factory method for constructing an object used for performing adaptive bond dimension shift-invert DMRG calculations

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param subspace_krylov_dim: The krylov subspace dimension used for the subspace expansion steps. (Default: 6)
        :type subspace_krylov_dim: int, optional
        :param subspace_neigs: The number of eigenvalues evaluated through the subspace expansion step. (Default: 2)
        :type subspace_neigs: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional
        :param set_var_num_threads: Deprecated alias of nthreads. (Default: None)
        :type set_var_num_threads: int, optional
        :param num_threads: Deprecated alias of nthreads. (Default: None)
        :type num_threads: int, optional
        :param `**kwargs`: Allocation kwargs and any settable property of the engine, forwarded to the constructed engine - see :class:`DMRG` for the full semantics:

            - **allocate_full** (bool, optional): Which capacity the environment/Krylov/subspace-expansion/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front; False sizes from A's current physical bond dimension and grows at expansion events; None (the default) follows A's own allocate_full. (Default: None)
            - **spawning_threshold** (float, optional): The singular value threshold used to spawn a new basis vector from the two-site energy variance criterion. (Default: 1e-6)
            - **unoccupied_threshold** (float, optional): The threshold used to spawn a new basis vector based on occupancy of the existing ones. (Default: 1e-5)
            - **minimum_unoccupied** (int, optional): The minimum number of unoccupied basis vectors required at each subspace expansion step. (Default: 1)
            - **subspace_eigensolver_tol**, **subspace_eigensolver_reltol**, **subspace_weighting_factor**: Further subspace-expansion engine properties, forwarded unchanged and left at the engine's own default when omitted.

        :returns: The adaptive shift-invert DMRG evaluation object
        :rtype: SubspaceExpansionShiftInvertDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _subspace_shift_invert_dmrg(
            A,
            H,
            krylov_dim=krylov_dim,
            subspace_krylov_dim=subspace_krylov_dim,
            subspace_neigs=subspace_neigs,
            nthreads=nthreads,
            num_threads=num_threads,
            set_var_num_threads=set_var_num_threads,
            **kwargs,
        )


register(SubspaceExpansionShiftInvertDMRG, _SUBSPACE_SHIFT_INVERT_DMRG)

dmrg = DMRG
shift_invert_dmrg = ShiftInvertDMRG