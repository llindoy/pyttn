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

from pyttn._bound_classes import engine_table, register
from pyttn.ttns.algorithms._state_kind import select_engine, state_kind
from pyttn.ttns.algorithms._subspace_expansion_kwargs import SUBSPACE_EXPANSION_DEFAULTS, reject_subspace_expansion_kwargs
from pyttn.ttns.operators.mssopOperatorExt import ms_sop_operator
from pyttn.ttns.operators.sopOperatorExt import sop_operator
from pyttn.ttns.ttns.msttnExt import ms_ttn
from pyttn.ttns.ttns.ttnExt import ttn

_ONE_SITE_TDVP = engine_table("one_site_tdvp")
_SUBSPACE_TDVP = engine_table("adaptive_one_site_tdvp")
_cuda_import = ("dense", "cuda") in _ONE_SITE_TDVP


def _one_site_tdvp(A, H, **kwargs):
    reject_subspace_expansion_kwargs(kwargs, "onesite")
    if A.backend() not in ("blas", "cuda") or A.backend() != H.backend():
        raise RuntimeError("Invalid backend arguments.")
    return select_engine(_ONE_SITE_TDVP, A, H, "Invalid inputs for one site tdvp")(A, H, **kwargs)


#: the largest order of the lookahead under ``freeze_estimator_actions="adaptive"``
ADAPTIVE_FREEZE_ESTIMATOR_MAX_ACTIONS = 8


def resolve_adaptive_freeze_estimator(kwargs):
    """Replace ``freeze_estimator_actions="adaptive"`` by the two integer settings it stands for."""
    if kwargs.get("freeze_estimator_actions") == "adaptive":
        kwargs["freeze_estimator_actions"] = 1
        if not kwargs.get("freeze_estimator_max_actions"):
            kwargs["freeze_estimator_max_actions"] = ADAPTIVE_FREEZE_ESTIMATOR_MAX_ACTIONS
    elif isinstance(kwargs.get("freeze_estimator_actions"), str):
        raise ValueError('freeze_estimator_actions must be an integer or "adaptive".')


def _subspace_tdvp(A, H, **kwargs):
    if A.backend() not in ("blas", "cuda") or (A.backend() == "cuda" and not _cuda_import):
        raise RuntimeError("Backend not recognised.")
    resolve_adaptive_freeze_estimator(kwargs)
    return select_engine(_SUBSPACE_TDVP, A, H, "Invalid inputs for one site tdvp")(A, H, **{**SUBSPACE_EXPANSION_DEFAULTS, **kwargs})


class TDVP(metaclass=ABCMeta):
    """The base class for all Time Dependent Variational Principle implementations."""

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        expansion: str = "onesite",
        **kwargs,
    ) -> "TDVP":
        """Construct a single or multiset TDVP engine, chosen by the types of A and H.

        :param A: Tree Tensor Network that the tdvp algorithm will act on
        :type A: ttn | ms_ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator | ms_sop_operator
        :param expansion: A string determining the type of bond dimension expansion to be used.  Either no subspace expansion ('onesite') or energy variance based ('subspace').  (Default: 'onesite')
        :type expansion: {'onesite', 'subspace'}, optional
        :param `**kwargs`: Keyword arguments to pass to the tdvp engine constructor. The allowed values depend on the choice of expansion:
    
            - **krylov_dim** (int, optional): The krylov subspace dimension used for the eigensolver steps. (Default: 16)
            - **nthreads** (int, optional): The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
            - **nstep** (int, optional): The number of internal steps to use for evaluation of the matrix exponential. (Default: 1)
            - **subspace_krylov_dim** (int, optional): Only when expansion="subspace". The subspace expansion based krylov subspace dimension. This is only used if expansion="subspace". (Default: 6)
            - **subspace_neigs** (int, optional): Only when expansion="subspace".The number of eigenvalues to evaluate when performing the subspace steps. This is only used if expansion="subspace". (Default: 2)
            - **spawning_threshold** (float, optional): Only when expansion="subspace". The singular value threshold used to decide whether to spawn a new basis vector from the two-site energy variance criterion; raises ValueError if given with any other expansion. (Default: 1e-6)
            - **unoccupied_threshold** (float, optional): Only when expansion="subspace". The threshold used to decide whether to spawn a new basis vector based on occupancy of the existing ones; raises ValueError if given with any other expansion. (Default: 1e-5)
            - **minimum_unoccupied** (int, optional): Only when expansion="subspace". The minimum number of unoccupied basis vectors required at each subspace expansion step; raises ValueError if given with any other expansion. (Default: 1)
            - **subspace_eigensolver_tol**, **subspace_eigensolver_reltol**, **subspace_weighting_factor**, **only_apply_when_no_unoccupied**, **eval_but_dont_apply**, **maximum_bond_dimension**, **truncation_mode**: Only when expansion="subspace". Further subspace-expansion engine properties, forwarded unchanged and left at the engine's own default when omitted; raises ValueError if given with any other expansion.
            - **num_threads**, **set_var_num_threads** (int, optional): Deprecated aliases of nthreads; raise a DeprecationWarning.
            - **allocate_full** (bool, optional): Whether the scratch buffers this object owns are sized at the maximum bond dimension up front (True) or from A's current bond dimension, growing at expansion events (False); None follows A's own allocate_full. (Default: None)
            - Any other settable property of the engine (for example **dt**, **coefficient**, **expmv_tol**, **freeze_saturated_nodes**, or the **freeze_*** settings of a multiset ttn), set after construction, so that one dictionary of keywords can hold every setting.

        .. note::
           On the cuda backend each node runs on the host or the device by the `gpu_threshold`/`gpu_return_threshold` set on the ttn/ms_ttn before the engine is constructed; passing them here raises `TypeError`.

        .. note::
           A numpy view from a node's `as_matrix()` is invalidated by any bond growth, so re-fetch it after any operation that can grow the tree.

        :returns: The tdvp evaluation object
        :rtype: TDVP
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        if expansion == "onesite":
            return _one_site_tdvp(A, H, **kwargs)
        elif expansion == "subspace":
            return _subspace_tdvp(A, H, **kwargs)
        else:
            raise RuntimeError("Invalid input types for TDVP.")

    @abstractmethod
    def assign(self, o: "TDVP"):
        """Assign the value of the tdvp engine from another

        :param o: The TDVP object to copy into this one
        :type o: TDVP
        """
        pass

    @abstractmethod
    def __copy__(self):
        """Function implementing shallow copy of the TDVP object"""
        pass

    @abstractmethod
    def __deepcopy__(self, memo):
        """Function implementing deep copy of the TDVP object"""
        pass

    @property
    @abstractmethod
    def coefficient(self) -> Union[float, complex]:
        """A coefficient used to scale the timestep."""
        pass

    @property
    @abstractmethod
    def t(self) -> float:
        """The current time point reached by the integrator."""
        pass

    @property
    @abstractmethod
    def dt(self) -> float:
        """The timestep used for integration of the dynamics."""
        pass

    @property
    @abstractmethod
    def expmv_tol(self) -> float:
        """The tolerance used for the krylov subspace matrix exponential."""
        pass

    @property
    @abstractmethod
    def krylov_steps(self) -> int:
        """The number of internal substeps used by the krylov subspace integrator for each real step."""
        pass

    @property
    @abstractmethod
    def use_time_dependent_hamiltonian(self) -> bool:
        """Whether or not to update the time variable of the Hamiltonian object throughout integration."""
        pass

    @abstractmethod
    def clear(self):
        """Clear and deallocate all internal buffers of the TDVP object"""
        pass

    @abstractmethod
    def step(self, A: ttn, H: sop_operator, update_env: bool = False):
        """Performs a single step of the single site TDVP algorithm

        :param A: The Tree Tensor Network Object that will be optimised using the TDVP algorithm
        :type A: ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator
        :param update_env: Whether or not to force an update of all environment tensor at the start of the update scheme.  (Default: False)
        :type update_env: bool, optional
        """
        pass

    @abstractmethod
    def __call__(self, A: ttn, H: sop_operator, update_env: bool = False):
        """Performs a single step of the single site TDVP algorithm

        :param A: The Tree Tensor Network Object that will be optimised using the TDVP algorithm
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
        """Update all Single Particle Function environment tensors to prepare the system for performing a TDVP sweep.

        :param A: The Tree Tensor Network Object that will be optimised using the TDVP algorithm
        :type A: ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator
        :param attempt_expansion: Whether or not attempt to expand bond dimensions throughout this step.  (Default: False)
        :type attempt_expansion: bool, optional
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the TDVP

        :return: The backend type of the object
        :rtype: str
        """
        pass


class OneSiteTDVP(TDVP):
    """The base class for all one-site tdvp algorithm implementations."""

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        nthreads: Optional[int] = None,
        set_var_num_threads: Optional[int] = None,
        nstep: int = 1,
        num_threads: Optional[int] = None,
        **kwargs,
    ) -> "OneSiteTDVP":
        """A factory method for constructing an object used for performing single set tdvp calculations

        :param A: Tree Tensor Network that the tdvp algorithm will act on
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
        :param nstep: The number of internal steps to use for evaluation of the matrix exponential. (Default: 1)
        :type nstep: (int, optional)
        :param kwargs: Any other settable property of the engine, set after construction, so that one dictionary of keywords can hold every setting.

        :returns: The tdvp evaluation object
        :rtype: OneSiteTDVP
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        # the subspace-expansion keywords are as unknown here as any other, so they raise a TypeError
        reject_subspace_expansion_kwargs(kwargs, "onesite", TypeError)
        return _one_site_tdvp(A, H, krylov_dim=krylov_dim, nthreads=nthreads, nstep=nstep, num_threads=num_threads, set_var_num_threads=set_var_num_threads, **kwargs)

    def initialise(
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        nthreads: Optional[int] = None,
        nstep: int = 1,
    ) -> "OneSiteTDVP":
        """Initialise the internal buffers of the tdvp object needed to perform tdvp on a Tree Tensor Network A, with Hamiltonian H.

        :param A: Tree Tensor Network that the tdvp algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param nthreads: The number of openmp threads the solver splits the Hamiltonian's terms and, for a multiset ttn, its sets over.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type nthreads: int, optional
        :param nstep: The number of internal steps to use for evaluation of the matrix exponential. (Default: 1)
        :type nstep: (int, optional)
        :param kwargs: Any other settable property of the engine, set after construction, so that one dictionary of keywords can hold every setting.

        :returns: The tdvp evaluation object
        :rtype: OneSiteTDVP
        """


register(OneSiteTDVP, _ONE_SITE_TDVP)


class SubspaceExpansionTDVP(TDVP):
    """The base class of the subspace expansion TDVP engines, which grow the bond dimensions adaptively using two metrics.

    :Two-site Energy Variance:
        Expand the one-site tensors along the dominant directions of the two-site energy variance outside the current one-site manifold whose weight exceeds a tolerance.

    :One-site Natural Population:
        Spawn new random basis functions when fewer than a set number of basis functions are unoccupied.

    Multiset set freezing is opt-in through ``freeze_sets`` and needs at least one Krylov lookahead action (``freeze_estimator_actions >= 1``), each costing one local action per step.
    A lookahead of order k freezes any set more than k couplings from the populated sets; ``freeze_estimator_actions="adaptive"`` adds terms until the newest one puts no more than the predicted-weight tolerance into any set that could be frozen, up to ``freeze_estimator_max_actions`` terms (8 for ``"adaptive"``).
    """

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 4,
        subspace_neigs: int = 2,
        nthreads: Optional[int] = None,
        nstep: int = 1,
        freeze_sets: bool = False,
        freeze_weight_relative_tolerance: float = 0.0,
        freeze_weight_absolute_tolerance: float = 0.0,
        freeze_predicted_relative_tolerance: float = 0.0,
        freeze_predicted_absolute_tolerance: float = 0.0,
        freeze_safety_factor: float = 1.0,
        freeze_estimator_actions: Union[int, str] = 1,
        freeze_estimator_max_actions: int = 0,
        spawning_threshold: float = SUBSPACE_EXPANSION_DEFAULTS["spawning_threshold"],
        unoccupied_threshold: float = SUBSPACE_EXPANSION_DEFAULTS["unoccupied_threshold"],
        minimum_unoccupied: int = SUBSPACE_EXPANSION_DEFAULTS["minimum_unoccupied"],
        num_threads: Optional[int] = None,
        **kwargs,
    ) -> "SubspaceExpansionTDVP":
        """A factory method for constructing an object used for performing single set tdvp calculations

        :param A: Tree Tensor Network that the tdvp algorithm will act on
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
        :param nstep: The number of internal steps to use for evaluation of the matrix exponential. (Default: 1)
        :type nstep: (int, optional)
        :param freeze_estimator_actions: The order of the lookahead that decides which sets are frozen, or ``"adaptive"``. (Default: 1)
        :type freeze_estimator_actions: int | str, optional
        :param freeze_estimator_max_actions: The largest order of the adaptive lookahead; 0 keeps the order fixed. (Default: 0)
        :type freeze_estimator_max_actions: int, optional
        :param spawning_threshold: The singular value threshold used to spawn a new basis vector from the two-site energy variance criterion. (Default: 1e-6)
        :type spawning_threshold: float, optional
        :param unoccupied_threshold: The threshold used to spawn a new basis vector based on occupancy of the existing ones. (Default: 1e-5)
        :type unoccupied_threshold: float, optional
        :param minimum_unoccupied: The minimum number of unoccupied basis vectors required at each subspace expansion step. (Default: 1)
        :type minimum_unoccupied: int, optional
        :param kwargs: Any other settable property of the engine, set after construction, so that one dictionary of keywords can hold every setting.

        :returns: The tdvp evaluation object
        :rtype: SubspaceExpansionTDVP
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        freeze = dict(
            freeze_sets=freeze_sets,
            freeze_weight_relative_tolerance=freeze_weight_relative_tolerance,
            freeze_weight_absolute_tolerance=freeze_weight_absolute_tolerance,
            freeze_predicted_relative_tolerance=freeze_predicted_relative_tolerance,
            freeze_predicted_absolute_tolerance=freeze_predicted_absolute_tolerance,
            freeze_safety_factor=freeze_safety_factor,
            freeze_estimator_actions=freeze_estimator_actions,
            freeze_estimator_max_actions=freeze_estimator_max_actions,
        )
        # the freezing parameters are inert without freeze_sets, so a single set state takes them only with it
        return _subspace_tdvp(
            A,
            H,
            krylov_dim=krylov_dim,
            subspace_krylov_dim=subspace_krylov_dim,
            subspace_neigs=subspace_neigs,
            nthreads=nthreads,
            num_threads=num_threads,
            nstep=nstep,
            spawning_threshold=spawning_threshold,
            unoccupied_threshold=unoccupied_threshold,
            minimum_unoccupied=minimum_unoccupied,
            **(freeze if freeze_sets or state_kind(A) == "multiset" else {}),
            **kwargs,
        )


    def initialise(
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 4,
        subspace_neigs: int = 2,
        nthreads: Optional[int] = None,
        nstep: int = 1,
        freeze_sets: bool = False,
        freeze_weight_relative_tolerance: float = 0.0,
        freeze_weight_absolute_tolerance: float = 0.0,
        freeze_predicted_relative_tolerance: float = 0.0,
        freeze_predicted_absolute_tolerance: float = 0.0,
        freeze_safety_factor: float = 1.0,
        freeze_estimator_actions: int = 1,
    ) :
        """Initialise adaptive one-site TDVP object initialising all buffers needed to perform TDVP on a Tree Tensor Network A, with Hamiltonian H.

        :param A: Tree Tensor Network that the tdvp algorithm will act on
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
        :param nstep: The number of internal steps to use for evaluation of the matrix exponential. (Default: 1)
        :type nstep: (int, optional)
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
        """A coefficient used to weight the importance of the second order contributions.  Taken as 1 for the tdvp algorithm"""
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

register(SubspaceExpansionTDVP, _SUBSPACE_TDVP)

tdvp = TDVP
