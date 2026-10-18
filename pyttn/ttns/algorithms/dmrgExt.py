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

from pyttn.ttnpp import (
    adaptive_one_site_dmrg_complex,
    adaptive_one_site_shift_invert_dmrg_complex,
    multiset_adaptive_one_site_dmrg_complex,
    multiset_one_site_dmrg_complex,
    multiset_one_site_shift_invert_dmrg_complex,
    one_site_dmrg_complex,
    one_site_shift_invert_dmrg_complex,
)
from pyttn.ttns.algorithms._subspace_expansion_kwargs import (
    SUBSPACE_EXPANSION_DEFAULTS,
    pop_subspace_expansion_kwargs,
    reject_subspace_expansion_kwargs,
)
from pyttn.ttns.algorithms._thread_kwargs import resolve_set_var_num_threads
from pyttn.ttns.operators.mssopOperatorExt import ms_sop_operator
from pyttn.ttns.operators.sopOperatorExt import sop_operator
from pyttn.ttns.ttns.msttnExt import ms_ttn
from pyttn.ttns.ttns.ttnExt import ttn

# and attempt to import the cuda backend
try:
    from pyttn.ttnpp.cuda import multiset_one_site_dmrg_complex as multiset_one_site_dmrg_complex_cuda
    from pyttn.ttnpp.cuda import one_site_dmrg_complex as one_site_dmrg_complex_cuda
    from pyttn.ttnpp.cuda import adaptive_one_site_dmrg_complex as adaptive_one_site_dmrg_complex_cuda
    from pyttn.ttnpp.cuda import (
        multiset_adaptive_one_site_dmrg_complex as multiset_adaptive_one_site_dmrg_complex_cuda,
    )

    from pyttn.ttnpp.cuda import one_site_shift_invert_dmrg_complex as one_site_shift_invert_dmrg_complex_cuda
    from pyttn.ttnpp.cuda import (
        adaptive_one_site_shift_invert_dmrg_complex as adaptive_one_site_shift_invert_dmrg_complex_cuda,
    )
    from pyttn.ttnpp.cuda import (
        multiset_one_site_shift_invert_dmrg_complex as multiset_one_site_shift_invert_dmrg_complex_cuda,
    )

    _cuda_import = True

except ImportError:
    _cuda_import = False


def _one_site_dmrg_blas(A, H, **kwargs):
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        return one_site_dmrg_complex(A, H, **kwargs)
    elif isinstance(A, ms_ttn) and isinstance(H, ms_sop_operator):
        return multiset_one_site_dmrg_complex(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid inputs for one site dmrg")


def _one_site_dmrg_cuda(A, H, **kwargs):
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        return one_site_dmrg_complex_cuda(A, H, **kwargs)
    elif isinstance(A, ms_ttn) and isinstance(H, ms_sop_operator):
        return multiset_one_site_dmrg_complex_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid inputs for one site dmrg")


def _one_site_dmrg(A, H, **kwargs):
    reject_subspace_expansion_kwargs(kwargs, "onesite")
    resolve_set_var_num_threads(A, kwargs)
    if A.backend() == "blas" and H.backend() == "blas":
        obj = _one_site_dmrg_blas(A, H, **kwargs)
    elif _cuda_import and A.backend() == "cuda" and H.backend() == "cuda":
        obj = _one_site_dmrg_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid backend arguments.")
    return obj


def _subspace_dmrg_blas(A, H, **kwargs):
    subspace_kwargs = pop_subspace_expansion_kwargs(kwargs)
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        obj = adaptive_one_site_dmrg_complex(A, H, **kwargs)
    elif isinstance(A, ms_ttn) and isinstance(H, ms_sop_operator):
        obj = multiset_adaptive_one_site_dmrg_complex(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid inputs for one site dmrg")
    for name, value in subspace_kwargs.items():
        setattr(obj, name, value)
    return obj


def _subspace_dmrg_cuda(A, H, **kwargs):
    subspace_kwargs = pop_subspace_expansion_kwargs(kwargs)
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        obj = adaptive_one_site_dmrg_complex_cuda(A, H, **kwargs)
    elif isinstance(A, ms_ttn) and isinstance(H, ms_sop_operator):
        obj = multiset_adaptive_one_site_dmrg_complex_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid inputs for one site dmrg")
    for name, value in subspace_kwargs.items():
        setattr(obj, name, value)
    return obj


def _subspace_dmrg(A, H, **kwargs):
    resolve_set_var_num_threads(A, kwargs)
    if A.backend() == "blas":
        obj = _subspace_dmrg_blas(A, H, **kwargs)
    elif _cuda_import and A.backend() == "cuda":
        obj = _subspace_dmrg_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Backend not recognised.")
    return obj


def _shift_invert_dmrg_blas(A, H, **kwargs):
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        return one_site_shift_invert_dmrg_complex(A, H, **kwargs)
    elif isinstance(A, ms_ttn) and isinstance(H, ms_sop_operator):
        return multiset_one_site_shift_invert_dmrg_complex(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid inputs for one site shift invert dmrg")


def _shift_invert_dmrg_cuda(A, H, **kwargs):
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        return one_site_shift_invert_dmrg_complex_cuda(A, H, **kwargs)
    elif isinstance(A, ms_ttn) and isinstance(H, ms_sop_operator):
        return multiset_one_site_shift_invert_dmrg_complex_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid inputs for one site shift invert dmrg")


def _shift_invert_dmrg(A, H, **kwargs):
    reject_subspace_expansion_kwargs(kwargs, "onesite")
    resolve_set_var_num_threads(A, kwargs)
    if A.backend() == "blas" and H.backend() == "blas":
        obj = _shift_invert_dmrg_blas(A, H, **kwargs)
    elif _cuda_import and A.backend() == "cuda" and H.backend() == "cuda":
        obj = _shift_invert_dmrg_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid backend arguments.")
    return obj


def _subspace_shift_invert_dmrg_blas(A, H, **kwargs):
    subspace_kwargs = pop_subspace_expansion_kwargs(kwargs)
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        obj = adaptive_one_site_shift_invert_dmrg_complex(A, H, **kwargs)
    else:
        raise RuntimeError(
            "Invalid inputs for subspace expansion shift invert dmrg.  Only single set ttns are supported."
        )
    for name, value in subspace_kwargs.items():
        setattr(obj, name, value)
    return obj


def _subspace_shift_invert_dmrg_cuda(A, H, **kwargs):
    subspace_kwargs = pop_subspace_expansion_kwargs(kwargs)
    if isinstance(A, ttn) and isinstance(H, sop_operator):
        obj = adaptive_one_site_shift_invert_dmrg_complex_cuda(A, H, **kwargs)
    else:
        raise RuntimeError(
            "Invalid inputs for subspace expansion shift invert dmrg.  Only single set ttns are supported."
        )
    for name, value in subspace_kwargs.items():
        setattr(obj, name, value)
    return obj


def _subspace_shift_invert_dmrg(A, H, **kwargs):
    resolve_set_var_num_threads(A, kwargs)
    if A.backend() == "blas" and H.backend() == "blas":
        obj = _subspace_shift_invert_dmrg_blas(A, H, **kwargs)
    elif _cuda_import and A.backend() == "cuda" and H.backend() == "cuda":
        obj = _subspace_shift_invert_dmrg_cuda(A, H, **kwargs)
    else:
        raise RuntimeError("Invalid backend arguments.")
    return obj


class DMRG(metaclass=ABCMeta):
    """The base class for all Density Matrix Renormalisation Group implementations."""

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        expansion: str = "onesite",
        **kwargs,
    ) -> "DMRG":
        """A factory method for constructing an object used for performing either single or multi set DMRG calculations.
        Which type to construct is determined by the types of the input A and h matrices.

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: ttn | ms_ttn
        :param H: The Hamiltonian sop operator object
        :type H: sop_operator | ms_sop_operator
        :param expansion: A string determining the type of bond dimension expansion to be used.  Either no subspace expansion ('onesite') or energy variance based ('subspace').  (Default: 'onesite')
        :type expansion: {'onesite', 'subspace'}, optional
        :param `**kwargs`: Keyword arguments to pass to the tdvp engine constructor. The allowed values depend on the choice of expansion:
    
            - **krylov_dim** (int, optional): The krylov subspace dimension used for the eigensolver steps. (Default: 16)
            - **num_threads** (int, optional): The number of openmp threads to be used by the solver for parallelising over sum of terms. (Default: 1)
            - **subspace_krylov_dim** (int, optional): Only when expansion="subspace". The subspace expansion based krylov subspace dimension. This is only used if expansion="subspace". (Default: 6)
            - **subspace_neigs** (int, optional): Only when expansion="subspace".The number of eigenvalues to evaluate when performing the subspace steps. This is only used if expansion="subspace". (Default: 2)
            - **spawning_threshold** (float, optional): Only when expansion="subspace". The singular value threshold used to decide whether to spawn a new basis vector from the two-site energy variance criterion; raises ValueError if given with any other expansion. (Default: 1e-6)
            - **unoccupied_threshold** (float, optional): Only when expansion="subspace". The threshold used to decide whether to spawn a new basis vector based on occupancy of the existing ones; raises ValueError if given with any other expansion. (Default: 1e-5)
            - **minimum_unoccupied** (int, optional): Only when expansion="subspace". The minimum number of unoccupied basis vectors required at each subspace expansion step; raises ValueError if given with any other expansion. (Default: 1)
            - **subspace_eigensolver_tol**, **subspace_eigensolver_reltol**, **subspace_weighting_factor**, **only_apply_when_no_unoccupied**, **eval_but_dont_apply**, **maximum_bond_dimension**, **truncation_mode**: Only when expansion="subspace". Further subspace-expansion engine properties, forwarded unchanged and left at the engine's own default when omitted; raises ValueError if given with any other expansion.
            - **set_var_num_threads** (int, optional): The number of openmp threads to be used by the solver for parallelising over the set variable.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
            - **allocate_full** (bool, optional): Which capacity the environment/Krylov/subspace-expansion/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events, so an adaptive run starting well below its cap does not pay full-capacity memory from step 0; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)
            - **term_batch_size** (int, optional): Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path; values greater than 1 route dense/sparse site, single-particle-operator, mean-field and two-site-variance evaluation through the batched primitives instead. May also be changed after construction via the read/write `term_batch_size` property, which takes effect immediately rather than being deferred to the next `prepare_environment`. (Default: 1)

        .. note::
           On the cuda backend, where each node's work runs is a property of the state, not of this engine: a node with at least `A.gpu_threshold` tensor elements is placed on the device and one with fewer than `A.gpu_return_threshold` on the host (an unset `gpu_threshold` takes the calibrated `default_gpu_threshold` of `pyttn.get_host_svd_costs`, and `gpu_threshold = 0` places every node on the device), and each node update runs on its node's side.  The decompositions of a device node run on the host when the node is small (`node_host_elements` of `pyttn.set_host_svd_costs`), the small SVD of a tall matrix's R factor when R is (`host_svd_size`), or when the host decomposition cost model enabled by `pyttn.set_host_svd` predicts the host is faster.  Set the thresholds on the ttn/ms_ttn before constructing the engine; passing them here raises `TypeError`.

        .. note::
           A numpy array obtained from a node's `as_matrix()` accessor is a zero-copy view over that node's buffer.  Any bond growth - an ordinary resize or a lazy-allocation grow-to-fit event - may reallocate the underlying buffer, invalidating a previously obtained array.  Re-fetch the view after any operation that can grow the tree.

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
        num_threads: int = 1,
        set_var_num_threads: Optional[int] = None,
    ) -> "OneSiteDMRG":
        """A factory method for constructing an object used for performing single set DMRG calculations

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param num_threads: The number of openmp threads to be used by the solver for parallelising over the Hamiltonian sum. (Default: 1)
        :type num_threads: int, optional
        :param set_var_num_threads: The number of openmp threads to be used by the solver for parallelising over the set variable.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type set_var_num_threads: int, optional
        :returns: The DMRG evaluation object
        :rtype: OneSiteDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _one_site_dmrg(A, H, krylov_dim=krylov_dim, num_threads=num_threads, set_var_num_threads=set_var_num_threads)

    def initialise(
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        num_threads: int = 1,
    ) -> "OneSiteDMRG":
        """Initialise the internal buffers of the DMRG object needed to perform DMRG on a Tree Tensor Network A, with Hamiltonian H.

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param num_threads: The number of openmp threads to be used by the solver. (Default: 1)
        :type num_threads: int, optional

        :returns: The DMRG evaluation object
        :rtype: OneSiteDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _one_site_dmrg(A, H, krylov_dim=krylov_dim, num_threads=num_threads)


OneSiteDMRG.register(one_site_dmrg_complex)
OneSiteDMRG.register(multiset_one_site_dmrg_complex)
if _cuda_import:
    OneSiteDMRG.register(one_site_dmrg_complex_cuda)
    OneSiteDMRG.register(multiset_one_site_dmrg_complex_cuda)


class SubspaceExpansionDMRG(DMRG):
    """The base class for all subspace expansion based DMRG implementations.  This set of implementations
    allows for adaptive growth of the bond dimensions used throughout the tensor network throughout the
    optimisation process.  In order to do this, the code uses two metrics:

    :Two-site Energy Variance:
        This criteria expands the basis based on the use of the variance of the two-site energy.  In particular,
        this finds the dominant contribution to the two-site energy variance that does not lay in the current
        one-site manifold and expands the one-site tensors in these directions, if the weighting of these through
        an update step is larger than some user defined tolerance.

    :One-site Natural Population:
        This criteria expands the basis based on the occupancy of the one-site energy density matrix.  This spawns
        new random basis functions if there are not sufficiently many (a parameter controllued by the user)
        unoccupied basis functions, with the threshold for unoccupied being set by the user.
    """

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 4,
        subspace_neigs: int = 2,
        num_threads: int = 1,
        spawning_threshold: float = SUBSPACE_EXPANSION_DEFAULTS["spawning_threshold"],
        unoccupied_threshold: float = SUBSPACE_EXPANSION_DEFAULTS["unoccupied_threshold"],
        minimum_unoccupied: int = SUBSPACE_EXPANSION_DEFAULTS["minimum_unoccupied"],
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
        :param num_threads: The number of openmp threads to be used by the solver. (Default: 1)
        :type num_threads: int, optional
        :param spawning_threshold: The singular value threshold used to spawn a new basis vector from the two-site energy variance criterion. (Default: 1e-6)
        :type spawning_threshold: float, optional
        :param unoccupied_threshold: The threshold used to spawn a new basis vector based on occupancy of the existing ones. (Default: 1e-5)
        :type unoccupied_threshold: float, optional
        :param minimum_unoccupied: The minimum number of unoccupied basis vectors required at each subspace expansion step. (Default: 1)
        :type minimum_unoccupied: int, optional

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
            num_threads=num_threads,
            spawning_threshold=spawning_threshold,
            unoccupied_threshold=unoccupied_threshold,
            minimum_unoccupied=minimum_unoccupied,
        )

    def initialise(
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        subspace_krylov_dim: int = 4,
        subspace_neigs: int = 2,
        num_threads: int = 1,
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
        :param num_threads: The number of openmp threads to be used by the solver. (Default: 1)
        :type num_threads: int, optional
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
    def eval_but_dont_aply(self) -> bool:
        """A flag to set whether to evaluate the metric for subspace expansion but not to apply the 
        results. This should only be used for timing executation of the subspace expansion scheme."""
        pass

    @property
    def minimum_unoccupied(self) -> int:
        """The minimum number of unoccupied variables required at each subspace expansion step.  
        If fewer are detected, additional vectors will be added to reach this limit."""
        pass

    @property
    def maximum_bond_dimension(self) -> int:
        """The maximum bond dimension we can expand to through a subspace expansion step."""
        pass

SubspaceExpansionDMRG.register(adaptive_one_site_dmrg_complex)
SubspaceExpansionDMRG.register(multiset_adaptive_one_site_dmrg_complex)
if _cuda_import:
    SubspaceExpansionDMRG.register(adaptive_one_site_dmrg_complex_cuda)
    SubspaceExpansionDMRG.register(multiset_adaptive_one_site_dmrg_complex_cuda)


class ShiftInvertDMRG(DMRG):
    """The  shift-invert DMRG targetting interior eigenvalues of the Hamiltonian.
    """

    def __new__(
        cls,
        A: Union[ttn, ms_ttn],
        H: Union[sop_operator, ms_sop_operator],
        krylov_dim: int = 16,
        num_threads: int = 1,
        set_var_num_threads: Optional[int] = None,
        **kwargs,
    ) -> "ShiftInvertDMRG":
        """A factory method for shift-invert DMRG objects

        :param A: Tree Tensor Network that the DMRG algorithm will act on
        :type A: Union[ttn, ms_ttn]
        :param H: The Hamiltonian sop operator object
        :type H: Union[sop_operator, ms_sop_operator]
        :param krylov_dim: The krylov subspace dimension used for the eigensolver steps. (Default: 16)
        :type krylov_dim: int, optional
        :param num_threads: The number of openmp threads to be used by the solver for parallelising over the Hamiltonian sum. (Default: 1)
        :type num_threads: int, optional
        :param set_var_num_threads: The number of openmp threads to be used by the solver for parallelising over the set variable.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type set_var_num_threads: int, optional
        :param `**kwargs`: Allocation kwargs, forwarded to the constructed engine - see :class:`DMRG` for the full semantics:

            - **allocate_full** (bool, optional): Which capacity the environment/Krylov/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front; False sizes from A's current physical bond dimension and grows at expansion events; None (the default) follows A's own allocate_full. (Default: None)
            - **term_batch_size** (int, optional): Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path. May also be changed after construction via the read/write `term_batch_size` property. (Default: 1)

        :returns: The shift-invert DMRG evaluation object
        :rtype: ShiftInvertDMRG
        """
        if A.backend() != H.backend():
            raise RuntimeError(
                "Hamiltonian and operator do not have compatible backends."
            )

        return _shift_invert_dmrg(A, H, krylov_dim=krylov_dim, num_threads=num_threads, set_var_num_threads=set_var_num_threads, **kwargs)


ShiftInvertDMRG.register(one_site_shift_invert_dmrg_complex)
ShiftInvertDMRG.register(multiset_one_site_shift_invert_dmrg_complex)
if _cuda_import:
    ShiftInvertDMRG.register(one_site_shift_invert_dmrg_complex_cuda)
    ShiftInvertDMRG.register(multiset_one_site_shift_invert_dmrg_complex_cuda)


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
        num_threads: int = 1,
        set_var_num_threads: Optional[int] = None,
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
        :param num_threads: The number of openmp threads to be used by the solver for parallelising over the Hamiltonian sum. (Default: 1)
        :type num_threads: int, optional
        :param set_var_num_threads: The number of openmp threads to be used by the solver for parallelising over the set variable.  None selects the OpenMP thread count for a multiset ttn on the blas backend and 1 otherwise. (Default: None)
        :type set_var_num_threads: int, optional
        :param `**kwargs`: Allocation and subspace-expansion kwargs, forwarded to the constructed engine - see :class:`DMRG` for the full semantics:

            - **allocate_full** (bool, optional): Which capacity the environment/Krylov/subspace-expansion/orthogonality scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front; False sizes from A's current physical bond dimension and grows at expansion events; None (the default) follows A's own allocate_full. (Default: None)
            - **term_batch_size** (int, optional): Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path. May also be changed after construction via the read/write `term_batch_size` property. (Default: 1)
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
            num_threads=num_threads,
            set_var_num_threads=set_var_num_threads,
            **kwargs,
        )


SubspaceExpansionShiftInvertDMRG.register(adaptive_one_site_shift_invert_dmrg_complex)
if _cuda_import:
    SubspaceExpansionShiftInvertDMRG.register(adaptive_one_site_shift_invert_dmrg_complex_cuda)

dmrg = DMRG
shift_invert_dmrg = ShiftInvertDMRG