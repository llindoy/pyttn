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

from abc import ABCMeta, abstractmethod
from typing import Optional

from pyttn.ttnpp import als_complex

try:
    from pyttn.ttnpp import als_real

    _real_ttn_import = True
except ImportError:
    _real_ttn_import = False

try:
    from pyttn.ttnpp.cuda import als_complex as als_complex_cuda

    _cuda_import = True
    if _real_ttn_import:
        from pyttn.ttnpp.cuda import als_real as als_real_cuda
except ImportError:
    _cuda_import = False

# pyttn.ttns.operators must be imported before pyttn.ttns.ttns here (not just
# before this line - before pyttn.ttns.ttns is touched AT ALL) - entering
# pyttn.ttns.ttns directly (e.g. straight to ttnExt) makes ttns/ttns/__init__.py
# import msttnExt first, which imports ttnExt, which imports
# pyttn.ttns.operators.opExt, which pulls in the whole operators package
# including mssopOperatorExt - which itself needs pyttn.ttns.ttns.msttnExt,
# still mid-import at that point, causing a circular ImportError. Bootstrapping
# via pyttn.ttns.operators first (as dmrgExt.py does) avoids this: it completes
# pyttn.ttns.ttns cleanly from within its own import chain before this module
# ever touches it directly.
from pyttn.ttns.operators.sopOperatorExt import sop_operator  # noqa: F401
from pyttn.ttns.ttns.ttnExt import ttn
from pyttn.ttns.ttns.ttnExpressionExt import ttnExpression

__all__ = ["ALS"]


def _als_blas(A, target, **kwargs):
    if A.complex_dtype() or not _real_ttn_import:
        return als_complex(A, target, **kwargs)
    else:
        return als_real(A, target, **kwargs)


def _als_cuda(A, target, **kwargs):
    if A.complex_dtype() or not _real_ttn_import:
        return als_complex_cuda(A, target, **kwargs)
    else:
        return als_real_cuda(A, target, **kwargs)


def _als(A, target, **kwargs):
    if A.backend() == "blas":
        return _als_blas(A, target, **kwargs)
    elif _cuda_import and A.backend() == "cuda":
        return _als_cuda(A, target, **kwargs)
    else:
        raise RuntimeError("Invalid backend arguments.")


class ALS(metaclass=ABCMeta):
    """A class implementing the ALS (alternating least squares) algorithm for fitting a
    fixed-bond-dimension :class:`~pyttn.ttn` to a :class:`~pyttn.ttnExpression`, using the
    same one-site sweep skeleton as :class:`~pyttn.dmrg`/:class:`~pyttn.tdvp`.

    Unlike DMRG/TDVP, ALS performs no subspace expansion - the trial ttn's bond dimension is
    fixed by the caller before construction (e.g. via :meth:`~pyttn.ttn.random`/
    :meth:`~pyttn.ttn.resize` on a topology with the desired bond dimension already set).

    :Example:

    >>> A = pyttn.ttn(topology, dtype=complex)
    >>> A.random()
    >>> target = pyttn.ttnExpression(dtype=complex)
    >>> target += pyttn.ttnpp.sop_ttn_contraction_complex(op, B)
    >>> sweep = pyttn.ALS(A, target)
    >>> sweep.prepare_environment(A, target)
    >>> for i in range(nsweeps):
    ...     sweep(A, target)
    """

    def __new__(
        cls,
        A: ttn,
        target: ttnExpression,
        damping: float = 1.0,
        num_threads: int = 1,
        set_var_num_threads: int = 1,
        allocate_full: Optional[bool] = None,
        term_batch_size: int = 1,
    ) -> "ALS":
        """A factory method for constructing an ALS object bound to A's backend/dtype.

        :param A: The trial Tree Tensor Network to be fitted.
        :type A: ttn
        :param target: The target ttnExpression object being fitted against.
        :type target: ttnExpression
        :param damping: Damping factor for the local tensor update - 1.0 (default) performs a plain assignment; values below 1 blend the new local tensor with the previous one.
        :type damping: float, optional
        :param num_threads: The number of openmp threads to be used for parallelising over the expression's own term sum. (Default: 1)
        :type num_threads: int, optional
        :param set_var_num_threads: The number of openmp threads to be used for parallelising over the set by the solver. (Default: 1)
        :type set_var_num_threads: int, optional
        :param allocate_full: Which capacity the environment scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)
        :type allocate_full: bool, optional
        :param term_batch_size: Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path. May also be changed after construction via the read/write `term_batch_size` property, which takes effect immediately rather than being deferred to the next `prepare_environment`. (Default: 1)
        :type term_batch_size: int, optional
        :returns: The ALS evaluation object
        :rtype: ALS
        """
        return _als(
            A,
            target,
            damping=damping,
            num_threads=num_threads,
            set_var_num_threads=set_var_num_threads,
            allocate_full=allocate_full,
            term_batch_size=term_batch_size,
        )

    @abstractmethod
    def initialise(
        self,
        A: ttn,
        target: ttnExpression,
        damping: float = 1.0,
        num_threads: int = 1,
        set_var_num_threads: int = 1,
        allocate_full: Optional[bool] = None,
        term_batch_size: int = 1,
    ):
        """Reinitialise this ALS object for a new trial Tree Tensor Network and target ttnExpression.

        :param A: The trial Tree Tensor Network to be fitted.
        :type A: ttn
        :param target: The target ttnExpression object being fitted against.
        :type target: ttnExpression
        :param damping: Damping factor for the local tensor update. (Default: 1.0)
        :type damping: float, optional
        :param num_threads: The number of openmp threads used for parallelising over the expression's own term sum. (Default: 1)
        :type num_threads: int, optional
        :param set_var_num_threads: The number of openmp threads used for parallelising over the set by the solver. (Default: 1)
        :type set_var_num_threads: int, optional
        :param allocate_full: Which capacity the environment scratch buffers this object owns are sized from. True reserves the logical maximum bond dimension up front and never grows; False sizes from A's current physical bond dimension and grows geometrically at expansion events; None (the default) follows A's own allocate_full. For a fully allocated A all three are bit-identical. (Default: None)
        :type allocate_full: bool, optional
        :param term_batch_size: Per worker chunk cap of the environment's batched Kronecker product over a set of terms sharing a contraction pattern. 1 (the default) is the untouched per-term path. (Default: 1)
        :type term_batch_size: int, optional
        """

    @abstractmethod
    def clear(self):
        """Clear all internal buffers of the ALS object."""

    @abstractmethod
    def step(self, A: ttn, target: ttnExpression, update_env: bool = False):
        """Performs a single full sweep (forward and backward) of the ALS algorithm, updating
        A in place to better approximate target at its current (fixed) bond dimension.

        :param A: The Tree Tensor Network to update in place.
        :type A: ttn
        :param target: The target ttnExpression being fitted against.
        :type target: ttnExpression
        :param update_env: Whether to force an update of all environment tensors at the start of the sweep.  (Default: False)
        :type update_env: bool, optional
        """

    @abstractmethod
    def __call__(self, A: ttn, target: ttnExpression, update_env: bool = False):
        """As :meth:`step`."""

    @abstractmethod
    def prepare_environment(self, A: ttn, target: ttnExpression, attempt_expansion: bool = False):
        """Update all environment tensors required to perform an ALS sweep, without updating A itself.

        :param A: The Tree Tensor Network the environment is built against.
        :type A: ttn
        :param target: The target ttnExpression being fitted against.
        :type target: ttnExpression
        :param attempt_expansion: Ignored by ALS (no subspace expansion is performed) - present for interface consistency with DMRG/TDVP.  (Default: False)
        :type attempt_expansion: bool, optional
        """

    @property
    @abstractmethod
    def damping(self) -> float:
        """Damping factor for the local tensor update - 1.0 performs a plain assignment;
        values below 1 blend the new local tensor with the previous one.

        :type: float
        """

    @property
    @abstractmethod
    def freeze_saturated_nodes(self) -> bool:
        """Whether nodes whose bond dimension fully saturates the true Hilbert-space
        dimension of the subtree they root are treated as fixed, gauge-only basis transforms
        and skipped during sweeps (exact, not an approximation). (Default: True)

        :type: bool
        """

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the ALS object.

        :return: The backend type of the object
        :rtype: str
        """


ALS.register(als_complex)
if _real_ttn_import:
    ALS.register(als_real)
if _cuda_import:
    ALS.register(als_complex_cuda)
    if _real_ttn_import:
        ALS.register(als_real_cuda)

als = ALS
