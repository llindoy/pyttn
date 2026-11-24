# This files is part of the pyttn package.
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

import numpy as np

from pyttn._bound_classes import bound_classes, construct, register
from pyttn.ttnpp import eval_mode

__all__ = [
    "eval_mode",
    "ttnExpression",
    "ttn_scal_op",
    "sop_ttn_contraction",
    "ttn_hadamard_op",
    "msttnExpression",
    "ms_ttn_scal_op",
    "ms_sop_ttn_contraction_term",
]

def _infer(objs, dtype, backend):
    """The dtype and backend of a term, taken from its ttn arguments where they are not given.

    :param objs: The term's ttn (and operator) arguments.
    :type objs: Sequence
    :param dtype: The requested dtype, None to take it from the arguments.
    :type dtype: {np.float64, np.complex128, None}
    :param backend: The requested backend, None to take it from the arguments.
    :type backend: {"blas", "cuda", None}
    """
    for x in objs:
        if backend is None and callable(getattr(x, "backend", None)):
            try:
                backend = x.backend()
            except TypeError:
                pass
        if dtype is None and callable(getattr(x, "complex_dtype", None)):
            try:
                dtype = np.complex128 if x.complex_dtype() else np.float64
            except TypeError:
                pass
    return (np.complex128 if dtype is None else dtype), ("blas" if backend is None else backend)


_CLASSES = {name: bound_classes(name) for name in ("ttnExpression", "ttn_scal_op", "sop_ttn_contraction", "ttn_hadamard_op", "msttnExpression", "ms_ttn_scal_op", "ms_sop_ttn_contraction_term")}


def _resolve(name, *args, dtype=np.complex128, backend="blas", **kwargs):
    """Construct the bound class of an expression type for a backend and dtype."""
    return construct(_CLASSES[name], backend, args, kwargs, dtype, name)


class ttnExpression(metaclass=ABCMeta):
    """A lazy, deferred sum of scaled ttn/operator-applied-to-ttn terms."""

    def __new__(cls, *args, dtype=np.complex128, backend: str = "blas", **kwargs) -> "ttnExpression":
        """Factory function for constructing a ttnExpression object.

        :param `*args`: Variable length list of arguments
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param `**kwargs`: Additional keyword arguments forwarded to the constructor.
        :return: The lazy expression.
        :rtype: ttnExpression
        """
        return _resolve(
            "ttnExpression",
            *args,
            dtype=dtype,
            backend=backend,
            **kwargs,
        )

    @property
    @abstractmethod
    def mode(self):
        """The evaluation mode used by :meth:`evaluate`.

        :type: pyttn.ttnpp.eval_mode
        """
        pass

    @property
    @abstractmethod
    def nsweeps(self) -> int:
        """The number of ALS sweeps to perform.
        (Default: 1)

        :type: int
        """
        pass

    @property
    @abstractmethod
    def tol(self) -> float:
        """The singular value truncation tolerance used for zipup or ALS warm start

        :type: float
        """
        pass

    @property
    @abstractmethod
    def nbond(self) -> int:
        """The maximum bond dimension used for zipup or als warm start

        :type: int
        """
        pass

    @property
    @abstractmethod
    def als_guess(self) -> eval_mode:
        """The mode used to construct als warm start

        :type: pyttn.ttnpp.eval_mode
        """        
        pass

    @property
    @abstractmethod
    def full_contraction(self) -> bool:
        """Whether or not to attempt a full evaluation of the single contraction

        :type: bool
        """
        pass

    @property
    @abstractmethod
    def nthreads(self) -> int:
        """Degree of parallelism for pairwise reductions

        :type: int
        """
        pass

    @abstractmethod
    def evaluate(self, r=None):
        """Evaluates this expression

        :param r: The ttn (or ms_ttn slice) to evaluate into (if None returns new)
        :type r: ttn, optional
        :return: When r is None, The evaluated ttn 
        :rtype: ttn, optional
        """
        pass

    @abstractmethod
    def __iadd__(self, other):
        """Adds a term to the expression

        :param other: The term to add.
        :return: self
        :rtype: ttnExpression
        """
        pass

    @abstractmethod
    def __isub__(self, other):
        """Subtracts a term from the expression

        :param other: The term to subtract.
        :return: self
        :rtype: ttnExpression
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this expression uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ttn_scal_op(metaclass=ABCMeta):
    """A single scaled-ttn term (``coeff * A``)."""

    def __new__(cls, A, coeff=1.0, dtype=None, backend: Optional[str] = None) -> "ttn_scal_op":
        """Factory function for constructing a ttn_scal_op term.

        :param A: The ttn this term scales.
        :type A: ttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use, that of A when omitted.  (Default: None)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to use, that of A when omitted.  (Default: None)
        :type backend: {"blas", "cuda"}, optional
        :return: The scaled-ttn term.
        :rtype: ttn_scal_op
        """
        dtype, backend = _infer((A,), dtype, backend)
        return _resolve(
            "ttn_scal_op",
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class sop_ttn_contraction(metaclass=ABCMeta):
    """A single ``coeff * op @ A`` contraction term."""

    def __new__(cls, op, A, coeff=1.0, dtype=None, backend: Optional[str] = None) -> "sop_ttn_contraction":
        """Factory function for constructing a sop_ttn_contraction term.

        :param op: The operator to apply.
        :type op: sop_operator
        :param A: The ttn the operator is applied to.
        :type A: ttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use, that of A when omitted.  (Default: None)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to use, that of A when omitted.  (Default: None)
        :type backend: {"blas", "cuda"}, optional
        :return: The operator-contraction term.
        :rtype: sop_ttn_contraction
        """
        dtype, backend = _infer((A, op), dtype, backend)
        return _resolve(
            "sop_ttn_contraction",
            op,
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ttn_hadamard_op(metaclass=ABCMeta):
    """A single elementwise product term ``coeff * (u o v)`` of two ttns on the same topology."""

    def __new__(cls, u, v, coeff=1.0, dtype=None, backend: Optional[str] = None) -> "ttn_hadamard_op":
        """Factory function for constructing a ttn_hadamard_op term.

        :param u: One factor of the product.
        :type u: ttn
        :param v: The other factor, on the same topology and physical dimensions as u.
        :type v: ttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use, that of the factors when omitted.  (Default: None)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to use, that of the factors when omitted.  (Default: None)
        :type backend: {"blas", "cuda"}, optional
        :return: The elementwise product term.
        :rtype: ttn_hadamard_op
        """
        dtype, backend = _infer((u, v), dtype, backend)
        return _resolve(
            "ttn_hadamard_op",
            u,
            v,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


register(ttnExpression, _CLASSES["ttnExpression"])
register(ttn_scal_op, _CLASSES["ttn_scal_op"])
register(sop_ttn_contraction, _CLASSES["sop_ttn_contraction"])
register(ttn_hadamard_op, _CLASSES["ttn_hadamard_op"])


class msttnExpression(metaclass=ABCMeta):
    """A lazy expression working on multiset TTN objects"""

    def __new__(cls, *args, dtype=np.complex128, backend: str = "blas", **kwargs) -> "msttnExpression":
        """Factory function for constructing a msttnExpression object.

        :param `*args`: Variable length list of arguments - either none (an empty expression) or
            a single :class:`msttnExpression` to copy-construct from.
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param `**kwargs`: Additional keyword arguments forwarded to the underlying constructor.
        :return: The (initially empty, unless copy-constructed) lazy expression.
        :rtype: msttnExpression
        """
        return _resolve(
            "msttnExpression",
            *args,
            dtype=dtype,
            backend=backend,
            **kwargs,
        )

    @property
    @abstractmethod
    def mode(self):
        """The evaluation mode used .

        :type: pyttn.ttnpp.eval_mode
        """
        pass

    @property
    @abstractmethod
    def nsweeps(self) -> int:
        """The number of ALS sweeps to perform. (Default: 1)

        :type: int
        """
        pass

    @property
    @abstractmethod
    def tol(self) -> float:
        """The singular value truncation tolerance used

        :type: float
        """
        pass

    @property
    @abstractmethod
    def nbond(self) -> int:
        """The maximum bond dimension used .

        :type: int
        """
        pass

    @property
    @abstractmethod
    def als_guess(self) -> eval_mode:
        """The evaluation mode to use for the ALS warm start.

        :type: pyttn.ttnpp.eval_mode
        """
        pass


    @property
    @abstractmethod
    def full_contraction(self) -> bool:
        """Whether or not to evaluate the expression in a single pass

        :type: bool
        """
        pass

    @property
    @abstractmethod
    def nthreads(self) -> int:
        """Number of threads to use when evaluating the expression using a binary tree approach (Default: 1, fully serial)

        :type: int
        """
        pass

    @abstractmethod
    def evaluate(self, r=None):
        """Evaluates this expression,

        :param r: The ms_ttn to evaluate into. (Default: None)
        :type r: msttn, optional
        :return: If r is None, The evaluated ms_ttn.
        :rtype: msttn, optional
        """
        pass

    @abstractmethod
    def __iadd__(self, other):
        """Adds a term to the expressoin

        :param other: The term to add.
        :return: self
        :rtype: msttnExpression
        """
        pass

    @abstractmethod
    def __isub__(self, other):
        """Subtract a term from the expression

        :param other: The term to subtract.
        :return: self
        :rtype: msttnExpression
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this expression uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ms_ttn_scal_op(metaclass=ABCMeta):
    """A single scaled-ms_ttn term (``coeff * A``) """

    def __new__(cls, A, coeff=1.0, dtype=np.complex128, backend: str = "blas") -> "ms_ttn_scal_op":
        """Factory function for constructing a ms_ttn_scal_op term.

        :param A: The ms_ttn this term scales.
        :type A: msttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :return: The scaled-ms_ttn term.
        :rtype: ms_ttn_scal_op
        """
        return _resolve(
            "ms_ttn_scal_op",
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ms_sop_ttn_contraction_term(metaclass=ABCMeta):
    """A single ``coeff * multiset_sop_operator @ A`` contraction term"""

    def __new__(cls, op, A, coeff=1.0, dtype=np.complex128, backend: str = "blas") -> "ms_sop_ttn_contraction_term":
        """Factory function for constructing a ms_sop_ttn_contraction_term.

        :param op: The multiset operator to apply.
        :type op: multiset_sop_operator
        :param A: The ms_ttn the operator is applied to.
        :type A: msttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :return: The operator-contraction term.
        :rtype: ms_sop_ttn_contraction_term
        """
        return _resolve(
            "ms_sop_ttn_contraction_term",
            op,
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


register(msttnExpression, _CLASSES["msttnExpression"])
register(ms_ttn_scal_op, _CLASSES["ms_ttn_scal_op"])
register(ms_sop_ttn_contraction_term, _CLASSES["ms_sop_ttn_contraction_term"])
