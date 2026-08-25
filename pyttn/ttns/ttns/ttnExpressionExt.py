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

import numpy as np

from pyttn.ttnpp import (
    eval_mode,
    ms_sop_ttn_contraction_term_complex,
    ms_ttn_scal_op_complex,
    msttnExpression_complex,
    sop_ttn_contraction_complex,
    ttn_scal_op_complex,
    ttnExpression_complex,
)

try:
    from pyttn.ttnpp import (
        ms_sop_ttn_contraction_term_real,
        ms_ttn_scal_op_real,
        msttnExpression_real,
        sop_ttn_contraction_real,
        ttn_scal_op_real,
        ttnExpression_real,
    )

    _real_ttn_import = True
except ImportError:
    _real_ttn_import = False

try:
    from pyttn.ttnpp.cuda import (
        ms_sop_ttn_contraction_term_complex as ms_sop_ttn_contraction_term_complex_cuda,
    )
    from pyttn.ttnpp.cuda import ms_ttn_scal_op_complex as ms_ttn_scal_op_complex_cuda
    from pyttn.ttnpp.cuda import msttnExpression_complex as msttnExpression_complex_cuda
    from pyttn.ttnpp.cuda import (
        sop_ttn_contraction_complex as sop_ttn_contraction_complex_cuda,
    )
    from pyttn.ttnpp.cuda import ttn_scal_op_complex as ttn_scal_op_complex_cuda
    from pyttn.ttnpp.cuda import ttnExpression_complex as ttnExpression_complex_cuda

    _cuda_import = True
    if _real_ttn_import:
        from pyttn.ttnpp.cuda import (
            ms_sop_ttn_contraction_term_real as ms_sop_ttn_contraction_term_real_cuda,
        )
        from pyttn.ttnpp.cuda import ms_ttn_scal_op_real as ms_ttn_scal_op_real_cuda
        from pyttn.ttnpp.cuda import msttnExpression_real as msttnExpression_real_cuda
        from pyttn.ttnpp.cuda import (
            sop_ttn_contraction_real as sop_ttn_contraction_real_cuda,
        )
        from pyttn.ttnpp.cuda import ttn_scal_op_real as ttn_scal_op_real_cuda
        from pyttn.ttnpp.cuda import ttnExpression_real as ttnExpression_real_cuda
except ImportError:
    _cuda_import = False


__all__ = [
    "eval_mode",
    "ttnExpression",
    "ttn_scal_op",
    "sop_ttn_contraction",
    "msttnExpression",
    "ms_ttn_scal_op",
    "ms_sop_ttn_contraction_term",
]

# ---------------------------------------------------------------------------------------------
# Pure-Python documentation/dispatch wrappers for ttnExpression_*/ttn_scal_op_*/
# sop_ttn_contraction_* (the ttnAlgebra lazy-evaluation types), following exactly the same
# pattern already used for ttn/msttn (see ttnExt.py): each class here is a `metaclass=ABCMeta`
# factory whose `__new__` dispatches to the real, per-dtype/backend pybind11 class and is never
# itself instantiated - it exists purely so Sphinx autodoc and IDE static analysis see real,
# fully-documented signatures instead of pybind11's own generic ones, and so isinstance()/type
# hints have a single stable name to refer to across dtype/backend. eval_mode is a plain,
# non-backend-templated enum (registered once) and is simply re-exported as-is.
# ---------------------------------------------------------------------------------------------


def _dispatch(cls_complex, cls_real, *args, dtype=np.complex128, **kwargs):
    if dtype == np.complex128 or dtype is complex or cls_real is None:
        return cls_complex(*args, **kwargs)
    elif dtype == np.float64 or dtype is float:
        return cls_real(*args, **kwargs)
    else:
        raise RuntimeError("Invalid dtype")


def _resolve(cls_complex, cls_real, cls_complex_cuda, cls_real_cuda, *args, dtype=np.complex128, backend="blas", **kwargs):
    if backend == "blas":
        return _dispatch(cls_complex, cls_real if _real_ttn_import else None, *args, dtype=dtype, **kwargs)
    elif _cuda_import and backend == "cuda":
        return _dispatch(cls_complex_cuda, cls_real_cuda if _real_ttn_import else None, *args, dtype=dtype, **kwargs)
    else:
        raise RuntimeError("Invalid backend type")


class ttnExpression(metaclass=ABCMeta):
    """A lazy, deferred sum of scaled ttn/operator-applied-to-ttn terms.

    Built up via ``+=``/``-=`` (accepting a :class:`ttn_scal_op`, a :class:`sop_ttn_contraction`,
    a plain :class:`~pyttn.ttn`, or another :class:`ttnExpression`), or via the ordinary ``+``/
    ``-``/``*``/``@`` operators on a :class:`~pyttn.ttn` object (see :class:`pyttn.lazy` for how
    those operators pick between eager and lazy evaluation in Python). Nothing is actually
    computed until :meth:`evaluate` is called.

    :Example:

    >>> expr = pyttn.ttnpp.ttnExpression_complex()
    >>> expr += pyttn.ttnpp.sop_ttn_contraction_complex(op, A)
    >>> expr += pyttn.ttnpp.ttn_scal_op_complex(B, 0.5)
    >>> expr.mode = pyttn.ttnpp.eval_mode.zipup
    >>> expr.nbond = 16
    >>> C = expr.evaluate()
    """

    def __new__(cls, *args, dtype=np.complex128, backend: str = "blas", **kwargs) -> "ttnExpression":
        """Factory function for constructing a ttnExpression object.

        :param `*args`: Variable length list of arguments - either none (an empty expression) or
            a single :class:`ttnExpression` to copy-construct from.
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param `**kwargs`: Additional keyword arguments forwarded to the underlying constructor.
        :return: The (initially empty, unless copy-constructed) lazy expression.
        :rtype: ttnExpression
        """
        return _resolve(
            ttnExpression_complex,
            ttnExpression_real if _real_ttn_import else None,
            ttnExpression_complex_cuda if _cuda_import else None,
            (ttnExpression_real_cuda if (_cuda_import and _real_ttn_import) else None),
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
        """The number of ALS sweeps to perform when :attr:`mode` is ``eval_mode.als``.
        (Default: 1)

        :type: int
        """
        pass

    @property
    @abstractmethod
    def tol(self) -> float:
        """The singular value truncation tolerance used when :attr:`mode` is ``eval_mode.zipup``
        (and, if :attr:`als_guess` is True, for the ALS warm start).

        :type: float
        """
        pass

    @property
    @abstractmethod
    def nbond(self) -> int:
        """The maximum bond dimension used when :attr:`mode` is ``eval_mode.zipup`` (and, if
        :attr:`als_guess` is True, for the ALS warm start).

        :type: int
        """
        pass

    @property
    @abstractmethod
    def als_guess(self) -> eval_mode:
        """When :attr:`mode` is ``eval_mode.als``: the evaluation mode to use for the ALS warm start.

        :type: pyttn.ttnpp.eval_mode
        """        
        pass

    @property
    @abstractmethod
    def full_contraction(self) -> bool:
        """When :attr:`mode` is ``eval_mode.zipup`` or ``eval_mode.cbc``: if False (default), more
        than 2 simultaneous terms are combined via pairwise (binary-tree) reduction instead of one
        node-level merge across every term at once - this keeps every intermediate tensor bounded
        by :attr:`nbond` regardless of how many terms there are, instead of scaling combinatorially
        with term count. If True, reproduces the original "combine every term at once" behaviour
        unconditionally.

        :type: bool
        """
        pass

    @property
    @abstractmethod
    def nthreads(self) -> int:
        """Degree of parallelism for the independent per-pair evaluations within one level of
        pairwise reduction (irrelevant when :attr:`full_contraction` is True, or when there are 2
        or fewer terms). (Default: 1, fully serial)

        :type: int
        """
        pass

    @abstractmethod
    def evaluate(self, r=None):
        """Evaluates this expression, using the mode/nsweeps/tol/nbond/als_guess
        settings currently held on this object.

        :param r: The ttn (or ms_ttn slice) to evaluate into. If omitted, a new ttn is
            constructed and returned instead.
        :type r: ttn, optional
        :return: The evaluated ttn - only returned when ``r`` is omitted (otherwise ``r`` itself
            is mutated in place).
        :rtype: ttn, optional
        """
        pass

    @abstractmethod
    def __iadd__(self, other):
        """Adds a term (:class:`ttn_scal_op`, :class:`sop_ttn_contraction`, a plain
        :class:`~pyttn.ttn`, or another :class:`ttnExpression`) into this expression in place.

        :param other: The term to add.
        :return: self
        :rtype: ttnExpression
        """
        pass

    @abstractmethod
    def __isub__(self, other):
        """As :meth:`__iadd__`, but subtracting (negating) the given term.

        :param other: The term to subtract.
        :return: self
        :rtype: ttnExpression
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the computational backend this expression uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ttn_scal_op(metaclass=ABCMeta):
    """A single scaled-ttn term (``coeff * A``) usable as a term in a :class:`ttnExpression`."""

    def __new__(cls, A, coeff=1.0, dtype=np.complex128, backend: str = "blas") -> "ttn_scal_op":
        """Factory function for constructing a ttn_scal_op term.

        :param A: The ttn this term scales.
        :type A: ttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :return: The scaled-ttn term.
        :rtype: ttn_scal_op
        """
        return _resolve(
            ttn_scal_op_complex,
            ttn_scal_op_real if _real_ttn_import else None,
            ttn_scal_op_complex_cuda if _cuda_import else None,
            (ttn_scal_op_real_cuda if (_cuda_import and _real_ttn_import) else None),
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the computational backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class sop_ttn_contraction(metaclass=ABCMeta):
    """A single ``coeff * op @ A`` contraction term usable as a term in a :class:`ttnExpression`."""

    def __new__(cls, op, A, coeff=1.0, dtype=np.complex128, backend: str = "blas") -> "sop_ttn_contraction":
        """Factory function for constructing a sop_ttn_contraction term.

        :param op: The operator to apply.
        :type op: sop_operator
        :param A: The ttn the operator is applied to.
        :type A: ttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :return: The operator-contraction term.
        :rtype: sop_ttn_contraction
        """
        return _resolve(
            sop_ttn_contraction_complex,
            sop_ttn_contraction_real if _real_ttn_import else None,
            sop_ttn_contraction_complex_cuda if _cuda_import else None,
            (sop_ttn_contraction_real_cuda if (_cuda_import and _real_ttn_import) else None),
            op,
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the computational backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


ttnExpression.register(ttnExpression_complex)
ttn_scal_op.register(ttn_scal_op_complex)
sop_ttn_contraction.register(sop_ttn_contraction_complex)
if _real_ttn_import:
    ttnExpression.register(ttnExpression_real)
    ttn_scal_op.register(ttn_scal_op_real)
    sop_ttn_contraction.register(sop_ttn_contraction_real)
if _cuda_import:
    ttnExpression.register(ttnExpression_complex_cuda)
    ttn_scal_op.register(ttn_scal_op_complex_cuda)
    sop_ttn_contraction.register(sop_ttn_contraction_complex_cuda)
    if _real_ttn_import:
        ttnExpression.register(ttnExpression_real_cuda)
        ttn_scal_op.register(ttn_scal_op_real_cuda)
        sop_ttn_contraction.register(sop_ttn_contraction_real_cuda)


class msttnExpression(metaclass=ABCMeta):
    """A lazy, deferred sum of scaled ms_ttn/operator-applied-to-ms_ttn terms - the whole-ms_ttn
    analogue of :class:`ttnExpression`.

    Built up via ``+=``/``-=`` (accepting a :class:`ms_ttn_scal_op`, a
    :class:`ms_sop_ttn_contraction_term`, a plain :class:`~pyttn.msttn`, or another
    :class:`msttnExpression`), or via the ordinary ``+``/``-``/``*``/``@`` operators on a
    :class:`~pyttn.msttn` object (see :class:`pyttn.lazy`). Genuine cross-set (row != col)
    operator coupling from any :class:`ms_sop_ttn_contraction_term` is fully supported - each
    output row/set is evaluated independently, but a row's own terms may reference any input
    set(s).

    Like :class:`ttnExpression`, :meth:`evaluate` can be called with no argument: the output
    ms_ttn's nset/topology is inferred from this expression's own first term (every term already
    carries a reference to a concrete ms_ttn), mirroring plain ``ttnExpression``'s own no-arg
    convenience exactly.

    :Example:

    >>> expr = pyttn.ttnpp.msttnExpression_complex()
    >>> expr += pyttn.ttnpp.ms_sop_ttn_contraction_term_complex(msop, A)
    >>> expr += pyttn.ttnpp.ms_ttn_scal_op_complex(B, 0.5)
    >>> expr.mode = pyttn.ttnpp.eval_mode.zipup
    >>> expr.nbond = 16
    >>> C = expr.evaluate()
    """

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
            msttnExpression_complex,
            msttnExpression_real if _real_ttn_import else None,
            msttnExpression_complex_cuda if _cuda_import else None,
            (msttnExpression_real_cuda if (_cuda_import and _real_ttn_import) else None),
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
        """The number of ALS sweeps to perform (per row) when :attr:`mode` is ``eval_mode.als``.
        (Default: 1)

        :type: int
        """
        pass

    @property
    @abstractmethod
    def tol(self) -> float:
        """The singular value truncation tolerance used when :attr:`mode` is ``eval_mode.zipup``
        or ``eval_mode.cbc`` (and, if :attr:`als_guess` is not eval_mode::none, for the ALS warm
        start).

        :type: float
        """
        pass

    @property
    @abstractmethod
    def nbond(self) -> int:
        """The maximum bond dimension used when :attr:`mode` is ``eval_mode.zipup`` or
        ``eval_mode.cbc`` (and, if :attr:`als_guess` is not eval_mode::none, for the ALS warm start).

        :type: int
        """
        pass

    @property
    @abstractmethod
    def als_guess(self) -> eval_mode:
        """When :attr:`mode` is ``eval_mode.als``: the evaluation mode to use for the ALS warm start.

        :type: pyttn.ttnpp.eval_mode
        """
        pass


    @property
    @abstractmethod
    def full_contraction(self) -> bool:
        """When :attr:`mode` is ``eval_mode.zipup`` or ``eval_mode.cbc``: if False (default), a
        row with more than 2 simultaneous terms is combined via pairwise (binary-tree) reduction
        instead of one node-level merge across every term at once - this keeps every intermediate
        tensor bounded by :attr:`nbond` regardless of how many terms couple into that row, instead
        of scaling combinatorially with term count. If True, reproduces the original "combine
        every term at once" behaviour unconditionally.

        :type: bool
        """
        pass

    @property
    @abstractmethod
    def nthreads(self) -> int:
        """Degree of parallelism for the independent per-pair evaluations within one level of
        pairwise reduction (irrelevant when :attr:`full_contraction` is True, or when a row has 2
        or fewer simultaneous terms). (Default: 1, fully serial)

        :type: int
        """
        pass

    @abstractmethod
    def evaluate(self, r=None):
        """Evaluates this expression, using the mode/nsweeps/tol/nbond/als_guess
        settings currently held on this object.

        :param r: The ms_ttn to evaluate into. If omitted, a new ms_ttn is constructed (matching
            the nset/topology of this expression's own first term, mirroring
            :meth:`ttnExpression.evaluate`'s own no-arg convenience) and returned instead. If
            given but its own nset/topology don't already match, it is reconstructed the same
            way - except under ``eval_mode.als`` with :attr:`als_guess` eval_mode::node, where
            ``r`` is treated as the caller's own trial and a mismatch raises rather than
            reconstructing it. (Default: None)
        :type r: msttn, optional
        :return: The evaluated ms_ttn - only returned when ``r`` is omitted (otherwise ``r``
            itself is mutated in place).
        :rtype: msttn, optional
        """
        pass

    @abstractmethod
    def __iadd__(self, other):
        """Adds a term (:class:`ms_ttn_scal_op`, :class:`ms_sop_ttn_contraction_term`, a plain
        :class:`~pyttn.msttn`, or another :class:`msttnExpression`) into this expression in
        place.

        :param other: The term to add.
        :return: self
        :rtype: msttnExpression
        """
        pass

    @abstractmethod
    def __isub__(self, other):
        """As :meth:`__iadd__`, but subtracting (negating) the given term.

        :param other: The term to subtract.
        :return: self
        :rtype: msttnExpression
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the computational backend this expression uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ms_ttn_scal_op(metaclass=ABCMeta):
    """A single scaled-ms_ttn term (``coeff * A``) usable as a term in a
    :class:`msttnExpression` - the whole-ms_ttn analogue of :class:`ttn_scal_op`."""

    def __new__(cls, A, coeff=1.0, dtype=np.complex128, backend: str = "blas") -> "ms_ttn_scal_op":
        """Factory function for constructing a ms_ttn_scal_op term.

        :param A: The ms_ttn this term scales.
        :type A: msttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :return: The scaled-ms_ttn term.
        :rtype: ms_ttn_scal_op
        """
        return _resolve(
            ms_ttn_scal_op_complex,
            ms_ttn_scal_op_real if _real_ttn_import else None,
            ms_ttn_scal_op_complex_cuda if _cuda_import else None,
            (ms_ttn_scal_op_real_cuda if (_cuda_import and _real_ttn_import) else None),
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the computational backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


class ms_sop_ttn_contraction_term(metaclass=ABCMeta):
    """A single ``coeff * multiset_sop_operator @ A`` contraction term, with genuine cross-set
    (row != col) operator coupling, usable as a term in a :class:`msttnExpression` - the
    whole-ms_ttn analogue of :class:`sop_ttn_contraction`. A separate class from (but
    structurally mirroring) the standalone :class:`~pyttn.ttnpp.ms_sop_ttn_contraction_complex`,
    which remains available unchanged for evaluating a single such term directly."""

    def __new__(cls, op, A, coeff=1.0, dtype=np.complex128, backend: str = "blas") -> "ms_sop_ttn_contraction_term":
        """Factory function for constructing a ms_sop_ttn_contraction_term.

        :param op: The multiset operator to apply.
        :type op: multiset_sop_operator
        :param A: The ms_ttn the operator is applied to.
        :type A: msttn
        :param coeff: The scalar coefficient. (Default: 1.0)
        :param dtype: The dtype to use.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use.  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :return: The operator-contraction term.
        :rtype: ms_sop_ttn_contraction_term
        """
        return _resolve(
            ms_sop_ttn_contraction_term_complex,
            ms_sop_ttn_contraction_term_real if _real_ttn_import else None,
            ms_sop_ttn_contraction_term_complex_cuda if _cuda_import else None,
            (ms_sop_ttn_contraction_term_real_cuda if (_cuda_import and _real_ttn_import) else None),
            op,
            A,
            coeff,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def backend(self) -> str:
        """Returns the computational backend this term uses.

        :return: The backend label.
        :rtype: {"blas", "cuda"}
        """
        pass


msttnExpression.register(msttnExpression_complex)
ms_ttn_scal_op.register(ms_ttn_scal_op_complex)
ms_sop_ttn_contraction_term.register(ms_sop_ttn_contraction_term_complex)
if _real_ttn_import:
    msttnExpression.register(msttnExpression_real)
    ms_ttn_scal_op.register(ms_ttn_scal_op_real)
    ms_sop_ttn_contraction_term.register(ms_sop_ttn_contraction_term_real)
if _cuda_import:
    msttnExpression.register(msttnExpression_complex_cuda)
    ms_ttn_scal_op.register(ms_ttn_scal_op_complex_cuda)
    ms_sop_ttn_contraction_term.register(ms_sop_ttn_contraction_term_complex_cuda)
    if _real_ttn_import:
        msttnExpression.register(msttnExpression_real_cuda)
        ms_ttn_scal_op.register(ms_ttn_scal_op_real_cuda)
        ms_sop_ttn_contraction_term.register(ms_sop_ttn_contraction_term_real_cuda)
