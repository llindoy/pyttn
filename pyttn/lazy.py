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

import functools

from pyttn.ttnpp import _lazy_enter, _lazy_leave, ttnExpression_complex

try:
    from pyttn.ttnpp import ttnExpression_real

    _real_import = True
except ImportError:
    _real_import = False

try:
    from pyttn.ttnpp.cuda import ttnExpression_complex as ttnExpression_complex_cuda

    _cuda_import = True
    if _real_import:
        from pyttn.ttnpp.cuda import ttnExpression_real as ttnExpression_real_cuda
except ImportError:
    _cuda_import = False

from pyttn.ttnpp import msttnExpression_complex

try:
    from pyttn.ttnpp import msttnExpression_real
except ImportError:
    pass

if _cuda_import:
    from pyttn.ttnpp.cuda import msttnExpression_complex as msttnExpression_complex_cuda

    if _real_import:
        from pyttn.ttnpp.cuda import msttnExpression_real as msttnExpression_real_cuda

__all__ = ["lazy"]

# ---------------------------------------------------------------------------------------------
# pyttn.lazy: eager-by-default operator algebra for ttn/ms_ttn (`+`, `-`, `*`, `@`), with this
# decorator/context-manager as the explicit opt-in for lazy ttnExpression/msttnExpression
# composition.
#
# Python has no equivalent of C++'s operator= (which C++ uses as its own natural "materialise
# now" point for expression-template-style laziness) - `A = expr` in Python only rebinds a name,
# it can never dispatch to a method. Mirroring C++'s "operators are always lazy" design would
# therefore leave `C = A + B` silently holding an unevaluated object, which is a real footgun for
# anyone coming from numpy/torch-style semantics. So in Python, `+`/`-`/`*`/`@` are eager by
# default (immediately evaluate and return a concrete ttn/ms_ttn), with pyttn.lazy as the
# explicit, opt-in mechanism for composing several terms before choosing eval_mode/nbond/etc -
# usable either as a decorator (auto-evaluates the decorated function's own returned expression
# using this object's own settings, so the function's own contract - "returns a concrete
# ttn/ms_ttn" - is unaffected) or as a context manager (toggles operators to lazy for a block;
# there's no single return value to auto-materialise there, so the caller still calls
# .evaluate() explicitly on whichever expression they care about). Mirrors torch.no_grad()'s own
# dual usage.
#
# The eager/lazy operators themselves (`__add__`/`__radd__`/`__sub__`/`__rsub__`/`__mul__`/
# `__rmul__`/`__matmul__`/`__rmatmul__`) are bound directly in the pybind11 layer (ttn.tpp/
# ms_ttn.tpp), branching on `pyttn.ttnpp._lazy_active()` - a thread_local depth counter exposed
# via `_lazy_enter`/`_lazy_leave` (see python/lazy_context.hpp). This class's only job is to
# toggle that counter for its scope; unlike the previous implementation (a Python-side
# contextvars.ContextVar with the operators themselves monkey-patched on after module load), the
# eager/lazy *decision* is no longer made here at all. One real, narrow behavioural difference
# from before: a thread_local does not follow asyncio task/coroutine boundaries within a single
# OS thread the way contextvars.ContextVar did.
# ---------------------------------------------------------------------------------------------

try:
    from pyttn.ttnpp import op_application_complex
except ImportError:  # pragma: no cover - the binding is always present in a full build
    op_application_complex = None
try:
    from pyttn.ttnpp import op_application_real
except ImportError:
    op_application_real = None
try:
    from pyttn.ttnpp.cuda import op_application_complex as op_application_complex_cuda
except ImportError:
    op_application_complex_cuda = None
try:
    from pyttn.ttnpp.cuda import op_application_real as op_application_real_cuda
except ImportError:
    op_application_real_cuda = None

#: The deferred gate-layer types.  These accumulate a *product* of operators (op @ psi and
#: further op @ ... onto it), where a ttnExpression accumulates a *sum* of terms.  Both are
#: driven by the same settings and both are finished off by evaluate(), so `lazy` treats them
#: alike.
_op_application_types = tuple(
    t
    for t in (
        op_application_complex,
        op_application_real,
        op_application_complex_cuda,
        op_application_real_cuda,
    )
    if t is not None
)

_ttn_expression_types = tuple(
    t
    for t in (
        ttnExpression_complex,
        ttnExpression_real if _real_import else None,
        ttnExpression_complex_cuda if _cuda_import else None,
        (ttnExpression_real_cuda if (_cuda_import and _real_import) else None),
        msttnExpression_complex,
        msttnExpression_real if _real_import else None,
        msttnExpression_complex_cuda if _cuda_import else None,
        (msttnExpression_real_cuda if (_cuda_import and _real_import) else None),
    )
    if t is not None
)


class lazy:
    """Context manager / decorator enabling lazy expression composition for ``+``, ``-``,
    ``*`` and ``@`` on :class:`~pyttn.ttn` and :class:`~pyttn.msttn` objects.

    By default, these operators are eager: they immediately evaluate and return a concrete
    :class:`~pyttn.ttn`/:class:`~pyttn.msttn`, matching ordinary Python/numpy semantics. Inside
    a ``pyttn.lazy(...)`` scope, they instead compose a lazy
    :class:`~pyttn.ttnpp.ttnExpression_complex`/:class:`~pyttn.ttnpp.msttnExpression_complex` (or
    the matching real/cuda variant), letting several terms be combined before choosing how to
    evaluate them.

    Used as a decorator, the settings given here are applied to the decorated function's own
    returned :class:`~pyttn.ttnpp.ttnExpression_complex`/:class:`~pyttn.ttnpp.msttnExpression_complex`
    (if it returns one) and that expression is evaluated automatically - the decorated function's
    own contract (it returns a concrete :class:`~pyttn.ttn`/:class:`~pyttn.msttn`) is unaffected.
    Used as a context manager, only the eager/lazy operator behaviour is toggled for the block;
    there is no single return value to evaluate automatically, so call ``.evaluate()`` explicitly
    on whichever expression matters.

    :param mode: The evaluation mode to apply to the decorated function's own returned
        expression (ignored for the context-manager form, and left at the expression's own
        default if not given). (Default: None)
    :type mode: pyttn.ttnpp.eval_mode, optional
    :param nbond: The maximum bond dimension to apply. (Default: None)
    :type nbond: int, optional
    :param tol: The singular value truncation tolerance to apply. (Default: None)
    :type tol: float, optional
    :param nsweeps: The number of ALS sweeps to apply (only meaningful when mode is
        eval_mode.als). (Default: None)
    :type nsweeps: int, optional
    :param als_guess: The ALS guess mode to use. (Default: None)
    :type als_guess: pyttn.ttnpp.eval_mode, optional

    :Example:

    >>> @pyttn.lazy(mode=pyttn.ttnpp.eval_mode.cbc, nbond=16)
    ... def compute(H, psi, phi, c):
    ...     return H @ psi + c * phi
    >>> C = compute(H, psi, phi, 0.5)  # C is a concrete ttn

    >>> with pyttn.lazy():
    ...     e = H @ psi + c * phi  # e is a ttnExpression
    ...     e.mode = pyttn.ttnpp.eval_mode.zipup
    ...     e.nbond = 16
    ...     C = e.evaluate()
    """

    def __init__(
        self,
        mode=None,
        nbond=None,
        tol=None,
        nsweeps=None,
        als_guess=None,
        full_contraction=None,
        nthreads=None,
    ):
        self._settings = {
            "mode": mode,
            "nbond": nbond,
            "tol": tol,
            "nsweeps": nsweeps,
            "als_guess": als_guess,
            "full_contraction": full_contraction,
            "nthreads": nthreads,
        }

    def __enter__(self):
        _lazy_enter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _lazy_leave()
        return False

    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                result = func(*args, **kwargs)
            # A deferred gate layer carries the same settings and the same evaluate(), so it
            # is finished off exactly like an expression.
            if isinstance(result, _ttn_expression_types + _op_application_types):
                for name, value in self._settings.items():
                    if value is None:
                        continue
                    if not hasattr(result, name):
                        raise RuntimeError(
                            f"pyttn.lazy was given '{name}', which {type(result).__name__} does not support."
                        )
                    setattr(result, name, value)
                return result.evaluate()
            return result

        return wrapper
