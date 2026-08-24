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
# ---------------------------------------------------------------------------------------------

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

    def __init__(self, mode=None, nbond=None, tol=None, nsweeps=None, als_guess=None):
        self._settings = {
            "mode": mode,
            "nbond": nbond,
            "tol": tol,
            "nsweeps": nsweeps,
            "als_guess": als_guess,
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
            if isinstance(result, _ttn_expression_types):
                if self._settings["mode"] is not None:
                    result.mode = self._settings["mode"]
                if self._settings["nbond"] is not None:
                    result.nbond = self._settings["nbond"]
                if self._settings["tol"] is not None:
                    result.tol = self._settings["tol"]
                if self._settings["nsweeps"] is not None:
                    result.nsweeps = self._settings["nsweeps"]
                if self._settings["als_guess"] is not None:
                    result.als_guess = self._settings["als_guess"]
                return result.evaluate()
            return result

        return wrapper
