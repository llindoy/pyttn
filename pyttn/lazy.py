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
    """Decorator for lazy evaluation of TTN expression.

    :param mode: The evaluation mode to apply to the decorated function's own returned expression (Default: None)
    :type mode: pyttn.ttnpp.eval_mode, optional
    :param nbond: The maximum bond dimension to apply. (Default: None)
    :type nbond: int, optional
    :param tol: The singular value truncation tolerance to apply. (Default: None)
    :type tol: float, optional
    :param nsweeps: The number of ALS sweeps to apply. (Default: None)
    :type nsweeps: int, optional
    :param als_guess: The ALS guess mode to use. (Default: None)
    :type als_guess: pyttn.ttnpp.eval_mode, optional
    :param gpu_threshold: (for cuda backend + ALS) threshold for shifting tensors to GPU (Default: None)
    :type gpu_threshold: int, optional
    :param gpu_return_threshold: Threshold for placing result on host. (Default: None)
    :type gpu_return_threshold: int, optional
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
        gpu_threshold=None,
        gpu_return_threshold=None,
    ):
        self._settings = {
            "mode": mode,
            "nbond": nbond,
            "tol": tol,
            "nsweeps": nsweeps,
            "als_guess": als_guess,
            "full_contraction": full_contraction,
            "nthreads": nthreads,
            "gpu_threshold": gpu_threshold,
            "gpu_return_threshold": gpu_return_threshold,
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
