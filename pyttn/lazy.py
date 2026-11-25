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

from pyttn._bound_classes import bound_classes
from pyttn.ttnpp import _lazy_enter, _lazy_leave

__all__ = ["lazy"]

# the expression and op_application classes whose results lazy evaluates
_EVALUATED_TYPES = tuple(cls for name in ("ttnExpression", "msttnExpression", "op_application") for cls in bound_classes(name).values())


class lazy:
    """Decorator for lazy evaluation of TTN expression.

    :param mode: The evaluation mode to apply to the function's returned expression (Default: None)
    :type mode: pyttn.ttnpp.eval_mode, optional
    :param nbond: The maximum bond dimension to apply. (Default: None)
    :type nbond: int, optional
    :param tol: The singular value truncation tolerance to apply. (Default: None)
    :type tol: float, optional
    :param nsweeps: The number of ALS sweeps to apply. (Default: None)
    :type nsweeps: int, optional
    :param als_guess: The ALS guess mode to use. (Default: None)
    :type als_guess: pyttn.ttnpp.eval_mode, optional
    :param intermediate_bond_factor: The maximum bond dimension after the leaf-to-root pass of the cbc as a factor of nbond. (Default: None)
    :type intermediate_bond_factor: float, optional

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
        intermediate_bond_factor=None,
    ):
        self._settings = {
            "mode": mode,
            "nbond": nbond,
            "tol": tol,
            "nsweeps": nsweeps,
            "als_guess": als_guess,
            "full_contraction": full_contraction,
            "nthreads": nthreads,
            "intermediate_bond_factor": intermediate_bond_factor,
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
            if isinstance(result, _EVALUATED_TYPES):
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
