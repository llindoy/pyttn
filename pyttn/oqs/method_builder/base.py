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

import abc
from enum import Enum
from typing import ClassVar, Dict, Type, Union

from ...simulation.build_result import BuildResult
from ..baths.bath import BathSpec
from ..baths.bosonic_bath import BosonicBath
from ..baths.fermionic_bath import FermionicBath
from ..model import OQSModel

__all__ = ["BuildResult", "Method", "MethodBuilder"]


class Method(Enum):
    """Identifies the OQS simulation method to build a generator for."""

    UNITARY = "unitary"
    TEDOPA = "tedopa"
    HEOM = "heom"
    PSEUDOMODE = "pseudomode"
    LIOUVILLE_UNITARY = "liouville_unitary"


def _normalise_method(method: Union[str, Method]) -> Method:
    """Coerce a str or Method into a Method."""
    if isinstance(method, Method):
        return method
    return Method(str(method))


def _resolve_params(spec: BathSpec, method: Method) -> dict:
    """Look up per-method bath params, falling back to the flat params dict."""
    if method.value in spec.params:
        return spec.params[method.value]
    return spec.params


def _is_fermionic(bath) -> bool:
    """Return whether a bath object is fermionic (True) or bosonic (False)."""
    if isinstance(bath, FermionicBath):
        return True
    if isinstance(bath, BosonicBath):
        return False
    raise TypeError(f"Cannot determine whether bath object {bath!r} is bosonic or fermionic.")


def _system_is_fermionic(system_info) -> bool:
    """Return whether any primitive mode of the system is fermionic.

    The system has to be tested separately from the baths: a fermionic system coupled to
    a bosonic bath - or to no bath at all - still needs the Jordan-Wigner transformation,
    and deciding that from the baths alone silently leaves such a generator untransformed.
    """
    for label in system_info.composite_labels():
        for primitive in system_info.primitive_labels(label):
            if system_info[label][primitive].fermionic():
                return True
    return False


def _model_is_fermionic(model) -> bool:
    """Return whether a model has fermionic content, in either its system or any of its baths."""
    return _system_is_fermionic(model.system_info) or any(_is_fermionic(spec.bath) for spec in model.baths)


class MethodBuilder(metaclass=abc.ABCMeta):
    """Abstract base class for OQS simulation method builders.

    Concrete subclasses each handle one or more :class:`Method` values, declared via the
    ``handled_methods`` class attribute. ``MethodBuilder(model, method)`` dispatches to the
    registered concrete class directly. ``multiset=True`` dispatches to that method's
    multiset-building sibling instead (see ``is_multiset``).
    """

    handled_methods: ClassVar[tuple] = ()
    is_multiset: ClassVar[bool] = False
    _registry: ClassVar[Dict[tuple, Type["MethodBuilder"]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for m in cls.handled_methods:
            MethodBuilder._registry[(m, cls.is_multiset)] = cls

    def __new__(cls, model: OQSModel, method: Union[str, Method, None] = None, multiset: bool = False, **kwargs):
        if cls is MethodBuilder and method is not None:
            concrete = MethodBuilder._registry[(_normalise_method(method), multiset)]
            return concrete.__new__(concrete, model, method=method, **kwargs)
        return super().__new__(cls)

    def __init__(self, model: OQSModel, method: Union[str, Method, None] = None, multiset: bool = False):
        """:param model: The open quantum system model to build simulations for
        :param method: Unused on a bare MethodBuilder - already resolved by __new__
        :param multiset: Unused here too - already resolved by __new__
        """
        self.model = model

    @abc.abstractmethod
    def build(self, **kwargs) -> BuildResult:
        raise NotImplementedError("A bare MethodBuilder has no concrete builder to dispatch to; construct with a method, e.g. MethodBuilder(model, 'heom').build(...), or instantiate the concrete builder directly, e.g. HEOMMethodBuilder(model).build(...).")
