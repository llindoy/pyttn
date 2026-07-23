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
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Dict, List, Optional, Type, Union

from ...ttns.sop.labelled_SOP import lCSOP
from ...ttns.sop.labelled_sSOP import lSOP
from ...ttns.sop.system_information import SystemInfo
from ...ttns.ttns.topology_tree import TopoTree
from ..baths.bath import BathSpec
from ..baths.bosonic_bath import BosonicBath
from ..baths.fermionic_bath import FermionicBath
from ..model import OQSModel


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


@dataclass
class BuildResult:
    """Output of building an OQSModel for one method: generator + topology + supporting data.

    trace_state (Liouville methods only) gives Tr[op rho] via mel(op, A, trace_state);
    jordan_wigner_ordering/system_info are set only if the model has fermionic content.
    """

    generator: object
    system_modes: object
    topology: TopoTree
    capacity: TopoTree
    site_map: Dict[str, int]
    baths: Dict[str, object]
    trace_state: object = None
    jordan_wigner_ordering: Optional[List[str]] = None
    system_info: Optional[SystemInfo] = None

    def jordan_wigner(self, op: Union[lSOP, lCSOP]) -> Union[lSOP, lCSOP]:
        """Jordan-Wigner transform a labelled operator (lSOP/lCSOP) using this build's ordering."""
        if self.jordan_wigner_ordering is None:
            raise ValueError("This build has no Jordan-Wigner ordering to reuse (non-fermionic model?).")
        return op.jordan_wigner(self.jordan_wigner_ordering, self.system_info, tol=1e-15)


class MethodBuilder(metaclass=abc.ABCMeta):
    """Abstract base class for OQS simulation method builders.

    Concrete subclasses each handle one or more :class:`Method` values,
    declared via the ``handled_methods`` class attribute. ``MethodBuilder``
    itself also serves as the dispatching entry point: ``MethodBuilder(model,
    method)`` looks up the concrete class registered for ``method`` and
    returns an instance of it directly (equivalently, construct that concrete
    class yourself, e.g. ``HEOMMethodBuilder(model)``) - either way,
    ``method`` is resolved once, at construction, so ``.build(**kwargs)``
    never needs it again.
    """

    handled_methods: ClassVar[tuple] = ()
    _registry: ClassVar[Dict[Method, Type["MethodBuilder"]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for m in cls.handled_methods:
            MethodBuilder._registry[m] = cls

    def __new__(cls, model: OQSModel, method: Union[str, Method, None] = None, **kwargs):
        if cls is MethodBuilder and method is not None:
            concrete = MethodBuilder._registry[_normalise_method(method)]
            return concrete.__new__(concrete, model, method=method, **kwargs)
        return super().__new__(cls)

    def __init__(self, model: OQSModel, method: Union[str, Method, None] = None):
        """:param model: The open quantum system model to build simulations for
        :param method: Unused on a bare ``MethodBuilder`` (already resolved by ``__new__``
            for any registered method); present only for signature compatibility.
        """
        self.model = model

    @abc.abstractmethod
    def build(self, **kwargs) -> BuildResult:
        raise NotImplementedError("A bare MethodBuilder has no concrete builder to dispatch to; construct with a method, e.g. MethodBuilder(model, 'heom').build(...), or instantiate the concrete builder directly, e.g. HEOMMethodBuilder(model).build(...).")
