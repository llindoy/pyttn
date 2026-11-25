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
from typing import ClassVar, Dict, Type

from pyttn.simulation.build_result import BuildResult
from ..baths.bosonic_bath import BosonicBath
from ..baths.fermionic_bath import FermionicBath
from ..model import OQSModel
from .methods import METHODS, OQSMethod, as_method

__all__ = ["BuildResult", "Method", "MethodBuilder"]


class Method(Enum):
    """The names of the OQS simulation methods, accepted wherever a method object is."""

    UNITARY = "unitary"
    TEDOPA = "tedopa"
    HEOM = "heom"
    PSEUDOMODE = "pseudomode"
    LIOUVILLE_UNITARY = "liouville_unitary"
    TEMPO = "tempo"


def _is_fermionic(bath) -> bool:
    """Return whether a bath object is fermionic (True) or bosonic (False)."""
    if isinstance(bath, FermionicBath):
        return True
    if isinstance(bath, BosonicBath):
        return False
    raise TypeError(f"Cannot determine whether bath object {bath!r} is bosonic or fermionic.")


def _system_is_fermionic(system_info) -> bool:
    """Return whether any primitive mode of a system is fermionic."""
    return any(system_info[c][p].fermionic() for c in system_info.composite_labels() for p in system_info.primitive_labels(c))


def _model_is_fermionic(model) -> bool:
    """Return whether a model has fermionic content in its system or any of its baths."""
    return _system_is_fermionic(model.system_info) or any(_is_fermionic(spec.bath) for spec in model.baths)


class MethodBuilder(metaclass=abc.ABCMeta):
    """Build a simulation of an OQSModel; MethodBuilder(model, method) returns the builder for that method."""

    methods: ClassVar[tuple] = ()
    _registry: ClassVar[Dict[str, Type["MethodBuilder"]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for method in cls.methods:
            MethodBuilder._registry[method.name] = cls

    def __new__(cls, model: OQSModel, method=None):
        if cls is MethodBuilder:
            if method is None:
                raise TypeError(f"MethodBuilder needs a method, e.g. MethodBuilder(model, oqs.HEOM(...)); available methods are {sorted(METHODS)}.")
            cls = MethodBuilder._registry[as_method(method).name]
        return super().__new__(cls)

    def __init__(self, model: OQSModel, method=None):
        """Store the model and method to build.

        :param model: The open quantum system to build a simulation of
        :type model: OQSModel
        :param method: The method, as a method object or its name, this builder's first method if omitted
        :type method: OQSMethod or str or Method, optional
        """
        self.model = model
        self.method: OQSMethod = as_method(method if method is not None else self.methods[0]())
        if type(self.method) not in self.methods:
            raise ValueError(f"{type(self).__name__} does not build {type(self.method).__name__}; it builds {[m.__name__ for m in self.methods]}.")

    @abc.abstractmethod
    def build(self, chi=None, topology=None, multiset=False, initial_state=None, opdict=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", topology_options=None) -> BuildResult:
        """Build the simulation, with the same arguments as :meth:`pyttn.simulation.ModelBuilder.build`."""
