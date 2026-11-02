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

"""Method objects, which name a simulation method and hold its numerical options."""

import dataclasses
from dataclasses import dataclass, field
from typing import ClassVar, Dict, Optional, Tuple, Union

Chi = Union[int, Tuple[Optional[int], Optional[int]], None]


@dataclass(frozen=True)
class DiscreteOptions:
    """How a bath is represented by discrete modes, for Unitary, TEDOPA and LiouvilleUnitary.

    :param decomposition: The discretisation engine, or a (filled, empty) pair for a split fermionic bath
    :param truncation: The truncation of each mode's local Hilbert space
    :param geom: The bath geometry, "star" or "chain", defaulting to "chain" for TEDOPA
    :param degree: The degree of the bath's subtree
    :param lhd: The maximum local Hilbert space dimension of a bath leaf
    :param chi: The bath subtree's bond dimension, as one value or a (min, max) pair
    :param channels: "filled_empty" to split a fermionic bath into occupied and empty channels
    :param Ef: The Fermi energy of a split fermionic bath
    :param attachment: How the two channels of a split bath attach to the tree
    :param ordering: How the two channels of a split bath are ordered
    """

    decomposition: object = None
    truncation: object = None
    geom: Optional[str] = None
    degree: Optional[int] = None
    lhd: Optional[int] = None
    chi: Chi = None
    channels: Optional[str] = None
    Ef: float = 0.0
    attachment: str = "branch"
    ordering: str = "filled_first"


@dataclass(frozen=True)
class ExpFitOptions:
    """How a bath is represented by an exponential fit of its correlation function, for HEOM and Pseudomode.

    :param decomposition: The fitting engine, or a (filled, empty) pair for a fermionic bath
    :param truncation: The truncation of each mode's local Hilbert space
    :param degree: The degree of the bath's subtree
    :param lhd: The maximum local Hilbert space dimension of a bath leaf
    :param chi: The bath subtree's bond dimension, as one value or a (min, max) pair
    :param channels: Accepted for fermionic baths, which are always split into occupied and empty channels
    :param Ef: The Fermi energy of a fermionic bath
    :param attachment: How the two channels of a fermionic bath attach to the tree
    :param ordering: How the two channels of a fermionic bath are ordered
    :param combine_real: Whether an exactly real exponent uses one bath site rather than two (HEOM only)
    :param combine_real_tol: The tolerance for treating an exponent as real
    :param ado_scaling: The ADO rescaling strategy (HEOM only), see pyttn.oqs.heom.ado_scaling
    :param ado_scaling_power: The exponent of the ADO rescaling
    :param ado_scaling_threshold: The ratio below which a mode is not rescaled
    :param ado_scaling_maximum: The largest ADO rescaling factor
    :param preflight: Whether to run the warning-only stability check of a bosonic HEOM bath, see pyttn.oqs.heom.ado_scaling
    """

    decomposition: object = None
    truncation: object = None
    degree: Optional[int] = None
    lhd: Optional[int] = None
    chi: Chi = None
    channels: Optional[str] = None
    Ef: float = 0.0
    attachment: str = "branch"
    ordering: str = "filled_first"
    combine_real: bool = False
    combine_real_tol: float = 1e-12
    ado_scaling: Optional[str] = None
    ado_scaling_power: Optional[float] = None
    ado_scaling_threshold: Optional[float] = None
    ado_scaling_maximum: Optional[float] = None
    preflight: bool = True

    def ado_kwargs(self) -> dict:
        """Return the ADO rescaling options that were set."""
        keys = ("ado_scaling", "ado_scaling_power", "ado_scaling_threshold", "ado_scaling_maximum")
        return {k: getattr(self, k) for k in keys if getattr(self, k) is not None}


@dataclass(frozen=True)
class InfluenceOptions:
    """How a bath enters TEMPO's influence functional.

    :param decomposition: An exponential fitting engine giving closed-form coefficients, quadrature of C(t) if omitted
    :param npoints: The quadrature nodes per coefficient when there is no decomposition
    """

    decomposition: object = None
    npoints: int = 400


@dataclass(frozen=True)
class OQSMethod:
    """Base class of the method objects.

    :param bath: The options of every bath without its own entry in baths
    :param baths: The options of individual baths, keyed by bath tag
    """

    bath: object = None
    baths: Dict[str, object] = field(default_factory=dict)

    name: ClassVar[str] = ""
    bath_type: ClassVar[type] = DiscreteOptions
    # the further keys of a model's nested params this method falls back to, after its own name
    params_keys: ClassVar[tuple] = ()

    def bath_options(self, spec):
        """Return one bath's options: its tag's entry, the method default, or the model's own params."""
        options = self.baths.get(spec.tag, self.bath)
        if options is None:
            options = next((spec.params[k] for k in (self.name,) + self.params_keys if k in spec.params), spec.params)
        if isinstance(options, dict):
            options = dict(options)
            if "chi0" in options or "chi" in options:
                options["chi"] = (options.pop("chi0", None), options.pop("chi", None))
            try:
                options = self.bath_type(**options)
            except TypeError as exc:
                raise TypeError(f"Bath '{spec.tag}' has an option {self.bath_type.__name__} does not take: {exc}") from None
        if not isinstance(options, self.bath_type):
            raise TypeError(f"Bath '{spec.tag}' needs {self.bath_type.__name__} options for {type(self).__name__}, got {type(options).__name__}.")
        return options

    def resolved(self, model):
        """Return a copy holding every bath's resolved options."""
        return dataclasses.replace(self, baths={spec.tag: self.bath_options(spec) for spec in model.baths})


@dataclass(frozen=True)
class _PhaseSpaceMethod(OQSMethod):
    """Base class of the methods that add bath modes to the tree.

    :param bath_placement: "attach" bath subtrees to the system tree, place baths "joint"ly with the system, or cluster every mode in "full"
    """

    bath_placement: str = "attach"


@dataclass(frozen=True)
class Unitary(_PhaseSpaceMethod):
    """Unitary dynamics of the system and a discretised bath."""

    name: ClassVar[str] = "unitary"


@dataclass(frozen=True)
class TEDOPA(Unitary):
    """Unitary dynamics with each bath mapped to a chain."""

    name: ClassVar[str] = "tedopa"


@dataclass(frozen=True)
class LiouvilleUnitary(_PhaseSpaceMethod):
    """Unitary dynamics of the system and a discretised bath, in Liouville space.

    :param representation: "paired" keeps each mode and its tilde on one leaf, "ttndo" mirrors the tree
    """

    representation: str = "paired"
    name: ClassVar[str] = "liouville_unitary"
    params_keys: ClassVar[tuple] = ("unitary",)


@dataclass(frozen=True)
class HEOM(_PhaseSpaceMethod):
    """The hierarchical equations of motion from an exponential fit of each bath."""

    name: ClassVar[str] = "heom"
    bath_type: ClassVar[type] = ExpFitOptions


@dataclass(frozen=True)
class Pseudomode(_PhaseSpaceMethod):
    """Damped pseudomodes from an exponential fit of each bath."""

    name: ClassVar[str] = "pseudomode"
    bath_type: ClassVar[type] = ExpFitOptions


@dataclass(frozen=True)
class TEMPO(OQSMethod):
    """The time-evolving matrix product operator method, propagating the system's own history.

    :param dt: The time step
    :param nmemory: The number of time steps each memory chain holds
    :param tol: The singular value tolerance of every truncation
    :param order: The order of the Trotter sequence of the Trotterised propagator
    :param propagator: How the system is propagated, "auto", "dense" or "trotter"
    :param diagonal_tol: How far a coupling operator may depart from diagonal before being rejected
    :param options: Further keyword arguments for the TreeTempo engine
    """

    dt: Optional[float] = None
    nmemory: Optional[int] = None
    tol: float = 1e-12
    order: int = 2
    propagator: str = "auto"
    diagonal_tol: float = 1e-12
    options: Dict[str, object] = field(default_factory=dict)
    name: ClassVar[str] = "tempo"
    bath_type: ClassVar[type] = InfluenceOptions


METHODS = {cls.name: cls for cls in (Unitary, TEDOPA, LiouvilleUnitary, HEOM, Pseudomode, TEMPO)}


def methods() -> Dict[str, type]:
    """Return the available method classes keyed by name."""
    return dict(METHODS)


def as_method(method) -> OQSMethod:
    """Return a method object for a method object, a method name or a Method enum value."""
    if isinstance(method, OQSMethod):
        return method
    name = getattr(method, "value", method)
    if name not in METHODS:
        raise ValueError(f"Unknown method {method!r}; available methods are {sorted(METHODS)}.")
    return METHODS[name]()
