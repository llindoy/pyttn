# This files is part of the pyTTN package.
# (C) Copyright 2025 NPL Management Limited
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
from pyttn.ttns.sop import lSOP, lCSOP

class Bath(metaclass=abc.ABCMeta):
    """An abstract base class for representing a bath object"""
    @abc.abstractmethod
    def __init__(self):
        pass

    @abc.abstractmethod
    def expfit(self, *args, **kwargs):
        pass

    @abc.abstractmethod
    def discretise(self, *args, **kwargs):
        pass

def _to_lCSOP(op, name="op"):
    if isinstance(op, lCSOP):
        return op
    if isinstance(op, lSOP):
        return op.to_lCSOP()
    raise TypeError(f"{name} must be an lSOP or lCSOP, got {type(op)!r}")

class BathCoupling:
    """A class for handling the manner in which the bath couples to the system.

    :param Sp: The raising-operator (or, if symmetric, sole) coupling operator
    :type Sp: lSOP or lCSOP
    :param Sm: The independent lowering-operator coupling, if asymmetric
    :type Sm: lSOP or lCSOP, optional
    """

    def __init__(self, Sp, Sm=None):
        self.Sp = _to_lCSOP(Sp, "Sp")
        self.Sm = _to_lCSOP(Sm, "Sm") if Sm is not None else None

    def is_symmetric(self) -> bool:
        return self.Sm is None

    def sites(self) -> set:
        return self.Sp.sites() | (self.Sm.sites() if self.Sm is not None else set())

    def __repr__(self) -> str:
        return f"BathCoupling(Sp={self.Sp!r}, Sm={self.Sm!r})"

class BathSpec:
    """Container describing a system-bath coupling.

    Associates a bath with the system operator(s) through which it couples to the system, together with any method-specific parameters required for numerical simulation.

    Supports both single-channel and multi-channel baths. For multi-channel baths, the ordering of ``coupling_ops`` should match the bath's channel ordering.

    :param bath: Bath object describing the environment (e.g. BosonicBath, FermionicBath)
    :type bath: Bath
    :param coupling_ops: System operator(s) describing the coupling to the bath. Can be a single object or a list of objects for correlated baths.
    :type coupling_ops: lCSOP, lSOP, BathCoupling, or list[lCSOP | lSOP | BathCoupling]
    :param tag: User-defined label identifying this bath
    :type tag: str
    :param params: Additional method-specific parameters used when constructing the numerical representation of the bath
    :type params: dict, optional
    """

    def __init__( self, bath, coupling_ops, tag: str, params=None):
        if not isinstance(coupling_ops, (list, tuple)):
            coupling_ops = [coupling_ops]
        self.channels = []
        for entry in coupling_ops:
            if isinstance(entry, BathCoupling):
                self.channels.append(entry)
            elif isinstance(entry, (lSOP, lCSOP)):
                self.channels.append(BathCoupling(entry))
            else:
                raise TypeError("coupling_ops entries must be lSOP, lCSOP, or BathCoupling")

        self.bath = bath
        self.params = params or {}
        self.tag = tag

    def nchannels(self) -> int:    
        """Return the number of coupling channels for this bath specification.

        This corresponds to the number of system operators used to couple to
        the bath. For single-channel (uncorrelated) baths this will be 1, while
        for correlated baths it will match the number of coupling operators
        associated with the bath channels.

        :return: Number of coupling channels
        :rtype: int
        """
        return len(self.channels)

    @property
    def label(self):
        return self.tag

    def __repr__(self) -> str:
        """Return a string representation of the bath specification.

        The representation includes the bath tag (if provided), and the number 
        of coupling channels.

        :return: String representation of the bath specification
        :rtype: str
        """
        return ( f"BathSpec(tag={self.tag}, " f"nchannels={len(self.channels)})")
