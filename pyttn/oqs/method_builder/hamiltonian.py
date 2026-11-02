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

from typing import List

from ..baths.bath import BathSpec
from ..baths.discretised_bath import DiscreteBosonicBath, DiscreteFermionicBath, SplitDiscreteFermionicBath
from .base import _is_fermionic
from .methods import TEDOPA, Unitary
from .phase_space import BathPhaseSpaceMethodBuilder, _split, _validate_channels


class HamiltonianBathMethodBuilder(BathPhaseSpaceMethodBuilder):
    """Build Unitary and TEDOPA simulations, which discretise each bath into Hilbert-space modes."""

    methods = (Unitary, TEDOPA)

    @property
    def default_degree(self) -> int:
        return 1 if isinstance(self.method, TEDOPA) else 2

    def _effective_model(self, opdict=None):
        if not self.model.hilbert_space():
            raise ValueError(f"{type(self.method).__name__} requires a Hilbert-space OQSModel.")
        return False, self.model.system_info, self.model.system_generator

    def _build_raw_bath(self, spec: BathSpec, options):
        if options.decomposition is None:
            raise ValueError(f"Bath '{spec.tag}' has no decomposition for {type(self.method).__name__}.")
        fermionic = _is_fermionic(spec.bath)
        _validate_channels(spec, options.channels, fermionic)
        if options.channels == "filled_empty":
            filled, empty = _split(options.decomposition)
            gf, wf = spec.bath.discretise(filled, Ef=options.Ef, sigma="+")
            ge, we = spec.bath.discretise(empty, Ef=options.Ef, sigma="-")
            raw_bath = SplitDiscreteFermionicBath(gf, wf, ge, we, attachment=options.attachment, ordering=options.ordering)
        else:
            g, w = spec.bath.discretise(options.decomposition)
            raw_bath = DiscreteFermionicBath(g, w) if fermionic else DiscreteBosonicBath(g, w)
        raw_bath.truncate_modes(options.truncation)
        raw_bath.system_information()
        return raw_bath

    def _geom(self, options) -> str:
        """Return a bath's geometry, which only TEDOPA defaults (to a chain)."""
        if options.geom is not None:
            return options.geom
        if isinstance(self.method, TEDOPA):
            return "chain"
        raise ValueError(f"{type(self.method).__name__} needs each bath's geom, e.g. DiscreteOptions(..., geom='star'); TEDOPA defaults to 'chain'.")

    def _add_system_bath(self, H, spec: BathSpec, options, raw_bath, binds: List[int], site_map, opdict, effective_system_info, promoted: bool):
        channel = spec.channels[0]
        Sp = self._compile_hilbert(channel.Sp, site_map)
        Sm = self._compile_hilbert(channel.Sm, site_map) if channel.Sm is not None else None
        return raw_bath.add_system_bath_hamiltonian(H, Sp, Sm, geom=self._geom(options), binds=binds)

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return [[i] for i in range(len(raw_bath.primitive_mode_dims))]

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.primitive_mode_dims
