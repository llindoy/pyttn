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

from typing import Dict, List

from ..baths.bath import BathSpec
from ..baths.discretised_bath import DiscreteBosonicBath, DiscreteFermionicBath, SplitDiscreteFermionicBath
from .base import Method, _is_fermionic, _resolve_params
from .phase_space import BathPhaseSpaceMethodBuilder, _validate_channels


class HamiltonianBathMethodBuilder(BathPhaseSpaceMethodBuilder):
    """Discretised-bath, Hilbert-space methods: unitary and TEDOPA.

    These are the same physics with a different bath geometry: pass
    ``method=Method.TEDOPA`` for a chain-geometry default (``degree=1``); the
    default ``method=Method.UNITARY`` has no default geometry - ``geom`` must
    be supplied via bath params.
    """

    handled_methods = (Method.UNITARY, Method.TEDOPA)

    @property
    def default_degree(self) -> int:
        return 1 if self.method is Method.TEDOPA else 2

    def _effective_model(self):
        model = self.model
        if not model.hilbert_space():
            raise ValueError(f"Method '{self.method.value}' requires a Hilbert-space OQSModel.")
        return False, model.system_info, model.system_generator

    def _build_raw_bath(self, spec: BathSpec):
        params = _resolve_params(spec, self.method)
        decomposition = params.get("decomposition")
        if decomposition is None:
            raise ValueError(f"Bath '{spec.tag}' is missing a 'decomposition' parameter for method '{self.method.value}'.")
        truncation = params.get("truncation")
        fermionic = _is_fermionic(spec.bath)
        channels = params.get("channels")
        _validate_channels(spec, channels, fermionic)

        if channels == "filled_empty":
            Ef = params.get("Ef", 0.0)
            decomp_filled, decomp_empty = decomposition if isinstance(decomposition, tuple) else (decomposition, decomposition)
            gf, wf = spec.bath.discretise(decomp_filled, Ef=Ef, sigma="+")
            ge, we = spec.bath.discretise(decomp_empty, Ef=Ef, sigma="-")
            raw_bath = SplitDiscreteFermionicBath(gf, wf, ge, we, attachment=params.get("attachment", "branch"), ordering=params.get("ordering", "filled_first"))
        else:
            g, w = spec.bath.discretise(decomposition)
            raw_bath = DiscreteFermionicBath(g, w) if fermionic else DiscreteBosonicBath(g, w)

        if truncation is not None:
            raw_bath.truncate_modes(truncation)
        else:
            raw_bath.truncate_modes()
        raw_bath.system_information()
        return raw_bath

    def _resolve_geom(self, params: dict) -> str:
        geom = params.get("geom")
        if geom is not None:
            return geom
        if self.method is Method.TEDOPA:
            return "chain"
        raise ValueError("geom must be specified in bath params for method='unitary' (no default geometry); pass geom=..., or use method='tedopa' for the chain default.")

    def _add_system_bath(self, H, spec: BathSpec, raw_bath, binds: List[int], site_map: Dict[str, int], nmodes: int, opdict, effective_system_info, promoted: bool):
        channel = spec.channels[0]
        Sp = self._compile_hilbert(channel.Sp, site_map, nmodes)
        Sm = self._compile_hilbert(channel.Sm, site_map, nmodes) if channel.Sm is not None else None
        geom = self._resolve_geom(_resolve_params(spec, self.method))
        return raw_bath.add_system_bath_hamiltonian(H, Sp, Sm, geom=geom, binds=binds)

    def _bath_primitive_groups(self, raw_bath) -> List[List[int]]:
        return [[i] for i in range(len(raw_bath.primitive_mode_dims))]

    def _bath_primitive_dims(self, raw_bath) -> List[int]:
        return raw_bath.primitive_mode_dims
