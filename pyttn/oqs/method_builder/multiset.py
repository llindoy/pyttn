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

"""Multiset-dispatching MethodBuilder siblings.

Mirrors each existing MethodBuilder (HamiltonianBathMethodBuilder, HEOMMethodBuilder,
PseudomodeMethodBuilder, LiouvilleUnitaryMethodBuilder) but builds a multiset_SOP/ms_ttn
BuildResult by promoting a designated mode to the multiset set index via
:func:`pyttn.ttns.sop.promote_to_multiset`. Dispatched via
``MethodBuilder(model, method, multiset=True)``.

Note: multiset TDVP/DMRG has no adaptive bond growth - ``chi``/``lhd`` below are fixed
values, not min/max bounds.
"""

from typing import Optional, Union

from ...ttns.sop.labelled_SOP import lCSOP
from ...ttns.sop.super_operator import SuperOp
from .base import BuildResult, Method, _normalise_method
from .hamiltonian import HamiltonianBathMethodBuilder
from .liouville import HEOMMethodBuilder, PseudomodeMethodBuilder
from .liouville_unitary import LiouvilleUnitaryMethodBuilder
from ...simulation.multiset_build import finalise_multiset_build, resolve_and_promote


class _MultisetBuildMixin:
    """Shared build() for the template-method-based families (unitary/tedopa, HEOM, pseudomode)."""

    is_multiset = True

    def build(self, method: Union[str, Method, None] = None, set_mode: Union[str, int, None] = None, chi: int = 32, lhd: Optional[int] = None, opdict=None, bath_placement: str = "attach", bath_weight=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", **kwargs) -> BuildResult:
        """Build a multiset-form BuildResult.

        :param set_mode: Mode to promote to the set index (label or positional index into the
            effective SystemInfo's composite labels), defaults to None (group the whole system)
        :type set_mode: str | int, optional
        :param chi: Fixed bond dimension for the remaining-mode tree. (Default: 32)
        :type chi: int, optional
        :param lhd: Maximum leaf local Hilbert-space dimension after clustering
        :type lhd: int, optional
        :return: The multiset BuildResult
        :rtype: BuildResult
        """
        if method is not None and _normalise_method(method) is not self.method:
            raise ValueError(f"{type(self).__name__} builds method '{self.method.value}'; got method='{method}'.")

        # the tree built here only establishes each bath's own internal structure (e.g.
        # HEOM's ADO ordering) while compiling H - the BuildResult's own topology is proposed
        # fresh, after promotion, over the remaining modes only (see _finalise_multiset_build)
        (topo_min, _, H, merged_sysinfo, site_map, nmodes, _, raw_baths, bath_leaf_labels, has_fermionic, _, _) = self._build_topology_and_generator(None, opdict, bath_placement, bath_weight, **kwargs)

        promoted_to_liouville, effective_system_info, _ = self._effective_model()
        # hilbert_sysinfo (for later multiset_observable calls, see BuildResult) is the
        # pre-Liouville system_info this build's generator was promoted *from* - only
        # meaningful if a Hilbert->Liouville promotion actually happened here (HEOM/pseudomode
        # given a Hilbert-space model); None for unitary/tedopa (never promotes) and for a
        # model already supplied in Liouville representation (nothing to promote from).
        hilbert_sysinfo = self.model.system_info if promoted_to_liouville else None

        index_to_label = {idx: label for label, idx in site_map.items()}
        H_labelled = lCSOP(H, index_to_label)
        if has_fermionic:
            resolved_jw_ordering = self._resolve_jordan_wigner_ordering(jordan_wigner_ordering, topo_min.leaf_order(), merged_sysinfo)
            H_labelled = H_labelled.jordan_wigner(resolved_jw_ordering, merged_sysinfo, tol=jordan_wigner_tol)

        new_sysinfo, promoted, promote_sysinfo = resolve_and_promote(merged_sysinfo, effective_system_info, H_labelled, set_mode, opdict)
        return finalise_multiset_build(self, new_sysinfo, promoted, raw_baths, bath_leaf_labels, chi, lhd, backend, hilbert_sysinfo=hilbert_sysinfo, promote_sysinfo=promote_sysinfo)


class MultisetHamiltonianBathMethodBuilder(_MultisetBuildMixin, HamiltonianBathMethodBuilder):
    """Multiset-dispatching sibling of :class:`HamiltonianBathMethodBuilder` (unitary/tedopa)."""


class MultisetHEOMMethodBuilder(_MultisetBuildMixin, HEOMMethodBuilder):
    """Multiset-dispatching sibling of :class:`HEOMMethodBuilder`."""


class MultisetPseudomodeMethodBuilder(_MultisetBuildMixin, PseudomodeMethodBuilder):
    """Multiset-dispatching sibling of :class:`PseudomodeMethodBuilder`."""


class MultisetLiouvilleUnitaryMethodBuilder(LiouvilleUnitaryMethodBuilder):
    """Multiset-dispatching sibling of :class:`LiouvilleUnitaryMethodBuilder`.

    Reimplements the build steps directly rather than using :class:`_MultisetBuildMixin`,
    since :class:`LiouvilleUnitaryMethodBuilder` fuses bath construction and Liouville
    promotion in its own ``build()`` rather than through the per-bath template hooks.
    """

    is_multiset = True

    def build(self, method: Union[str, Method, None] = None, set_mode: Union[str, int, None] = None, chi: int = 32, lhd: Optional[int] = None, opdict=None, bath_placement: str = "attach", bath_weight=None, jordan_wigner_ordering=None, jordan_wigner_tol: float = 1e-15, backend: str = "blas", **kwargs) -> BuildResult:
        """Build a multiset-form BuildResult - see :meth:`_MultisetBuildMixin.build` for the parameters."""
        if method is not None and _normalise_method(method) is not self.method:
            raise ValueError(f"{type(self).__name__} builds method '{self.method.value}'; got method='{method}'.")

        model = self.model
        model.validate()
        if not model.hilbert_space():
            raise ValueError(f"Method '{self.method.value}' requires a Hilbert-space OQSModel.")

        helper = HamiltonianBathMethodBuilder(self.model, method=Method.UNITARY)
        (topo_min, _, H, hilbert_sysinfo, site_map, nmodes, _, raw_baths, bath_leaf_labels, has_fermionic, _, _) = helper._build_topology_and_generator(None, opdict, bath_placement, bath_weight, **kwargs)

        index_to_label = {idx: label for label, idx in site_map.items()}
        H_labelled = lCSOP(H, index_to_label)
        if has_fermionic:
            resolved_jw_ordering = self._resolve_jordan_wigner_ordering(jordan_wigner_ordering, topo_min.leaf_order(), hilbert_sysinfo)
            H_labelled = H_labelled.jordan_wigner(resolved_jw_ordering, hilbert_sysinfo, tol=jordan_wigner_tol)

        canonical = hilbert_sysinfo.build_system_modes(hilbert_sysinfo.composite_labels())
        canonical_site_map = canonical["primitive_label_to_index"]
        H_canonical = H_labelled.compile(canonical_site_map, len(canonical_site_map))
        H_labelled_canonical = lCSOP(H_canonical, {v: k for k, v in canonical_site_map.items()})
        lsys = hilbert_sysinfo.liouville_space(grouping="paired", suffix="~")
        generator_labelled, _ = SuperOp.commutator(H_labelled_canonical, hilbert_sysinfo, lsys, opdict)

        new_sysinfo, promoted, promote_sysinfo = resolve_and_promote(lsys, model.system_info, generator_labelled, set_mode, opdict)
        return finalise_multiset_build(self, new_sysinfo, promoted, raw_baths, bath_leaf_labels, chi, lhd, backend, hilbert_sysinfo=hilbert_sysinfo, promote_sysinfo=promote_sysinfo)
