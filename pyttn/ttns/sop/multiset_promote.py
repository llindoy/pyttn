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

from typing import Dict, List, Tuple, Union

import numpy as np

from .sSOPExt import sOP, sPOP, sSOP, multiset_sSOP
from .SOPExt import SOP, multiset_SOP
from .labelled_sSOP import lSOP
from .labelled_SOP import lCSOP
from .labelled_multiset_sSOP import ms_lSOP
from .labelled_multiset_SOP import ms_lCSOP
from .system_information import SystemInfo


def _process_terms(result, terms: List[Tuple], designated_set, remap_designated: Dict[int, int],
                    remap_remaining: Dict[int, int], small_sys, opdict, tol: float):
    """Densify each term's designated-mode factors and accumulate the result into result's (row, col) blocks."""
    for coeff_value, factors in terms:
        designated_factors = []
        remaining_factors = []
        for f in factors:
            if f.fermionic:
                raise NotImplementedError(
                    "promote_to_multiset does not support operators with fermionic factors; "
                    "apply jordan_wigner(...) before promotion (and ensure no resulting "
                    "parity string straddles the designated/remaining mode boundary)."
                )
            if f.mode in designated_set:
                designated_factors.append(sOP(f.op, remap_designated[f.mode]))
            else:
                remaining_factors.append(sOP(f.op, remap_remaining[f.mode]))

        small_pop = sPOP(designated_factors) if designated_factors else sPOP()
        dense = np.asarray(small_pop.todense(small_sys, opdict))

        rows, cols = np.nonzero(np.abs(dense) > tol)
        for a, b in zip(rows.tolist(), cols.tolist()):
            scaled = coeff_value * complex(dense[a, b])
            if remaining_factors:
                result[a, b] += scaled * sPOP(remaining_factors)
            else:
                result[a, b] += scaled


def promote_to_multiset(op: Union[SOP, sSOP, lSOP, lCSOP], sysinfo: SystemInfo,
                         mode: Union[str, int], opdict=None, tol: float = 1e-15
                         ) -> Tuple[SystemInfo, Union[multiset_SOP, multiset_sSOP, ms_lSOP, ms_lCSOP]]:
    """Promote an operator to multiset form by pulling one composite mode out to become the set index.

    :param op: The operator to promote
    :type op: SOP | sSOP | lSOP | lCSOP
    :param sysinfo: System information describing the full (pre-promotion) mode structure
    :type sysinfo: SystemInfo
    :param mode: The composite mode (label or positional index) to promote to the set index
    :type mode: str | int
    :param opdict: Optional operator dictionary used when densifying the designated mode's block
    :param tol: Tolerance below which a dense entry is treated as exactly zero. (Default: 1e-15)
    :type tol: float, optional
    :return: (new_sysinfo, promoted_op), with the promoted mode removed from new_sysinfo
    :rtype: tuple[SystemInfo, multiset_SOP | multiset_sSOP | ms_lSOP | ms_lCSOP]

    :raises NotImplementedError: If any factor of any term is fermionic
    """
    labels = sysinfo.composite_labels()
    mode_label = labels[mode] if isinstance(mode, (int, np.integer)) else mode
    if mode_label not in sysinfo:
        raise ValueError(f"Unknown composite mode '{mode_label}'")

    built = sysinfo.build_system_modes(labels)
    labels_to_prim = built["labels_to_prim_indices"]
    primitive_label_to_index = built["primitive_label_to_index"]
    nmodes_total = sysinfo.nprimitive()

    designated_raw = labels_to_prim[mode_label]
    designated_set = set(designated_raw)
    remaining_raw = [i for i in range(nmodes_total) if i not in designated_set]

    remap_designated = {raw: local for local, raw in enumerate(designated_raw)}
    remap_remaining = {raw: local for local, raw in enumerate(remaining_raw)}

    # build_system_modes() requires its `ordering` to cover *every* composite label in
    # sysinfo (it raises on missing/extra labels) - build_flattened_modes() has no such
    # restriction and constructs a system_modes from exactly the primitive labels given, so
    # it is the right tool for a genuine subset (just the designated composite's primitives).
    small_sys = sysinfo.build_flattened_modes(sysinfo.primitive_labels(mode_label))
    nset = sysinfo.lhd(mode_label)
    new_sysinfo = sysinfo.extract_mode(mode_label)

    canonical_label_of = {v: k for k, v in primitive_label_to_index.items()}
    new_index_to_label = {remap_remaining[raw]: canonical_label_of[raw] for raw in remaining_raw}

    if isinstance(op, lSOP):
        canonical = op.to_sSOP(primitive_label_to_index)
        terms = [(term.coeff, list(term.ops)) for term in canonical]
        # dense conversion (used to densify the designated-mode block below) is always
        # complex-valued regardless of op's own dtype (see bind_todense) - so the accumulation
        # target is always constructed at the default complex128, not op.dtype, to avoid a
        # real/complex coeff mismatch when accumulating scaled contributions into it.
        result = multiset_sSOP(nset, len(remaining_raw))
        _process_terms(result, terms, designated_set, remap_designated, remap_remaining, small_sys, opdict, tol)
        ms_result = ms_lSOP(nset, new_index_to_label)
        for (i, j), block in result:
            ms_result[i, j] = lSOP(block, new_index_to_label)
        return new_sysinfo, ms_result

    elif isinstance(op, lCSOP):
        canonical = op.to_SOP(primitive_label_to_index, nmodes_total)
        # SOP's own internal operator dictionary (str labels per mode, needed to interpret a
        # compact prodOP term back into an sPOP) - distinct from the *user-supplied* `opdict`
        # (an OperatorDictionary of custom operator *matrices*, used only for dense conversion
        # in _process_terms below).
        terms = [(c, list(term.as_sPOP(canonical.get_operator_dictionary()).ops)) for term, c in canonical]
        # see the dtype note in the lSOP branch above - always complex128 here too.
        result = multiset_SOP(nset, len(remaining_raw))
        _process_terms(result, terms, designated_set, remap_designated, remap_remaining, small_sys, opdict, tol)
        if not canonical.Eshift.is_zero(tol):
            _process_terms(result, [(canonical.Eshift, [])], designated_set, remap_designated,
                            remap_remaining, small_sys, opdict, tol)
        ms_result = ms_lCSOP(nset, len(remaining_raw), new_index_to_label)
        for (i, j), block in result:
            ms_result[i, j] = lCSOP(block, new_index_to_label)
        return new_sysinfo, ms_result

    elif isinstance(op, SOP):
        terms = [(c, list(term.as_sPOP(op.get_operator_dictionary()).ops)) for term, c in op]
        # see the dtype note in the lSOP branch above - always complex128 here too.
        result = multiset_SOP(nset, len(remaining_raw))
        _process_terms(result, terms, designated_set, remap_designated, remap_remaining, small_sys, opdict, tol)
        if not op.Eshift.is_zero(tol):
            _process_terms(result, [(op.Eshift, [])], designated_set, remap_designated,
                            remap_remaining, small_sys, opdict, tol)
        return new_sysinfo, result

    elif isinstance(op, sSOP):
        terms = [(term.coeff, list(term.ops)) for term in op]
        # dense conversion (used to densify the designated-mode block below) is always
        # complex-valued regardless of op's own dtype (see bind_todense) - so the accumulation
        # target is always constructed at the default complex128, not op.dtype, to avoid a
        # real/complex coeff mismatch when accumulating scaled contributions into it.
        result = multiset_sSOP(nset, len(remaining_raw))
        _process_terms(result, terms, designated_set, remap_designated, remap_remaining, small_sys, opdict, tol)
        return new_sysinfo, result

    else:
        raise TypeError(f"promote_to_multiset does not support operator type {type(op)}")
