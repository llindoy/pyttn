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


def _process_terms(result, terms: List[Tuple], labelled_set, remap_labelled: Dict[int, int], remap_other: Dict[int, int], small_sys, opdict, tol: float):
    for coeff_value, factors in terms:
        labelled_factors = []
        other_factors = []
        for f in factors:
            if f.fermionic:
                raise NotImplementedError("convert_to_multiset does not support operators with fermionic factors.  Jordan-Wigner first.")
            if f.mode in labelled_set:
                labelled_factors.append(sOP(f.op, remap_labelled[f.mode]))
            else:
                other_factors.append(sOP(f.op, remap_other[f.mode]))

        small_pop = sPOP(labelled_factors) if labelled_factors else sPOP()
        dense = np.asarray(small_pop.todense(small_sys, opdict))

        rows, cols = np.nonzero(np.abs(dense) > tol)
        for a, b in zip(rows.tolist(), cols.tolist()):
            scaled = coeff_value * complex(dense[a, b])
            if other_factors:
                result[a, b] += scaled * sPOP(other_factors)
            else:
                result[a, b] += scaled


def convert_to_multiset(op: Union[SOP, sSOP, lSOP, lCSOP], sysinfo: SystemInfo,
                         mode: Union[str, int], opdict=None, tol: float = 1e-15
                         ) -> Tuple[SystemInfo, Union[multiset_SOP, multiset_sSOP, ms_lSOP, ms_lCSOP]]:
    """Convert an operator to multiset form by making one composite mode the set index.

    :param op: The operator to convert
    :type op: SOP | sSOP | lSOP | lCSOP
    :param sysinfo: System information describing the full system
    :type sysinfo: SystemInfo
    :param mode: The composite mode to turn into to the set index
    :type mode: str | int
    :param opdict: Optional operator dictionary used when making the mode into a dense block
    :param tol: Tolerance for treating an entry as zero. (Default: 1e-15)
    :type tol: float, optional
    :return: the system information and the new multiset operator.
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

    labelled_raw = labels_to_prim[mode_label]
    labelled_set = set(labelled_raw)
    other_raw = [i for i in range(nmodes_total) if i not in labelled_set]

    remap_labelled = {raw: local for local, raw in enumerate(labelled_raw)}
    remap_other = {raw: local for local, raw in enumerate(other_raw)}

    small_sys = sysinfo.build_flattened_modes(sysinfo.primitive_labels(mode_label))
    nset = sysinfo.lhd(mode_label)
    new_sysinfo = sysinfo.extract_mode(mode_label)

    reference_label_of = {v: k for k, v in primitive_label_to_index.items()}
    new_index_to_label = {remap_other[raw]: reference_label_of[raw] for raw in other_raw}

    if isinstance(op, lSOP):
        reference = op.to_sSOP(primitive_label_to_index)
        terms = [(term.coeff, list(term.ops)) for term in reference]
        result = multiset_sSOP(nset, len(other_raw))

        _process_terms(result, terms, labelled_set, remap_labelled, remap_other, small_sys, opdict, tol)

        ms_result = ms_lSOP(nset, new_index_to_label)
        for (i, j), block in result:
            ms_result[i, j] = lSOP(block, new_index_to_label)
        return new_sysinfo, ms_result

    elif isinstance(op, lCSOP):
        reference = op.to_SOP(primitive_label_to_index, nmodes_total)
        terms = [(c, list(term.as_sPOP(reference.get_operator_dictionary()).ops)) for term, c in reference]
        result = multiset_SOP(nset, len(other_raw))

        _process_terms(result, terms, labelled_set, remap_labelled, remap_other, small_sys, opdict, tol)
        if not reference.Eshift.is_zero(tol):
            _process_terms(result, [(reference.Eshift, [])], labelled_set, remap_labelled, remap_other, small_sys, opdict, tol)

        ms_result = ms_lCSOP(nset, len(other_raw), new_index_to_label)
        for (i, j), block in result:
            ms_result[i, j] = lCSOP(block, new_index_to_label)
        return new_sysinfo, ms_result

    elif isinstance(op, SOP):
        terms = [(c, list(term.as_sPOP(op.get_operator_dictionary()).ops)) for term, c in op]
        result = multiset_SOP(nset, len(other_raw))

        _process_terms(result, terms, labelled_set, remap_labelled, remap_other, small_sys, opdict, tol)
        if not op.Eshift.is_zero(tol):
            _process_terms(result, [(op.Eshift, [])], labelled_set, remap_labelled, remap_other, small_sys, opdict, tol)

        return new_sysinfo, result

    elif isinstance(op, sSOP):
        terms = [(term.coeff, list(term.ops)) for term in op]
        result = multiset_sSOP(nset, len(other_raw))
        _process_terms(result, terms, labelled_set, remap_labelled, remap_other, small_sys, opdict, tol)
        return new_sysinfo, result

    else:
        raise TypeError(f"convert_to_multiset does not support operator type {type(op)}")
