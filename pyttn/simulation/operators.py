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

from typing import Optional

import numpy as np

from pyttn.ttns import ms_sop_operator

from ..ttns.operators.build import build_operator
from ..ttns.operators.mssopOperatorExt import MultisetSOPOperator
from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.labelled_operator_dictionary import LabelledOperatorDictionary, remap_operator_dictionary
from ..ttns.sop.labelled_sSOP import lSOP
from .build_result import BuildResult
from .multiset_observable import multiset_observable


def compile_operator(op, result: BuildResult, A=None, multiset: bool = False, opdict=None, backend: Optional[str] = None, dtype=np.complex128):
    """Build the cheapest operator representation for op against a system construction result, in either single-set or multiset form.

    :param op: The operator specification to build. 
    :param result: The system construction
    :type result: BuildResult
    :param A: The state defining the topology, if op requires one
    :type A: ttn or ms_ttn, optional
    :param multiset: Use multiset form
    :type multiset: bool, optional
    :param opdict: Optional operator dictionary for building operators; a LabelledOperatorDictionary is keyed like the one given to the build and is re-keyed onto result.site_map, an OperatorDictionary is used as is
    :param backend: Compute backend, defaults to result.backend
    :type backend: {"blas", "cuda"}, optional
    :param dtype: Scalar dtype for operator build.
    :return: The built operator

    :raises ValueError: If A is given and its backend does not match the requested backend, or if multiset=True but result is not a multiset BuildResult
    """
    if op is None:
        return None

    if multiset:
        if result.nset is None:
            raise ValueError("compile_operator: multiset=True requires a multiset BuildResult (result.nset is None - was this built with multiset=True?).")
        if isinstance(op, MultisetSOPOperator):
            return op
        promoted = multiset_observable(result, op, opdict=opdict)
        compiled = promoted.compile(result.site_map, len(result.site_map))
        return ms_sop_operator(compiled, A, result.system_modes)

    if isinstance(op, (lSOP, lCSOP)) and result.jordan_wigner_ordering is not None:
        op = result.jordan_wigner(op)

    if isinstance(opdict, LabelledOperatorDictionary):
        if result.opdict_labels is None:
            raise ValueError("compile_operator: a LabelledOperatorDictionary can only be re-keyed against a build that records its mode labels (result.opdict_labels) - pass an OperatorDictionary keyed by result.site_map instead.")
        opdict = remap_operator_dictionary(opdict, result.opdict_labels, result.site_map, len(result.site_map))

    resolved_backend = backend if backend is not None else result.backend
    if A is not None and A.backend() != resolved_backend:
        raise ValueError(f"compile_operator: state 'A' has backend '{A.backend()}' but the requested backend is '{resolved_backend}' (from BuildResult.backend unless overridden by backend=...) - build 'A' with a matching backend, or pass backend='{A.backend()}' explicitly.")

    return build_operator(op, result.system_modes, site_map=result.site_map, nmodes=len(result.site_map), A=A, opdict=opdict, backend=resolved_backend, dtype=dtype)
