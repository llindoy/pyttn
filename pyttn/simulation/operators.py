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

from pyttn import ms_sop_operator

from ..ttns.operators.build import build_operator
from ..ttns.operators.mssopOperatorExt import MultisetSOPOperator
from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.labelled_sSOP import lSOP
from .build_result import BuildResult
from .multiset_observable import multiset_observable


def compile_operator(op, result: BuildResult, A=None, multiset: bool = False, opdict=None, backend: Optional[str] = None, dtype=np.complex128):
    """Build the cheapest operator representation for op against a system construction result, in either single-set or multiset form.

    :param op: The operator specification to build. For ``multiset=False`` see
        :func:`~pyttn.ttns.operators.build_operator`; for ``multiset=True``, a labelled
        (``lSOP``/``lCSOP``) operator over result's pre-promotion labels, or an already-built
        ``ms_sop_operator``
    :param result: The system construction to build against
    :type result: BuildResult
    :param A: The corresponding state to build a ``sop_operator``/``ms_sop_operator`` onto, if op requires one
    :type A: ttn or ms_ttn, optional
    :param multiset: Promote and build op in multiset form against a multiset BuildResult
        (``result.nset`` must not be ``None``) instead of the plain single-set path. (Default: False)
    :type multiset: bool, optional
    :param opdict: Optional operator dictionary forwarded to whichever operator type is built (or,
        for multiset=True, used to densify the promoted set-index block)
    :param backend: Compute backend, defaults to result.backend. Unused when multiset=True.
    :type backend: {"blas", "cuda"}, optional
    :param dtype: Scalar dtype for a site_operator/product_operator build. Unused when multiset=True.
    :return: The built operator

    :raises ValueError: If A is given and its backend does not match the requested backend, or if
        multiset=True but result is not a multiset BuildResult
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

    resolved_backend = backend if backend is not None else result.backend
    if A is not None and A.backend() != resolved_backend:
        raise ValueError(f"compile_operator: state 'A' has backend '{A.backend()}' but the requested backend is '{resolved_backend}' (from BuildResult.backend unless overridden by backend=...) - build 'A' with a matching backend, or pass backend='{A.backend()}' explicitly.")

    return build_operator(op, result.system_modes, site_map=result.site_map, nmodes=len(result.site_map), A=A, opdict=opdict, backend=resolved_backend, dtype=dtype)
