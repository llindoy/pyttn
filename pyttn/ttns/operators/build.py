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

from typing import Dict, Optional

import numpy as np

from ..sop.labelled_SOP import lCSOP
from ..sop.labelled_sSOP import lSOP
from ..sop.SOPExt import SOP
from ..sop.sSOPExt import sNBO, sOP, sPOP
from .productOperatorExt import ProductOperator, product_operator
from .siteOperatorsExt import SiteOperator, site_operator
from .sopOperatorExt import SOPOperator, sop_operator

_BUILT_OPERATOR_TYPES = (SiteOperator, ProductOperator, SOPOperator)


def _build_product_operator(h, system_modes, opdict, backend: str, dtype):
    if opdict is not None:
        return product_operator(h, system_modes, opdict, backend=backend, dtype=dtype)
    return product_operator(h, system_modes, backend=backend, dtype=dtype)


def _build_site_operator(h, system_modes, opdict, backend: str, dtype):
    if opdict is not None:
        return site_operator(h, system_modes, opdict, backend=backend, dtype=dtype)
    return site_operator(h, system_modes, backend=backend, dtype=dtype)

#to do add multiset generalisation.
def build_operator(op, system_modes, site_map: Optional[Dict[str, int]] = None, nmodes: Optional[int] = None, A=None, opdict=None, backend: str = "blas", dtype=np.complex128):
    """Build the cheapest (depending on whether it can be treated as a site_operator, product_operator, or sop_operator) representation for an operator.

    :param op: The operator specification to build
    :param system_modes: The system's system_modes object
    :param site_map: Mapping from site label to physical mode index, required if op is an uncompiled lSOP/lCSOP
    :type site_map: dict[str, int], optional
    :param nmodes: Total number of modes, defaults to len(site_map)
    :type nmodes: int, optional
    :param A: A ttn defining the topology to build a sop_operator onto, if op requires one
    :type A: ttn, optional
    :param opdict: Optional operator dictionary forwarded to whichever operator type is built
    :param backend: Compute backend for a site_operator/product_operator build
    :type backend: {"blas", "cuda"}, optional
    :param dtype: Scalar dtype for a site_operator/product_operator build
    :return: The built operator (or op/None unchanged, if already built)
    """
    if op is None or isinstance(op, _BUILT_OPERATOR_TYPES):
        return op

    if isinstance(op, (lSOP, lCSOP)):
        if site_map is None:
            raise ValueError("build_operator: a labelled (lSOP/lCSOP) operator requires site_map=... to compile.")
        n = nmodes if nmodes is not None else len(site_map)
        op = op.compile(site_map, n)

    if isinstance(op, SOP):
        nterms = op.nterms()
        if nterms == 0:
            nbo = sNBO()
            nbo.coeff = op.Eshift
            return _build_product_operator(nbo, system_modes, opdict, backend, dtype)
        
        if nterms == 1:
            term, coeff = next(iter(op))
            # the SOP's own label table resolves the term's operator indices; opdict supplies the operators themselves
            pop = term.as_sPOP(op.get_operator_dictionary())
            factors = list(pop)
            is_unit_coeff = not coeff.is_time_dependent() and (coeff - 1).is_zero()
            if len(factors) == 1 and is_unit_coeff:
                return _build_site_operator(factors[0], system_modes, opdict, backend, dtype)
            nbo = sNBO()
            nbo.coeff = coeff
            for factor in factors:
                nbo.insert_back(factor)
            return _build_product_operator(nbo, system_modes, opdict, backend, dtype)
        if A is None:
            raise ValueError(f"build_operator: operator has {nterms} terms (a genuine sum) and requires a ttn 'A' to build a sop_operator.")
        return sop_operator(op, A, system_modes, opdict) if opdict is not None else sop_operator(op, A, system_modes)

    if isinstance(op, sOP):
        return _build_site_operator(op, system_modes, opdict, backend, dtype)

    if isinstance(op, (sPOP, sNBO)):
        return _build_product_operator(op, system_modes, opdict, backend, dtype)

    return op
