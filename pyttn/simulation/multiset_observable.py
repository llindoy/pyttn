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

"""Evaluate an observable acting (at least in part) on a multiset build's promoted set mode."""

from typing import Optional, Union

from .build_result import BuildResult
from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.labelled_sSOP import lSOP
from ..ttns.sop.multiset_promote import promote_to_multiset
from ..ttns.sop.super_operator import SuperOp
from ..ttns.operators.build import build_operator


def multiset_observable(result: BuildResult, op: Union[lSOP, lCSOP], opdict=None):
    """Promote an observable through the same multiset promotion a BuildResult's generator went through.

    For Liouville-family builds, op is first embedded as a left-multiplication superoperator
    (so Tr[op*rho] comes out correct); for Hilbert-space builds it is promoted unchanged.

    :param result: A multiset BuildResult to promote op for
    :type result: BuildResult
    :param op: The observable, labelled over the same primitive labels as result's own system
    :type op: lSOP | lCSOP
    :param opdict: Optional operator dictionary forwarded to SuperOp.left/promote_to_multiset
    :return: The promoted multiset operator, ready for :func:`multiset_matrix_element`
    :rtype: multiset_SOP | ms_lCSOP
    """
    if result.nset is None:
        raise ValueError("multiset_observable requires a multiset BuildResult (nset is None - was this built with multiset=True?).")
    if result.promote_sysinfo is None:
        raise ValueError("multiset_observable requires result.promote_sysinfo (missing on this BuildResult).")

    if result.hilbert_sysinfo is not None:
        op, _ = SuperOp.left(op, result.hilbert_sysinfo, result.promote_sysinfo, opdict)

    # promote_to_multiset's lSOP path accumulates into a symbolic multiset_sSOP, where a
    # bare-scalar contribution (e.g. a pure off-diagonal set-index coupling with no remaining-mode
    # operator, such as a promoted sx-like observable) becomes an explicit zero-factor term rather
    # than folding into the compiled form's Eshift - which a downstream compiled
    # multiset_sop_operator cannot handle. Coercing to lCSOP here (matching
    # MultisetModelBuilder.__init__'s own coercion for the generator) avoids that path entirely.
    if not isinstance(op, lCSOP):
        op = op.to_lCSOP()

    _, promoted = promote_to_multiset(op, result.promote_sysinfo, result.set_mode_info[0], opdict=opdict)
    return promoted


def multiset_matrix_element(mel, result: BuildResult, op_multiset, bra, ket=None, opdict=None, backend: str = "blas"):
    """<bra|op_multiset|ket> (or Tr[op_multiset * ket] if ket is a trace state), summing over every populated (i, j) block.

    :param mel: A constructed :class:`matrix_element` evaluator
    :param result: The multiset BuildResult op_multiset was promoted for
    :type result: BuildResult
    :param op_multiset: A promoted multiset operator, from :func:`multiset_observable`
    :param bra: The multiset state to use as the bra
    :type bra: ms_ttn
    :param ket: The multiset state/trace state to use as the ket, defaults to bra
    :type ket: ms_ttn, optional
    :param opdict: Optional operator dictionary forwarded to build_operator
    :param backend: Compute backend for a site_operator/product_operator build. (Default: "blas")
    :type backend: str, optional
    :return: The resulting matrix element
    :rtype: complex
    """
    ket = bra if ket is None else ket
    nmodes = len(result.site_map)
    compiled = op_multiset.compile(result.site_map, nmodes) if hasattr(op_multiset, "compile") else op_multiset

    total = 0.0
    for (i, j), block in compiled:
        bra_slice = bra.slice(i)
        ket_slice = ket.slice(j)
        compiled_op = build_operator(block, result.system_modes, opdict=opdict, backend=backend, A=bra_slice)
        total += mel(compiled_op, bra_slice, ket_slice)
    return total
