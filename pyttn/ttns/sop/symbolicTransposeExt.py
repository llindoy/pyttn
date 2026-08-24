# This files is part of the pyTTN package.
#(C) Copyright 2026 NPL Management Limited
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


from pyttn.ttnpp import symbolic_transpose as _symbolic_transpose_backend
from pyttn.ttnpp import system_modes

from .opdictExt import OperatorDictionary
from .sSOPExt import OPBase

# Fermionic operator labels recognised by the backend fermion dictionary,
# split by whether they change the local parity (see ttnpp.fermion_operator).
_FERMI_ODD_LABELS = frozenset(
    {"c", "a", "f", "cdag", "adag", "fdag", "cd", "ad", "fd"}
)
_FERMI_EVEN_LABELS = frozenset(
    {"n", "cdagc", "adaga", "fdagf", "cdc", "ada", "fdf", "v", "jw", "id"}
)


def _fermionic_reversal_sign(ops) -> float:
    """Sign relating an operator product to its reversed-order product.

    The transpose of a product must reverse the operator order,
    :math:`(AB)^T = B^T A^T`; for a term whose operators act on distinct modes
    this reversal is equivalent to keeping the original order and multiplying
    by :math:`(-1)^{k(k-1)/2}`, where :math:`k` is the number of
    parity-changing (odd) fermionic operators in the term.

    :param ops: The site operators of one product term
    :type ops: list of sOP
    :return: The reversal sign
    :rtype: float
    """
    k = 0
    for o in ops:
        if not o.fermionic:
            continue
        if o.op in _FERMI_ODD_LABELS:
            k += 1
        elif o.op not in _FERMI_EVEN_LABELS:
            raise ValueError(
                f"Cannot determine the parity of fermionic operator label "
                f"'{o.op}' when forming a symbolic transpose."
            )
    return -1.0 if (k * (k - 1) // 2) % 2 else 1.0


def _reverse_same_site_order(ops):
    """Return the operator list with the order of same-mode factors reversed.

    The transpose of a product must reverse the operator order; factors on
    different modes commute, so only the relative order of operators sharing a
    mode matters.  Reversing within same-mode groups (keeping each group at its
    first-occurrence position) therefore realises the reversal exactly, without
    touching the cross-site ordering the fermionic sign accounting relies on.
    """
    groups = {}
    order = []
    for o in ops:
        if o.mode not in groups:
            groups[o.mode] = []
            order.append(o.mode)
        groups[o.mode].append(o)
    out = []
    consumed = dict.fromkeys(groups, 0)
    for o in ops:
        g = groups[o.mode]
        out.append(g[len(g) - 1 - consumed[o.mode]])
        consumed[o.mode] += 1
    return out


def _rebuild_term(term, ops):
    """Rebuild a product term with the given operator order, preserving its coefficient."""
    from .sSOPExt import sNBO, sOP as _sOP

    nbo = sNBO()
    nbo.coeff = term.coeff
    for o in ops:
        nbo.insert_back(_sOP(o.op, o.mode, o.fermionic))
    return nbo


def _apply_fermionic_reversal(res):
    """Apply the transpose reversal sign term-wise to a backend transpose result.

    The backend transposes each site operator in place without reversing the
    product order; for products containing multiple odd fermionic operators
    this is off by the reversal sign, which this helper restores.
    """
    def _fix_term(term):
        ops = list(term.ops)
        reordered = _reverse_same_site_order(ops)
        sign = _fermionic_reversal_sign(ops)
        if any(a.op != b.op or a.mode != b.mode for a, b in zip(ops, reordered)):
            return sign * _rebuild_term(term, reordered)
        return sign * term

    name = type(res).__name__
    if name.startswith("SOP"):
        fixed = None
        for term in res.expand():
            scaled = _fix_term(term)
            fixed = scaled if fixed is None else fixed + scaled
        out = type(res)(res.nmodes())
        if fixed is not None:
            out += fixed
        return out
    if name.startswith("sSOP"):
        fixed = None
        for term in res:
            scaled = _fix_term(term)
            fixed = scaled if fixed is None else fixed + scaled
        return fixed if fixed is not None else res
    if hasattr(res, "ops"):  # sNBO / sPOP-like product terms
        return _fix_term(res)
    return res  # single sOP: nothing to reverse


def symbolic_transpose(
    Op : OPBase, sys : system_modes, opdict: Optional[OperatorDictionary]=None, Lopdict: Optional[OperatorDictionary]=None, suffix : str = "~",
) -> OPBase:
    """
    Apply a symbolic transpose to an operator.

    This constructs the transpose of an operator using the operator
    dictionary associated with the system modes. For composite operators,
    the transpose is applied term-wise, including any required phase
    factors.

    :param Op: Input operator (sOP, sPOP, sNBO, sSOP, or SOP)
    :type Op: OPBase
    :param sys: System mode information describing the Hilbert space
    :type sys: system_modes
    :param opdict: Operator dictionary for input transformations, defaults to None
    :type opdict: Optional[OperatorDictionary], optional
    :param Lopdict: Operator dictionary for output operators, defaults to None
    :type Lopdict: Optional[OperatorDictionary], optional
    :param suffix: A string to append to non-trivial transpose operators default to ~
    :type suffix: str
    :return: Transposed operator of the same type as the input
    :rtype: tuple[OPBase, OperatorDictionary]
    """

    if isinstance(opdict, OperatorDictionary):
        if not isinstance(Lopdict, OperatorDictionary):
            Lopdict = type(opdict)(opdict.nmodes())
        res = _symbolic_transpose_backend.apply(Op, opdict, sys, Lopdict, suffix)

    else:
        res = _symbolic_transpose_backend.apply(Op, sys)

    # The backend transposes site operators in place without reversing the
    # product order; restore the fermionic reversal sign term-wise.
    res = _apply_fermionic_reversal(res)

    return res, Lopdict
