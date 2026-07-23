# This files is part of the pyTTN package.
# (C) Copyright 2025 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

from typing import Optional, Union

import numpy as np

from pyttn import SOP, OPBase, sSOP


def add_fermionic_heom_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    Sm: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
) -> Union[sSOP, SOP]:
    """A function for adding the fermionic HEOM dynamics system+bath terms to the SOP object generator.

    Not yet implemented: the auxiliary-density-operator sign/Jordan-Wigner convention for
    fermionic HEOM has not been derived to a validated confidence level (attempts to
    cross-check candidate extended-phase-space generators against the published hierarchy
    equations - BoFiN Eq.43-45, HEOM-QUICK2 Eq.5, and Dan et al. arXiv:2211.04089
    Eq.7/8a/8b - did not converge on a self-consistent match). Rather than risk silently
    wrong dynamics, this raises until that derivation is completed and validated against a
    reference implementation, the way :func:`add_fermionic_pseudomode_bath_generator` now
    is against a dense exact-diagonalisation calculation.

    :raises NotImplementedError: always
    """
    raise NotImplementedError(
        "Fermionic HEOM is not yet implemented - the auxiliary-density-operator "
        "sign/Jordan-Wigner convention has not been validated against a reference "
        "implementation. Use method='pseudomode' for fermionic baths in the meantime."
    )


def add_fermionic_pseudomode_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    Sm: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
) -> Union[sSOP, SOP]:
    """A function for adding the fermionic pseudomode dynamics system+bath terms to the SOP object generator.

    Not yet implemented. This was a direct structural port of the bosonic pseudomode
    generator (:func:`~.bosonic_bath_operator.add_bosonic_pseudomode_bath_generator`),
    treating each pseudomode's forward/backward-path pair (``i1``, ``i2``) as independent
    left-acting/right-acting copies of one physical auxiliary mode - correct for bosons
    (whose operators commute, so the construction is insensitive to this choice), but
    validated (against a dense exact-diagonalisation reference, adapted from a reference
    notebook) to give non-trace-conserving, unphysical dynamics for fermions. The
    fermionic case needs the *entire* joint (system + all auxiliary modes) Fock space
    vectorised together (i.e. each auxiliary mode individually gaining its own tilde
    partner, akin to a superfermion/Dzhioev-Kosov-style construction), not a per-pseudomode
    left/right split - and a correct dense reference for that specific structure (as
    opposed to the simpler single-real-mode-per-exponent model the first reference
    validated) still needs to be built before re-attempting this. Rather than risk
    silently wrong dynamics, this raises until that is done.

    :raises NotImplementedError: always
    """
    raise NotImplementedError(
        "Fermionic pseudomode is not yet implemented - the existing bosonic-pattern "
        "generator construction was validated (against a dense reference) to give "
        "non-trace-conserving dynamics for fermions, and needs restructuring to jointly "
        "vectorise system+auxiliary modes rather than per-pseudomode. Use method='unitary' "
        "or 'tedopa' for fermionic baths in the meantime."
    )


def add_fermionic_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    Sm: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
    method: str = "heom",
) -> Union[sSOP, SOP]:
    """A function for adding either HEOM or pseudomode dynamics system+bath terms to the SOP object generator.  Specifalised

    Additionally this function allows for user specified indices for the bath modes, or by default uses
    contiguous set of bath modes starting at index bskip.

    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: SOP
    :param Sp: The system part of the system bath coupling term corresponding to the system raising operator
    :type Sp: OPBase
    :param Sm: The system part of the system bath coupling term corresponding to the system lowering operator
    :type Sm: OPBase   
    :param dks: The coefficients in the bath correlation function expansion
    :type dks: np.ndarray
    :param zks:  The exponents in the bath correlation function expansion
    :type zks: np.ndarray
    :param binds: The indices of the HEOM bath modes, defaults to None
    :type binds: list , optional
    :param bskip: The number of sites to skip when define a contiguous set of bath mode indices, defaults to 2
    :type bskip: int, optional
    :param method: The method to use, defaults to "heom"
    :type method: {"heom", "pseudomode"}, optional
    :return: The HEOM/pseudomode system bath generator
    :rtype: Union[sSOP, SOP]
    """
    if not isinstance(Sp, list):
        raise RuntimeError("Invalid Sp operator for heom.add_bosonic_bath_generator")
    if method == "heom":
        return add_fermionic_heom_bath_generator(H, Sp, Sm, dks, zks, binds=binds, bskip=bskip)
    elif method == "pseudomode":
        return add_fermionic_pseudomode_bath_generator(
            H, Sp, Sm, dks, zks, binds=binds, bskip=bskip
        )
    else:
        raise RuntimeError("Pseudomode based bath method not recognised.")
