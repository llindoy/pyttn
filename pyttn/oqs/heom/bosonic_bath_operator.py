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

from pyttn import SOP, OPBase, sOP, sSOP

from .ado_scaling import ado_scaling_factors
from .utils import generate_binds


def add_bosonic_heom_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    Sm: Optional[OPBase] = None,
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
    ado_scaling: str = "balance",
    ado_scaling_power: float = 0.5,
    ado_scaling_threshold: float = 1.0,
    ado_scaling_maximum: float = 1e8,
) -> Union[sSOP, SOP]:
    """A function for adding the HEOM dynamics system+bath terms to the SOP object generator.  This function
    optionally allows for separate system raising and lowering operators, however, in the instance that the
    lowering operator is not defined it uses the raising operator for both.

    Additionally this function allows for user specified indices for the bath modes, or by default uses
    contiguous set of bath modes starting at index bskip.

    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: Union[sSOP, SOP]
    :param Sp: The system part of the system bath coupling term corresponding to the system raising operator
    :type Sp: OPBase
    :param dks: The coefficients in the bath correlation function expansion
    :type dks: np.ndarray
    :param zks:  The exponents in the bath correlation function expansion
    :type zks: np.ndarray
    :param Sm: The system part of the system bath coupling term corresponding to the system lowering operator, defaults to None
    :type Sm: OPBase, optional
    :param binds: The indices of the HEOM bath modes, defaults to None
    :type binds: list, optional
    :param bskip: The number of sites to skip when define a contiguous set of bath mode indices, defaults to 2
    :type bskip: int, optional
    :param ado_scaling: Strategy for rescaling the ADO basis, one of ``"shi"``,
        ``"balance"``, ``"damping"``, ``"none"``; defaults to ``"balance"``.  See
        :mod:`pyttn.oqs.heom.ado_scaling`.  The HEOM generator is non-normal
        when the expansion carries large weights, which drives unbounded growth
        of the state 2-norm even though every observable stays finite until
        double precision is exhausted; the rescaling is a gauge transformation
        that leaves the spectrum unchanged while symmetrising the couplings.
    :type ado_scaling: str, optional
    :param ado_scaling_power: Exponent applied to the scaling ratio, defaults to 0.5.
    :type ado_scaling_power: float, optional
    :param ado_scaling_threshold: Only rescale modes with :math:`|d_k|` above
        this, defaults to 1.0 -- coefficients of order unity need no correction.
    :type ado_scaling_threshold: float, optional
    :return: The HEOM system bath generator
    :rtype: Union[sSOP, SOP]
    """
    lams = ado_scaling_factors(dks, zks, strategy=ado_scaling,
                               power=ado_scaling_power,
                               threshold=ado_scaling_threshold,
                               maximum=ado_scaling_maximum)
    Nb = 0
    for dk in dks:
        Nb = Nb + len(dk)
        if not (len(dk) == 1 or len(dk) == 2):
            raise Exception("Cannot add HEOM  bath unless each unexpected mode size")
    binds = generate_binds(binds, bskip, Nb)

    # set up the system bath operator
    c = 0
    for dk, zk, lam in zip(dks, zks, lams):
        # if we are dealing with a single terms.  This corresponds to the case that we have a single real value frequency
        if len(dk) == 1:
            # add on the bath terms
            H += -1.0j * zk[0] * sOP("n", binds[c])

            # a single mode stands for the forward and backward ADOs together, which only holds for a Hermitian coupling
            if isinstance(Sm, list) and Sm is not Sp:
                raise ValueError("A bosonic HEOM bath with an asymmetric coupling needs separate forward and backward ADOs: disable combine_real.")

            # add on the bath annihilation terms
            H += complex(dk[0]) * lam[0] * (Sp[0] - Sp[1]) * sOP("a", binds[c])

            # add on the bath creation terms
            if isinstance(Sm, list) and len(Sm) == 2:
                H += ((dk[0] / lam[0]) * Sm[0] - (np.conj(dk[0]) / lam[0]) * Sm[1]) * sOP("adag", binds[c])

            # otherwise just use the Sp operators
            else:
                H += ((dk[0] / lam[0]) * Sp[0] - (np.conj(dk[0]) / lam[0]) * Sp[1]) * sOP("adag", binds[c])
                
            c = c + 1
        # otherwise we need to add on modes corresponding to forward and backward paths
        elif len(dk) == 2:
            # add on the bath terms
            H += -1.0j * zk[0] * sOP("n", binds[c])
            H += -1.0j * zk[1] * sOP("n", binds[c + 1])

            # for Sp A + Sm A^dag at zero temperature the forward ADO is Tr_B[A rho], lowered by [Sp, .] and raised by Sm rho,
            # and the backward ADO is Tr_B[A^dag rho], lowered by [Sm, .] and raised by rho Sp.  Sm = Sp recovers the Hermitian coupling
            if isinstance(Sm, list) and len(Sm) == 2:
                H += complex(dk[0]) * lam[0] * (Sp[0] - Sp[1]) * sOP("a", binds[c])
                H += complex(dk[1]) * lam[1] * (Sm[0] - Sm[1]) * sOP("a", binds[c + 1])
                H += (dk[0] / lam[0]) * Sm[0] * sOP("adag", binds[c])
                H += (-dk[1] / lam[1]) * Sp[1] * sOP("adag", binds[c + 1])

            # otherwise just use the Sp operators
            else:
                H += complex(dk[0]) * lam[0] * (Sp[0] - Sp[1]) * sOP("a", binds[c])
                H += complex(dk[1]) * lam[1] * (Sp[0] - Sp[1]) * sOP("a", binds[c + 1])
                H += (dk[0] / lam[0]) * Sp[0] * sOP("adag", binds[c])
                H += (-dk[1] / lam[1]) * Sp[1] * sOP("adag", binds[c + 1])
            c = c + 2

    return H


def add_bosonic_pseudomode_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    Sm: Optional[OPBase] = None,
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
) -> Union[sSOP, SOP]:
    """A function for adding the pseudomode dynamics system+bath terms to the SOP object generator.  This function
    optionally allows for separate system raising and lowering operators, however, in the instance that the
    lowering operator is not defined it uses the raising operator for both.

    Additionally this function allows for user specified indices for the bath modes, or by default uses
    contiguous set of bath modes starting at index bskip.

    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: Union[sSOP, SOP]
    :param Sp: The system part of the system bath coupling term corresponding to the system raising operator
    :type Sp: OPBase
    :param dks: The coefficients in the bath correlation function expansion
    :type dks: np.ndarray
    :param zks:  The exponents in the bath correlation function expansion
    :type zks: np.ndarray
    :param Sm: The system part of the system bath coupling term corresponding to the system lowering operator, defaults to None
    :type Sm: OPBase, optional
    :param binds: The indices of the HEOM bath modes, defaults to None
    :type binds: list , optional
    :param bskip: The number of sites to skip when define a contiguous set of bath mode indices, defaults to 2
    :type bskip: int, optional
    :return: The pseudomode system bath generator
    :rtype: Union[sSOP, SOP]
    """

    Nb = 0
    for dk in dks:
        Nb = Nb + len(dk)
        if not (len(dk) == 2):
            raise Exception("Cannot add pseudomode bath unless each mode corresponds to forward and backward paths")

    binds = generate_binds(binds, bskip, Nb)

    c = 0
    # No ADO rescaling here: the pseudomode representation carries the bath in
    # physical damped modes rather than a hierarchy, so there is no tier basis
    # to regauge -- the ado_scaling machinery is HEOM-only.
    for dk, zk in zip(dks, zks):
        gk = np.real(zk[0])
        Ek = np.imag(zk[0])
        Mk = -np.imag(dk[0])

        i1 = binds[c]
        i2 = binds[c + 1]

        # add on the bath only terms
        H += complex(Ek) * (sOP("n", i1) - sOP("n", i2))  # the energy terms
        H += (2.0j* complex(gk)* (sOP("a", i1) * sOP("a", i2) - 0.5 * (sOP("n", i1) + sOP("n", i2))))  # the dissipators

        # now add on the system bath coupling terms
        # if the Sm operator is correctly defined use it
        if isinstance(Sm, list) and len(Sm) == 2:
            H += 2.0j * complex(Mk) * (Sp[1] * sOP("a", i1))
            H += 2.0j * complex(np.conj(Mk)) * (Sp[0] * sOP("a", i2))

            H += complex(dk[0]) * Sm[0] * sOP("adag", i1) - complex(dk[1]) * Sm[1] * sOP("adag", i2)
            H += complex(dk[0]) * Sp[0] * sOP("a", i1) - complex(dk[1]) * Sp[1] * sOP("a", i2)

        # otherwise just use the Sp operators
        else:
            H += 2.0j * complex(Mk) * (Sp[1] * sOP("a", i1))
            H += 2.0j * complex(np.conj(Mk)) * (Sp[0] * sOP("a", i2))

            H += complex(dk[0]) * Sp[0] * sOP("adag", i1) - complex(dk[1]) * Sp[1] * sOP("adag", i2)
            H += complex(dk[0]) * Sp[0] * sOP("a", i1) - complex(dk[1]) * Sp[1] * sOP("a", i2)

        c = c + 2

    return H


def add_bosonic_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    Sm: Optional[OPBase] = None,
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
    method: str = "heom",
    ado_scaling: str = "balance",
    ado_scaling_power: float = 0.5,
    ado_scaling_threshold: float = 1.0,
    ado_scaling_maximum: float = 1e8,
) -> Union[sSOP, SOP]:
    """A function for adding either HEOM or pseudomode dynamics system+bath terms to the SOP object generator.  This function
    optionally allows for separate system raising and lowering operators, however, in the instance that the
    lowering operator is not defined it uses the raising operator for both.

    Additionally this function allows for user specified indices for the bath modes, or by default uses
    contiguous set of bath modes starting at index bskip.

    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: SOP
    :param Sp: The system part of the system bath coupling term corresponding to the system raising operator
    :type Sp: OPBase
    :param dks: The coefficients in the bath correlation function expansion
    :type dks: np.ndarray
    :param zks:  The exponents in the bath correlation function expansion
    :type zks: np.ndarray
    :param Sm: The system part of the system bath coupling term corresponding to the system lowering operator, defaults to None
    :type Sm: OPBase, optional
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
        return add_bosonic_heom_bath_generator(
            H, Sp, dks, zks, Sm=Sm, binds=binds, bskip=bskip,
            ado_scaling=ado_scaling, ado_scaling_power=ado_scaling_power,
            ado_scaling_threshold=ado_scaling_threshold,
            ado_scaling_maximum=ado_scaling_maximum)
    elif method == "pseudomode":
        return add_bosonic_pseudomode_bath_generator(
            H, Sp, dks, zks, Sm=Sm, binds=binds, bskip=bskip
        )
    else:
        raise RuntimeError("Pseudomode based bath method not recognised.")
