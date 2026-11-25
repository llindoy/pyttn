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

from pyttn.ttns import SOP, OPBase, fOP, sSOP

from .ado_scaling import ado_scaling_factors
from .utils import generate_binds

# Both generators use the superfermion convention, with pair trace vector (1, 0, 0, -i).


def _validate_fermionic_coupling(Sp: OPBase, Sm: OPBase, name: str):
    if not (isinstance(Sp, list) and len(Sp) == 2):
        raise RuntimeError(
            f"Invalid Sp operator for {name}: fermionic Liouville-space "
            "generators require Sp = [left-acting, right-acting]."
        )
    if not (isinstance(Sm, list) and len(Sm) == 2):
        raise RuntimeError(
            f"Invalid Sm operator for {name}: fermionic Liouville-space "
            "generators require Sm = [left-acting, right-acting] (the "
            "Hermitian conjugate coupling cannot be inferred from Sp)."
        )


def _normalise_sigma(sigma, ncomposite: int) -> list:
    if isinstance(sigma, str):
        sigma = [sigma] * ncomposite
    if len(sigma) != ncomposite:
        raise RuntimeError(
            "Invalid sigma argument: expected a single channel label or one "
            "label per composite mode."
        )
    for s in sigma:
        if s not in ("+", "-"):
            raise RuntimeError(f"Invalid channel label '{s}'; expected '+' or '-'.")
    return list(sigma)


def add_fermionic_heom_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    Sm: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    sigma: Union[str, list] = "+",
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
    ado_scaling: str = "balance",
    ado_scaling_power: float = 0.5,
    ado_scaling_threshold: float = 1.0,
    ado_scaling_maximum: float = 1e8,
) -> Union[sSOP, SOP]:
    """Add the fermionic HEOM system+bath terms for one bath channel to the generator.

    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: Union[sSOP, SOP]
    :param Sp: The left- and right-acting system raising operators, as a 2-list
    :type Sp: OPBase
    :param Sm: The left- and right-acting system lowering operators, as a 2-list
    :type Sm: OPBase
    :param dks: The composite-paired square roots of the expansion coefficients
    :type dks: np.ndarray
    :param zks: The composite-paired exponents in the expansion
    :type zks: np.ndarray
    :param sigma: The bath channel ("+" filled or "-" empty), either one label for every composite or one label per composite, defaults to "+"
    :type sigma: str or list, optional
    :param binds: The indices of the HEOM bath modes, defaults to None
    :type binds: list, optional
    :param bskip: The number of sites to skip when defining a contiguous set of bath mode indices, defaults to 2
    :type bskip: int, optional
    :param ado_scaling: Strategy for rescaling the ADO basis; see :mod:`pyttn.oqs.heom.ado_scaling`.  Defaults to "balance".
    :type ado_scaling: str, optional
    :param ado_scaling_power: Exponent applied to the scaling ratio, defaults to 0.5
    :type ado_scaling_power: float, optional
    :param ado_scaling_threshold: Only rescale modes with ratio above this, defaults to 1.0
    :type ado_scaling_threshold: float, optional
    :param ado_scaling_maximum: Cap on the scaling factors, defaults to 1e8
    :type ado_scaling_maximum: float, optional
    :return: The generator including the HEOM system bath terms
    :rtype: Union[sSOP, SOP]
    """
    _validate_fermionic_coupling(Sp, Sm, "add_fermionic_heom_bath_generator")
    sigma = _normalise_sigma(sigma, len(dks))

    lams = ado_scaling_factors(dks, zks, strategy=ado_scaling,
                               power=ado_scaling_power,
                               threshold=ado_scaling_threshold,
                               maximum=ado_scaling_maximum)
    Nb = 0
    for dk in dks:
        Nb = Nb + len(dk)
        if len(dk) != 2:
            raise RuntimeError(
                "Cannot add fermionic HEOM bath terms unless every composite "
                "mode carries the conjugate-pole pair of hierarchy modes."
            )
    binds = generate_binds(binds, bskip, Nb)

    # left/right system operator slots by channel character
    SL = {"+": Sp, "-": Sm}

    c = 0
    for dk, zk, lam, s in zip(dks, zks, lams, sigma):
        sb = "-" if s == "+" else "+"
        i1 = binds[c]
        i2 = binds[c + 1]

        # auxiliary mode decay terms
        H += -1.0j * complex(zk[0]) * fOP("n", i1)
        H += -1.0j * complex(zk[1]) * fOP("n", i2)

        # mode i1: left insertions of the channel's own poles.
        # tier-raising (eta d^sigma rho), split as sqrt(eta)/lam raising and
        # sqrt(eta)*lam lowering for conditioning (a per-mode gauge)
        H += complex(dk[0] / lam[0]) * SL[s][0] * fOP("cdag", i1)
        # tier-lowering (d^{sigma bar} rho +/- rho d^{sigma bar})
        H += complex(-dk[0] * lam[0]) * SL[sb][0] * fOP("c", i1)
        H += 1.0j * complex(dk[0] * lam[0]) * SL[sb][1] * fOP("c", i1)

        # mode i2: right insertions on the conjugate poles
        H += 1.0j * complex(dk[1] / lam[1]) * SL[sb][1] * fOP("cdag", i2)
        H += complex(-dk[1] * lam[1]) * SL[s][0] * fOP("c", i2)
        H += 1.0j * complex(dk[1] * lam[1]) * SL[s][1] * fOP("c", i2)

        c = c + 2

    return H


def add_fermionic_pseudomode_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    Sm: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    sigma: Union[str, list] = "+",
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
) -> Union[sSOP, SOP]:
    """Add the fermionic pseudomode system+bath terms for one bath channel to the generator.



    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: Union[sSOP, SOP]
    :param Sp: The left- and right-acting system raising operators, as a 2-list
    :type Sp: OPBase
    :param Sm: The left- and right-acting system lowering operators, as a 2-list
    :type Sm: OPBase
    :param dks: The composite-paired square roots of the expansion coefficients
    :type dks: np.ndarray
    :param zks: The composite-paired exponents in the expansion
    :type zks: np.ndarray
    :param sigma: The bath channel ("+" filled or "-" empty), either one label for every composite or one label per composite, defaults to "+"
    :type sigma: str or list, optional
    :param binds: The indices of the pseudomode bath modes, defaults to None
    :type binds: list, optional
    :param bskip: The number of sites to skip when defining a contiguous set of bath mode indices, defaults to 2
    :type bskip: int, optional
    :return: The generator including the pseudomode system bath terms
    :rtype: Union[sSOP, SOP]
    """
    _validate_fermionic_coupling(Sp, Sm, "add_fermionic_pseudomode_bath_generator")
    sigma = _normalise_sigma(sigma, len(dks))

    Nb = 0
    for dk in dks:
        Nb = Nb + len(dk)
        if len(dk) != 2:
            raise RuntimeError(
                "Cannot add fermionic pseudomode bath terms unless every "
                "composite mode carries a pseudomode and its tilde partner."
            )
    binds = generate_binds(binds, bskip, Nb)

    SL = {"+": Sp, "-": Sm}

    c = 0
    for dk, zk, s in zip(dks, zks, sigma):
        sb = "-" if s == "+" else "+"
        gk = np.real(zk[0])
        # pseudomode energy: +Im(z) for the empty channel, -Im(z) for filled
        Ek = np.imag(zk[0]) if s == "-" else -np.imag(zk[0])
        Vk = np.real(dk[0])
        # cross-dissipator weight: -Im(sqrt(d)) empty, +Im(sqrt(d)) filled
        Mk = -np.imag(dk[0]) if s == "-" else np.imag(dk[0])

        i1 = binds[c]
        i2 = binds[c + 1]

        # jump-operator characters: the local dissipator jump is c for the
        # empty channel and cdag for the filled channel
        X = "c" if s == "-" else "cdag"
        Xb = "cdag" if s == "-" else "c"

        # All terms below are the i * (generator) H-form contributions of the
        # vectorised master equation, term-family by term-family.

        # Hamiltonian, left acting (-i H rho -> H-form + H)
        H += complex(Ek) * fOP("n", i1)
        H += complex(Vk) * fOP("cdag", i1) * Sm[0]
        H += complex(Vk) * Sp[0] * fOP("c", i1)
        # Hamiltonian, right acting (+i rho H -> H-form - H~)
        H += complex(-Ek) * fOP("n", i2)
        H += complex(-Vk) * Sm[1] * fOP("c", i2)
        H += complex(-Vk) * fOP("cdag", i2) * Sp[1]

        # local dissipator sandwich 2 g (J rho Jdag): DK phase -i, H-form x i
        H += complex(2.0 * gk) * fOP(X, i1) * fOP(X, i2)
        # local dissipator anticommutator -g {Jdag J, rho}
        if s == "-":
            H += -1.0j * complex(gk) * (fOP("n", i1) + fOP("n", i2))
        else:
            H += -1.0j * complex(gk) * (fOP("v", i1) + fOP("v", i2))

        # cross dissipator sandwiches
        H += complex(2.0 * Mk) * SL[s][0] * fOP(X, i2)
        H += complex(2.0 * Mk) * fOP(X, i1) * SL[sb][1]
        # cross dissipator anticommutators (-Mk {.,.} terms, H-form x i)
        H += -1.0j * complex(Mk) * fOP(Xb, i1) * SL[s][0]
        H += -1.0j * complex(Mk) * SL[s][1] * fOP(X, i2)
        H += -1.0j * complex(Mk) * SL[sb][0] * fOP(X, i1)
        H += -1.0j * complex(Mk) * fOP(Xb, i2) * SL[sb][1]

        c = c + 2

    return H


def add_fermionic_bath_generator(
    H: Union[sSOP, SOP],
    Sp: OPBase,
    Sm: OPBase,
    dks: np.ndarray,
    zks: np.ndarray,
    sigma: Union[str, list] = "+",
    binds: Optional[list[int]] = None,
    bskip: Optional[int] = 2,
    method: str = "heom",
    ado_scaling: str = "balance",
    ado_scaling_power: float = 0.5,
    ado_scaling_threshold: float = 1.0,
    ado_scaling_maximum: float = 1e8,
) -> Union[sSOP, SOP]:
    """A function for adding either fermionic HEOM or pseudomode system+bath terms to the generator.

    :param H: The input sum-of-product operator that the generator is to be added to
    :type H: SOP
    :param Sp: The left- and right-acting system raising operators, as a 2-list
    :type Sp: OPBase
    :param Sm: The left- and right-acting system lowering operators, as a 2-list
    :type Sm: OPBase
    :param dks: The composite-paired square roots of the expansion coefficients
    :type dks: np.ndarray
    :param zks: The composite-paired exponents in the expansion
    :type zks: np.ndarray
    :param sigma: The bath channel ("+" filled or "-" empty), either one label for every composite or one label per composite, defaults to "+"
    :type sigma: str or list, optional
    :param binds: The indices of the bath modes, defaults to None
    :type binds: list , optional
    :param bskip: The number of sites to skip when define a contiguous set of bath mode indices, defaults to 2
    :type bskip: int, optional
    :param method: The method to use, defaults to "heom"
    :type method: {"heom", "pseudomode"}, optional
    :return: The HEOM/pseudomode system bath generator
    :rtype: Union[sSOP, SOP]
    """
    if not isinstance(Sp, list):
        raise RuntimeError("Invalid Sp operator for heom.add_fermionic_bath_generator")
    if method == "heom":
        return add_fermionic_heom_bath_generator(
            H, Sp, Sm, dks, zks, sigma=sigma, binds=binds, bskip=bskip,
            ado_scaling=ado_scaling, ado_scaling_power=ado_scaling_power,
            ado_scaling_threshold=ado_scaling_threshold,
            ado_scaling_maximum=ado_scaling_maximum)
    elif method == "pseudomode":
        return add_fermionic_pseudomode_bath_generator(
            H, Sp, Sm, dks, zks, sigma=sigma, binds=binds, bskip=bskip
        )
    else:
        raise RuntimeError("Fermionic bath method not recognised.")
