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

"""Shared subspace-expansion keyword handling for the TDVP and DMRG wrappers."""

# Defaults applied to a subspace-expansion engine's spawning criteria whenever the
# corresponding keyword is not supplied; both criteria are disabled (-1) at the C++
# level, so without these no bond dimension growth ever occurs.
SUBSPACE_EXPANSION_DEFAULTS = {
    "spawning_threshold": 1e-6,
    "unoccupied_threshold": 1e-5,
    "minimum_unoccupied": 1,
}

# The subspace-expansion keywords that raise a ValueError, rather than a TypeError, for any other expansion.
SUBSPACE_EXPANSION_KEYWORDS = tuple(SUBSPACE_EXPANSION_DEFAULTS) + (
    "subspace_eigensolver_tol",
    "subspace_eigensolver_reltol",
    "subspace_weighting_factor",
    "only_apply_when_no_unoccupied",
    "eval_but_dont_apply",
    "maximum_bond_dimension",
    "truncation_mode",
)


def reject_subspace_expansion_kwargs(kwargs: dict, expansion: str, error=ValueError) -> None:
    """Raise an error, a ``ValueError`` by default, if any subspace-expansion keyword is present for a non-subspace expansion.

    :param kwargs: The keyword argument dictionary to check
    :type kwargs: dict
    :param expansion: The expansion strategy the keywords were supplied alongside
    :type expansion: str
    :param error: The exception type to raise
    :raises ValueError: If a subspace-expansion keyword is present
    """
    present = [name for name in SUBSPACE_EXPANSION_KEYWORDS if name in kwargs]
    if present:
        raise error(
            f"{present} are only valid when expansion='subspace'; expansion={expansion!r} was requested."
        )
