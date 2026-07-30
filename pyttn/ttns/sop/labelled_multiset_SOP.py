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

from typing import Dict, List, Optional, Set, Tuple

from .SOPExt import SOP, multiset_SOP
from .labelled_SOP import lCSOP
from .system_information import SystemInfo


class ms_lCSOP:
    """A matrix of :class:`lCSOP` operators sharing a common set of remaining-mode labels -
    the labelled analogue of :class:`multiset_SOP` at the compiled level. The label set (and
    nmodes) is fixed at construction and cannot grow via :meth:`__setitem__`.
    """

    def __init__(self, nset: int, nmodes: int, index_to_label: Optional[Dict[int, str]] = None):
        """Initialise an empty labelled compiled multiset operator container.

        :param nset: The number of set values (the size of the matrix of lCSOP blocks)
        :type nset: int
        :param nmodes: The (fixed) number of remaining modes every block acts on
        :type nmodes: int
        :param index_to_label: Mapping from mode indices to site labels - this defines the
            complete label set every block may reference
        :type index_to_label: dict[int, str], optional
        """
        self._nset = nset
        self._nmodes = nmodes
        self.index_to_label: Dict[int, str] = dict(index_to_label) if index_to_label else {}
        self._label_to_index: Dict[str, int] = {v: k for k, v in self.index_to_label.items()}
        self._blocks: Dict[Tuple[int, int], SOP] = {}

    def nset(self) -> int:
        """Return the number of set values.

        :return: The number of set values
        :rtype: int
        """
        return self._nset

    def nmodes(self) -> int:
        """Return the (fixed) number of remaining modes.

        :return: The number of remaining modes
        :rtype: int
        """
        return self._nmodes

    def sites(self) -> Set[str]:
        """Return the set of (remaining-mode) site labels known to this container.

        :return: The set of site labels
        :rtype: set[str]
        """
        return set(self.index_to_label.values())

    def _check_index(self, key: Tuple[int, int]):
        i, j = key
        if not (0 <= i < self._nset and 0 <= j < self._nset):
            raise IndexError(f"multiset index {key} out of bounds for nset={self._nset}")

    def __getitem__(self, key: Tuple[int, int]) -> lCSOP:
        """Return the lCSOP associated with a specific set index, wrapping an empty (identity)
        block if it is not yet populated. Returns a copy - mutating it does not affect this container.

        :param key: The set index to access
        :type key: tuple[int, int]
        :return: The lCSOP associated with this set index
        :rtype: lCSOP
        """
        self._check_index(key)
        block = self._blocks.get(key)
        if block is None:
            block = SOP(self._nmodes)
        return lCSOP(block, dict(self.index_to_label))

    def __setitem__(self, key: Tuple[int, int], value: lCSOP):
        """Set the lCSOP associated with a specific set index.

        :param key: The set index to edit
        :type key: tuple[int, int]
        :param value: The new value for this set index
        :type value: lCSOP

        :raises ValueError: If value references a label not already known to this container
        """
        self._check_index(key)
        if not isinstance(value, lCSOP):
            raise TypeError(f"ms_lCSOP block must be an lCSOP, got {type(value)}")
        missing = value.sites() - self.sites()
        if missing:
            raise ValueError(
                f"ms_lCSOP block introduces new labels {missing} - this container's label set "
                "(and nmodes) is fixed at construction, unlike ms_lSOP; pass a complete "
                "index_to_label upfront."
            )
        self._blocks[key] = value.to_SOP(self._label_to_index, self._nmodes)

    def compile(self, site_map: Optional[Dict[str, int]] = None, nmodes: Optional[int] = None) -> multiset_SOP:
        """Compile every populated block into a concrete :class:`multiset_SOP`.

        :param site_map: Mapping from site labels to physical mode indices (Default: this
            container's own label<->index map)
        :type site_map: dict[str, int], optional
        :param nmodes: The total number of (remaining) modes in the system (Default:
            this container's own fixed ``nmodes``)
        :type nmodes: int, optional
        :return: The compiled multiset operator
        :rtype: multiset_SOP
        """
        if site_map is None:
            site_map = dict(self._label_to_index)
        if nmodes is None:
            nmodes = self._nmodes

        result = multiset_SOP(self._nset, nmodes)
        for (i, j), block in self._blocks.items():
            result[i, j] = lCSOP(block, self.index_to_label).to_SOP(site_map, nmodes)
        return result

    def todense(self, sysinfo: SystemInfo, remaining_ordering: Optional[List[str]] = None,
                opdict=None, tol: float = 1e-15, reshape: bool = False):
        """
        Convert the multiset operator to a dense matrix representation, with the set index as
        the leading (outer, more-significant) index of both the row and column.

        :param sysinfo: SystemInfo describing the (shared) remaining-mode universe (e.g. the
            reduced SystemInfo returned by :func:`~.multiset_promote.promote_to_multiset`)
        :type sysinfo: SystemInfo
        :param remaining_ordering: Ordering of remaining-mode labels to compile against
            (Default: this container's own labels, sorted by index)
        :type remaining_ordering: list[str], optional
        :param opdict: Operator dictionary defining site operators, defaults to None
        :param tol: unused placeholder for interface symmetry with :func:`promote_to_multiset`
        :type tol: float, optional
        :param reshape: If True, return the un-flattened (nset, D, nset, D) tensor
        :type reshape: bool, optional
        :return: Dense matrix (or tensor, if reshape=True) representation of the operator
        :rtype: numpy.ndarray
        """
        ordering = remaining_ordering if remaining_ordering is not None else [
            self.index_to_label[i] for i in sorted(self.index_to_label)
        ]
        site_map = {s: i for i, s in enumerate(ordering)}
        compiled = self.compile(site_map, nmodes=len(ordering))
        remaining_sys = sysinfo.build_system_modes(ordering)["system_modes"]
        return compiled.todense(remaining_sys, opdict, reshape=reshape)

    def __repr__(self):
        return f"ms_lCSOP(nset={self._nset}, nmodes={self._nmodes}, sites={self.sites()})"
