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

from typing import Dict, List, Optional, Set, Tuple, Union

from .sSOPExt import sSOP, multiset_sSOP
from .SOPExt import multiset_SOP
from .labelled_sSOP import lSOP
from .system_information import SystemInfo


class ms_lSOP:
    """A matrix of :class:`lSOP` operators sharing a common set of remaining-mode labels -
    the labelled analogue of :class:`multiset_SOP` at the symbolic (uncompiled) level.
    """

    def __init__(self, nset: int, index_to_label: Optional[Dict[int, str]] = None):
        """Initialise an empty labelled multiset operator container.

        :param nset: The number of set values (the size of the matrix of lSOP blocks)
        :type nset: int
        :param index_to_label: Initial mapping from placeholder indices to site labels
            (may be grown later - see :meth:`__setitem__`)
        :type index_to_label: dict[int, str], optional
        """
        self._nset = nset
        self.index_to_label: Dict[int, str] = dict(index_to_label) if index_to_label else {}
        self._label_to_index: Dict[str, int] = {v: k for k, v in self.index_to_label.items()}
        self._next_index = (max(self.index_to_label) + 1) if self.index_to_label else 0
        self._blocks: Dict[Tuple[int, int], sSOP] = {}

    def nset(self) -> int:
        """Return the number of set values.

        :return: The number of set values
        :rtype: int
        """
        return self._nset

    def sites(self) -> Set[str]:
        """Return the set of (remaining-mode) site labels appearing across all blocks.

        :return: The set of site labels
        :rtype: set[str]
        """
        return set(self.index_to_label.values())

    def _register_labels(self, labels: Set[str]):
        """Grow the shared label<->index map with any newly-seen labels."""
        for label in labels:
            if label not in self._label_to_index:
                idx = self._next_index
                self._next_index += 1
                self._label_to_index[label] = idx
                self.index_to_label[idx] = label

    def _check_index(self, key: Tuple[int, int]):
        i, j = key
        if not (0 <= i < self._nset and 0 <= j < self._nset):
            raise IndexError(f"multiset index {key} out of bounds for nset={self._nset}")

    def __getitem__(self, key: Tuple[int, int]) -> lSOP:
        """Return the lSOP associated with a specific set index, wrapping an empty (identity)
        block if it is not yet populated. Returns a copy - mutating it does not affect this container.

        :param key: The set index to access
        :type key: tuple[int, int]
        :return: The lSOP associated with this set index
        :rtype: lSOP
        """
        self._check_index(key)
        expr = self._blocks.get(key, sSOP())
        return lSOP(expr, dict(self.index_to_label))

    def __setitem__(self, key: Tuple[int, int], value: lSOP):
        """Set the lSOP associated with a specific set index, re-keying it through this
        container's shared label<->index map (growing the map with any newly-seen labels).

        :param key: The set index to edit
        :type key: tuple[int, int]
        :param value: The new value for this set index
        :type value: lSOP
        """
        self._check_index(key)
        if not isinstance(value, lSOP):
            raise TypeError(f"ms_lSOP block must be an lSOP, got {type(value)}")
        self._register_labels(value.sites())
        self._blocks[key] = value.to_sSOP(self._label_to_index)

    def compile(self, site_map: Optional[Dict[str, int]] = None, nmodes: Optional[int] = None,
                backend: str = "sop") -> Union[multiset_SOP, multiset_sSOP]:
        """Compile every populated block into a concrete backend representation.

        :param site_map: Mapping from site labels to physical mode indices (Default: this
            container's own label<->index map, sorted by index)
        :type site_map: dict[str, int], optional
        :param nmodes: The total number of (remaining) modes in the system (Default:
            ``len(site_map)``)
        :type nmodes: int, optional
        :param backend: "sop" (compact, default) or "ssop" (symbolic)
        :type backend: str, optional
        :return: The compiled multiset operator
        :rtype: multiset_SOP or multiset_sSOP
        """
        if site_map is None:
            site_map = dict(self._label_to_index)
        if nmodes is None:
            nmodes = len(site_map)

        if backend == "sop":
            result = multiset_SOP(self._nset, nmodes)
            for (i, j), block in self._blocks.items():
                result[i, j] = lSOP(block, self.index_to_label).to_SOP(site_map, nmodes)
            return result
        elif backend == "ssop":
            result = multiset_sSOP(self._nset, nmodes)
            for (i, j), block in self._blocks.items():
                result[i, j] = lSOP(block, self.index_to_label).to_sSOP(site_map)
            return result
        raise ValueError(f"Unknown backend '{backend}'")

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
        compiled = self.compile(site_map, nmodes=len(ordering), backend="sop")
        remaining_sys = sysinfo.build_system_modes(ordering)["system_modes"]
        return compiled.todense(remaining_sys, opdict, reshape=reshape)

    def __repr__(self):
        return f"ms_lSOP(nset={self._nset}, sites={self.sites()})"
