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

import abc
from typing import Optional, Union

from pyttn.ttns import ntreeNode
from pyttn.utils.truncate import TruncationBase


class _SplitFermionicChannels(metaclass=abc.ABCMeta):
    """Shared channel handling of a fermionic bath split into filled and empty channels."""

    def __init__(self, filled, empty, attachment: str = "branch", ordering: Union[str, list] = "filled_first"):
        if attachment not in ("branch", "merge"):
            raise ValueError(f"Unknown attachment '{attachment}'; expected 'branch' or 'merge'.")
        self._filled = filled
        self._empty = empty
        self._attachment = attachment
        self._ordering = ordering
        self._leaf_source: Optional[list] = None

    @staticmethod
    @abc.abstractmethod
    def _nleaves(channel) -> int:
        """Return the number of tree leaves a channel's own bath tree has."""

    @abc.abstractmethod
    def _merge(self, order: list):
        """Return a single bath holding both channels' modes in order, ready to attach to a tree."""

    def is_fermionic(self) -> bool:
        """Returns True: a split bath is always fermionic."""
        return True

    def truncate_modes(self, truncation: Optional[TruncationBase] = None):
        """Apply the same truncation rule to both channels.

        :param truncation: The truncation rule, forwarded to both channels' own ``truncate_modes``. (Default DepthTruncation(2), per channel)
        :type truncation: TruncationBase, optional
        """
        self._filled.truncate_modes(truncation)
        self._empty.truncate_modes(truncation)

    def system_information(self, mode_comb=None, force_evaluate=False):
        """Force both channels to evaluate their own internal system_modes objects."""
        self._filled.system_information(mode_comb=mode_comb, force_evaluate=force_evaluate)
        self._empty.system_information(mode_comb=mode_comb, force_evaluate=force_evaluate)

    def _resolve_merge_order(self) -> list:
        """Return the (channel, index) order of the leaves of a merged bath."""
        nf, ne = self._nleaves(self._filled), self._nleaves(self._empty)
        full = [("filled", i) for i in range(nf)] + [("empty", i) for i in range(ne)]
        if self._ordering == "filled_first":
            return full
        if self._ordering == "interleaved":
            order = []
            for i in range(max(nf, ne)):
                if i < nf:
                    order.append(("filled", i))
                if i < ne:
                    order.append(("empty", i))
            return order
        if isinstance(self._ordering, list):
            if sorted(self._ordering) != sorted(full):
                raise ValueError(f"Custom ordering must contain each of {full} exactly once.")
            return list(self._ordering)
        raise ValueError(f"Unknown ordering '{self._ordering}'; expected 'filled_first', 'interleaved', or an explicit list of ('filled'|'empty', index) tuples.")

    def add_bath_tree(self, node: ntreeNode, degree: int, chi, lhd=None) -> list:
        """Attach both channels under ``node``, per ``attachment``/``ordering``; see the class docstring."""
        if self._attachment == "branch":
            # each channel appends its own subtree to node, so every filled leaf comes before any empty leaf
            self._filled.add_bath_tree(node, degree, chi, lhd)
            self._empty.add_bath_tree(node, degree, chi, lhd)
            self._leaf_source = [("filled", i) for i in range(self._nleaves(self._filled))] + [("empty", i) for i in range(self._nleaves(self._empty))]
        else:
            order = self._resolve_merge_order()
            self._merged = self._merge(order)
            self._merged.add_bath_tree(node, degree, chi, lhd)
            self._leaf_source = order
        return []
