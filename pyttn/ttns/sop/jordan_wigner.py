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

from typing import List, Optional

from .system_information import SystemInfo


def resolve_jordan_wigner_ordering(jordan_wigner_ordering, tree_leaf_order: List[str], sysinfo: Optional[SystemInfo] = None) -> List[str]:
    """Resolve a jordan_wigner_ordering argument (explicit list, or "tree") into a primitive mode fermionic ordering.

    :param jordan_wigner_ordering: An explicit list of primitive labels, or "tree" to reuse a topology's own leaf order
    :param tree_leaf_order: A topology's leaf label order, used when jordan_wigner_ordering="tree"
    :type tree_leaf_order: list[str]
    :param sysinfo: System information used to expand composite leaves into primitive labels, used when jordan_wigner_ordering="tree"
    :type sysinfo: SystemInfo, optional
    :return: The resolved per-primitive ordering
    :rtype: list[str]

    :raises ValueError: If jordan_wigner_ordering is None
    :raises NotImplementedError: If jordan_wigner_ordering="auto" (not yet implemented)
    """
    if jordan_wigner_ordering is None:
        raise ValueError("This model has fermionic content; jordan_wigner_ordering=[...] must be supplied (or 'tree' to reuse the topology's own leaf order). Automatic ordering estimation is not yet implemented - pass jordan_wigner_ordering='auto' to see the reserved error for that path.")
    if jordan_wigner_ordering == "tree":
        # A tree leaf's label may be a composite housing several primitives sharing
        # one physical leaf - a Liouville-promoted composite gains a "~" tilde
        # primitive alongside its original, and a multi-primitive bath composite
        # (e.g. pseudomode's i1/i2 pair) houses several sub-primitives - either way,
        # every primitive needs its own JW position, in the composite's own order.
        ordering = []
        for label in tree_leaf_order:
            if sysinfo is not None and label in sysinfo:
                ordering.extend(sysinfo.primitive_labels(label))
            else:
                ordering.append(label)
        return ordering
    if jordan_wigner_ordering == "auto":
        raise NotImplementedError("Automatic Jordan-Wigner ordering estimation is not yet implemented; pass an explicit ordering list, or 'tree' to reuse the topology leaf order.")
    return list(jordan_wigner_ordering)
