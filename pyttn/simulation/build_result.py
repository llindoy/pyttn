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

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from ..ttns.sop.labelled_SOP import lCSOP
from ..ttns.sop.labelled_sSOP import lSOP
from ..ttns.sop.system_information import SystemInfo
from ..ttns.ttns.topology_tree import TopoTree


@dataclass
class BuildResult:
    """Output of building a system (OQS or closed) for one method: generator + topology + supporting data.

    :param generator: The compiled Hamiltonian/Liouvillian
    :param system_modes: The system's modes
    :param topology: The tree topology
    :type topology: TopoTree
    :param capacity: The maximum bond dimension tree (equal to topology for non-adaptive builds)
    :type capacity: TopoTree
    :param site_map: Mapping from site label to physical mode index
    :type site_map: dict[str, int]
    :param baths: The raw bath objects, keyed by tag
    :type baths: dict[str, object]
    :param trace_state: Tr[op rho] via mel(op, A, trace_state), for Liouville OQS methods only
    :param jordan_wigner_ordering: The fermionic ordering used, if the model has fermionic content
    :type jordan_wigner_ordering: list[str], optional
    :param system_info: System information, if the model has fermionic content
    :type system_info: SystemInfo, optional
    :param backend: Compute backend this build's tensors target. (Default: "blas")
    :type backend: str, optional
    :param bath_leaf_labels: Each bath's expanded leaf labels in topology, used by MethodBuilder.build_generator
    :type bath_leaf_labels: dict[str, list[str]], optional
    :param nset: The multiset set-index size, for multiset builds only
    :type nset: int, optional
    :param set_mode_info: Which mode was promoted to the set index, for multiset builds only
    :type set_mode_info: tuple, optional
    :param promote_sysinfo: The SystemInfo a new observable should be promoted through, via multiset_observable
    :type promote_sysinfo: SystemInfo, optional
    :param hilbert_sysinfo: The pre-Liouville system+bath SystemInfo, for Liouville-family multiset builds only
    :type hilbert_sysinfo: SystemInfo, optional
    """

    generator: object
    system_modes: object
    topology: TopoTree
    capacity: TopoTree
    site_map: Dict[str, int]
    baths: Dict[str, object]
    trace_state: object = None
    jordan_wigner_ordering: Optional[List[str]] = None
    system_info: Optional[SystemInfo] = None
    backend: str = "blas"
    bath_leaf_labels: Dict[str, List[str]] = field(default_factory=dict)
    nset: Optional[int] = None
    set_mode_info: Optional[tuple] = None
    promote_sysinfo: Optional[SystemInfo] = None
    hilbert_sysinfo: Optional[SystemInfo] = None

    def jordan_wigner(self, op: Union[lSOP, lCSOP]) -> Union[lSOP, lCSOP]:
        """Jordan-Wigner transform a labelled operator (lSOP/lCSOP) using this build's ordering."""
        if self.jordan_wigner_ordering is None:
            raise ValueError("This build has no Jordan-Wigner ordering to reuse (non-fermionic model?).")
        return op.jordan_wigner(self.jordan_wigner_ordering, self.system_info, tol=1e-15)
