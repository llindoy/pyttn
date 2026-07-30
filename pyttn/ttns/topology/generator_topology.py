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

from typing import Callable, Optional

from ..sop.labelled_SOP import lCSOP
from ..sop.system_information import SystemInfo
from ..ttns.topology_tree import TopoTree
from .cluster_modes import cluster_modes_graph
from .interaction_graph import build_interaction_graph
from .spanning_tree import generate_spanning_tree
from .topology_proposal import propose_topology_from_graph


def propose_topology_for_generator(system_info: SystemInfo, system_generator: lCSOP, tree_generator: Callable = generate_spanning_tree, cluster_max_lhd: Optional[int] = None, disconnected_strategy: str = "weak_link", degree: int = 1, bridge_weight: Optional[float] = None, **tree_kwargs) -> TopoTree:
    """Propose a tree topology for a labelled generator, by building a weighted interaction graph and constructing a tree from it.

    :param system_info: System information describing the modes system_generator acts on
    :type system_info: SystemInfo
    :param system_generator: Labelled generator (Hamiltonian/Liouvillian) to propose a topology for
    :type system_generator: lCSOP
    :param tree_generator: A function used to construct a tree from a weight matrix, defaults to :func:`generate_spanning_tree`
    :type tree_generator: Callable, optional
    :param cluster_max_lhd: Cluster composite modes so no leaf exceeds this local Hilbert-space dimension.
    :type cluster_max_lhd: int, optional
    :param disconnected_strategy: How to handle a disconnected interaction graph
    :type disconnected_strategy: {"weak_link", "join"}, optional
    :param degree: Degree of tree used when joining disconnected subgraphs
    :type degree: int, optional
    :param bridge_weight: Edge weight used to bridge components when ``disconnected_strategy="weak_link"``
    :type bridge_weight: float, optional
    :param `**tree_kwargs`: Additional keyword arguments forwarded to ``tree_generator``
    :return: A labelled topology tree covering the system composite modes
    :rtype: TopoTree
    """
    sysinfo = system_info
    if cluster_max_lhd is not None:
        sysinfo = cluster_modes_graph(system_generator, sysinfo, max_lhd=cluster_max_lhd)

    graph = build_interaction_graph(system_generator, sysinfo)

    return propose_topology_from_graph(graph, tree_generator, disconnected_strategy=disconnected_strategy, degree=degree, bridge_weight=bridge_weight, **tree_kwargs)
