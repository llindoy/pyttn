import gc

import numpy as np

from pyttn.ttnpp import ntree
from pyttn.ttns.topology import build_topology_tree, generate_spanning_tree


def test_at_empty_path_returns_self():
    t = ntree("0")
    t().insert(1)
    root = t()
    assert root.at([]) is root
    assert root[[]] is root


def test_at_empty_path_does_not_register_self_as_keep_alive_patient():
    # Repeated at() with an empty path, collecting in between, must not use a freed object.
    for _ in range(200):
        t = ntree("0")
        t().insert(1)
        t().insert(2)
        root = t()
        same = root.at([])
        assert same is root
        del root
        del same
        del t
        gc.collect()


def test_convert_nx_to_tree_repeated_builds_survive_gc():
    # This mirrors convert_nx_to_tree's actual call pattern
    # (res().at(path).insert(child)), which hits the empty-path case on
    # the very first edge since node_dict[root_ind] starts as [].
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    labels = ["a", "b", "c"]
    for _ in range(50):
        topo_tree = build_topology_tree(W, labels, generate_spanning_tree)
        assert set(topo_tree.leaf_order()) == set(labels)
        del topo_tree
        gc.collect()
