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
    # A plain keep_alive<0, 1>() on the path-based at() would register the
    # returned object as its own keep-alive patient whenever the path is
    # empty (at() returns *this in that case).  pybind11 clears an
    # instance's patients during that same instance's own deallocation, so
    # a self-patient is Py_CLEAR'd while already mid-teardown -- a
    # use-after-free.  Exercise the exact call pattern many times, forcing
    # collection in between, so a regression here has a chance to surface
    # rather than being masked by allocator reuse timing.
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
