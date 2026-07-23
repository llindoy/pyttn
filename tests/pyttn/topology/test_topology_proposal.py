import os

os.environ["OMP_NUM_THREADS"] = "1"

import networkx as nx
import numpy as np
import pytest

from pyttn.ttns.topology import (
    InteractionGraph,
    bridge_disconnected_components,
    build_topology_tree,
    connected_components,
    generate_spanning_tree,
    join_disconnected_components,
    propose_topology_from_graph,
)
from pyttn.ttns.topology.networkx_converter import convert_nx_to_tree


def _graph_from_matrix(labels, W):
    graph = InteractionGraph()
    for label in labels:
        graph.add_node(label)
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            if W[i, j] != 0:
                key = graph.add_edge(labels[i], labels[j])
                graph.edges[key]["weight"] += W[i, j]
    return graph


def test_connected_components_single_block():
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    comps = connected_components(W)
    assert comps == [[0, 1, 2]]


def test_connected_components_multiple_blocks():
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    comps = connected_components(W)
    assert comps == [[0, 1], [2, 3]]


def test_disconnected_weight_matrix_breaks_generate_spanning_tree():
    # documents the underlying failure this module exists to work around: a
    # disconnected weight matrix produces a spanning forest, not a tree.
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    nx_tree, root = generate_spanning_tree(W, root_index=0)
    assert not nx.is_tree(nx_tree)
    with pytest.raises(RuntimeError):
        convert_nx_to_tree(nx_tree, root)


def test_bridge_disconnected_components_connects_everything():
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    comps = connected_components(W)
    bridged = bridge_disconnected_components(W, comps)

    bridged_comps = connected_components(bridged)
    assert len(bridged_comps) == 1

    # the bridge weight should be far smaller than any real edge weight
    bridge_entries = bridged[bridged != 0][bridged[bridged != 0] < 1]
    assert bridge_entries.size > 0
    assert np.all(bridge_entries < 1e-3)


def test_build_topology_tree_single_node():
    tree = build_topology_tree(np.zeros((1, 1)), ["only"], generate_spanning_tree)
    assert tree.leaf_order() == ["only"]
    assert tree.tree.nleaves() == 1


def test_build_topology_tree_connected():
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    tree = build_topology_tree(W, ["a", "b", "c"], generate_spanning_tree)
    assert set(tree.leaf_order()) == {"a", "b", "c"}
    assert tree.tree.nleaves() == 3


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_join_disconnected_components(degree):
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    labels = ["a0", "a1", "b0", "b1"]
    comps = connected_components(W)

    tree = join_disconnected_components(comps, W, labels, generate_spanning_tree, degree)
    assert set(tree.leaf_order()) == set(labels)
    assert tree.tree.nleaves() == 4


def test_join_disconnected_components_invalid_degree_raises():
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    labels = ["a0", "a1", "b0", "b1"]
    comps = connected_components(W)
    with pytest.raises(ValueError):
        join_disconnected_components(comps, W, labels, generate_spanning_tree, 0)


@pytest.mark.parametrize(
    "degree,expected_paths",
    [
        # degree=1: C1(T1)(C2(T2)(C3(T3))) - a linear MPS backbone
        (1, {"t1": [0], "t2": [1, 0], "t3": [1, 1, 0]}),
        # degree=2: C1(C2(T1)(T2))(T3) - a balanced binary backbone
        (2, {"t1": [0, 0], "t2": [0, 1], "t3": [1]}),
        # degree=3: C1(T1)(T2)(T3) - everything fits under one entangling node
        (3, {"t1": [0], "t2": [1], "t3": [2]}),
    ],
)
def test_join_disconnected_components_matches_backbone_shape(degree, expected_paths):
    # three trivial single-node components, joined via brand-new entangling nodes
    # C1/C2/C3 (never reusing a component's own root as part of the backbone) -
    # see join_disconnected_components' docstring for the shapes.
    labels = ["t1", "t2", "t3"]
    W = np.zeros((3, 3))
    comps = connected_components(W)

    tree = join_disconnected_components(comps, W, labels, generate_spanning_tree, degree)
    assert tree.tree.nleaves() == 3
    assert tree.leaf_paths() == expected_paths


def test_join_disconnected_components_degree_2_is_balanced():
    # 7 fully disconnected single-node components joined with degree=2 via fresh
    # entangling nodes: this is exactly ntreeBuilder.mlmctdh_tree's own balanced
    # binary shape for 7 leaves - six at depth 3, one at depth 2.
    n = 7
    W = np.zeros((n, n))
    labels = [f"n{i}" for i in range(n)]
    comps = connected_components(W)

    tree = join_disconnected_components(comps, W, labels, generate_spanning_tree, 2)
    assert tree.tree.nleaves() == n
    depths = {label: len(path) for label, path in tree.leaf_paths().items()}
    assert sorted(depths.values()) == [2, 3, 3, 3, 3, 3, 3]


@pytest.mark.parametrize("disconnected_strategy,degree", [("weak_link", 1), ("join", 1), ("join", 2), ("join", 3)])
def test_propose_topology_from_graph_disconnected(disconnected_strategy, degree):
    labels = ["a0", "a1", "b0", "b1"]
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    graph = _graph_from_matrix(labels, W)

    tree = propose_topology_from_graph(graph, generate_spanning_tree, disconnected_strategy=disconnected_strategy, degree=degree)
    assert set(tree.leaf_order()) == set(labels)
    assert tree.tree.nleaves() == 4


def test_propose_topology_from_graph_connected():
    labels = ["a", "b", "c"]
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    graph = _graph_from_matrix(labels, W)

    tree = propose_topology_from_graph(graph, generate_spanning_tree)
    assert set(tree.leaf_order()) == set(labels)


def test_propose_topology_from_graph_unknown_strategy_raises():
    labels = ["a0", "a1", "b0", "b1"]
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    graph = _graph_from_matrix(labels, W)
    with pytest.raises(ValueError):
        propose_topology_from_graph(graph, generate_spanning_tree, disconnected_strategy="bogus")
