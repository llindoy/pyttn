import os

os.environ["OMP_NUM_THREADS"] = "1"

import gc

import numpy as np
import pytest

from pyttn import (
    SOP,
    multiset_SOP,
    ms_ttn,
    ntreeBuilder,
    operator_dictionary,
    site_operator,
    sOP,
    ttn,
)
from pyttn.ttns.sop import sSOP, multiset_sSOP

# Regression coverage for a class of pybind11 lifetime bug: methods that returned a *reference*
# into a parent C++ object's own internals (py::return_value_policy::reference) without a
# py::keep_alive<0, 1>() to keep that parent alive for as long as Python holds the returned
# reference. Before the fix, each case below reliably segfaulted (not intermittently - every
# single time) once the parent object was garbage collected while the child reference was still
# held. See feedback_pybind_multiset_ttn_gotchas / feedback_pybind11_base_class_binding memory.
#
# Each test's shape is the same: build a short-lived parent inside a helper function, return only
# a reference obtained from it, let the parent go out of scope and force gc.collect(), then use
# the still-held reference - this must not crash and must still report sane values.

N = 3
CHI = 4


def test_ntree_child_outlives_parent():
    def get_child():
        tree = ntreeBuilder.mps_tree([2] * N, CHI)
        return tree[0]

    child = get_child()
    gc.collect()
    assert child.depth() == 1


def test_ntree_at_outlives_parent():
    def get_node():
        tree = ntreeBuilder.mps_tree([2] * N, CHI)
        return tree.at([0])

    node = get_node()
    gc.collect()
    assert node.depth() == 1


def test_ntree_root_outlives_parent():
    def get_root():
        tree = ntreeBuilder.mps_tree([2] * N, CHI)
        return tree.root()

    root = get_root()
    gc.collect()
    assert root.is_root()


def test_ntree_node_parent_outlives_child():
    def get_grandparent():
        tree = ntreeBuilder.mps_tree([2] * N, CHI)
        return tree[0].parent()

    gp = get_grandparent()
    gc.collect()
    assert gp.is_root()


def test_ttn_node_outlives_parent():
    def get_node():
        topo = ntreeBuilder.mps_tree([2] * N, CHI)
        A = ttn(topo, dtype=np.complex128)
        A.random()
        return A.node(0)

    node = get_node()
    gc.collect()
    assert node.is_root()


def test_ttn_child_outlives_parent():
    def get_child():
        topo = ntreeBuilder.mps_tree([2] * N, CHI)
        A = ttn(topo, dtype=np.complex128)
        A.random()
        return A.node(0).child(0)

    child = get_child()
    gc.collect()
    assert child.is_leaf() or child.nmodes() >= 0


def test_ttn_getitem_data_outlives_parent():
    def get_data():
        topo = ntreeBuilder.mps_tree([2] * N, CHI)
        A = ttn(topo, dtype=np.complex128)
        A.random()
        return A[0]

    data = get_data()
    gc.collect()
    assert data.hrank(False) >= 1


def test_ms_ttn_node_outlives_parent():
    def get_node():
        topo = ntreeBuilder.mps_tree([2] * N, CHI)
        A = ms_ttn(2, topo, dtype=np.complex128)
        A.random()
        return A.node(0)

    node = get_node()
    gc.collect()
    assert node.is_root()


def test_ms_ttn_child_outlives_parent():
    def get_child():
        topo = ntreeBuilder.mps_tree([2] * N, CHI)
        A = ms_ttn(2, topo, dtype=np.complex128)
        A.random()
        return A.node(0).child(0)

    child = get_child()
    gc.collect()
    assert child.is_leaf() or child.nmodes() >= 0


def test_multiset_sop_getitem_outlives_parent():
    def get_term():
        H = multiset_SOP(2, N)
        H[0, 0] += -1.0 * sOP("sx", 0)
        H[0, 1] += -0.5
        return H[0, 0]

    term = get_term()
    gc.collect()
    assert term.nterms() >= 1


def test_sop_getitem_outlives_parent():
    def get_term():
        h = SOP(N)
        h += -1.0 * sOP("sx", 0)
        h += -1.0 * sOP("sz", 0) * sOP("sz", 1)
        sop_terms = sSOP(N)
        sop_terms += sOP("sx", 0)
        return sop_terms[0]

    term = get_term()
    gc.collect()
    assert term is not None


def test_multiset_ssop_getitem_outlives_parent():
    def get_term():
        H = multiset_sSOP(2, N)
        H[0, 0] += sOP("sx", 0)
        return H[0, 0]

    term = get_term()
    gc.collect()
    assert term is not None


def test_operator_dictionary_getitem_returns_independent_dict():
    # operator_dictionary's __getitem__ converts its C++ elem_type (a std::unordered_map) to a
    # native Python dict via pybind11's STL caster, which always copies by value regardless of
    # the declared return_value_policy - unlike the other cases in this file, there is no
    # reference into the parent's own memory here to keep alive (and a python dict cannot be
    # weak-referenced, so py::keep_alive is not even applicable to this binding - confirmed by
    # trying it, which raises "cannot create weak reference to 'dict' object" at call time).
    def get_elem():
        ops = operator_dictionary(N)
        sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        ops.insert(0, "SpinX", site_operator(sx, optype="matrix", mode=0))
        return ops[0]

    elem = get_elem()
    gc.collect()
    assert "SpinX" in elem
