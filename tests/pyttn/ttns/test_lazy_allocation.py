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

"""Node-level tests for the optional ``allocate_full`` allocation policy.

``allocate_full=True`` (the default) is what pyTTN has always done: every node
allocates the capacity tree's shape at construction and never reallocates.
``allocate_full=False`` allocates only the node's initial occupied shape and
grows it geometrically - value preservingly - towards that same maximum as the
bonds grow.

These are the tests for the node/tree primitive itself: construction
capacities, the geometric growth sequence and its reallocation bound, contents
surviving a growth, copies not re-inflating a lazy tree, and the pickle round
trip (the policy is not archived; ``allocate_full`` is inferred from the
physical capacity and the growth factor returns to its default), plus the tree
level operations that go through the orthogonality engine -
``random``/``orthogonalise``/``normalise``/``truncate`` - which is the first
thing a lazy tree could not do at all before the engine was taught to follow
the allocation policy.  Running an actual algorithm sweep on a lazy tree needs
the environment and buffer sizing to follow it too and is tested separately.

Single-set node data is reached through ``A[i]``, never through
``A.node(i).data()``: the latter hands back a COPY of the node data, so a
resize through it would never reach the tree (see ``pyttn.testing``).  A
multiset node's data is a ``std::vector``, which pybind can only hand back as
a list, so it has no by-reference accessor at all and is only read here - see
``_node_data``.
"""

import copy
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import is_ms_ttn, ms_ttn, ntreeBuilder, ttn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import backends  # noqa: E402

N, DIM = 4, 8
CHI0, CHI = 2, 8
DEFAULT_GROWTH_FACTOR = 2.0


def _trees(chi0=CHI0, chi=CHI):
    """The (topology, capacity) pair every state here is built from.

    A fresh pair per call: the ttn constructor sanitises its inputs, and the
    ntree objects are cheap.
    """
    return (
        ntreeBuilder.mlmctdh_tree([DIM] * N, 2, chi0),
        ntreeBuilder.mlmctdh_tree([DIM] * N, 2, chi),
    )


def _state(backend, allocate_full, nset=None):
    topo, capacity = _trees()
    if nset is None:
        return ttn(
            topo,
            capacity,
            dtype=np.complex128,
            backend=backend,
            allocate_full=allocate_full,
        )
    return ms_ttn(
        nset,
        topo,
        capacity,
        dtype=np.complex128,
        backend=backend,
        allocate_full=allocate_full,
    )


def _node_data(A, i):
    """The node data of node ``i``.

    ``A[i]`` returns a live reference for a single-set tree.  For a multiset
    tree the node data is a ``std::vector``, which pybind hands back as a list
    - and ``__getitem__``'s ``keep_alive`` cannot attach to a list - so that
    one is reached through ``node(i).data()`` instead, which is read-only here.
    """
    if is_ms_ttn(A):
        return A.node(i).data()
    return A[i]


def _node_sizes(A):
    """The occupied element count of every node, summed over sets."""
    out = []
    for i in range(A.ntensors()):
        data = _node_data(A, i)
        if isinstance(data, list):
            out.append(sum(d.dimen(False) * d.hrank(False) for d in data))
        else:
            out.append(data.dimen(False) * data.hrank(False))
    return out


def _grow_target(cur, need, ceiling, f):
    """The Python mirror of ``ttns::capacity_policy::grow_target``."""
    if need <= cur:
        return cur
    geometric = need if cur == 0 else math.ceil(cur * max(f, 1.0))
    target = max(need, geometric)
    if ceiling != 0 and ceiling >= need:
        target = min(target, ceiling)
    return target


# ---------------------------------------------------------------------------
# (i) construction capacities and the policy accessors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
def test_lazy_construction_allocates_only_the_occupied_shape(backend):
    A = _state(backend, allocate_full=False)
    assert A.allocate_full is False
    assert A.total_capacity() == sum(_node_sizes(A))
    assert A.total_capacity() < A.total_max_capacity()
    assert A.node_capacities() == _node_sizes(A)


@pytest.mark.parametrize("backend", backends())
def test_full_construction_allocates_the_logical_maximum(backend):
    A = _state(backend, allocate_full=True)
    assert A.allocate_full is True
    assert A.total_capacity() == A.total_max_capacity()
    assert sum(A.node_capacities()) == A.total_capacity()
    # the default really is the full allocation
    B = ttn(*_trees(), dtype=np.complex128, backend=backend)
    assert B.allocate_full is True
    assert B.total_capacity() == B.total_max_capacity()
    assert B.total_capacity() == A.total_capacity()


@pytest.mark.parametrize("backend", backends())
def test_per_node_capacities_match_the_node_accessors(backend):
    for allocate_full in (True, False):
        A = _state(backend, allocate_full=allocate_full)
        caps = A.node_capacities()
        assert len(caps) == A.ntensors()
        for i in range(A.ntensors()):
            d = A[i]
            assert d.capacity() == caps[i]
            assert d.max_capacity() == d.max_dimen() * d.max_hrank()
            assert d.allocate_full() is allocate_full
            if allocate_full:
                assert d.capacity() == d.max_capacity()
            else:
                assert d.capacity() == d.dimen(False) * d.hrank(False)


@pytest.mark.parametrize("backend", backends())
def test_growth_factor_is_readable_writable_and_stamped_onto_every_node(backend):
    A = _state(backend, allocate_full=False)
    assert A.growth_factor == DEFAULT_GROWTH_FACTOR
    A.growth_factor = 1.5
    assert A.growth_factor == 1.5
    for i in range(A.ntensors()):
        assert A[i].growth_factor() == 1.5
    with pytest.raises(Exception):
        A.growth_factor = 0.5


@pytest.mark.parametrize("backend", backends())
def test_multiset_construction_capacities(backend):
    nset = 3
    lazy = _state(backend, allocate_full=False, nset=nset)
    full = _state(backend, allocate_full=True, nset=nset)
    assert lazy.allocate_full is False
    assert full.allocate_full is True
    assert lazy.total_capacity() == sum(_node_sizes(lazy))
    assert full.total_capacity() == full.total_max_capacity()
    assert lazy.total_capacity() < full.total_capacity()
    assert lazy.total_max_capacity() == full.total_max_capacity()
    assert lazy.node_capacities() == _node_sizes(lazy)
    lazy.growth_factor = 1.25
    assert lazy.growth_factor == 1.25


# ---------------------------------------------------------------------------
# (ii) geometric growth, its reallocation bound, and contents surviving it
# ---------------------------------------------------------------------------


def _growable_node(A):
    """Index of a node whose hierarchical rank can still grow.

    Deliberately keyed on the LOGICAL headroom (max_hrank > hrank) only: a
    fully allocated tree has capacity == max_capacity at every node by
    construction, so a physical-headroom test would find nothing there.
    """
    for i in range(A.ntensors()):
        d = A[i]
        if d.max_hrank() > d.hrank(False):
            return i
    raise AssertionError("no growable node in the test tree")


def _fill(node, tag):
    """Deterministic, shape-preserving content for a node (works on cuda too)."""
    d0, d1 = node.dimen(False), node.hrank(False)
    vals = (tag + np.arange(d0 * d1, dtype=np.float64)).reshape(d0, d1)
    node.set_matrix(np.ascontiguousarray(vals.astype(np.complex128)))


@pytest.mark.parametrize("backend", backends())
def test_growth_follows_the_geometric_capacity_sequence(backend):
    A = _state(backend, allocate_full=False)
    idx = _growable_node(A)

    dims = list(A[idx].dims())
    dimen = A[idx].dimen(False)
    h0 = A[idx].hrank(False)
    hmax = A[idx].max_hrank()
    ceiling = A[idx].max_capacity()
    factor = A.growth_factor
    initial = A[idx].capacity()

    observed = [initial]
    predicted = [initial]
    for hrank in range(h0 + 1, hmax + 1):
        predicted.append(_grow_target(predicted[-1], dimen * hrank, ceiling, factor))
        A[idx].resize(hrank, dims)
        observed.append(A[idx].capacity())
        assert A[idx].capacity() >= A[idx].dimen(False) * A[idx].hrank(False)

    assert observed == predicted
    assert observed[-1] <= ceiling

    nreallocations = sum(1 for a, b in zip(observed, observed[1:]) if b != a)
    assert nreallocations >= 1, "the test node must actually have to grow"
    assert nreallocations <= math.ceil(math.log(ceiling / initial) / math.log(factor))


@pytest.mark.parametrize("backend", backends())
def test_a_full_tree_never_reallocates_on_growth(backend):
    A = _state(backend, allocate_full=True)
    idx = _growable_node(A)
    caps = {A[idx].capacity()}
    dims = list(A[idx].dims())
    for hrank in range(A[idx].hrank(False) + 1, A[idx].max_hrank() + 1):
        A[idx].resize(hrank, dims)
        caps.add(A[idx].capacity())
    assert len(caps) == 1


def test_growth_preserves_the_node_contents_blas():
    """The value-preserving half of the growth primitive.

    blas only: on the cuda backend ``as_matrix()`` hands back a numpy-opaque
    device matrix, so the contents cannot be read back from python (see
    ``node_data_to_python``).
    """
    for allocate_full in (False, True):
        A = _state("blas", allocate_full=allocate_full)
        idx = _growable_node(A)
        dims = list(A[idx].dims())
        _fill(A[idx], 1.0)

        for hrank in range(A[idx].hrank(False) + 1, A[idx].max_hrank() + 1):
            before = np.array(A[idx].as_matrix(), copy=True).ravel()
            A[idx].resize(hrank, dims)
            # the previous as_matrix() array may have been invalidated by the
            # growth, so it is re-fetched here rather than reused
            after = np.array(A[idx].as_matrix(), copy=True).ravel()
            assert after.size >= before.size
            assert np.array_equal(after[: before.size], before)


def test_lazy_and_full_growth_agree_elementwise_blas():
    """A lazy tree and a full one carry the same values through the same growth."""
    lazy = _state("blas", allocate_full=False)
    full = _state("blas", allocate_full=True)
    idx = _growable_node(lazy)
    assert idx == _growable_node(full)
    dims = list(lazy[idx].dims())
    _fill(lazy[idx], 3.0)
    _fill(full[idx], 3.0)

    for hrank in range(lazy[idx].hrank(False) + 1, lazy[idx].max_hrank() + 1):
        n = lazy[idx].dimen(False) * lazy[idx].hrank(False)
        lazy[idx].resize(hrank, dims)
        full[idx].resize(hrank, dims)
        a = np.array(lazy[idx].as_matrix(), copy=True).ravel()[:n]
        b = np.array(full[idx].as_matrix(), copy=True).ravel()[:n]
        assert np.array_equal(a, b)
    assert lazy.total_capacity() < full.total_capacity()


# ---------------------------------------------------------------------------
# (iii) copies keep the policy and the capacity - no silent re-inflation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
def test_deepcopy_preserves_policy_and_capacity(backend):
    A = _state(backend, allocate_full=False)
    B = copy.deepcopy(A)
    # deepcopy reaches ttn_node_data's copy ASSIGNMENT operator (ttn_base::_assign_ttn
    # falls through to tree_base::operator=, which runs assignment_traits per node);
    # ttn(A) below reaches the same code through the ttn copy constructor.
    assert B.allocate_full is False
    assert B.total_capacity() == A.total_capacity()
    assert B.node_capacities() == A.node_capacities()
    assert B.total_max_capacity() == A.total_max_capacity()
    assert B.total_capacity() < B.total_max_capacity()


@pytest.mark.parametrize("backend", backends())
def test_copy_construction_preserves_policy_and_capacity(backend):
    A = _state(backend, allocate_full=False)
    B = ttn(A, dtype=np.complex128, backend=backend)
    assert B.allocate_full is False
    assert B.node_capacities() == A.node_capacities()

    F = _state(backend, allocate_full=True)
    G = ttn(F, dtype=np.complex128, backend=backend)
    assert G.allocate_full is True
    assert G.node_capacities() == F.node_capacities()


@pytest.mark.parametrize("backend", backends())
def test_multiset_deepcopy_preserves_policy_and_capacity(backend):
    A = _state(backend, allocate_full=False, nset=2)
    B = copy.deepcopy(A)
    assert B.allocate_full is False
    assert B.node_capacities() == A.node_capacities()


# ---------------------------------------------------------------------------
# (iv) pickle round trip - the policy is inferred, not archived
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
def test_pickle_round_trip_of_a_lazy_tree(backend):
    A = _state(backend, allocate_full=False)
    A.growth_factor = 1.5
    B = pickle.loads(pickle.dumps(A))

    assert B.node_capacities() == A.node_capacities()
    assert B.total_capacity() == A.total_capacity()
    assert B.total_max_capacity() == A.total_max_capacity()
    # inferred from the physical capacity, not read from the archive
    assert B.allocate_full is False
    # and the growth factor is not archived at all
    assert B.growth_factor == DEFAULT_GROWTH_FACTOR


@pytest.mark.parametrize("backend", backends())
def test_pickle_round_trip_of_a_full_tree(backend):
    A = _state(backend, allocate_full=True)
    B = pickle.loads(pickle.dumps(A))
    assert B.allocate_full is True
    assert B.node_capacities() == A.node_capacities()
    assert B.total_capacity() == B.total_max_capacity()
    assert B.growth_factor == DEFAULT_GROWTH_FACTOR


@pytest.mark.parametrize("backend", backends())
def test_pickle_round_trip_of_a_grown_lazy_tree(backend):
    """A partly grown lazy tree round trips at its grown capacity."""
    A = _state(backend, allocate_full=False)
    idx = _growable_node(A)
    dims = list(A[idx].dims())
    A[idx].resize(A[idx].hrank(False) + 1, dims)
    grown = A.node_capacities()
    assert A.total_capacity() < A.total_max_capacity()

    B = pickle.loads(pickle.dumps(A))
    assert B.node_capacities() == grown
    assert B.allocate_full is False


@pytest.mark.parametrize("backend", backends())
def test_multiset_pickle_round_trip_of_a_lazy_tree(backend):
    A = _state(backend, allocate_full=False, nset=2)
    B = pickle.loads(pickle.dumps(A))
    assert B.allocate_full is False
    assert B.node_capacities() == A.node_capacities()
    assert B.growth_factor == DEFAULT_GROWTH_FACTOR


# ---------------------------------------------------------------------------
# (v) orthogonalisation, normalisation and truncation on a lazy tree
# ---------------------------------------------------------------------------
#
# Everything below goes through the orthogonality engine, which is what U2
# taught to follow the allocation policy: its workspaces used to be sized from
# the LOGICAL maxima through as_rank_2(true)/as_rank_3(true), and those views
# go through reinterpret_capacity, whose assert an under-allocated node fails.
# A lazy tree could not be orthogonalised (nor even randomised - random() runs
# a leaf-to-root decomposition of its own) before that fix.
#
# matrix_element is deliberately NOT called on a lazy tree here: its buffers
# are still sized from the logical maxima until the environment/buffer units
# land.

SEED = 11


def _seeded_pair(backend, seed=SEED):
    """A lazy and a fully allocated tree holding the same random state.

    Same backend, same seed and the same sequence of draws (the allocation
    policy changes no RNG call), so the two states agree to round-off.  They
    are not bit-identical in general: the svd work space passed to lapack as
    LWORK is the buffer the engine happens to hold, and the lazy tree's is
    smaller, which can move the last bits of a decomposition.
    """
    lazy = _state(backend, allocate_full=False)
    full = _state(backend, allocate_full=True)
    for A in (lazy, full):
        A.set_seed(seed)
        A.random()
    return lazy, full


def _node_matrices(A):
    """Every node's matricised tensor, as numpy arrays (blas only)."""
    return [np.array(A[i].as_matrix(), copy=True) for i in range(A.ntensors())]


def _assert_nodes_agree(lazy, full, tol=1e-12):
    a, b = _node_matrices(lazy), _node_matrices(full)
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.shape == y.shape, f"node {i}: {x.shape} != {y.shape}"
        assert np.max(np.abs(x - y)) < tol, f"node {i}: max|lazy-full| too large"


def _assert_not_reinflated(A, caps_before):
    """The lazy tree stayed lazy: capacities may only grow, and not to the max."""
    caps = A.node_capacities()
    assert len(caps) == len(caps_before)
    for c, c0 in zip(caps, caps_before):
        assert c >= c0
    assert A.total_capacity() < A.total_max_capacity()


@pytest.mark.parametrize("backend", backends())
def test_lazy_tree_orthogonalises_and_normalises(backend):
    A = _state(backend, allocate_full=False)
    caps = A.node_capacities()

    # random() itself runs a leaf-to-root decomposition through the engine
    A.set_seed(SEED)
    A.random()
    A.orthogonalise()
    A.normalise()

    assert A.is_orthogonalised()
    assert abs(A.norm() - 1.0) < 1e-12
    assert A.allocate_full is False
    _assert_not_reinflated(A, caps)


@pytest.mark.parametrize("backend", backends())
def test_lazy_tree_truncates(backend):
    A = _state(backend, allocate_full=False)
    caps = A.node_capacities()
    A.set_seed(SEED)
    A.random()

    A.truncate(tol=1e-10)
    A.normalise()
    assert abs(A.norm() - 1.0) < 1e-12

    # and the same again with an explicit bond dimension cap, which drives the
    # apply_with_truncation set_matrix + set_dim path in both directions
    hranks = [A[i].hrank(False) for i in range(A.ntensors())]
    A.truncate(nchi=CHI0)
    A.normalise()
    assert abs(A.norm() - 1.0) < 1e-12
    # a bond may only have been narrowed by the cap (never widened, beyond the
    # decomposition engine's own floor of 2 on a bond it would otherwise drop
    # entirely)
    for i in range(A.ntensors()):
        assert A[i].hrank(False) <= max(hranks[i], 2)

    assert A.allocate_full is False
    _assert_not_reinflated(A, caps)


@pytest.mark.parametrize("backend", backends())
def test_lazy_multiset_tree_orthogonalises_and_normalises(backend):
    A = _state(backend, allocate_full=False, nset=2)
    caps = A.node_capacities()

    A.set_seed(SEED)
    A.random()
    A.orthogonalise()
    A.normalise()

    assert abs(A.norm() - 1.0) < 1e-12
    assert A.allocate_full is False
    _assert_not_reinflated(A, caps)


@pytest.mark.parametrize("backend", backends())
def test_lazy_multiset_tree_truncates(backend):
    A = _state(backend, allocate_full=False, nset=2)
    caps = A.node_capacities()
    A.set_seed(SEED)
    A.random()

    A.truncate(tol=1e-10)
    A.normalise()
    assert abs(A.norm() - 1.0) < 1e-12
    assert A.allocate_full is False
    _assert_not_reinflated(A, caps)


def test_lazy_and_full_orthogonalisation_agree_blas():
    """The lazy tree computes the same state as the fully allocated one."""
    lazy, full = _seeded_pair("blas")
    _assert_nodes_agree(lazy, full)

    for A in (lazy, full):
        A.orthogonalise(force=True)
        A.normalise()

    assert abs(lazy.norm() - full.norm()) < 1e-12
    _assert_nodes_agree(lazy, full)

    a = np.array(lazy.todense(), copy=True)
    b = np.array(full.todense(), copy=True)
    assert a.shape == b.shape
    assert np.max(np.abs(a - b)) < 1e-12

    assert lazy.total_capacity() < full.total_capacity()


def test_lazy_and_full_truncation_agree_blas():
    lazy, full = _seeded_pair("blas")
    for A in (lazy, full):
        A.truncate(tol=1e-10)
        A.normalise()

    _assert_nodes_agree(lazy, full)
    a = np.array(lazy.todense(), copy=True)
    b = np.array(full.todense(), copy=True)
    assert np.max(np.abs(a - b)) < 1e-12
    assert lazy.total_capacity() < lazy.total_max_capacity()


def test_lazy_orthogonality_workspace_is_not_sized_from_the_maximum_blas():
    """The engine really is sized lazily, not just tolerated.

    A lazy tree's workspaces are allocated from the CURRENT node shapes, so a
    tree built at chi0 in a much larger capacity tree must still be lazy after
    a full orthogonalisation - the check that would fail if the fix had been to
    keep sizing the workspace from the logical maxima and simply allocate the
    nodes fully on demand.
    """
    A = _state("blas", allocate_full=False)
    A.set_seed(SEED)
    A.random()
    A.orthogonalise(force=True)
    A.normalise()
    assert A.total_capacity() == sum(_node_sizes(A))
