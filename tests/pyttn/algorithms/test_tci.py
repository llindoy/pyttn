import itertools
import os
import random as _random

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import TCI, pivot_strategy, ttn

# Python port of the native C++ regression suites for tree_cross_interpolation
# (src/tci_test.cpp, src/tci_random_tree_test.cpp), exercised through the
# pybind11 bindings (pyttn.TCI / pyttn.ttnpp.tci_complex / tci_real) rather
# than the raw C++ API.  See ttnpp/ttns_lib/ttn/ttnAlgebra/tree_cross_interpolation.hpp
# for the algorithm itself.

try:
    from pyttn.ttnpp import tci_real  # noqa: F401

    _real_import = True
except ImportError:
    _real_import = False


def _contract_ttn_at(A: ttn, idx):
    """Independent bottom-up contraction of a ttn at a fixed multi-index idx
    (leaf order = DFS/child order, matching A.mode_dimensions()), without
    densifying - deliberately not reusing tree_cross_interpolation's own
    sample_error/approx_value machinery, so ground truth and the feature
    under test do not share a bug."""
    leaf_counter = [0]

    def rec(node):
        d = node.data()
        if node.is_leaf():
            s = idx[leaf_counter[0]]
            leaf_counter[0] += 1
            mat = np.asarray(d.as_matrix())
            return mat[s, :]
        r = d.hrank(False)
        nmodes = d.nmodes()
        childvecs = [rec(node.child(c)) for c in range(nmodes)]
        mat = np.asarray(d.as_matrix()).reshape([len(cv) for cv in childvecs] + [r])
        out = childvecs[0]
        out = np.tensordot(out, mat, axes=([0], [0]))
        for cv in childvecs[1:]:
            out = np.tensordot(cv, out, axes=([0], [0]))
        return out

    return rec(A.node(0))[0]


def _dense_reconstruction_error(f, dims, A_reconstructed: ttn):
    """Brute-force compare f against A_reconstructed.todense() over the full
    grid (only used for small tensors - see the random-tree tests below for
    the large-tensor, sample_error-only equivalent)."""
    dense = np.asarray(A_reconstructed.todense()).reshape(dims)
    maxerr = 0.0
    for idx in itertools.product(*(range(d) for d in dims)):
        maxerr = max(maxerr, abs(f(list(idx)) - dense[idx]))
    return maxerr


# ---------------------------------------------------------------------------
# rank-1 (fully separable) function on an MPS chain
# ---------------------------------------------------------------------------
def test_tci_rank1_mps():
    rng = np.random.default_rng(1)
    dims = [3, 4, 3, 5]
    g = [rng.normal(size=d) + 1j * rng.normal(size=d) for d in dims]

    def f(idx):
        val = 1.0 + 0j
        for i, x in zip(idx, g):
            val *= x[i]
        return val

    # root -> [leaf(3), node -> [leaf(4), node -> [leaf(3), leaf(5)]]]
    prototype = ttn("(1(1(3))(1(1(4))(1(1(3))(1(5)))))", dtype=complex)
    tci = TCI(prototype, f, tol=1e-12, n_random_pivots=4, max_sweeps=10, seed=2)
    tci.run()

    ranks = tci.bond_dimensions()
    assert all(v == 1 for v in ranks.values()), f"expected every bond dim == 1, got {ranks}"

    A = tci.construct()
    err = _dense_reconstruction_error(f, dims, A)
    assert err < 1e-8


# ---------------------------------------------------------------------------
# exact recovery on a hand-built, genuinely n-ary, non-uniform topology
# (root has 3 children; one child itself has 2 children) - the same scenario
# verified against the numpy derivation prototype before implementation.
# ---------------------------------------------------------------------------
def test_tci_mixed_arity_exact_recovery():
    rng = np.random.default_rng(20260810)
    rA, rB, rL1, rL2, rC = 2, 3, 2, 3, 2
    nA, nL1, nL2, nC = 4, 3, 3, 5

    def rt(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    coreA, coreL1, coreL2, coreC = rt(nA, rA), rt(nL1, rL1), rt(nL2, rL2), rt(nC, rC)
    coreB = rt(rL1, rL2, rB)
    coreRoot = rt(rA, rB, rC)

    def f(idx):
        a_i, l1_i, l2_i, c_i = idx
        b = np.einsum("i,j,ijk->k", coreL1[l1_i], coreL2[l2_i], coreB)
        return complex(np.einsum("i,k,l,ikl->", coreA[a_i], b, coreC[c_i], coreRoot))

    prototype = ttn("(1(1(4))(1(1(3))(1(3)))(1(5)))", dtype=complex)
    tci = TCI(prototype, f, tol=1e-10, n_random_pivots=0, max_sweeps=15, nesting_sweeps=3, seed=1)
    converged = tci.run()
    assert converged

    ranks = sorted(tci.bond_dimensions().values())
    assert ranks == sorted([rA, rB, rL1, rL2, rC])

    A = tci.construct()
    err = _dense_reconstruction_error(f, [nA, nL1, nL2, nC], A)
    assert err < 1e-8

    serr = tci.sample_error(50)
    assert serr < 1e-8

    assert tci.nfunction_evaluations() < nA * nL1 * nL2 * nC


# ---------------------------------------------------------------------------
# self-recovery: build a random ttn with prescribed bond dimensions, define f
# as its own evaluation, and check TCI recovers it exactly.
# ---------------------------------------------------------------------------
def test_tci_self_recovery():
    truth = ttn("(1(2(4))(3(2(3))(2(3)))(2(3)))", dtype=complex)
    truth.random()

    def f(idx):
        return _contract_ttn_at(truth, idx)

    prototype = ttn("(1(1(4))(1(1(3))(1(3)))(1(3)))", dtype=complex)
    tci = TCI(prototype, f, tol=1e-11, n_random_pivots=6, max_sweeps=15, nesting_sweeps=2, seed=3)
    converged = tci.run()
    assert converged

    ranks = sorted(tci.bond_dimensions().values())
    assert ranks == sorted([2, 3, 2, 2, 2])

    serr = tci.sample_error(100)
    assert serr < 1e-8


# ---------------------------------------------------------------------------
# tol / nbond semantics on a sum-of-5-separable-terms function
# ---------------------------------------------------------------------------
def test_tci_tol_nbond_semantics():
    rng = np.random.default_rng(7)
    dims = [6, 6, 6]
    true_rank = 5
    g = [[rng.normal(size=d) + 1j * rng.normal(size=d) for d in dims] for _ in range(true_rank)]

    def f(idx):
        val = 0.0 + 0j
        for t in range(true_rank):
            term = 1.0 + 0j
            for i, gi in zip(idx, g[t]):
                term *= gi[i]
            val += term
        return val

    prototype = ttn("(1(1(6))(1(6))(1(6)))", dtype=complex)

    tci_loose = TCI(prototype, f, tol=1e-2, n_random_pivots=4, max_sweeps=10, seed=11)
    tci_loose.run()
    tci_tight = TCI(prototype, f, tol=1e-12, n_random_pivots=6, max_sweeps=15, seed=11)
    tci_tight.run()
    tci_capped = TCI(prototype, f, tol=1e-12, n_random_pivots=6, max_sweeps=15, seed=11, nbond=2)
    tci_capped.run()

    max_loose = max(tci_loose.bond_dimensions().values())
    max_tight = max(tci_tight.bond_dimensions().values())
    max_capped = max(tci_capped.bond_dimensions().values())

    assert max_tight >= max_loose
    assert max_tight == true_rank
    assert max_capped <= 2

    assert tci_tight.sample_error(50) < 1e-8


# ---------------------------------------------------------------------------
# real (non-complex) dtype, if this build was configured with real ttn support
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _real_import, reason="This build does not include real-dtype ttn support (BUILD_REAL_TTN).")
def test_tci_real_dtype():
    rng = np.random.default_rng(5)
    dims = [3, 3, 4]
    g = [rng.normal(size=d) for d in dims]

    def f(idx):
        val = 1.0
        for i, x in zip(idx, g):
            val *= x[i]
        return val

    prototype = ttn("(1(1(3))(1(3))(1(4)))", dtype=float)
    tci = TCI(prototype, f, tol=1e-12, n_random_pivots=4, max_sweeps=10, seed=9)
    tci.run()
    assert tci.sample_error(30) < 1e-8


# ---------------------------------------------------------------------------
# random, at-most-ternary tree topologies + tensors far too large to
# enumerate densely - correctness checked via sample_error() only (which
# itself contracts bottom-up, never densifying).
# ---------------------------------------------------------------------------
class _RandomTernaryTree:
    def __init__(self, seed, max_leaves, max_depth, leaf_min_dim, leaf_max_dim, target_bond):
        self.rng = _random.Random(seed)
        self.max_leaves = max_leaves
        self.max_depth = max_depth
        self.leaf_min_dim = leaf_min_dim
        self.leaf_max_dim = leaf_max_dim
        self.target_bond = target_bond
        self.leaves_made = 0
        self.max_arity_seen = 0

    def _gen(self, depth):
        force_leaf = depth >= self.max_depth or self.leaves_made >= self.max_leaves
        random_leaf = (
            depth >= 2
            and self.leaves_made >= self.max_leaves // 2
            and self.rng.random() < 0.25
        )
        if force_leaf or random_leaf:
            dim = self.rng.randint(self.leaf_min_dim, self.leaf_max_dim)
            self.leaves_made += 1
            return f"(1({dim}))", f"({self.target_bond}({dim}))"
        arity = self.rng.randint(1, 3)
        self.max_arity_seen = max(self.max_arity_seen, arity)
        placeholder, truth = "(1", f"({self.target_bond}"
        c = 0
        while c < arity and self.leaves_made < self.max_leaves:
            pf, tf = self._gen(depth + 1)
            placeholder += pf
            truth += tf
            c += 1
        return placeholder + ")", truth + ")"

    def generate(self):
        self.leaves_made = 0
        self.max_arity_seen = 0
        root_arity = self.rng.randint(2, 3)
        placeholder, truth = "(1", "(1"
        c = 0
        while c < root_arity and self.leaves_made < self.max_leaves:
            pf, tf = self._gen(1)
            placeholder += pf
            truth += tf
            c += 1
        self.max_arity_seen = max(self.max_arity_seen, root_arity)
        return placeholder + ")", truth + ")"


def _run_one_random_tree(seed, max_leaves, max_depth, leaf_min_dim, leaf_max_dim, target_bond):
    gen = _RandomTernaryTree(seed, max_leaves, max_depth, leaf_min_dim, leaf_max_dim, target_bond)
    placeholder_topo = truth_topo = None
    for attempt in range(50):
        gen.rng = _random.Random(seed + attempt * 7919)
        placeholder_topo, truth_topo = gen.generate()
        if gen.leaves_made >= (max_leaves * 3) // 4:
            break

    assert gen.max_arity_seen <= 3
    assert gen.leaves_made >= (max_leaves * 3) // 4

    truth = ttn(truth_topo, dtype=complex)
    truth.random()

    tensor_size = 1
    for d in truth.mode_dimensions():
        tensor_size *= d

    def f(idx):
        return _contract_ttn_at(truth, idx)

    prototype = ttn(placeholder_topo, dtype=complex)
    tci = TCI(
        prototype,
        f,
        tol=1e-10,
        n_random_pivots=2 * target_bond + 2,
        max_sweeps=20,
        nesting_sweeps=2,
        seed=seed + 1000,
    )
    converged = tci.run()
    assert converged

    ranks = tci.bond_dimensions()
    assert all(v == target_bond for v in ranks.values()), ranks

    serr = tci.sample_error(200)
    assert serr < 1e-8, f"seed {seed}: sample_error={serr}"

    assert tci.nfunction_evaluations() < tensor_size

    return tensor_size, tci.nfunction_evaluations()


@pytest.mark.parametrize(
    "seed, max_leaves, max_depth, leaf_min_dim, leaf_max_dim, target_bond",
    [
        (101, 6, 3, 4, 6, 2),
        (202, 8, 4, 4, 7, 2),
        (303, 10, 4, 5, 8, 2),
        (404, 8, 3, 5, 9, 3),
        (505, 12, 5, 4, 6, 2),
        (606, 9, 4, 6, 10, 3),
    ],
)
def test_tci_random_ternary_tree_large_tensor(seed, max_leaves, max_depth, leaf_min_dim, leaf_max_dim, target_bond):
    tensor_size, nfeval = _run_one_random_tree(seed, max_leaves, max_depth, leaf_min_dim, leaf_max_dim, target_bond)
    # sanity: this parametrisation should indeed be exercising "large" tensors
    # for at least some seeds (the largest configurations run into the tens
    # of millions of entries) - not asserted per-seed since small trees are
    # allowed to occur, just used to document intent.
    assert tensor_size >= 1


def test_tci_pivot_strategy_rook_vs_full_agree():
    rng = np.random.default_rng(55)
    dims = [4, 4, 4, 4]
    rank = 3
    g = [[rng.normal(size=d) + 1j * rng.normal(size=d) for d in dims] for _ in range(rank)]

    def f(idx):
        val = 0.0 + 0j
        for t in range(rank):
            term = 1.0 + 0j
            for i, gi in zip(idx, g[t]):
                term *= gi[i]
            val += term
        return val

    prototype = ttn("(1(1(4))(1(1(4))(1(4)))(1(4)))", dtype=complex)

    tci_full = TCI(prototype, f, tol=1e-11, n_random_pivots=6, max_sweeps=15, seed=8, search=pivot_strategy.full)
    tci_full.run()
    tci_rook = TCI(prototype, f, tol=1e-11, n_random_pivots=6, max_sweeps=15, seed=8, search=pivot_strategy.rook)
    tci_rook.run()

    assert max(tci_full.bond_dimensions().values()) == rank
    assert max(tci_rook.bond_dimensions().values()) == rank
    assert tci_full.sample_error(30) < 1e-8
    assert tci_rook.sample_error(30) < 1e-8


def test_tci_zero_function():
    prototype = ttn("(1(1(3))(1(1(4))(1(2))))", dtype=complex)
    tci = TCI(prototype, lambda idx: 0.0, n_random_pivots=2, max_sweeps=3)
    tci.run()
    A = tci.construct()
    assert np.max(np.abs(np.asarray(A.todense()))) == 0.0


# ---------------------------------------------------------------------------
# global pivot insertion on a branch-only interior: inserting enough points of
# a random ttn gives every edge its exact rank without random enrichment
# ---------------------------------------------------------------------------
def test_tci_insert_global_pivots_branch_tree():
    topo = "(1(1(1(1(4))(1(4)))(1(1(4))(1(4))))(1(1(1(4))(1(4)))(1(1(4))(1(4)))))"
    truth = ttn(topo[:2] + topo[2:].replace("(1", "(3"), dtype=complex, collapse_bond_matrices=False)
    truth.random()

    def f(idx):
        return _contract_ttn_at(truth, idx)

    prototype = ttn(topo, dtype=complex, collapse_bond_matrices=False)
    tci = TCI(prototype, f, tol=1e-12, n_random_pivots=0, max_sweeps=4, seed=4)
    rng = np.random.default_rng(4)
    for _ in range(6):
        tci.insert_global_pivot([int(i) for i in rng.integers(0, 4, size=8)])
    tci.run()

    assert sorted(tci.bond_dimensions().values()) == [3] * 14
    assert tci.sample_error(100) < 1e-8


# ---------------------------------------------------------------------------
# the global error search alone (no random enrichment) finds the exact ranks of
# a random ttn on a branch-only interior, and the narrow features of a sum of
# localised gaussians that uniform sampling never hits
# ---------------------------------------------------------------------------
def test_tci_global_search_branch_tree():
    topo = "(1(1(1(1(5))(1(5)))(1(1(5))(1(5))))(1(1(1(5))(1(5)))(1(1(5))(1(5)))))"
    truth = ttn(topo[:2] + topo[2:].replace("(1", "(4"), dtype=complex, collapse_bond_matrices=False)
    truth.random()

    def f(idx):
        return _contract_ttn_at(truth, idx)

    prototype = ttn(topo, dtype=complex, collapse_bond_matrices=False)
    tci = TCI(prototype, f, tol=1e-12, seed=5)
    assert tci.run()
    assert sorted(tci.bond_dimensions().values()) == [4] * 14
    assert tci.sample_error(100) < 1e-8


def test_tci_global_search_localised_gaussians():
    rng = np.random.default_rng(6)
    nleaf, d = 8, 8
    centres = [rng.integers(0, d, size=nleaf) for _ in range(2)]

    def f(idx):
        x = np.asarray(idx)
        return sum(np.exp(-np.sum((x - c) ** 2) / 2.0) for c in centres)

    topo = "(1(1(1(1(8))(1(8)))(1(1(8))(1(8))))(1(1(1(8))(1(8)))(1(1(8))(1(8)))))"
    prototype = ttn(topo, dtype=complex, collapse_bond_matrices=False)
    tci = TCI(prototype, f, tol=1e-10, seed=6)
    tci.run()
    A = tci.construct()
    for c in centres:
        for _ in range(10):
            x = [int(v) for v in np.clip(c + rng.integers(-1, 2, size=nleaf), 0, d - 1)]
            assert abs(_contract_ttn_at(A, x) - f(x)) < 1e-8


def test_tci_spare_pivots_branch_tree():
    topo = "(1(1(1(1(5))(1(5)))(1(1(5))(1(5))))(1(1(1(5))(1(5)))(1(1(5))(1(5)))))"
    truth = ttn(topo[:2] + topo[2:].replace("(1", "(4"), dtype=complex, collapse_bond_matrices=False)
    truth.random()

    def f(idx):
        return _contract_ttn_at(truth, idx)

    prototype = ttn(topo, dtype=complex, collapse_bond_matrices=False)
    tci = TCI(prototype, f, tol=1e-12, seed=7, pool_size=2)
    assert tci.run()
    assert sorted(tci.bond_dimensions().values()) == [4] * 14
    assert tci.sample_error(100) < 1e-8
