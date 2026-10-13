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

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
import pyttn.ttnpp as tp
from pyttn import Op, SystemInfo, lOp, ntreeBuilder, tls_mode, ttn

# Applying an operator acting on any number of modes.  Operators with more than two modes are
# decomposed into a ttno over the subtree spanning the leaves they act on; one- and two-body
# operators keep the older in-place paths unless force_ttno asks otherwise.
#
# The oracle throughout is the operator embedded densely over every mode, applied to the state's
# own dense amplitude vector - independent of any of the tensor network machinery.

N = 6
DIMS = [2] * N


def _topologies():
    return {
        "mps": ntreeBuilder.mps_tree(DIMS, 32),
        "balanced": ntreeBuilder.mlmctdh_tree(DIMS, 2, 32),
    }


def _state(topo, seed=3):
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _gate(modes, rng, unitary=False):
    D = 2 ** len(modes)
    M = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    if unitary:
        Q, R = np.linalg.qr(M)
        M = Q * (np.diag(R) / np.abs(np.diag(R)))
    return Op(M, list(modes), [2] * len(modes), dtype=np.complex128), M


def _embed_apply(psi, M, modes, n=N):
    """(M on `modes`, identity elsewhere) @ psi, done densely."""
    nm = len(modes)
    out = np.zeros_like(psi)
    for i in range(2**n):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        ia = 0
        for m in modes:
            ia = ia * 2 + bits[m]
        for oa in range(2**nm):
            c = M[oa, ia]
            if c == 0:
                continue
            ob = list(bits)
            rem = oa
            for k in range(nm - 1, -1, -1):
                ob[modes[k]] = rem & 1
                rem >>= 1
            j = 0
            for b in ob:
                j = j * 2 + b
            out[j] += c * psi[i]
    return out


def _max_bond(A):
    m = [0]

    def rec(node, path):
        m[0] = max(m[0], int(A.at(path).hrank(False)))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return m[0]


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("modes", [[3], [0, 1], [1, 4], [0, 2, 5], [1, 2, 3], [0, 1, 3, 5], [0, 1, 2, 3, 4]])
def test_apply_operator_matches_dense(topology, modes):
    """Operators on one through five modes, on two different tree shapes."""
    rng = np.random.default_rng(7)
    topo = _topologies()[topology]
    op, M = _gate(modes, rng)

    A = _state(topo)
    psi = np.array(A.todense())
    A.apply_operator(op)

    want = _embed_apply(psi, M, modes)
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-10


@pytest.mark.parametrize("modes", [[0, 1], [1, 4], [0, 5]])
def test_ttno_path_matches_the_in_place_two_body_path(modes):
    """For the cases both handle, the new decomposition must reproduce the pre-existing
    two-body path exactly.  That path predates this code and was validated independently."""
    rng = np.random.default_rng(11)
    topo = _topologies()["mps"]
    op, _ = _gate(modes, rng)

    legacy = _state(topo)
    legacy.apply_operator(op)

    ttno = _state(topo)
    ttno.apply_operator(op, force_ttno=True)

    assert float(np.max(np.abs(np.array(legacy.todense()) - np.array(ttno.todense())))) < 1e-10


@pytest.mark.parametrize("modes", [[0, 3], [1, 2, 5], [0, 2, 3, 4]])
def test_unitary_gate_preserves_the_norm(modes):
    """A generic random matrix hides leg-permutation and row/column transposition errors; a
    unitary does not, because either one stops the norm being preserved."""
    rng = np.random.default_rng(13)
    topo = _topologies()["balanced"]
    op, _ = _gate(modes, rng, unitary=True)

    A = _state(topo)
    before = float(np.linalg.norm(np.array(A.todense())))
    A.apply_operator(op)
    after = float(np.linalg.norm(np.array(A.todense())))

    assert abs(after - before) < 1e-10


@pytest.mark.parametrize("mode", ["exact", "zipup", "cbc"])
def test_eval_modes_agree_when_lossless(mode):
    rng = np.random.default_rng(17)
    topo = _topologies()["mps"]
    op, M = _gate([0, 2, 5], rng)

    A = _state(topo)
    psi = np.array(A.todense())
    A.apply_operator(op, mode=getattr(tp.eval_mode, mode))

    want = _embed_apply(psi, M, [0, 2, 5])
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-10


def test_nbond_caps_the_resulting_bond_dimension():
    rng = np.random.default_rng(19)
    topo = _topologies()["mps"]
    op, _ = _gate([0, 2, 5], rng)

    A = _state(topo)
    A.apply_operator(op, mode=tp.eval_mode.zipup, nbond=3)
    assert _max_bond(A) <= 3


def test_matmul_operators_handle_more_than_two_modes():
    """@= and @ used to raise for operators acting on more than two modes."""
    rng = np.random.default_rng(23)
    topo = _topologies()["mps"]
    op, M = _gate([0, 2, 5], rng)

    A = _state(topo)
    psi = np.array(A.todense())
    want = _embed_apply(psi, M, [0, 2, 5])

    inplace = _state(topo)
    inplace @= op
    assert float(np.max(np.abs(np.array(inplace.todense()) - want))) < 1e-10

    copied = op @ _state(topo)
    assert float(np.max(np.abs(np.array(copied.todense()) - want))) < 1e-10


# --------------------------------------------------------------------- layers of operators


@pytest.mark.parametrize(
    "gates,label",
    [
        ([[0, 1], [3, 4]], "disjoint supports and disjoint paths"),
        ([[0, 5], [2, 3]], "disjoint supports but shared paths"),
        ([[0, 1], [1, 2]], "overlapping supports, so order matters"),
        ([[0, 1], [1, 2], [0, 2]], "a cycle of overlapping supports"),
        ([[2, 3], [2, 3]], "the same pair twice"),
        ([[1, 3, 5], [0, 2]], "a three body gate alongside a disjoint two body one"),
    ],
)
def test_layer_matches_sequential_application(gates, label):
    """A layer applied in one sweep must equal the same operators applied one after another."""
    rng = np.random.default_rng(29)
    topo = _topologies()["mps"]
    ops = [_gate(g, rng)[0] for g in gates]

    sequential = _state(topo)
    for op in ops:
        sequential.apply_operator(op, force_ttno=True)

    layer = _state(topo)
    layer.apply_operators(ops)

    err = float(np.max(np.abs(np.array(sequential.todense()) - np.array(layer.todense()))))
    assert err < 1e-10, f"{label}: layer and sequential application differ by {err}"


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("modes", [[0, 2, 5], [1, 2, 3], [0, 1, 3, 5]])
def test_dense_and_sparse_ttno_cores_agree(topology, modes):
    """C3: assemble_ttno's branch nodes can be emitted as a single dense block
    (set_dense) instead of enumerating r_up*nb sparse (index, coefficient) terms.
    Both are exact reorderings of the same operator - no truncation happens either
    way - so they must reproduce the same state to numerical precision, not just
    within a truncation-tolerant bound."""
    rng = np.random.default_rng(37)
    topo = _topologies()[topology]
    op, _ = _gate(modes, rng)

    dense = _state(topo)
    dense.apply_operator(op, force_ttno=True, dense=True)

    sparse = _state(topo)
    sparse.apply_operator(op, force_ttno=True, dense=False)

    err = float(np.max(np.abs(np.array(dense.todense()) - np.array(sparse.todense()))))
    assert err < 1e-12, f"dense vs sparse ttno cores differ by {err}"


def test_product_operator_short_circuit_matches_ttno_path():
    """C2: a layer of one body operators on distinct modes never builds a ttno at
    all (apply_detail::is_disjoint_one_body_layer short circuits straight to
    ttn::apply_product_operator).  force_ttno=True bypasses that and goes through
    the pre-existing op_to_ttno/apply_ttno route instead - both must agree exactly
    (no truncation is possible either way: every operator bond is 1)."""
    rng = np.random.default_rng(41)
    topo = _topologies()["mps"]
    ops = [_gate([m], rng)[0] for m in (0, 2, 3, 5)]

    short_circuit = _state(topo)
    short_circuit.apply_operators(ops)

    via_ttno = _state(topo)
    via_ttno.apply_operators(ops, force_ttno=True)

    err = float(np.max(np.abs(np.array(short_circuit.todense()) - np.array(via_ttno.todense()))))
    assert err < 1e-12, f"product operator short circuit vs ttno path differ by {err}"


def test_layer_reports_which_nodes_it_touches():
    """A node with no acted-on leaf beneath it has only the identity acting on it, so its
    tensor cannot change and the application never has to descend into it."""
    rng = np.random.default_rng(31)
    topo = _topologies()["mps"]
    A = _state(topo)

    local = tp.op_layer_complex()
    local.append(_gate([0], rng)[0])
    active_local = local.active_nodes(A)

    everywhere = tp.op_layer_complex()
    for m in range(N):
        everywhere.append(_gate([m], rng)[0])
    active_all = everywhere.active_nodes(A)

    assert sum(active_local) < sum(active_all)
    assert sum(active_all) == len(active_all)
    assert sum(active_local) >= 2


# ------------------------------------------------------------------- C1: active-node restriction
#
# apply_ttno used to visit every node of the tree regardless of how many of them the ttno
# actually touched - a single gate on a balanced tree cost the same as a full brick layer.  It
# now restricts the zipup/cbc/exact passes to the nodes with an acted-on leaf beneath them
# (op_to_ttno.hpp's own `nacted`/`active`), copying every other node verbatim from the input,
# provided the input is root-canonical (ttn.is_orthogonalised_at_root()) - the precondition
# under which every non-root node is already parent-isometric, so the skipped
# merge/decomposition would, up to that isometry's own gauge freedom, just have reproduced the
# node unchanged (see feedback_no_bit_identity_for_float_reorder: gauge freedom means this is
# not bit-identical to the unrestricted path in general, only physically equivalent).
# restrict_active (apply_options<T>, default True) switches it off for comparison.

_LAYER_SCENARIOS = {
    # a single two body gate: most of the tree is untouched.
    "one_gate": [[2, 3]],
    # two disjoint two body gates: still most of the tree untouched, but two separate
    # acted-on regions instead of one.
    "two_disjoint": [[0, 1], [4, 5]],
    # one two body gate plus every other leaf covered by its own one body gate - C2's
    # is_disjoint_one_body_layer short circuit does not apply (one operator is two body), so
    # this still goes through the ttno/cbc path, but nothing is left untouched.
    "mixed": [[0, 1], [2], [3], [4], [5]],
    # every leaf covered by a disjoint two body gate: nothing left untouched at all.
    "full_brick": [[0, 1], [2, 3], [4, 5]],
}


def _layer_ops(mode_groups, rng, unitary=True):
    return [_gate(g, rng, unitary=unitary)[0] for g in mode_groups]


def _snapshot_leaves_and_arrays(root_node):
    """path (tuple of child indices from the root) -> (array, frozenset of mode indices
    beneath that node).  Assumes, exactly as _dense_subtree does in test_ttn_expression.py,
    that a left-to-right node()/child() walk visits leaves in ascending mode-index order."""
    out = {}
    counter = [0]

    def rec(node, path):
        d = node.data()
        arr = np.array(d.as_matrix(), copy=True)
        if node.is_leaf():
            m = counter[0]
            counter[0] += 1
            out[path] = (arr, frozenset((m,)))
            return frozenset((m,))
        leaves = frozenset()
        for c in range(d.nmodes()):
            child = node.child(c)
            leaves = leaves | rec(child, path + (c,))
        out[path] = (arr, leaves)
        return leaves

    rec(root_node, ())
    return out


def _root_canonical_state(topo, seed=3):
    """_state() (.random() then .normalise()) is already root-canonical - .random() itself
    sets the centre at 0 and .normalise() has no reason to move it.  Deliberately does *not*
    also call .orthogonalise(): for an mps tree built with spare bond capacity (as
    _topologies() does, capacity 32 against N=6's natural max bond 8), orthogonalise()'s
    force=False *and* force=True paths both re-target highest_unfrozen_node_id(), which is a
    capacity/freeze-boundary concept unrelated to this test - confirmed to actually relocate
    the centre off the root for that topology, which is exactly what this helper must avoid."""
    A = _state(topo, seed=seed)
    assert A.is_orthogonalised_at_root()
    return A


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["zipup", "cbc"])
@pytest.mark.parametrize("scenario", ["one_gate", "two_disjoint"])
def test_inactive_nodes_are_copied_verbatim(topology, eval_mode_name, scenario):
    """C1: a node with no acted-on leaf beneath it comes out of apply_operators bit for bit
    unchanged - no merge, no decomposition ever runs on it.  The oracle is an independent,
    from-scratch recomputation (in Python, straight from the gate's own mode list) of which
    nodes that is - not op_layer.active_nodes(), so this cannot pass merely because the
    production mask-building code and the test share the same bug."""
    rng = np.random.default_rng(61)
    topo = _topologies()[topology]
    mode_groups = _LAYER_SCENARIOS[scenario]
    touched_modes = frozenset(m for g in mode_groups for m in g)
    ops = _layer_ops(mode_groups, rng)
    mode = getattr(tp.eval_mode, eval_mode_name)

    A = _root_canonical_state(topo)
    root = A.node(0)
    pre = _snapshot_leaves_and_arrays(root)

    A.apply_operators(ops, mode=mode, force_ttno=True, restrict_active=True)

    root_after = A.node(0)
    post = _snapshot_leaves_and_arrays(root_after)

    checked_untouched = 0
    for path, (arr_pre, leaves) in pre.items():
        if leaves & touched_modes:
            continue
        arr_post, _ = post[path]
        checked_untouched += 1
        assert np.array_equal(arr_pre, arr_post), (
            f"{scenario}/{eval_mode_name}/{topology}: node at path {path} "
            "(untouched by the operator) changed"
        )
    # the scenario must actually leave some node untouched, or the check above is vacuous.
    assert checked_untouched > 0


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["zipup", "cbc"])
@pytest.mark.parametrize("scenario", list(_LAYER_SCENARIOS))
def test_restricted_matches_unrestricted_on_root_canonical_input(topology, eval_mode_name, scenario):
    """C1: with restrict_active on, a root-canonical input gives the same physical result as
    with it off (the pre-unit-C behaviour) for every kind of layer the review measured -
    localised, disjoint, mixed (still ttno-routed, since one operator is two body) and a full
    covering brick layer (nothing skipped either way)."""
    rng = np.random.default_rng(59)
    topo = _topologies()[topology]
    ops = _layer_ops(_LAYER_SCENARIOS[scenario], rng)
    mode = getattr(tp.eval_mode, eval_mode_name)

    A = _root_canonical_state(topo)
    B = _root_canonical_state(topo)

    A.apply_operators(ops, mode=mode, force_ttno=True, restrict_active=True)
    B.apply_operators(ops, mode=mode, force_ttno=True, restrict_active=False)

    va = np.array(A.todense())
    vb = np.array(B.todense())
    err = float(np.max(np.abs(va - vb)))
    assert err < 1e-13, f"{scenario}/{eval_mode_name}/{topology}: restricted vs unrestricted differ by {err}"

    # gauge-invariant quantities: unaffected by the choice of isometry gauge at any skipped node.
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    assert abs(na - nb) < 1e-13
    overlap = complex(np.vdot(vb, va))
    assert abs(abs(overlap) - na * nb) < 1e-12


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["zipup", "cbc"])
def test_hard_nbond_cap_is_still_enforced_at_an_untouched_node(topology, eval_mode_name):
    """A node the operator never touches is not automatically exempt from a *requested* hard
    bond cap: nbond bounds the whole result, not just where the operator acts.  Regression
    case for a real bug this project's own test_lazy_decorator_applies_its_options caught -
    an untouched node whose pre-existing bond (here up to 8, on an N=6 mps built with tree
    capacity 32) exceeds a small requested nbond (2) must still be truncated down to it, not
    left at its old size because the operator's identity there was mistaken for exemption from
    truncation too.  ttnExpression::ensure_active_closure() now falls back to full processing
    at (and above) any node whose current bond exceeds m_nbond, operator-active or not."""
    rng = np.random.default_rng(71)
    topo = _topologies()[topology]
    ops = _layer_ops(_LAYER_SCENARIOS["one_gate"], rng)
    mode = getattr(tp.eval_mode, eval_mode_name)

    A = _root_canonical_state(topo)
    A.apply_operators(ops, mode=mode, nbond=2, force_ttno=True, restrict_active=True)
    assert _max_bond(A) <= 2


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["cbc"])
def test_restricted_matches_unrestricted_under_a_steady_state_hard_nbond_cap(topology, eval_mode_name):
    """The bit-for-bit comparison test_restricted_matches_unrestricted_on_root_canonical_input
    does is only well posed in the lossless regime (nbond=0): a *freshly random* state is, by
    construction, exactly isometric with every singular value equal to 1 at every bond, so
    forcing a smaller nbond in one shot hits an exactly degenerate spectrum, where "which
    subspace survives" is genuinely gauge-dependent - restricted and unrestricted can pick
    different (not merely re-gauged) answers there, and so, independently, can e.g. two
    different LAPACK builds; this is inherent to truncating a degenerate spectrum, not specific
    to the active-node restriction.  A steady-state circuit workload - repeated gate layers on
    a state already compressed to the same nbond by a previous (real, generically
    non-degenerate) truncation - is the regime this optimisation actually targets, and is well
    posed: verified here by applying one lossy layer unrestricted to get a realistic starting
    state, then comparing a second layer's restricted vs unrestricted result.  The zipup is left
    out: over the whole tree it runs from a different start, with a hard cap truncating bonds the
    restricted run never visits, so the two are different approximations rather than one."""
    rng = np.random.default_rng(71)
    topo = _topologies()[topology]
    op1 = _layer_ops(_LAYER_SCENARIOS["one_gate"], rng)
    op2 = _layer_ops([[1, 4]], rng)
    mode = getattr(tp.eval_mode, eval_mode_name)

    A = _root_canonical_state(topo)
    A.apply_operators(op1, mode=mode, nbond=2, force_ttno=True, restrict_active=False)
    B = _root_canonical_state(topo)
    B.apply_operators(op1, mode=mode, nbond=2, force_ttno=True, restrict_active=False)
    for state in (A, B):
        assert state.is_orthogonalised_at_root()

    A.apply_operators(op2, mode=mode, nbond=2, force_ttno=True, restrict_active=True)
    B.apply_operators(op2, mode=mode, nbond=2, force_ttno=True, restrict_active=False)

    va = np.array(A.todense())
    vb = np.array(B.todense())
    err = float(np.max(np.abs(va - vb)))
    assert err < 1e-12, f"{eval_mode_name}/{topology}: restricted vs unrestricted (steady-state hard nbond) differ by {err}"


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["zipup", "cbc"])
def test_restricted_matches_unrestricted_with_tol_truncation(topology, eval_mode_name):
    """A tol-only cap (no hard nbond) needs no such fallback: under the root-canonical
    precondition, every operator-untouched node is already exactly isometric (all singular
    values 1), so a tol < 1 never removes any of them there - only the operator-active region
    can actually lose weight.  Verifies that directly, rather than just the no-op corner
    (nbond=0, tol=0) the other comparison tests exercise."""
    rng = np.random.default_rng(73)
    topo = _topologies()[topology]
    ops = _layer_ops(_LAYER_SCENARIOS["mixed"], rng)
    mode = getattr(tp.eval_mode, eval_mode_name)

    A = _root_canonical_state(topo)
    B = _root_canonical_state(topo)

    A.apply_operators(ops, mode=mode, tol=1e-2, force_ttno=True, restrict_active=True)
    B.apply_operators(ops, mode=mode, tol=1e-2, force_ttno=True, restrict_active=False)

    va = np.array(A.todense())
    vb = np.array(B.todense())
    err = float(np.max(np.abs(va - vb)))
    assert err < 1e-12, f"{eval_mode_name}/{topology}: restricted vs unrestricted (tol) differ by {err}"


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["zipup", "cbc"])
def test_restrict_active_falls_back_when_input_is_not_root_canonical(topology, eval_mode_name):
    """Off apply_ttno's root-canonical precondition, restrict_active=True must take the exact
    same code path as restrict_active=False for cbc: neither one ever sets an active mask (the
    term's is_node_active() default stays "always true" either way), so the two runs are not
    merely close, they are bit for bit the same computation.  The zipup first brings the state
    to its root, where the mask does apply, so there the two only agree to rounding."""
    rng = np.random.default_rng(67)
    topo = _topologies()[topology]
    ops = _layer_ops(_LAYER_SCENARIOS["two_disjoint"], rng)
    mode = getattr(tp.eval_mode, eval_mode_name)

    A = _root_canonical_state(topo)
    A.set_orthogonality_centre(1)
    assert not A.is_orthogonalised_at_root()
    B = _root_canonical_state(topo)
    B.set_orthogonality_centre(1)
    assert not B.is_orthogonalised_at_root()

    A.apply_operators(ops, mode=mode, force_ttno=True, restrict_active=True)
    B.apply_operators(ops, mode=mode, force_ttno=True, restrict_active=False)

    va = np.array(A.todense())
    vb = np.array(B.todense())
    if eval_mode_name == "zipup":
        assert np.max(np.abs(va - vb)) < 1e-12
    else:
        assert np.array_equal(va, vb)


# ------------------------------------------------------------------- deferred / lazy layers


def test_lazy_defers_and_accumulates_operators():
    rng = np.random.default_rng(37)
    topo = _topologies()["mps"]
    g1, g2, g3 = (_gate(m, rng)[0] for m in ([0, 1], [3, 4], [1, 2]))

    sequential = _state(topo)
    for g in (g1, g2, g3):
        sequential.apply_operator(g, force_ttno=True)

    with pyttn.lazy():
        deferred = g3 @ (g2 @ (g1 @ _state(topo)))
        assert deferred.size() == 3
        got = deferred.evaluate()

    assert float(np.max(np.abs(np.array(got.todense()) - np.array(sequential.todense())))) < 1e-10


def test_lazy_decorator_applies_its_options():
    rng = np.random.default_rng(41)
    topo = _topologies()["mps"]
    g1, g2 = (_gate(m, rng)[0] for m in ([0, 1], [1, 2]))

    @pyttn.lazy(mode=tp.eval_mode.zipup, nbond=2)
    def tight(A):
        return g2 @ (g1 @ A)

    result = tight(_state(topo))
    assert isinstance(result, type(_state(topo)))
    assert _max_bond(result) <= 2


def test_matmul_stays_eager_outside_a_lazy_scope():
    rng = np.random.default_rng(43)
    topo = _topologies()["mps"]
    op, _ = _gate([0, 1], rng)

    eager = op @ _state(topo)
    assert isinstance(eager, type(_state(topo)))

    # and @= stays eager even inside one, matching every other operator
    with pyttn.lazy():
        inplace = _state(topo)
        inplace @= op
        assert isinstance(inplace, type(_state(topo)))


# ------------------------------------------------------------------------------ labelled Op


def test_labelled_op_permutes_its_matrix_to_match_the_ordering():
    """A gate written control-first must still act as a control gate when the control sits at a
    higher leaf index.  Op takes ascending indices, so lOp has to permute the matrix - skipping
    that would silently swap the gate's legs."""
    sysinf = SystemInfo({"a": tls_mode(), "b": tls_mode(), "c": tls_mode()})
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    # control on c (leaf 2), target on a (leaf 0)
    op = lOp(cnot, ["c", "a"]).resolve(sysinf, ["a", "b", "c"])
    assert list(op.indices) == [0, 2]

    topo = ntreeBuilder.mps_tree([2, 2, 2], 8)
    for bits in ([0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]):
        A = ttn(topo, dtype=np.complex128)
        A.set_state(bits)
        A @= op
        v = np.array(A.todense())
        out = int(np.argmax(np.abs(v)))
        got = [(out >> 2) & 1, (out >> 1) & 1, out & 1]

        expected = list(bits)
        if bits[2] == 1:
            expected[0] ^= 1
        assert got == expected, f"|{bits}> -> |{got}>, expected |{expected}>"


def test_labelled_op_rejects_unknown_labels():
    sysinf = SystemInfo({"a": tls_mode(), "b": tls_mode()})
    g = lOp(np.eye(4, dtype=complex), ["a", "z"])
    with pytest.raises(ValueError):
        g.resolve(sysinf, ["a", "b"])
