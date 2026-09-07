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

"""Unit G1: the sparse_section pattern index (pattern_groups/mf_pattern_groups,
partition, term_incidence).

sop_operator/multiset_sop_operator evaluate every node's sum over sparse terms
one term at a time.  G1 (docs/design/tensor_contraction_redesign.md section 14)
adds a DERIVED index grouping a node's sub-terms by contraction pattern ahead
of the batched kron_prod work that later units build on it - grouping only,
no evaluation code reads it yet, so this suite checks the index's own
bookkeeping, not physics: every non-identity sub-term lands in exactly one
group, `operand_index` round-trips to the raw `spf_indexing`/`mf_indexing`
data pyttn already computes, `partition()` covers every member with bounded
chunks, `term_incidence()`'s parent/child references are in range, the index
is rebuilt (not archived) across a pickle round trip, and multiset
common-diagonal blocks - which alias one shared_ptr payload
(`sttn_node_data::share_payload_from`) - report identical groups.

None of this needs dynamics: sop_operator's contraction info is built purely
from the Hamiltonian and the TTN's TOPOLOGY, never its tensor content, so
every fixture here skips `A.random()`/sweeping entirely and just introspects
the built `sop_operator`/`multiset_sop_operator` through the opt-in
`pyttn._ttns_selftest` module (built only with PYTTN_BUILD_SELFTEST=1).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle

import numpy as np
import pytest

from pyttn import (
    SOP,
    multiset_SOP,
    multiset_sop_operator,
    ms_ttn,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)

selftest = pytest.importorskip(
    "pyttn._ttns_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)


# ---------------------------------------------------------------------------
# Fixtures: (sop_operator, node ids), built from a topology + a fully
# connected Hamiltonian (onsite field + every pairwise ZZ coupling) so that
# internal branch nodes see more than one distinct contraction pattern - the
# case the index exists for.  No dynamics: the contraction info depends only
# on the topology and the operator, not on the tensor's content.
# ---------------------------------------------------------------------------

# The 6 site, 3 way branching topology used elsewhere for mean field oracle
# coverage (tests/pyttn/algorithms/test_mean_field_tensordot.py) - a small
# tree with genuine multi-child branch nodes.
_SMALL_TOPO = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"
_SMALL_N = 6

# A wider/deeper balanced binary tree over more sites, for a denser pattern
# index (more groups, bigger groups) while staying cheap to build.
_DENSE_N = 10
_DENSE_DEGREE = 2
_DENSE_CHI = 4


def _fully_connected_tfim(n):
    H = SOP(n)
    for i in range(n):
        H += -1.0 * sOP("sx", i)
    for i in range(n):
        for j in range(i + 1, n):
            H += (-0.3 / (1 + abs(i - j))) * sOP("sz", i) * sOP("sz", j)
    return H


def _system_modes(n):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    return sysinf


def _small_operator():
    sysinf = _system_modes(_SMALL_N)
    H = _fully_connected_tfim(_SMALL_N)
    A = ttn(_SMALL_TOPO, dtype=np.complex128)
    return sop_operator(H, A, sysinf)


def _dense_operator():
    sysinf = _system_modes(_DENSE_N)
    H = _fully_connected_tfim(_DENSE_N)
    dims = [2 for _ in range(_DENSE_N)]
    topo = ntreeBuilder.mlmctdh_tree(dims, _DENSE_DEGREE, _DENSE_CHI)
    A = ttn(topo, dtype=np.complex128)
    return sop_operator(H, A, sysinf)


_FIXTURES = {"small": _small_operator, "dense": _dense_operator}


def _all_nodes(op):
    return list(range(selftest.node_count(op)))


# ---------------------------------------------------------------------------
# Independent (Python side) oracle grouping, computed straight from
# raw_terms() - the same ground truth sparse_section::build_pattern_index()
# consumes - so a test comparing it against pattern_groups()/mf_pattern_groups()
# is not just checking the index agrees with itself.
# ---------------------------------------------------------------------------


def _expected_spf_groups(raw):
    groups = {}
    identity = []
    for ind, term in enumerate(raw):
        # an identity spf term has no spf_indexing entries but one identity
        # member per spf coefficient (what the per term site action sums)
        if term["is_identity_spf"]:
            identity.extend((ind, i) for i in range(int(term.get("nspf_coeff", 1))))
            continue
        for i, subterm in enumerate(term["spf_indexing"]):
            if len(subterm) == 0:
                identity.append((ind, i))
                continue
            modes = tuple(mc[0] for mc in subterm)
            operands = tuple(mc[1] for mc in subterm)
            groups.setdefault(modes, []).append(((ind, i), operands))
    return groups, identity


def _expected_mf_groups(raw):
    groups = {}
    identity = []
    for ind, term in enumerate(raw):
        for it, mfi in enumerate(term["mf_indexing"]):
            sib = mfi["sibling_indices"]
            if len(sib) == 0:
                identity.append((ind, it))
                continue
            modes = tuple(mc[0] for mc in sib)
            operands = tuple(mc[1] for mc in sib)
            key = (mfi["parent_index"], modes)
            groups.setdefault(key, []).append(((ind, it), operands))
    return groups, identity


@pytest.mark.parametrize("fixture", _FIXTURES)
def test_spf_pattern_groups_cover_every_nonidentity_subterm(fixture):
    op = _FIXTURES[fixture]()
    for node in _all_nodes(op):
        raw = selftest.raw_terms(op, node)
        expected, expected_identity = _expected_spf_groups(raw)
        got = selftest.pattern_groups(op, node)

        # every group's modes are ascending and non-empty (identity-free)
        for g in got:
            assert len(g["modes"]) > 0, f"{fixture} node {node}: empty-mode group should not exist"
            assert list(g["modes"]) == sorted(g["modes"]), f"{fixture} node {node}: group modes not ascending"
            assert len(g["operand_index"]) == len(g["members"]) * len(g["modes"])

        # coverage: exactly the same set of (ind, i) pairs, no more, no less
        got_members = set()
        got_by_modes = {}
        for g in got:
            key = tuple(g["modes"])
            got_by_modes.setdefault(key, []).append(g)
            for m in g["members"]:
                assert tuple(m) not in got_members, f"{fixture} node {node}: {m} appears in more than one group"
                got_members.add(tuple(m))
        expected_members = {mi for members in expected.values() for mi, _ in members}
        assert got_members == expected_members, f"{fixture} node {node}: pattern_groups does not cover exactly the non-identity spf sub-terms"

        # every expected mode key appears as exactly one group (patterns are
        # never split across two groups)
        assert set(got_by_modes.keys()) == set(expected.keys())
        for key, glist in got_by_modes.items():
            assert len(glist) == 1, f"{fixture} node {node}: pattern {key} split across {len(glist)} groups"

        # operand_index round-trips to spf_indexing, member by member
        for key, members in expected.items():
            (g,) = got_by_modes[key]
            member_index = {tuple(m): idx for idx, m in enumerate(g["members"])}
            nmodes = len(g["modes"])
            for mi, operands in members:
                idx = member_index[mi]
                got_ops = tuple(g["operand_index"][idx * nmodes:(idx + 1) * nmodes])
                assert got_ops == operands, f"{fixture} node {node} member {mi}: operand_index {got_ops} != spf_indexing {operands}"

        # identity members: exactly the empty-pattern sub-terms, nothing lost
        got_identity = set(map(tuple, selftest.identity_spf_members(op, node)))
        assert got_identity == set(expected_identity)


@pytest.mark.parametrize("fixture", _FIXTURES)
def test_mf_pattern_groups_cover_every_nonidentity_subterm(fixture):
    op = _FIXTURES[fixture]()
    for node in _all_nodes(op):
        raw = selftest.raw_terms(op, node)
        expected, expected_identity = _expected_mf_groups(raw)
        got = selftest.mf_pattern_groups(op, node)

        for g in got:
            assert len(g["modes"]) > 0
            assert list(g["modes"]) == sorted(g["modes"])
            assert len(g["operand_index"]) == len(g["members"]) * len(g["modes"])

        got_members = set()
        got_by_key = {}
        for g in got:
            key = (g["parent_index"], tuple(g["modes"]))
            got_by_key.setdefault(key, []).append(g)
            for m in g["members"]:
                assert tuple(m) not in got_members
                got_members.add(tuple(m))
        expected_members = {mi for members in expected.values() for mi, _ in members}
        assert got_members == expected_members, f"{fixture} node {node}: mf_pattern_groups does not cover exactly the non-identity mf sub-terms"

        assert set(got_by_key.keys()) == set(expected.keys())
        for key, glist in got_by_key.items():
            assert len(glist) == 1

        for key, members in expected.items():
            (g,) = got_by_key[key]
            member_index = {tuple(m): idx for idx, m in enumerate(g["members"])}
            nmodes = len(g["modes"])
            for mi, operands in members:
                idx = member_index[mi]
                got_ops = tuple(g["operand_index"][idx * nmodes:(idx + 1) * nmodes])
                assert got_ops == operands

        got_identity = set(map(tuple, selftest.identity_mf_members(op, node)))
        assert got_identity == set(expected_identity)


@pytest.mark.parametrize("fixture", _FIXTURES)
def test_has_pattern_index_is_set_after_construction(fixture):
    op = _FIXTURES[fixture]()
    for node in _all_nodes(op):
        assert selftest.has_pattern_index(op, node)


@pytest.mark.parametrize("fixture", _FIXTURES)
@pytest.mark.parametrize("batch_size", [1, 2, 3, 7, 10_000])
def test_partition_covers_all_members_with_bounded_chunks(fixture, batch_size):
    op = _FIXTURES[fixture]()
    for node in _all_nodes(op):
        groups = selftest.pattern_groups(op, node)
        identity = selftest.identity_spf_members(op, node)
        chunks = selftest.term_partition(op, node, batch_size)

        expected_nchunks = sum(-(-len(g["members"]) // batch_size) for g in groups if len(g["members"]) > 0)
        if len(identity) > 0:
            expected_nchunks += -(-len(identity) // batch_size)
        assert len(chunks) == expected_nchunks, f"{fixture} node {node} B={batch_size}: chunk count"

        covered = {}
        for c in chunks:
            assert c["end"] - c["begin"] <= batch_size
            assert c["end"] > c["begin"]
            covered.setdefault(c["group"], []).append((c["begin"], c["end"]))

        for gi, g in enumerate(groups):
            n = len(g["members"])
            if n == 0:
                continue
            ranges = sorted(covered.pop(gi, []))
            assert ranges[0][0] == 0 and ranges[-1][1] == n
            for (b0, e0), (b1, e1) in zip(ranges, ranges[1:]):
                assert e0 == b1, f"{fixture} node {node} group {gi}: chunk ranges not contiguous"

        if len(identity) > 0:
            ranges = sorted(covered.pop(len(groups), []))
            assert ranges[0][0] == 0 and ranges[-1][1] == len(identity)
        assert not covered, f"{fixture} node {node}: unexpected chunk groups {list(covered)}"


@pytest.mark.parametrize("fixture", _FIXTURES)
@pytest.mark.parametrize("batch_size", [1, 4, 10_000])
def test_mf_partition_covers_all_members_with_bounded_chunks(fixture, batch_size):
    op = _FIXTURES[fixture]()
    for node in _all_nodes(op):
        groups = selftest.mf_pattern_groups(op, node)
        identity = selftest.identity_mf_members(op, node)
        chunks = selftest.mf_term_partition(op, node, batch_size)

        total_members = sum(len(g["members"]) for g in groups) + len(identity)
        assert sum(c["end"] - c["begin"] for c in chunks) == total_members
        for c in chunks:
            assert c["end"] - c["begin"] <= batch_size


@pytest.mark.parametrize("fixture", _FIXTURES)
def test_term_incidence_parent_and_child_indices_are_in_range(fixture):
    op = _FIXTURES[fixture]()
    for node in _all_nodes(op):
        incidence = selftest.term_incidence(op, node)
        nterms_here = selftest.nterms_sparse(op, node)
        assert len(incidence) == nterms_here

        parent = selftest.parent_id(op, node)
        is_leaf = selftest.is_leaf(op, node)
        children = None if is_leaf else selftest.children_ids(op, node)

        for entry in incidence:
            if parent is not None:
                parent_nterms = selftest.nterms_sparse(op, parent)
                for pi in entry["parent_indices"]:
                    assert 0 <= pi < parent_nterms, f"{fixture} node {node}: parent_index {pi} out of range (parent has {parent_nterms} terms)"
            else:
                # the root's mf sub-terms are always the identity pattern
                # (get_contraction_info_mf_term's is_root() special case) -
                # parent_index there is a dummy value, not a real reference.
                pass

            for mode, cri in entry["child_operands"]:
                if is_leaf:
                    leaf_idx = selftest.leaf_index(op, node)
                    assert mode == leaf_idx, f"{fixture} leaf node {node}: child_operands mode {mode} != leaf_index {leaf_idx}"
                    assert 0 <= cri < op.nterms(mode), f"{fixture} leaf node {node}: cri {cri} out of range for mode {mode}"
                else:
                    assert 0 <= mode < len(children), f"{fixture} node {node}: child_operands mode {mode} out of range ({len(children)} children)"
                    child_nterms = selftest.nterms_sparse(op, children[mode])
                    assert 0 <= cri < child_nterms, f"{fixture} node {node}: cri {cri} out of range for child {children[mode]} ({child_nterms} terms)"


@pytest.mark.parametrize("fixture", _FIXTURES)
def test_pattern_index_survives_pickle_round_trip(fixture):
    op = _FIXTURES[fixture]()
    nodes = _all_nodes(op)
    before = {n: (selftest.pattern_groups(op, n), selftest.mf_pattern_groups(op, n)) for n in nodes}

    restored = pickle.loads(pickle.dumps(op))

    assert selftest.node_count(restored) == len(nodes)
    for n in nodes:
        assert selftest.has_pattern_index(restored, n)
        spf_before, mf_before = before[n]
        assert selftest.pattern_groups(restored, n) == spf_before, f"{fixture} node {n}: spf pattern groups changed across a pickle round trip"
        assert selftest.mf_pattern_groups(restored, n) == mf_before, f"{fixture} node {n}: mf pattern groups changed across a pickle round trip"


def test_multiset_common_diagonal_blocks_report_identical_groups():
    """Common-diagonal blocks alias one shared_ptr payload
    (sttn_node_data::share_payload_from) rather than each building their own
    contraction info, so two diagonal blocks' pattern index should not just
    happen to agree - it is the literal same object.  Checked here by content
    equality (the only thing visible from Python), across every node.
    """
    n = _SMALL_N
    nset = 3
    sysinf = _system_modes(n)
    common = _fully_connected_tfim(n)

    # deliberately empty: every (alpha, alpha) diagonal slot is left unbound
    # in H itself, so the ONLY diagonal contribution comes from
    # common_diagonal, and it lands at list position 0 for every row.
    H = multiset_SOP(nset, n)

    A = ms_ttn(nset, _SMALL_TOPO, dtype=np.complex128)
    op = multiset_sop_operator(H, A, sysinf, common_diagonal=common)

    for node in range(selftest.ms_node_count(op)):
        reference = selftest.ms_pattern_groups(op, node, 0, 0)
        for alpha in range(1, nset):
            got = selftest.ms_pattern_groups(op, node, alpha, 0)
            assert got == reference, f"node {node}: set {alpha}'s common-diagonal pattern groups differ from set 0's"
