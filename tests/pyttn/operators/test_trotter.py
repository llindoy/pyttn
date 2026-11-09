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

from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm

import pyttn.ttnpp as tp
from pyttn import TrotterSequence, convert_to_dense, ntreeBuilder, tls_mode, ttn
from pyttn.ttns.sop import OperatorBuilder, SuperOp, SystemInfo
from pyttn.ttns.sop.labelled_SOP import lCSOP

# The oracle throughout is the dense propagator: the generator embedded densely over every mode
# and exponentiated with scipy.  Every system here is small enough for that to be cheap - a
# 5 spin Hilbert space operator is 32x32, and the largest paired Liouville superoperator (3 spins,
# leaves of dimension 4) is 64x64.

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.diag([1.0, -1.0]).astype(np.complex128)
LOCAL = {"sx": SX, "sy": SY, "sz": SZ}


def _labels(n):
    return [f"s{i}" for i in range(n)]


def _system(n):
    sysinf = SystemInfo()
    for label in _labels(n):
        sysinf[label] = tls_mode()
    return sysinf


def _random_terms(n, rng, two_body_pairs):
    """A list of (coefficient, {label: operator name}) terms - the single source of truth for both
    the labelled generator and the dense oracle."""
    labels = _labels(n)
    terms = []
    for i in range(n):
        terms.append((float(rng.normal()), {labels[i]: "sz"}))
        terms.append((float(rng.normal()), {labels[i]: "sx"}))
    for i, j in two_body_pairs:
        terms.append((float(rng.normal()), {labels[i]: "sz", labels[j]: "sz"}))
        terms.append((float(rng.normal()), {labels[i]: "sx", labels[j]: "sx"}))
    return terms


def _generator(terms):
    """The labelled operator for a term list."""
    b = OperatorBuilder()
    expr = None
    for coefficient, ops in terms:
        factor = None
        for label, name in sorted(ops.items()):
            factor = b.op(name, label) if factor is None else factor * b.op(name, label)
        contribution = coefficient * factor
        expr = contribution if expr is None else expr + contribution
    return b.wrap(expr)


def _matrix_terms(terms):
    """The same term list with dense local matrices in place of operator names."""
    return [(coefficient, {label: LOCAL[name] for label, name in ops.items()}) for coefficient, ops in terms]


def _embed(matrix, sites, dims):
    """A matrix on `sites` embedded over every mode, with identity elsewhere."""
    n = len(dims)
    rest = [k for k in range(n) if k not in sites]
    other = int(np.prod([dims[k] for k in rest])) if rest else 1
    full = np.kron(matrix, np.eye(other, dtype=np.complex128))
    order = list(sites) + rest
    shape = [dims[k] for k in order]
    inverse = list(np.argsort(order))
    full = full.reshape(shape + shape).transpose(inverse + [n + i for i in inverse])
    D = int(np.prod(dims))
    return full.reshape(D, D)


def _dense_hamiltonian(terms, n):
    labels = _labels(n)
    H = np.zeros((2**n, 2**n), dtype=np.complex128)
    for coefficient, ops in terms:
        sites = sorted(labels.index(label) for label in ops)
        block = reduce(np.kron, [LOCAL[ops[labels[site]]] for site in sites])
        H += coefficient * _embed(block, sites, [2] * n)
    return H


def _state(topo, seed=3):
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _topology(kind, dims, capacity=32):
    if kind == "mps":
        return ntreeBuilder.mps_tree(dims, capacity)
    return ntreeBuilder.mlmctdh_tree(dims, 2, capacity)


def _trotter_error(terms, n, kind, dt, nsteps, order, seed=3):
    """max|Trotter sequence applied through the ttn path - dense propagator| after nsteps steps."""
    sysinf = _system(n)
    sequence = TrotterSequence.build(_generator(terms), sysinf, dt, order=order, ordering=_labels(n))

    A = _state(_topology(kind, [2] * n), seed=seed)
    psi = np.array(A.todense())
    sequence.step(A, nsteps)
    got = np.array(A.todense())

    want = expm(-1j * dt * nsteps * _dense_hamiltonian(terms, n)) @ psi
    return float(np.max(np.abs(got - want)))


# --------------------------------------------------------------------------- colouring / merging


def test_colour_classes_are_support_disjoint_and_cover_every_block():
    """Every class is support-disjoint, and every block belongs to exactly one class."""
    n = 5
    terms = _random_terms(n, np.random.default_rng(11), [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)])
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.1, ordering=_labels(n))

    seen = []
    for members in sequence.class_supports:
        used = set()
        for support in members:
            assert not (used & set(support)), f"class {members} is not support-disjoint"
            used |= set(support)
        seen += members

    assert sorted(seen) == sorted(sequence.supports)
    assert len(seen) == len(set(seen))


def test_every_block_of_a_class_appears_exactly_once_in_its_layer():
    """A layer is one colour class at one tau, so each of its blocks appears once, and every class
    appears in the sequence."""
    n = 5
    terms = _random_terms(n, np.random.default_rng(13), [(0, 1), (1, 2), (2, 3), (3, 4)])
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.1, order=2, ordering=_labels(n))

    for layer, c in zip(sequence.operators, sequence.layer_classes):
        supports = [tuple(sorted(op.indices)) for op in layer]
        expected = [tuple(sorted(_labels(n).index(label) for label in support)) for support in sequence.class_supports[c]]
        assert sorted(supports) == sorted(expected)
        assert len(supports) == len(set(supports))

    assert set(sequence.layer_classes) == set(range(len(sequence.class_supports)))


def test_the_colouring_is_deterministic():
    n = 5
    terms = _random_terms(n, np.random.default_rng(17), [(0, 1), (1, 2), (2, 3), (3, 4)])
    first = TrotterSequence.build(_generator(terms), _system(n), 0.1, ordering=_labels(n))
    second = TrotterSequence.build(_generator(terms), _system(n), 0.1, ordering=_labels(n))
    assert first.class_supports == second.class_supports
    assert first.layer_classes == second.layer_classes


def test_the_sequence_is_symmetric_and_sums_to_dt():
    """Each colour class gets a total of dt, and the layer order reads the same backwards."""
    n = 4
    terms = _random_terms(n, np.random.default_rng(19), [(0, 1), (1, 2), (2, 3)])
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.2, order=2, ordering=_labels(n))
    totals = {}
    for c, tau in zip(sequence.layer_classes, sequence.taus):
        totals[c] = totals.get(c, 0.0) + tau
    for c, total in totals.items():
        assert total == pytest.approx(0.2, rel=1e-12)
    assert sequence.layer_classes == sequence.layer_classes[::-1]


def test_terms_with_the_same_support_are_merged_into_one_block():
    """Two terms on the same support give one block that is the sum of the two, so the layer holds
    exp(A+B) - not exp(A)exp(B), which for non-commuting A and B differ at first order in dt."""
    sysinf = _system(2)
    terms = [(0.9, {"s0": "sx", "s1": "sz"}), (0.4, {"s0": "sz", "s1": "sz"})]
    dt = 0.3
    sequence = TrotterSequence.build(_generator(terms), sysinf, dt, order=1, ordering=_labels(2))

    assert len(sequence.blocks) == 1
    support, block = sequence.blocks[0]
    assert support == ("s0", "s1")

    A = 0.9 * np.kron(SX, SZ)
    B = 0.4 * np.kron(SZ, SZ)
    assert np.max(np.abs(block - (-1j) * (A + B))) < 1e-14

    gate = np.array(sequence.operators[0][0].operator)
    summed = expm(-1j * dt * (A + B))
    product = expm(-1j * dt * A) @ expm(-1j * dt * B)
    assert np.max(np.abs(gate - summed)) < 1e-12
    assert np.max(np.abs(summed - product)) > 1e-3


def test_the_blocks_sum_to_the_dense_generator():
    """Merging and colouring only regroup terms - the blocks must still add up to -i H exactly."""
    n = 4
    terms = _random_terms(n, np.random.default_rng(23), [(0, 1), (1, 3), (0, 2)])
    labels = _labels(n)
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.1, ordering=labels)

    total = np.zeros((2**n, 2**n), dtype=np.complex128)
    for support, block in sequence.blocks:
        total += _embed(block, [labels.index(label) for label in support], [2] * n)
    assert np.max(np.abs(total + 1j * _dense_hamiltonian(terms, n))) < 1e-12


def test_an_explicit_term_list_builds_the_same_sequence_as_a_labelled_generator():
    n = 4
    terms = _random_terms(n, np.random.default_rng(29), [(0, 1), (2, 3)])
    labels = _labels(n)
    from_labelled = TrotterSequence.build(_generator(terms), _system(n), 0.1, ordering=labels)
    from_matrices = TrotterSequence.build(_matrix_terms(terms), _system(n), 0.1, ordering=labels)

    assert from_labelled.supports == from_matrices.supports
    for (_, a), (_, b) in zip(from_labelled.blocks, from_matrices.blocks):
        assert np.max(np.abs(a - b)) < 1e-14


# ------------------------------------------------------------------------------- order of accuracy


@pytest.mark.parametrize("kind", ["mps", "balanced"])
def test_second_order_sequence_converges_as_dt_squared(kind):
    n = 4
    terms = _random_terms(n, np.random.default_rng(31), [(0, 1), (1, 2), (2, 3)])
    coarse = _trotter_error(terms, n, kind, 0.08, 4, order=2)
    fine = _trotter_error(terms, n, kind, 0.04, 8, order=2)
    ratio = coarse / fine
    assert ratio == pytest.approx(4.0, rel=0.2), f"{kind}: error ratio {ratio} (errors {coarse}, {fine})"


def test_first_order_sequence_converges_as_dt():
    n = 4
    terms = _random_terms(n, np.random.default_rng(41), [(0, 1), (1, 2), (2, 3)])
    coarse = _trotter_error(terms, n, "mps", 0.02, 4, order=1)
    fine = _trotter_error(terms, n, "mps", 0.01, 8, order=1)
    ratio = coarse / fine
    assert ratio == pytest.approx(2.0, rel=0.2), f"error ratio {ratio} (errors {coarse}, {fine})"


@pytest.mark.parametrize("kind", ["mps", "balanced"])
def test_a_tree_with_longer_range_couplings_still_converges_as_dt_squared(kind):
    """Couplings that are not nearest neighbour in the leaf ordering, so the classes are not just
    even and odd bonds and the gates span several tree levels."""
    n = 5
    terms = _random_terms(n, np.random.default_rng(43), [(0, 3), (1, 4), (2, 3)])
    coarse = _trotter_error(terms, n, kind, 0.08, 3, order=2)
    fine = _trotter_error(terms, n, kind, 0.04, 6, order=2)
    ratio = coarse / fine
    assert ratio == pytest.approx(4.0, rel=0.2), f"{kind}: error ratio {ratio} (errors {coarse}, {fine})"


def test_a_single_class_sequence_is_exact():
    """With only commuting, support-disjoint blocks there is one colour class and so no Trotter
    error at all, at any dt."""
    n = 4
    terms = [(0.7, {"s0": "sz", "s1": "sz"}), (1.3, {"s2": "sx", "s3": "sx"})]
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.5, order=2, ordering=_labels(n))
    assert len(sequence.class_supports) == 1
    assert _trotter_error(terms, n, "mps", 0.5, 3, order=2) < 1e-11


# ------------------------------------------------------------------------------- paired Liouville


def _paired_liouville_reference(terms, n):
    """-i[H, .] as the codebase's own paired-Liouville SOP, made dense (4^n by 4^n)."""
    sysinf = _system(n)
    labels = _labels(n)
    raw = sysinf.build_system_modes(labels)
    site_map = raw["primitive_label_to_index"]
    H = _generator(terms).compile(site_map, len(site_map))
    labelled = lCSOP(H, {v: k for k, v in site_map.items()})

    lsys = sysinf.liouville_space(grouping="paired", suffix="~")
    commutator, _ = SuperOp.commutator(labelled, sysinf, lsys)
    lraw = lsys.build_system_modes(labels)
    compiled = commutator.compile(lraw["primitive_label_to_index"], len(lraw["primitive_label_to_index"]))
    return -1.0j * np.array(convert_to_dense(compiled, lraw["system_modes"]), dtype=np.complex128)


def test_liouville_blocks_match_the_codebases_own_paired_superoperator():
    """The paired convention (leaf index a*d+b, ket first) is the one liouville_space_superoperator
    and SystemInfo.liouville_space(grouping="paired") use; the promoted blocks must sum to exactly
    the same superoperator as the codebase builds symbolically."""
    n = 3
    terms = _random_terms(n, np.random.default_rng(47), [(0, 1), (1, 2)])
    labels = _labels(n)
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.05, liouville=True, ordering=labels)

    total = np.zeros((4**n, 4**n), dtype=np.complex128)
    for support, block in sequence.blocks:
        total += _embed(block, [labels.index(label) for label in support], [4] * n)
    assert np.max(np.abs(total - _paired_liouville_reference(terms, n))) < 1e-12


def _liouville_error(terms, n, dt, nsteps, order, dissipators=None, factorise=True, state=None):
    """max|sequence applied to a product density matrix - dense expm of the superoperator|."""
    labels = _labels(n)
    sysinf = _system(n)
    sequence = TrotterSequence.build(
        _generator(terms), sysinf, dt, order=order, liouville=True, ordering=labels,
        dissipators=dissipators, factorise=factorise,
    )

    rng = np.random.default_rng(101)
    rhos = []
    for _ in range(n):
        M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = M @ M.conj().T
        rhos.append(rho / np.trace(rho))

    A = ttn(_topology("mps", [4] * n), dtype=np.complex128)
    A.set_product([rho.flatten() for rho in rhos])
    vec = np.array(A.todense())
    sequence.step(A, nsteps)
    got = np.array(A.todense())
    if state is not None:
        state.append(got)

    L = _paired_liouville_reference(terms, n)
    for rate, ops in dissipators or []:
        sites = sorted(labels.index(label) for label in ops)
        jump = reduce(np.kron, [ops[labels[site]] for site in sites])
        dims = [2] * len(sites)
        identity = np.eye(int(np.prod(dims)), dtype=np.complex128)
        LdL = jump.conj().T @ jump
        S = rate * (np.kron(jump, jump.conj()) - 0.5 * np.kron(LdL, identity) - 0.5 * np.kron(identity, LdL.T))
        k = len(sites)
        perm = []
        for i in range(k):
            perm += [i, k + i]
        perm = perm + [2 * k + p for p in perm]
        D = int(np.prod(dims)) ** 2
        S = S.reshape(list(dims) * 4).transpose(perm).reshape(D, D)
        L += _embed(S, sites, [4] * n)

    want = expm(dt * nsteps * L) @ vec
    return float(np.max(np.abs(got - want)))


def test_liouville_dynamics_converges_as_dt_squared():
    """Three spins in paired Liouville space (leaves of dimension 4, a 64 by 64 superoperator)."""
    n = 3
    terms = _random_terms(n, np.random.default_rng(53), [(0, 1), (1, 2)])
    coarse = _liouville_error(terms, n, 0.08, 4, order=2)
    fine = _liouville_error(terms, n, 0.04, 8, order=2)
    ratio = coarse / fine
    assert ratio == pytest.approx(4.0, rel=0.2), f"error ratio {ratio} (errors {coarse}, {fine})"


def test_liouville_dynamics_with_dissipators_matches_the_dense_lindbladian():
    """Lindblad jump operators enter as extra local superoperator blocks on the same paired leaves."""
    n = 3
    terms = _random_terms(n, np.random.default_rng(59), [(0, 1), (1, 2)])
    lowering = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    dissipators = [(0.7, {"s0": lowering}), (0.3, {"s2": lowering.conj().T})]

    coarse = _liouville_error(terms, n, 0.08, 4, order=2, dissipators=dissipators)
    fine = _liouville_error(terms, n, 0.04, 8, order=2, dissipators=dissipators)
    assert fine < 5e-3
    ratio = coarse / fine
    assert ratio == pytest.approx(4.0, rel=0.25), f"error ratio {ratio} (errors {coarse}, {fine})"


def test_dissipators_preserve_the_trace():
    """A dissipative layer is not unitary; its correctness shows up as trace preservation of the
    paired density matrix, which the identity product state measures directly."""
    n = 3
    labels = _labels(n)
    terms = _random_terms(n, np.random.default_rng(61), [(0, 1), (1, 2)])
    lowering = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sequence = TrotterSequence.build(
        _generator(terms), _system(n), 0.05, order=2, liouville=True, ordering=labels,
        dissipators=[(0.9, {"s1": lowering})],
    )

    A = ttn(_topology("mps", [4] * n), dtype=np.complex128)
    rho = np.array([[0.8, 0.1], [0.1, 0.2]], dtype=np.complex128)
    A.set_product([rho.flatten()] * n)
    trace_vector = np.kron(np.kron(np.eye(2).flatten(), np.eye(2).flatten()), np.eye(2).flatten())

    before = complex(np.dot(trace_vector, np.array(A.todense())))
    sequence.step(A, 5)
    after = complex(np.dot(trace_vector, np.array(A.todense())))
    assert abs(after - before) < 1e-9
    assert abs(before - 1.0) < 1e-12


def test_dissipators_require_liouville_space():
    with pytest.raises(ValueError):
        TrotterSequence.build(
            _generator([(1.0, {"s0": "sz"})]), _system(2), 0.1, ordering=_labels(2),
            dissipators=[(1.0, {"s0": np.eye(2, dtype=np.complex128)})],
        )


# ------------------------------------------------------------------- routing, caching and guards


def test_single_leaf_blocks_take_the_product_operator_route():
    """A generator of purely one-body terms colours into a single class of single-leaf blocks, which
    is exactly the layer apply_operators short circuits straight to apply_product_operator (no ttno
    is built).  Checked without timing: the short circuit and the forced ttno path agree exactly,
    and a layer restricted to one leaf reports fewer active nodes than one covering every leaf."""
    n = 4
    labels = _labels(n)
    terms = [(0.4, {labels[i]: "sz"}) for i in range(n)] + [(0.6, {labels[i]: "sx"}) for i in range(n)]
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.1, order=2, ordering=labels)

    assert len(sequence.class_supports) == 1
    assert all(len(support) == 1 for support in sequence.supports)

    topo = _topology("mps", [2] * n)
    short_circuit = _state(topo)
    short_circuit.apply_operators(sequence.operators[0])
    via_ttno = _state(topo)
    via_ttno.apply_operators(sequence.operators[0], force_ttno=True)
    err = float(np.max(np.abs(np.array(short_circuit.todense()) - np.array(via_ttno.todense()))))
    assert err < 1e-12

    one_leaf = TrotterSequence.build(_generator([(0.4, {labels[0]: "sz"})]), _system(n), 0.1, order=1, ordering=labels)
    A = _state(topo)
    assert sum(one_leaf.layers[0].active_nodes(A)) < sum(sequence.layers[0].active_nodes(A))


def test_exponentials_are_cached_across_builds_with_the_same_generator_dt_and_order():
    n = 4
    terms = _random_terms(n, np.random.default_rng(67), [(0, 1), (2, 3)])
    generator = _generator(terms)

    TrotterSequence.cache_clear()
    TrotterSequence.build(generator, _system(n), 0.1, order=2, ordering=_labels(n))
    first = TrotterSequence.cache_info()
    assert first["misses"] > 0

    TrotterSequence.build(generator, _system(n), 0.1, order=2, ordering=_labels(n))
    second = TrotterSequence.cache_info()
    assert second["misses"] == first["misses"]
    assert second["hits"] > first["hits"]

    # a different dt is a different exponential
    TrotterSequence.build(generator, _system(n), 0.05, order=2, ordering=_labels(n))
    assert TrotterSequence.cache_info()["misses"] > first["misses"]
    TrotterSequence.cache_clear()
    assert TrotterSequence.cache_info() == {"hits": 0, "misses": 0, "size": 0}


def test_a_symmetric_sequence_reuses_each_taus_exponential():
    """The 2nd order sequence applies most classes twice at the same tau, so it must not
    exponentiate the same block twice."""
    n = 4
    terms = _random_terms(n, np.random.default_rng(71), [(0, 1), (1, 2), (2, 3)])
    TrotterSequence.cache_clear()
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.1, order=2, ordering=_labels(n))
    nblocks_applied = sum(len(ops) for ops in sequence.operators)
    assert TrotterSequence.cache_info()["misses"] < nblocks_applied
    TrotterSequence.cache_clear()


@pytest.mark.parametrize("order", [0, 3, 4])
def test_unsupported_order_is_rejected(order):
    with pytest.raises(ValueError):
        TrotterSequence.build(_generator([(1.0, {"s0": "sz"})]), _system(2), 0.1, order=order, ordering=_labels(2))


def test_an_unknown_label_is_rejected():
    with pytest.raises(ValueError):
        TrotterSequence.build([(1.0, {"nope": np.eye(2, dtype=np.complex128)})], _system(2), 0.1, ordering=_labels(2))


def test_layers_can_be_built_as_ttnos():
    """The emitted OpLayer objects are ordinary layers - they build a ttno over the tree."""
    n = 4
    terms = _random_terms(n, np.random.default_rng(73), [(0, 1), (2, 3)])
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.1, ordering=_labels(n))
    A = _state(_topology("mps", [2] * n))
    for layer in sequence.layers:
        assert layer.size() > 0
        layer.build(A)


def test_composite_leaves_hold_several_primitive_modes():
    """A term written on one primitive of a composite mode becomes a gate on that whole leaf, with
    the identity on the composite's other primitives."""
    sysinf = SystemInfo()
    sysinf["A"] = {"p0": tls_mode(), "p1": tls_mode()}
    sysinf["B"] = {"p2": tls_mode()}
    terms = [(0.9, {"p0": "sz"}), (0.5, {"p1": "sx", "p2": "sz"})]
    sequence = TrotterSequence.build(_generator(terms), sysinf, 0.1, order=2, ordering=["A", "B"])

    supports = dict(sequence.blocks)
    assert set(supports) == {("A",), ("A", "B")}
    assert np.max(np.abs(supports[("A",)] - (-1j) * 0.9 * np.kron(SZ, np.eye(2)))) < 1e-14
    assert np.max(np.abs(supports[("A", "B")] - (-1j) * 0.5 * np.kron(np.kron(np.eye(2), SX), SZ))) < 1e-14

    A = ttn(_topology("mps", [4, 2]), dtype=np.complex128)
    A.set_seed(5)
    A.random()
    A.normalise()
    psi = np.array(A.todense())
    sequence.step(A, 3)
    H = 0.9 * np.kron(np.kron(SZ, np.eye(2)), np.eye(2)) + 0.5 * np.kron(np.kron(np.eye(2), SX), SZ)
    want = expm(-1j * 0.3 * H) @ psi
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-10


def test_fermionic_operators_are_rejected():
    sysinf = SystemInfo()
    sysinf["f0"] = tp.fermion_mode()
    sysinf["f1"] = tp.fermion_mode()
    b = OperatorBuilder()
    generator = b.wrap(1.0 * b.op("cdag", "f0") * b.op("c", "f1"))
    with pytest.raises(NotImplementedError):
        TrotterSequence.build(generator, sysinf, 0.1, ordering=["f0", "f1"])


# Ket and bra factorisation of Hamiltonian blocks in paired Liouville space.


@pytest.mark.parametrize("order", [1, 2])
def test_factorised_and_combined_liouville_sequences_agree(order):
    """The two routes must agree to numerical precision, not just to the Trotter error."""
    n = 3
    terms = _random_terms(n, np.random.default_rng(67), [(0, 1), (1, 2)])
    factorised, combined = [], []
    err_f = _liouville_error(terms, n, 0.05, 3, order=order, factorise=True, state=factorised)
    err_c = _liouville_error(terms, n, 0.05, 3, order=order, factorise=False, state=combined)
    assert float(np.max(np.abs(factorised[0] - combined[0]))) < 1e-12
    assert abs(err_f - err_c) < 1e-12


@pytest.mark.parametrize("order,expected", [(1, 2.0), (2, 4.0)])
def test_factorised_sequence_keeps_its_order_of_convergence(order, expected):
    n = 3
    terms = _random_terms(n, np.random.default_rng(71), [(0, 1), (1, 2)])
    coarse = _liouville_error(terms, n, 0.08, 4, order=order, factorise=True)
    fine = _liouville_error(terms, n, 0.04, 8, order=order, factorise=True)
    ratio = coarse / fine
    assert ratio == pytest.approx(expected, rel=0.25), f"error ratio {ratio} (errors {coarse}, {fine})"


def test_a_dissipative_block_stays_combined():
    """A block a dissipator contributes to is not a commutator, so it has no ket and bra factors:
    its class emits the one combined gate, where a Hamiltonian-only class emits two layers."""
    n = 1
    labels = _labels(n)
    terms = _random_terms(n, np.random.default_rng(73), [])
    lowering = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)

    unitary = TrotterSequence.build(
        _generator(terms), _system(n), 0.05, order=1, liouville=True, ordering=labels, factorise=True,
    )
    dissipative = TrotterSequence.build(
        _generator(terms), _system(n), 0.05, order=1, liouville=True, ordering=labels, factorise=True,
        dissipators=[(0.7, {"s0": lowering})],
    )
    assert len(unitary.layers) == 2 * len(dissipative.layers)
    assert len(dissipative.layers) == 1


def test_factorised_liouville_dynamics_with_a_dissipator_matches_the_dense_lindbladian():
    """The mixed case: the Hamiltonian blocks factorise while the dissipative one does not."""
    n = 3
    terms = _random_terms(n, np.random.default_rng(79), [(0, 1), (1, 2)])
    lowering = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    dissipators = [(0.7, {"s0": lowering}), (0.3, {"s2": lowering.conj().T})]
    coarse = _liouville_error(terms, n, 0.08, 4, order=2, dissipators=dissipators, factorise=True)
    fine = _liouville_error(terms, n, 0.04, 8, order=2, dissipators=dissipators, factorise=True)
    assert fine < 5e-3
    ratio = coarse / fine
    assert ratio == pytest.approx(4.0, rel=0.25), f"error ratio {ratio} (errors {coarse}, {fine})"


def test_step_accepts_the_deprecated_nsteps_keyword():
    n = 3
    terms = _random_terms(n, np.random.default_rng(5), [(0, 1), (1, 2)])
    sequence = TrotterSequence.build(_generator(terms), _system(n), 0.05, order=2, ordering=_labels(n))
    A, B = _state(_topology("mps", [2] * n)), _state(_topology("mps", [2] * n))
    sequence.step(A, nstep=2)
    with pytest.warns(DeprecationWarning, match="nsteps"):
        sequence.step(B, nsteps=2)
    np.testing.assert_allclose(np.array(B.todense()), np.array(A.todense()), rtol=1e-10, atol=1e-12)
