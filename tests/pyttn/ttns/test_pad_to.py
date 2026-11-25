import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import (
    SOP,
    matrix_element,
    ms_ttn,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)

# Tests for ttn.pad_to()/ms_ttn.pad_to() (ttnpp/ttns_lib/ttn/ttnbase.hpp): growing every bond of a
# network up to a target tree of bond dimensions must leave the state it holds untouched, must leave
# the orthogonality centre, the norm and the frozen/true-dimension cache valid, and must reproduce
# the bond dimensions (and the frozen flags) of a network constructed at the target dimensions.

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _mps(n, chi):
    return ntreeBuilder.mps_tree([2] * n, chi)


def _balanced(n, chi):
    return ntreeBuilder.mlmctdh_tree([2] * n, 2, chi)


def _degree3(n, chi):
    return ntreeBuilder.mlmctdh_tree([2] * n, 3, chi)


TOPOLOGIES = {"mps": _mps, "balanced": _balanced, "degree3": _degree3}
NLEAVES = {"mps": 6, "balanced": 6, "degree3": 9}


def _state(topology, capacity=None, seed=5):
    A = ttn(topology, capacity if capacity is not None else topology, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    return A


def _bonds(A):
    return dict(A.bond_dimensions())


def _capacities(A):
    return dict(A.bond_capacities())


def _frozen(A):
    return [A.node(i).is_frozen() for i in range(A.ntensors())]


@pytest.mark.parametrize("name", list(TOPOLOGIES))
def test_pad_to_reaches_the_target_without_changing_the_state(name):
    """Padding grows every bond to the dimensions of a network built at the target and leaves the dense state alone."""
    builder, n = TOPOLOGIES[name], NLEAVES[name]
    A = _state(builder(n, 2))
    target = builder(n, 8)
    reference = ttn(target, dtype=np.complex128)
    before = np.asarray(A.todense()).reshape(-1)

    A.pad_to(target)

    assert _bonds(A) == _bonds(reference)
    assert np.max(np.abs(np.asarray(A.todense()).reshape(-1) - before)) < 1e-14
    assert A.norm() == pytest.approx(1.0, abs=1e-13)
    assert A.is_orthogonalised()
    assert A.orthogonality_centre() < A.ntensors()


def test_pad_to_copies_the_occupied_functions_rather_than_recomputing_them():
    """The occupied functions are copied, so the dense state only moves by the rounding of a contraction over the wider bonds."""
    A = _state(_mps(6, 2))
    before = np.asarray(A.todense()).reshape(-1)
    A.pad_to(_mps(6, 8))
    assert np.max(np.abs(np.asarray(A.todense()).reshape(-1) - before)) < 4e-16


def test_pad_to_caps_the_target_at_the_local_dimensions():
    """A target beyond what the subtree or its complement can support is clipped exactly as construction clips it."""
    A = _state(_mps(6, 2))
    target = _mps(6, 64)
    reference = ttn(target, dtype=np.complex128)
    A.pad_to(target)
    assert _bonds(A) == _bonds(reference)
    assert max(_bonds(A).values()) < 64


def test_pad_to_leaves_bonds_that_are_already_larger_alone():
    """Padding never shrinks a bond, and a network already at or above the target is untouched."""
    A = _state(_mps(6, 8))
    before_bonds = _bonds(A)
    before = np.asarray(A.todense()).reshape(-1)
    A.pad_to(_mps(6, 2))
    assert _bonds(A) == before_bonds
    assert np.array_equal(np.asarray(A.todense()).reshape(-1), before)


def test_pad_to_grows_capacity_only_when_the_target_needs_it():
    """A bond capacity below the target is grown to it, and a capacity already above the target is kept."""
    tight = _state(_mps(6, 2))
    tight.pad_to(_mps(6, 8))
    grown = _capacities(tight)
    assert grown == _bonds(tight)

    spare = _state(_mps(6, 2), capacity=_mps(6, 16))
    before = _capacities(spare)
    spare.pad_to(_mps(6, 8))
    assert _capacities(spare) == before
    assert all(before[bond] >= _bonds(spare)[bond] for bond in before)


@pytest.mark.parametrize("name", list(TOPOLOGIES))
def test_pad_to_leaves_the_frozen_state_as_a_fresh_network_has_it(name):
    """The true-dimension and frozen caches come back as they are on a network constructed at the target dimensions."""
    builder, n = TOPOLOGIES[name], NLEAVES[name]
    A = _state(builder(n, 2))
    target = builder(n, 8)
    A.pad_to(target)
    assert _frozen(A) == _frozen(_state(target))


def test_pad_to_rejects_a_mismatched_topology():
    """A target tree of a different structure or different local dimensions is refused."""
    A = _state(_mps(6, 2))
    with pytest.raises(RuntimeError, match="same tree structure"):
        A.pad_to(_mps(8, 4))
    with pytest.raises(RuntimeError, match="same tree structure"):
        A.pad_to(ntreeBuilder.mps_tree([3] * 6, 4))


def test_pad_to_accepts_another_network_as_the_target():
    """The target bond dimensions can be given as another network of the same structure."""
    A = _state(_mps(6, 2))
    reference = ttn(_mps(6, 8), dtype=np.complex128)
    before = np.asarray(A.todense()).reshape(-1)
    A.pad_to(reference)
    assert _bonds(A) == _bonds(reference)
    assert np.max(np.abs(np.asarray(A.todense()).reshape(-1) - before)) < 1e-14


def test_ms_pad_to_pads_every_slice_without_changing_any_of_them():
    """Every set of a multiset network is padded to the same target, and no slice's overlap with itself changes."""
    nset = 3
    topology = _mps(5, 2)
    A = ms_ttn(nset, topology, dtype=np.complex128)
    A.set_seed(11)
    A.random()
    before = [np.asarray(ttn(A.slice(i)).todense()).reshape(-1) for i in range(nset)]

    target = _mps(5, 8)
    A.pad_to(target)

    reference = ttn(target, dtype=np.complex128)
    after = [ttn(A.slice(i)) for i in range(nset)]
    for i in range(nset):
        assert dict(after[i].bond_dimensions()) == dict(reference.bond_dimensions())
        dense = np.asarray(after[i].todense()).reshape(-1)
        assert np.max(np.abs(dense - before[i])) < 1e-13
        for j in range(nset):
            assert complex(np.vdot(before[j], before[i])) == pytest.approx(complex(np.vdot(np.asarray(ttn(A.slice(j)).todense()).reshape(-1), dense)), abs=1e-13)
    assert A.norm() == pytest.approx(1.0, abs=1e-12)
    assert A.is_orthogonalised()


def test_ms_pad_to_keeps_a_zero_coefficient_slice_valid():
    """A slice carrying no weight is padded like any other and stays a usable, normalisable network."""
    nset = 2
    topology = _mps(5, 2)
    A = ms_ttn(nset, topology, dtype=np.complex128)
    A.set_seed(13)
    A.set_product(np.array([1.0 + 0.0j, 0.0 + 0.0j]), [[np.array([1.0, 0.0]) for _ in range(5)] for _ in range(nset)])

    target = _mps(5, 8)
    A.pad_to(target)

    reference = ttn(target, dtype=np.complex128)
    for i in range(nset):
        assert dict(ttn(A.slice(i)).bond_dimensions()) == dict(reference.bond_dimensions())
    assert A.norm() == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(np.asarray(ttn(A.slice(1)).todense()).reshape(-1))) < 1e-14


def _tfim(n, J=1.0, h=0.7):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    H = SOP(n)
    for i in range(n):
        H += -h * sOP("sx", i)
    for i in range(n - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _dense_tfim(n, J=1.0, h=0.7):
    def embed(op, site):
        out = np.eye(1, dtype=np.complex128)
        for i in range(n):
            out = np.kron(out, op if i == site else np.eye(2, dtype=np.complex128))
        return out

    H = np.zeros((2**n, 2**n), dtype=np.complex128)
    for i in range(n):
        H += -h * embed(SX, i)
    for i in range(n - 1):
        H += -J * embed(SZ, i) @ embed(SZ, i + 1)
    return H


def test_padding_makes_a_one_site_tdvp_run_no_worse_than_the_unpadded_one():
    """One-site TDVP from the padded state stays closer to the exact propagation than from the same state unpadded."""
    n, dt, nstep = 6, 0.02, 20
    sysinf, H = _tfim(n)
    dense = _dense_tfim(n)

    unpadded = _state(_mps(n, 2), capacity=_mps(n, 8), seed=17)
    values, vectors = np.linalg.eigh(dense)
    psi0 = np.asarray(unpadded.todense()).reshape(-1)

    op = sop_operator(H, unpadded, sysinf)
    mel = matrix_element(unpadded)
    assert complex(mel(op, unpadded, unpadded)) == pytest.approx(complex(np.vdot(psi0, dense @ psi0)), abs=1e-10)

    exact = vectors @ (np.exp(-1.0j * values * dt * nstep) * (vectors.conj().T @ psi0))

    def run(A):
        h_op = sop_operator(H, A, sysinf)
        sweep = tdvp(A, h_op, krylov_dim=12)
        sweep.dt = dt
        sweep.coefficient = -1.0j
        for _ in range(nstep):
            sweep.step(A, h_op)
        psi = np.asarray(A.todense()).reshape(-1)
        return 1.0 - abs(np.vdot(exact, psi))

    padded = _state(_mps(n, 2), capacity=_mps(n, 8), seed=17)
    padded.pad_to(_mps(n, 8))
    assert np.max(np.abs(np.asarray(padded.todense()).reshape(-1) - psi0)) < 1e-14

    padded_error = run(padded)
    unpadded_error = run(unpadded)
    assert padded_error <= unpadded_error + 1e-12
    assert unpadded_error > 1e-9
