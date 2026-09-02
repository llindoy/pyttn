import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import (
    SOP,
    coeff,
    combine,
    compress_ttno,
    dmrg,
    matrix_element,
    ntreeBuilder,
    sOP,
    sop_operator,
    spin_mode,
    system_modes,
    to_dense_ttno,
    to_sparse_ttno,
    ttn,
    ttno_compress_report,
)

# Tests for the SVD rounding of a summed TTNO.  combine() concatenates term
# lists, so N summands add their bond dimensions; compress_ttno() rounds that
# back down.  Ground truth throughout is pre-existing machinery: matrix_element
# against the uncompressed operator, and for the smallest cases an exact
# densification over the whole product basis.

def _chain(N, chi=4):
    return ntreeBuilder.mps_tree([2] * N, chi)


def _binary(N, chi=4):
    return ntreeBuilder.mlmctdh_tree([2] * N, 2, chi)


TOPOLOGIES = [
    ("MPS chain", 5, _chain(5)),
    ("balanced binary tree", 4, _binary(4)),
    ("star topology (arity 3)", 3, "(1(1(2))(1(2))(1(2)))"),
    ("mixed-arity multi-level", 4, "(1(1(2))(1(1(2))(1(2)))(1(2)))"),
]

LABELS = ["sx", "sy", "sz"]


def _sysinf(N):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = spin_mode(2)
    return sysinf


def _random_summand(rng, N, decay=1.0, index=0, real=False):
    """A single low-rank SOP: one product over a random subset of the modes."""
    s = SOP(N)
    nfac = int(rng.integers(1, min(N, 3) + 1))
    modes = rng.choice(N, size=nfac, replace=False)
    term = None
    for mu in modes:
        op = sOP(LABELS[int(rng.integers(0, 3))], int(mu))
        term = op if term is None else term * op
    scale = decay**index
    c = complex(rng.uniform(-1, 1) * scale, 0.0 if real else rng.uniform(-1, 1) * scale)
    s += c * term
    return s


def _combined(topo, N, nsum, seed, decay=1.0, real=False):
    """Sums nsum random low-rank operators with combine(), returning the reference ttn too."""
    rng = np.random.default_rng(seed)
    sysinf = _sysinf(N)
    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()

    total = None
    for i in range(nsum):
        op = sop_operator(_random_summand(rng, N, decay, i, real), ref, sysinf)
        total = op if total is None else combine(total, op)
    return total, ref


def _max_bond(op):
    return max(op.bond_dimensions().values())


def _random_states(topo, n, seed0):
    out = []
    for i in range(n):
        psi = ttn(topo, dtype=complex)
        psi.set_seed(seed0 + i)
        psi.random()
        out.append(psi)
    return out


def _max_rel_melement_error(topo, a, b, nstates=5, seed0=4000):
    bras = _random_states(topo, nstates, seed0)
    kets = _random_states(topo, nstates, seed0 + 500)
    mel = matrix_element(bras[0], nbuffers=1)
    err, scale = 0.0, 0.0
    for bra, ket in zip(bras, kets):
        ea = mel(a, bra, ket)
        eb = mel(b, bra, ket)
        err = max(err, abs(ea - eb))
        scale = max(scale, abs(ea))
    return err / scale


def _product_basis(topo, dims):
    total = int(np.prod(dims))
    basis = []
    for flat in range(total):
        occ, rem = [], flat
        for d in reversed(dims):
            occ.append(rem % d)
            rem //= d
        b = ttn(topo, dtype=complex)
        b.set_state(occ[::-1])
        basis.append(b)
    return basis


def _densify(op, basis):
    mel = matrix_element(basis[0], nbuffers=1)
    n = len(basis)
    out = np.zeros((n, n), dtype=complex)
    for j in range(n):
        for i in range(n):
            out[i, j] = mel(op, basis[i], basis[j])
    return out


@pytest.mark.parametrize("label, N, topo", TOPOLOGIES)
@pytest.mark.parametrize("nsum", [10, 30])
def test_compress_preserves_matrix_elements(label, N, topo, nsum):
    total, _ = _combined(topo, N, nsum, seed=17 + nsum)
    rep = ttno_compress_report()
    comp = compress_ttno(total, report=rep)

    err = _max_rel_melement_error(topo, total, comp)
    assert err < 1e-11, f"{label} (nsum={nsum}): compressed operator differs (rel err={err})"
    assert rep.max_bond_before == _max_bond(total)
    assert rep.max_bond_after == _max_bond(comp)


@pytest.mark.parametrize("label, N, topo", TOPOLOGIES)
def test_compress_matches_densified_operator_exactly(label, N, topo):
    total, _ = _combined(topo, N, 12, seed=5)
    comp = compress_ttno(total, tol=1e-14)

    basis = _product_basis(topo, [2] * N)
    dref = _densify(total, basis)
    dcomp = _densify(comp, basis)
    err = float(np.max(np.abs(dref - dcomp)))
    scale = float(np.max(np.abs(dref)))
    assert err < 1e-10 * scale, f"{label}: densified compressed operator differs (max err={err})"


@pytest.mark.parametrize("label, N, topo", TOPOLOGIES)
@pytest.mark.parametrize("nsum", [10, 30])
def test_compress_reduces_bond_dimension(label, N, topo, nsum):
    total, _ = _combined(topo, N, nsum, seed=101 + nsum)
    rep = ttno_compress_report()
    comp = compress_ttno(total, report=rep)

    # every summand is a single product, so its own bonds are 2 at most (the
    # operator plus the identity) and combine() makes them add
    additive = rep.max_bond_before
    reduced = rep.max_bond_after
    assert additive >= nsum, f"{label}: combine() did not add bonds as expected ({additive} for {nsum} summands)"
    assert reduced < additive, f"{label} (nsum={nsum}): bond {additive} -> {reduced} is not a reduction"
    assert rep.total_bond_after < 0.75 * rep.total_bond_before, f"{label} (nsum={nsum}): total bond {rep.total_bond_before} -> {rep.total_bond_after}"
    if nsum >= 30:
        # a two-dimensional mode carries a four-dimensional operator space, so
        # the true rank saturates long before the additive bond does
        assert reduced <= 0.6 * additive, f"{label} (nsum={nsum}): bond {additive} -> {reduced} is not a substantial reduction"
    # the rounding was lossless, so the reduction is a genuine rank reduction
    assert rep.max_discarded_weight < 1e-12
    assert _max_rel_melement_error(topo, total, comp) < 1e-11


@pytest.mark.parametrize("tol", [1e-2, 1e-4, 1e-6, 1e-8])
def test_tol_controls_the_error(tol):
    # a decaying coefficient spectrum, so that tol actually bites
    label, N, topo = TOPOLOGIES[1]
    total, _ = _combined(topo, N, 40, seed=909, decay=0.75)
    rep = ttno_compress_report()
    comp = compress_ttno(total, tol=tol, report=rep)

    err = _max_rel_melement_error(topo, total, comp)
    # the discarded weight is the exact relative Hilbert-Schmidt error of each
    # bond truncation, and no bond may discard more than tol allows
    assert rep.max_discarded_weight <= tol * 1.000001
    # a handful of bonds are truncated, so the total error stays within a small
    # multiple of tol
    assert err < 100 * tol, f"tol={tol}: rel err {err} is not controlled by tol"


def test_leaf_to_root_half_is_exact_by_default():
    # the leaf-to-root half sees only each subtree's own singular values, so a cut
    # there is one-directional in a way the root-to-leaf half's is not.  It is
    # therefore exact by default, leaving the root-to-leaf half - where the rest
    # of the tree is isometric and the singular values are the true ones - as the
    # only place a truncation decision is taken.
    label, N, topo = TOPOLOGIES[1]
    total, _ = _combined(topo, N, 40, seed=909, decay=0.75)

    rep = ttno_compress_report()
    compress_ttno(total, tol=1e-3, report=rep)
    assert rep.max_zip_discarded_weight < 1e-12
    assert rep.max_discarded_weight > 1e-6

    # raising zip_tol turns that half into a zip-up style pre-truncation, which
    # can only ever shrink the result further (it may find nothing to drop, when
    # the subtree spectra already fall off a cliff)
    rep2 = ttno_compress_report()
    comp2 = compress_ttno(total, tol=1e-3, zip_tol=1e-1, report=rep2)
    assert rep2.max_zip_discarded_weight >= 0.0
    assert rep2.max_bond_after <= rep.max_bond_after
    assert _max_rel_melement_error(topo, total, comp2) < 1.0


def test_tol_monotonically_trades_bond_for_accuracy():
    label, N, topo = TOPOLOGIES[1]
    total, _ = _combined(topo, N, 40, seed=909, decay=0.75)

    bonds, errs = [], []
    for tol in [1e-2, 1e-4, 1e-6, 1e-8, 0.0]:
        comp = compress_ttno(total, tol=tol)
        bonds.append(_max_bond(comp))
        errs.append(_max_rel_melement_error(topo, total, comp))

    assert bonds == sorted(bonds), f"bond dimension is not monotone in tol: {bonds}"
    assert errs[0] > errs[-1], f"error did not improve as tol tightened: {errs}"
    assert errs[-1] < 1e-11


@pytest.mark.parametrize("nbond", [1, 2, 4, 8])
def test_nbond_caps_every_bond(nbond):
    label, N, topo = TOPOLOGIES[0]
    total, _ = _combined(topo, N, 20, seed=31)
    comp = compress_ttno(total, nbond=nbond)
    assert _max_bond(comp) <= nbond
    # nbond=0 is the "uncapped" sentinel, mirroring the state-side truncate
    assert _max_bond(compress_ttno(total, nbond=0)) > 1


def test_nbond_and_tol_combine():
    label, N, topo = TOPOLOGIES[1]
    total, _ = _combined(topo, N, 40, seed=909, decay=0.75)
    tol_only = _max_bond(compress_ttno(total, tol=1e-10))
    assert tol_only > 3
    assert _max_bond(compress_ttno(total, tol=1e-10, nbond=3)) <= 3


def test_dense_input_and_mixed_input():
    label, N, topo = TOPOLOGIES[1]
    sysinf = _sysinf(N)
    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()

    sop = SOP(N)
    sop += 0.7 * sOP("sz", 0) * sOP("sz", 1)
    sop += -1.1 * sOP("sx", 2) * sOP("sx", 3)
    sop += 0.3 * sOP("sy", 1) * sOP("sy", 2)
    sparse = sop_operator(sop, ref, sysinf)
    dense = to_dense_ttno(sparse)

    comp = compress_ttno(dense)
    assert _max_rel_melement_error(topo, sparse, comp) < 1e-11

    other, _ = _combined(topo, N, 8, seed=77)
    mixed = combine(dense, other)
    comp_mixed = compress_ttno(mixed)
    assert _max_rel_melement_error(topo, mixed, comp_mixed) < 1e-11
    assert _max_bond(comp_mixed) < _max_bond(mixed)


def test_sparse_output_round_trips():
    label, N, topo = TOPOLOGIES[0]
    total, _ = _combined(topo, N, 12, seed=55)

    comp = compress_ttno(total, dense=False)
    assert _max_rel_melement_error(topo, total, comp) < 1e-11

    # a fully sparse result is exactly dense-representable again, and is what
    # combine() needs to fuse two rounded operators without an intermediate
    assert _max_rel_melement_error(topo, total, to_dense_ttno(comp)) < 1e-11
    assert _max_rel_melement_error(topo, total, to_sparse_ttno(compress_ttno(total))) < 1e-11


def test_eshift_preserved_and_result_recombines():
    label, N, topo = TOPOLOGIES[1]
    total, _ = _combined(topo, N, 10, seed=222)
    total.set_Eshift(complex(1.75, -0.25))

    comp = compress_ttno(total)
    assert abs(comp.Eshift - total.Eshift) < 1e-14
    assert _max_rel_melement_error(topo, total, comp) < 1e-11

    other, _ = _combined(topo, N, 5, seed=333)
    expect = combine(total, other)

    # a dense-section result still fuses with a fully sparse operand
    assert _max_rel_melement_error(topo, expect, combine(comp, other)) < 1e-11

    # and the compressing overload fuses two rounded operators
    fused = combine(comp, compress_ttno(other), tol=1e-12)
    assert _max_rel_melement_error(topo, expect, fused) < 1e-11
    assert abs(fused.Eshift - expect.Eshift) < 1e-14
    assert _max_bond(fused) <= _max_bond(expect)


def test_hermitian_operator_stays_hermitian():
    label, N, topo = TOPOLOGIES[1]
    total, _ = _combined(topo, N, 30, seed=444, decay=0.75, real=True)

    bras = _random_states(topo, 5, 8000)
    kets = _random_states(topo, 5, 8500)
    mel = matrix_element(bras[0], nbuffers=1)

    def hermiticity(op):
        err, scale = 0.0, 0.0
        for bra, ket in zip(bras, kets):
            e1 = mel(op, bra, ket)
            e2 = mel(op, ket, bra)
            err = max(err, abs(e1 - np.conj(e2)))
            scale = max(scale, abs(e1))
        return err / scale

    # the input is a real-coefficient sum of products of hermitian spin
    # operators, so it is hermitian to begin with
    assert hermiticity(total) < 1e-12

    # an exact rounding keeps it hermitian to machine precision, and a lossy one
    # degrades no worse than the weight it discarded
    assert hermiticity(compress_ttno(total)) < 1e-11
    for tol in [1e-6, 1e-3]:
        rep = ttno_compress_report()
        comp = compress_ttno(total, tol=tol, report=rep)
        assert hermiticity(comp) < 100 * tol, f"tol={tol}: hermiticity error exceeds the discarded weight"


def test_dmrg_ground_state_agrees():
    N = 6
    topo = ntreeBuilder.mlmctdh_tree([2] * N, 2, 16)
    sysinf = _sysinf(N)

    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()

    # transverse field Ising, assembled one term at a time through combine() so
    # that the bond dimension is the additive one compress_ttno() has to round
    total = None
    for i in range(N):
        s = SOP(N)
        s += -1.0 * sOP("sx", i)
        op = sop_operator(s, ref, sysinf)
        total = op if total is None else combine(total, op)
    for i in range(N - 1):
        s = SOP(N)
        s += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
        op = sop_operator(s, ref, sysinf)
        total = combine(total, op)

    comp = compress_ttno(total, tol=1e-12)
    assert _max_bond(comp) < _max_bond(total)

    def ground_state_energy(h):
        A = ttn(topo, dtype=complex)
        A.set_seed(7)
        A.random()
        sweep = dmrg(A, h, krylov_dim=12)
        e = None
        for _ in range(12):
            e = sweep(A, h)
        return np.real(e)

    e_ref = ground_state_energy(total)
    e_comp = ground_state_energy(comp)
    assert abs(e_ref - e_comp) < 1e-8, f"dmrg energies differ: {e_ref} vs {e_comp}"


def test_time_dependent_operator_is_rejected():
    N = 4
    label, _, topo = TOPOLOGIES[1]
    sysinf = _sysinf(N)
    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()

    s = SOP(N)
    s += coeff(lambda t: np.cos(t)) * sOP("sx", 0)
    s += 1.0 * sOP("sz", 1) * sOP("sz", 2)
    op = sop_operator(s, ref, sysinf)

    with pytest.raises(RuntimeError):
        compress_ttno(op)
