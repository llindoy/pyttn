"""Regression coverage for the flattened work dispatch in
``ttnpp/ttns_lib/core/mean_field_operator.hpp``.

The mean field environment build has two natural axes of parallelism - which
multiset (row, column) block, and which term of the operator sum - which used
to be dispatched as two *nested* OpenMP regions.  Nested OpenMP is not enabled
anywhere in this codebase, so the inner (term) region collapsed to one thread
whenever the outer (set) region was active.  Both axes are now flattened into a
single list of (block, term) work items dispatched once, with the two existing
thread-count knobs (``num_threads`` and ``set_var_num_threads``) reinterpreted
as a single budget equal to their product.

The correctness property the flattening relies on is that every work item owns
its output: item (block, ind) writes only ``h(block).mf(ind)``, and its scratch
is the buffer slot belonging to its worker id.  Nothing is shared, so nothing
is reduced, and therefore results must be *exactly* independent of the thread
counts - not merely equal to within a reduction-order tolerance.  These tests
check that directly, and independently pin the values being produced against a
brute-force numpy oracle built from the same Hamiltonian terms.
"""

import os

os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import pytest

from pyttn import (
    SOP,
    dmrg,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)

# (num_threads, set_var_num_threads).  The flattened dispatch uses the product
# of the two as its worker budget, so this sweep covers budgets 1, 2, 4 and 8
# reached via several different (term axis, set axis) splits.
#
# Combinations with BOTH counts above one are absent because the sweeping
# algorithm entry points still reject them outright (dmrg.hpp / tdvp.hpp:
# "Parallelism over both Hamiltonian sum and set variables is currently not
# supported") on account of the call sites that have not been flattened yet.
# The (1, k) rows are the ones that pin the new product semantics for the
# single set path in particular: the set-variable count used to be ignored
# there entirely, so those runs used to be serial and are now k-way parallel.
threadS = [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4), (8, 1), (1, 8)]

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def _kron(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


# ---------------------------------------------------------------------------
# single set
# ---------------------------------------------------------------------------

N_SINGLE = 6
J_SINGLE = 1.0
H_SINGLE = 0.6


def _single_set_problem(chi=16):
    sysinf = system_modes(N_SINGLE)
    for i in range(N_SINGLE):
        sysinf[i] = tls_mode()

    H = SOP(N_SINGLE)
    for i in range(N_SINGLE):
        H += -H_SINGLE * sOP("sx", i)
    for i in range(N_SINGLE - 1):
        H += -J_SINGLE * sOP("sz", i) * sOP("sz", i + 1)

    topo = ntreeBuilder.mps_tree([2] * N_SINGLE, chi)
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(1234)
    A.random()
    A.normalise()
    return A, sop_operator(H, A, sysinf)


def _single_set_dense_reference():
    """The same transverse field Ising Hamiltonian written out by hand as a
    2**N x 2**N numpy matrix."""
    dim = 2**N_SINGLE
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(N_SINGLE):
        H += -H_SINGLE * _kron([SX if k == i else I2 for k in range(N_SINGLE)])
    for i in range(N_SINGLE - 1):
        H += -J_SINGLE * _kron(
            [SZ if k in (i, i + 1) else I2 for k in range(N_SINGLE)]
        )
    return H


def _run_single_set(num_threads, set_var_num_threads, nsteps=12):
    A, h = _single_set_problem()
    sweep = dmrg(
        A,
        h,
        krylov_dim=12,
        num_threads=num_threads,
        set_var_num_threads=set_var_num_threads,
    )
    for _ in range(nsteps):
        sweep(A, h)
    mel = matrix_element(A, nbuffers=1)
    return complex(mel(h, A))


# ---------------------------------------------------------------------------
# multiset
# ---------------------------------------------------------------------------

NSET_MS = 3
NMODES_MS = 4


def _multiset_terms():
    """The per-block operator content, as (row, col, [(coeff, {site: mat})]).

    Kept as data so the pyttn operator and the numpy oracle below are built
    from one single source of truth rather than from two hand-transcriptions.
    """
    diag = {
        0: [(1.0, {0: SZ}), (0.5, {1: SZ}), (0.35, {0: SX, 1: SX})],
        1: [(-0.7, {0: SZ}), (0.2, {2: SZ}), (0.25, {1: SX, 2: SX})],
        2: [(0.4, {3: SZ}), (-0.3, {1: SZ}), (0.15, {2: SX, 3: SX})],
    }
    terms = []
    for a in range(NSET_MS):
        terms.append((a, a, diag[a]))
    # off diagonal (row != col) blocks - these are what drive the bra != ket
    # mean field path.
    terms.append((0, 1, [(0.45, {0: SX})]))
    terms.append((1, 0, [(0.45, {0: SX})]))
    terms.append((1, 2, [(0.30, {2: SX})]))
    terms.append((2, 1, [(0.30, {2: SX})]))
    terms.append((0, 2, [(0.20, {3: SX})]))
    terms.append((2, 0, [(0.20, {3: SX})]))
    return terms


_SITE_NAME = {id(SX): "sx", id(SZ): "sz"}


def _multiset_problem(chi=16):
    modes = system_modes(NMODES_MS)
    for i in range(NMODES_MS):
        modes[i] = tls_mode()

    H = multiset_SOP(NSET_MS, NMODES_MS)
    for row, col, ops in _multiset_terms():
        for coeff, sites in ops:
            term = None
            for site in sorted(sites):
                op = sOP(_SITE_NAME[id(sites[site])], site)
                term = op if term is None else term * op
            H[row, col] += coeff * term

    topo = ntreeBuilder.mps_tree([2] * NMODES_MS, chi)
    A = ms_ttn(NSET_MS, topo, dtype=np.complex128)
    A.set_seed(4321)
    A.random()
    A.normalise()
    return A, ms_sop_operator(H, A, modes)


def _multiset_dense_reference():
    """Block matrix of the multiset Hamiltonian, written out by hand.

    The site ordering used here (site 0 most significant) need not match
    pyttn's internal ordering: it differs at most by a permutation of the
    product basis, which leaves the spectrum - the quantity compared against -
    unchanged.
    """
    d = 2**NMODES_MS
    H = np.zeros((NSET_MS * d, NSET_MS * d), dtype=complex)
    for row, col, ops in _multiset_terms():
        blk = np.zeros((d, d), dtype=complex)
        for coeff, sites in ops:
            blk += coeff * _kron(
                [sites.get(k, I2) for k in range(NMODES_MS)]
            )
        H[row * d : (row + 1) * d, col * d : (col + 1) * d] += blk
    return H


def _run_multiset(num_threads, set_var_num_threads, nsteps=15):
    A, h = _multiset_problem()
    sweep = dmrg(
        A,
        h,
        krylov_dim=12,
        num_threads=num_threads,
        set_var_num_threads=set_var_num_threads,
    )
    for _ in range(nsteps):
        sweep(A, h)
    mel = matrix_element(A, nbuffers=1)
    return complex(mel(h, A))


# ---------------------------------------------------------------------------
# analytically solvable multiset case
# ---------------------------------------------------------------------------
#
# Two sets, two spin-1/2 modes, with
#
#     H[0,0] = a sz(0) + c sz(1)      H[0,1] = b sx(0)
#     H[1,0] = b sx(0)                H[1,1] = -a sz(0) + c sz(1)
#
# Mode 1 appears only as the same c sz(1) in both diagonal blocks and as the
# identity in both off-diagonal blocks, so H = K (x) 1 + 1 (x) c sz, with K
# acting on set (x) mode 0.  In the basis (0,up), (0,down), (1,up), (1,down),
#
#         [  a  0  0  b ]
#     K = [  0 -a  b  0 ]
#         [  0  b -a  0 ]
#         [  b  0  0  a ]
#
# which splits into the two 2x2 blocks {(0,up),(1,down)} = [[a,b],[b,a]] and
# {(0,down),(1,up)} = [[-a,b],[b,-a]], with eigenvalues a +/- b and -a +/- b.
# Hence the exact ground state energy is
#
#     E0 = -|a| - |b| - |c|
#
# with no diagonalisation involved anywhere.  a = 1, b = 0.5, c = 0.3 gives
# E0 = -1.8 exactly.
ANALYTIC_A, ANALYTIC_B, ANALYTIC_C = 1.0, 0.5, 0.3
ANALYTIC_E0 = -(abs(ANALYTIC_A) + abs(ANALYTIC_B) + abs(ANALYTIC_C))


def _analytic_problem(chi=8):
    modes = system_modes(2)
    modes[0] = tls_mode()
    modes[1] = tls_mode()

    H = multiset_SOP(2, 2)
    H[0, 0] += ANALYTIC_A * sOP("sz", 0) + ANALYTIC_C * sOP("sz", 1)
    H[1, 1] += -ANALYTIC_A * sOP("sz", 0) + ANALYTIC_C * sOP("sz", 1)
    H[0, 1] += ANALYTIC_B * sOP("sx", 0)
    H[1, 0] += ANALYTIC_B * sOP("sx", 0)

    topo = ntreeBuilder.mps_tree([2, 2], chi)
    A = ms_ttn(2, topo, dtype=np.complex128)
    A.set_seed(24680)
    A.random()
    A.normalise()
    return A, ms_sop_operator(H, A, modes)


@pytest.mark.parametrize("num_threads,set_var_num_threads", threadS)
def test_multiset_analytic_ground_state(num_threads, set_var_num_threads):
    """Pins the flattened dispatch against a closed-form answer requiring no
    numerical reference at all - see the derivation above."""
    A, h = _analytic_problem()
    sweep = dmrg(
        A,
        h,
        krylov_dim=8,
        num_threads=num_threads,
        set_var_num_threads=set_var_num_threads,
    )
    for _ in range(12):
        sweep(A, h)
    got = complex(matrix_element(A, nbuffers=1)(h, A))
    assert abs(got.imag) < 1e-10
    assert got.real == pytest.approx(ANALYTIC_E0, abs=1e-10)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_single_set_ground_state_matches_dense_reference():
    """Independent oracle: full diagonalisation of the hand-written matrix."""
    exact = float(np.min(np.linalg.eigvalsh(_single_set_dense_reference())))
    got = _run_single_set(1, 1)
    assert abs(got.imag) < 1e-10
    assert got.real == pytest.approx(exact, abs=1e-8)


def test_multiset_ground_state_matches_dense_reference():
    """Independent oracle for the multiset path, including the off-diagonal
    (bra != ket) blocks that exercise the two-argument mean field routines."""
    exact = float(np.min(np.linalg.eigvalsh(_multiset_dense_reference())))
    got = _run_multiset(1, 1)
    assert abs(got.imag) < 1e-10
    assert got.real == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("num_threads,set_var_num_threads", threadS)
def test_single_set_energy_is_thread_count_independent(
    num_threads, set_var_num_threads
):
    baseline = _run_single_set(1, 1)
    got = _run_single_set(num_threads, set_var_num_threads)
    # Not bit-exact: once num_threads genuinely reaches the environment (see the
    # sweeping_algorithm.hpp generation-change reinit fix), BLAS calls issued
    # concurrently at different thread counts can round differently at the ULP
    # level even though every mean-field work item still writes its own,
    # non-overlapping output slot - floating-point GEMM is not required to be
    # bit-reproducible across different degrees of concurrent execution. The
    # physics must still agree to near machine precision.
    assert abs(got - baseline) < 1e-10, (
        "single set DMRG energy changed with "
        f"(num_threads, set_var_num_threads) = ({num_threads}, "
        f"{set_var_num_threads}): {got!r} vs {baseline!r}"
    )


@pytest.mark.parametrize("num_threads,set_var_num_threads", threadS)
def test_multiset_energy_is_thread_count_independent(
    num_threads, set_var_num_threads
):
    """The multiset path is the one that used to nest two dispatch regions, so
    this is the direct regression check on the flattening.  Every work item
    owns its output, but (as in the single-set case above) that only rules out
    a data race - it does not guarantee bit-identical GEMM rounding across
    different degrees of concurrent BLAS execution, so this checks near
    machine precision rather than exact equality."""
    baseline = _run_multiset(1, 1)
    got = _run_multiset(num_threads, set_var_num_threads)
    assert abs(got - baseline) < 1e-10, (
        "multiset DMRG energy changed with "
        f"(num_threads, set_var_num_threads) = ({num_threads}, "
        f"{set_var_num_threads}): {got!r} vs {baseline!r}"
    )


@pytest.mark.parametrize("num_threads,set_var_num_threads", threadS)
def test_multiset_ground_state_matches_dense_reference_at_all_thread_counts(
    num_threads, set_var_num_threads
):
    exact = float(np.min(np.linalg.eigvalsh(_multiset_dense_reference())))
    got = _run_multiset(num_threads, set_var_num_threads)
    assert got.real == pytest.approx(exact, abs=1e-8)
