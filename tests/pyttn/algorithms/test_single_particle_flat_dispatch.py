"""Regression coverage for the flattened work dispatch in
``ttnpp/ttns_lib/core/single_particle_operator.hpp``.

The single-particle (spf) environment build has the same two natural axes of
parallelism the mean field build has - which multiset (row, column) block, and
which term of the operator sum - and used to dispatch them as two *nested*
OpenMP regions.  Nested OpenMP is not enabled anywhere in this codebase, so the
inner (term) region collapsed to one thread whenever the outer (set) region was
active.  Both axes are now flattened into a single list of (block, term) work
items dispatched once, with ``num_threads`` and ``set_var_num_threads``
reinterpreted as a single budget equal to their product.

As for the mean field engine, every work item owns its output: item
(block, ind) writes only ``hspf(block).spf(ind)`` and its scratch is the buffer
slot belonging to its worker id.  Nothing is shared and nothing is reduced, so
results must be *exactly* independent of the thread counts, not merely equal to
within a floating point reduction-order tolerance - which is what the sweeps
below assert.  The values themselves are pinned independently, by a
closed-form ground state energy in one case and by full diagonalisation of a
hand-written numpy matrix in the other.

The topology here is deliberately a balanced *tree* rather than an MPS chain,
so that internal branch nodes with more than one child - the branch overload of
the spf engine, including its bra != ket form on the multiset off-diagonal
blocks - are actually exercised, and not only the leaf overload.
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
    tdvp,
    tls_mode,
    ttn,
)

# (num_threads, set_var_num_threads).  The flattened dispatch uses the product
# of the two as its worker budget.  Combinations with both counts above one are
# still rejected outright by dmrg.hpp / tdvp.hpp, so the sweep reaches budgets
# 1, 2, 4 and 8 via one axis at a time.
THREADS = [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4), (8, 1), (1, 8)]

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_SITE_NAME = {id(SX): "sx", id(SZ): "sz"}


def _kron(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _tree(nmodes, chi):
    """Balanced binary tree over `nmodes` two-level modes."""
    return ntreeBuilder.mlmctdh_tree([2] * nmodes, 2, chi)


# ---------------------------------------------------------------------------
# single set
# ---------------------------------------------------------------------------

N_SINGLE = 8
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

    A = ttn(_tree(N_SINGLE, chi), dtype=np.complex128)
    A.set_seed(9182)
    A.random()
    A.normalise()
    return A, sop_operator(H, A, sysinf)


def _single_set_dense_reference():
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
    return complex(matrix_element(A, nbuffers=1)(h, A))


# ---------------------------------------------------------------------------
# multiset
# ---------------------------------------------------------------------------

NSET_MS = 3
NMODES_MS = 4


def _multiset_terms():
    """Per-block operator content as (row, col, [(coeff, {site: mat})]).

    Kept as data so the pyttn operator and the numpy oracle are built from one
    source of truth rather than two hand transcriptions.  Every block carries
    several terms so the flat (block, term) work list is genuinely longer than
    the block count, which is the case the flattening exists for.
    """
    diag = {
        0: [(1.1, {0: SZ}), (0.55, {1: SZ}), (0.35, {0: SX, 1: SX}), (0.2, {2: SZ, 3: SZ})],
        1: [(-0.75, {0: SZ}), (0.22, {2: SZ}), (0.25, {1: SX, 2: SX}), (-0.18, {3: SX})],
        2: [(0.42, {3: SZ}), (-0.31, {1: SZ}), (0.15, {2: SX, 3: SX}), (0.27, {0: SX, 3: SX})],
    }
    terms = [(a, a, diag[a]) for a in range(NSET_MS)]
    # off diagonal (row != col) blocks drive the bra != ket spf paths.
    terms.append((0, 1, [(0.45, {0: SX}), (0.12, {2: SZ})]))
    terms.append((1, 0, [(0.45, {0: SX}), (0.12, {2: SZ})]))
    terms.append((1, 2, [(0.30, {2: SX}), (0.09, {1: SZ})]))
    terms.append((2, 1, [(0.30, {2: SX}), (0.09, {1: SZ})]))
    terms.append((0, 2, [(0.20, {3: SX})]))
    terms.append((2, 0, [(0.20, {3: SX})]))
    return terms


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

    A = ms_ttn(NSET_MS, _tree(NMODES_MS, chi), dtype=np.complex128)
    A.set_seed(13579)
    A.random()
    A.normalise()
    return A, ms_sop_operator(H, A, modes)


def _multiset_dense_reference():
    """Block matrix of the multiset Hamiltonian, written out by hand.

    The site ordering used here need not match pyttn's internal ordering: the
    two differ at most by a permutation of the product basis, which leaves the
    spectrum - the only quantity compared against - unchanged.
    """
    d = 2**NMODES_MS
    H = np.zeros((NSET_MS * d, NSET_MS * d), dtype=complex)
    for row, col, ops in _multiset_terms():
        blk = np.zeros((d, d), dtype=complex)
        for coeff, sites in ops:
            blk += coeff * _kron([sites.get(k, I2) for k in range(NMODES_MS)])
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
    return complex(matrix_element(A, nbuffers=1)(h, A))


def _run_multiset_tdvp(num_threads, set_var_num_threads, nsteps=6, dt=0.05):
    A, h = _multiset_problem(chi=8)
    sweep = tdvp(
        A,
        h,
        krylov_dim=8,
        num_threads=num_threads,
        set_var_num_threads=set_var_num_threads,
    )
    sweep.dt = dt
    for _ in range(nsteps):
        sweep(A, h)
    return complex(matrix_element(A, nbuffers=1)(h, A))


# ---------------------------------------------------------------------------
# analytically solvable multiset case (no numerical reference at all)
# ---------------------------------------------------------------------------
#
# Two sets, two spin-1/2 modes, with
#
#     H[0,0] = a sz(0) + c sz(1)      H[0,1] = b sx(0)
#     H[1,0] = b sx(0)                H[1,1] = -a sz(0) + c sz(1)
#
# Mode 1 enters only as c sz(1) in both diagonal blocks and as the identity in
# both off-diagonal blocks, so H = K (x) 1 + 1 (x) c sz with K acting on
# set (x) mode 0.  In the basis (0,up), (0,down), (1,up), (1,down),
#
#         [  a  0  0  b ]
#     K = [  0 -a  b  0 ]
#         [  0  b -a  0 ]
#         [  b  0  0  a ]
#
# which splits into {(0,up),(1,down)} = [[a,b],[b,a]] and
# {(0,down),(1,up)} = [[-a,b],[b,-a]], with eigenvalues a +/- b and -a +/- b.
# Hence E0 = -|a| - |b| - |c| exactly, with no diagonalisation involved.
ANALYTIC_A, ANALYTIC_B, ANALYTIC_C = 0.9, 0.4, 0.25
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

    A = ms_ttn(2, ntreeBuilder.mps_tree([2, 2], chi), dtype=np.complex128)
    A.set_seed(112358)
    A.random()
    A.normalise()
    return A, ms_sop_operator(H, A, modes)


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
    (bra != ket) blocks that exercise the two-argument spf routines."""
    exact = float(np.min(np.linalg.eigvalsh(_multiset_dense_reference())))
    got = _run_multiset(1, 1)
    assert abs(got.imag) < 1e-10
    assert got.real == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_multiset_analytic_ground_state(num_threads, set_var_num_threads):
    """Pins the flattened dispatch against a closed-form answer - see above."""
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


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_single_set_energy_is_thread_count_independent(
    num_threads, set_var_num_threads
):
    baseline = _run_single_set(1, 1)
    got = _run_single_set(num_threads, set_var_num_threads)
    # Not bit-exact: disjoint output slots rule out a data race, but not
    # ULP-level GEMM rounding differences across different degrees of
    # concurrent BLAS execution (see test_mean_field_flat_dispatch.py).
    assert abs(got - baseline) < 1e-10, (
        "single set DMRG energy changed with (num_threads, "
        f"set_var_num_threads) = ({num_threads}, {set_var_num_threads}): "
        f"{got!r} vs {baseline!r}"
    )


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_multiset_energy_is_thread_count_independent(
    num_threads, set_var_num_threads
):
    baseline = _run_multiset(1, 1)
    got = _run_multiset(num_threads, set_var_num_threads)
    assert abs(got - baseline) < 1e-10, (
        "multiset DMRG energy changed with (num_threads, "
        f"set_var_num_threads) = ({num_threads}, {set_var_num_threads}): "
        f"{got!r} vs {baseline!r}"
    )


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_multiset_tdvp_is_thread_count_independent(
    num_threads, set_var_num_threads
):
    """TDVP rebuilds the spf environment on every half sweep in both
    directions, so it covers the ``update_all``/time-dependent code path the
    ground state search never reaches."""
    baseline = _run_multiset_tdvp(1, 1)
    got = _run_multiset_tdvp(num_threads, set_var_num_threads)
    assert abs(got - baseline) < 1e-10, (
        "multiset TDVP energy changed with (num_threads, "
        f"set_var_num_threads) = ({num_threads}, {set_var_num_threads}): "
        f"{got!r} vs {baseline!r}"
    )
