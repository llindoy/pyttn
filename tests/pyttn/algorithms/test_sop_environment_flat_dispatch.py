"""Regression coverage for the flattened work dispatch in
``ttnpp/ttns_lib/sweeping_algorithm/environment/sop_environment_traits.hpp``.

The six multiset action sites there (``bond_action``, ``site_action_leaf``,
``site_action_branch``, each with a full and a selection-restricted variant)
used to dispatch two *nested* OpenMP regions - an outer one over the multiset
output rows and an inner one over the terms of each block's operator sum.
Nested OpenMP is not enabled anywhere in this codebase, so the inner region
collapsed to a single thread whenever the outer one was active and the term
axis was effectively serial.  All six now go through one shared flattened
dispatch (``dispatch_multiset_flat_action``).

Unlike the mean-field and single-particle engines, whose flattened items write
to disjoint outputs, every work item here is part of a genuine REDUCTION: the
terms of every block of one output row all accumulate into that row's single
output tensor via per-worker accumulator slots that are summed afterwards.
Two consequences for this file:

* results are NOT expected to be bit-identical across thread counts, and are
  not expected to be bit-identical to the pre-flattening code either.  Both
  the worker count and the flattening change the order in which the same terms
  are summed, and floating point addition is not associative.  Cross-thread
  comparisons therefore use an absolute tolerance, exactly as
  ``test_mean_field_flat_dispatch.py`` / ``test_single_particle_flat_dispatch.py``
  do; and
* the values themselves are pinned by references that owe nothing to this
  implementation: a closed-form, hand-derived propagator in one case, and the
  eigendecomposition of an independently assembled dense Hamiltonian matrix in
  the others.

The site actions are what the Krylov propagator applies, so TDVP with a
complete (full-rank) manifold reproduces ``exp(-iHt)`` to machine precision -
which makes exact time evolution a sharp oracle for these functions,
substantially sharper than a variational energy.
"""

import os

os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import pytest

from pyttn import (
    boson_mode,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    system_modes,
    tdvp,
    tls_mode,
)
from pyttn.ttnpp import (
    ms_materialise_to_sparse,
    ms_ttn_matrix_complex,
    ms_ttn_to_sop,
)
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# (num_threads, set_var_num_threads).  The flattened dispatch uses the product
# of the two as its worker budget.  Combinations with both counts above one are
# rejected outright by dmrg.hpp / tdvp.hpp, so the sweep reaches budgets
# 1, 2, 4 and 8 via one axis at a time.
THREADS = [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4), (8, 1), (1, 8)]

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
PAULI = {"sx": SX, "sz": SZ}


def _kron(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _state_vector(A):
    """The multiset state as one flat (nset x config) vector."""
    return np.asarray(A.todense()).reshape(-1).copy()


def _propagate_exactly(H, psi, t):
    """exp(-i H t) psi for Hermitian H, via eigh - no scipy, and nothing in
    common with the tensor network code path."""
    w, V = np.linalg.eigh(H)
    return V @ (np.exp(-1.0j * w * t) * (V.conj().T @ psi))


def _evolve(A, h, num_threads, set_var_num_threads, dt, nsteps, krylov_dim=12, **kwargs):
    sweep = tdvp(
        A,
        h,
        krylov_dim=krylov_dim,
        num_threads=num_threads,
        set_var_num_threads=set_var_num_threads,
        **kwargs,
    )
    sweep.dt = dt
    sweep.coefficient = -1.0j
    for _ in range(nsteps):
        sweep(A, h)
    return sweep


# ---------------------------------------------------------------------------
# a multiset problem with several terms in every block
# ---------------------------------------------------------------------------

NSET = 3
NMODES = 4

# (row, col, [(coeff, {site: pauli name})]) - kept as data so the pyttn
# operator and the numpy matrix are built from one source of truth.  Every
# block carries several terms, so the flat (block, term) work list is
# genuinely longer than the block count - the case the flattening exists for.
TERMS = [
    (0, 0, [(1.1, {0: "sz"}), (0.55, {1: "sz"}), (0.35, {0: "sx", 1: "sx"}), (0.2, {2: "sz", 3: "sz"})]),
    (1, 1, [(-0.75, {0: "sz"}), (0.22, {2: "sz"}), (0.25, {1: "sx", 2: "sx"}), (-0.18, {3: "sx"})]),
    (2, 2, [(0.42, {3: "sz"}), (-0.31, {1: "sz"}), (0.15, {2: "sx", 3: "sx"}), (0.27, {0: "sx", 3: "sx"})]),
    # row != col blocks drive the cross-set (bra != ket) branch/leaf paths.
    (0, 1, [(0.45, {0: "sx"}), (0.12, {2: "sz"})]),
    (1, 0, [(0.45, {0: "sx"}), (0.12, {2: "sz"})]),
    (1, 2, [(0.30, {2: "sx"}), (0.09, {1: "sz"})]),
    (2, 1, [(0.30, {2: "sx"}), (0.09, {1: "sz"})]),
    (0, 2, [(0.20, {3: "sx"})]),
    (2, 0, [(0.20, {3: "sx"})]),
]


def _sop_from_terms(nset, nmodes, terms):
    H = multiset_SOP(nset, nmodes)
    for row, col, ops in terms:
        for coeff, sites in ops:
            term = None
            for site in sorted(sites):
                op = sOP(sites[site], site)
                term = op if term is None else term * op
            H[row, col] += coeff * term
    return H


def _matrix_from_terms(nset, nmodes, terms):
    d = 2**nmodes
    H = np.zeros((nset * d, nset * d), dtype=complex)
    for row, col, ops in terms:
        blk = np.zeros((d, d), dtype=complex)
        for coeff, sites in ops:
            blk += coeff * _kron([PAULI[sites[k]] if k in sites else I2 for k in range(nmodes)])
        H[row * d : (row + 1) * d, col * d : (col + 1) * d] += blk
    return H


def _problem(nset=NSET, nmodes=NMODES, terms=None, chi=16, seed=13579):
    """A balanced binary tree (so genuine multi-child BRANCH nodes are
    exercised, not only leaves) at full rank, so the TDVP manifold is
    complete and the propagation is exact."""
    terms = TERMS if terms is None else terms
    modes = system_modes(nmodes)
    for i in range(nmodes):
        modes[i] = tls_mode()
    A = ms_ttn(nset, ntreeBuilder.mlmctdh_tree([2] * nmodes, 2, chi), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A, ms_sop_operator(_sop_from_terms(nset, nmodes, terms), A, modes)


DT = 0.02
NSTEPS = 5
TIME = DT * NSTEPS


def _run(num_threads, set_var_num_threads, **kwargs):
    A, h = _problem(**kwargs)
    psi0 = _state_vector(A)
    _evolve(A, h, num_threads, set_var_num_threads, DT, NSTEPS)
    return psi0, _state_vector(A)


# ---------------------------------------------------------------------------
# basis agreement between todense() and the numpy matrix
# ---------------------------------------------------------------------------


def test_dense_matrix_and_operator_agree_on_the_same_state():
    """Guards every oracle below: it only means anything if the numpy matrix
    and the ms_sop_operator describe the same operator in the same basis."""
    A, h = _problem()
    psi = _state_vector(A)
    assert abs(np.linalg.norm(psi) - 1.0) < 1e-12
    expect = complex(psi.conj() @ _matrix_from_terms(NSET, NMODES, TERMS) @ psi)
    got = complex(matrix_element(A, nbuffers=1)(h, A))
    assert got == pytest.approx(expect, abs=1e-12)


# ---------------------------------------------------------------------------
# brute force oracle: exact propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_multiset_tdvp_matches_exact_propagator(num_threads, set_var_num_threads):
    """The sharpest available check on the flattened site/bond actions: at full
    rank the TDVP manifold is the whole space, so the Krylov propagator - which
    is nothing but repeated application of these six action sites - must
    reproduce exp(-iHt) exactly.  Compared against an eigendecomposition of the
    independently assembled 48x48 matrix."""
    psi0, got = _run(num_threads, set_var_num_threads)
    H = _matrix_from_terms(NSET, NMODES, TERMS)
    exact = _propagate_exactly(H, psi0, TIME)
    err = float(np.max(np.abs(got - exact)))
    assert err < 1e-10, (
        f"(num_threads, set_var_num_threads) = ({num_threads}, "
        f"{set_var_num_threads}): max deviation from exp(-iHt) is {err}"
    )


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_multiset_tdvp_is_thread_count_independent(num_threads, set_var_num_threads):
    """Not bit-exact: these sites are genuine reductions, so both the worker
    count and the resulting summation order change the result at the ULP
    level.  A real defect (a slot shared by two concurrent workers, a lost or
    double-counted term) shows up orders of magnitude above this tolerance."""
    _, baseline = _run(1, 1)
    _, got = _run(num_threads, set_var_num_threads)
    err = float(np.max(np.abs(got - baseline)))
    assert err < 1e-10, (
        f"multiset TDVP state changed with (num_threads, set_var_num_threads) "
        f"= ({num_threads}, {set_var_num_threads}): max deviation {err}"
    )


# ---------------------------------------------------------------------------
# one output row, many terms
# ---------------------------------------------------------------------------
#
# The case a row-only flattening would silently regress: with a single
# multiset row there is nothing to spread over the set axis at all, so every
# worker beyond the first is only usable if the TERM axis is still being
# flattened.  Correctness-wise it also pins the degenerate nrows == 1 branch of
# the worker allocation.

SINGLE_ROW_TERMS = [(0, 0, TERMS[0][2] + TERMS[1][2] + TERMS[2][2])]


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_single_row_many_terms_matches_exact_propagator(num_threads, set_var_num_threads):
    A, h = _problem(nset=1, terms=SINGLE_ROW_TERMS)
    psi0 = _state_vector(A)
    _evolve(A, h, num_threads, set_var_num_threads, DT, NSTEPS)
    got = _state_vector(A)
    exact = _propagate_exactly(_matrix_from_terms(1, NMODES, SINGLE_ROW_TERMS), psi0, TIME)
    err = float(np.max(np.abs(got - exact)))
    assert err < 1e-10, (
        f"(num_threads, set_var_num_threads) = ({num_threads}, "
        f"{set_var_num_threads}): max deviation from exp(-iHt) is {err}"
    )


# ---------------------------------------------------------------------------
# hand derived closed form propagator
# ---------------------------------------------------------------------------
#
# Two sets, two spin-1/2 modes:
#
#     H[0,0] = a sz(0) + c sz(1)      H[0,1] = b sx(0)
#     H[1,0] = b sx(0)                H[1,1] = -a sz(0) + c sz(1)
#
# Mode 1 appears only as c sz(1) on both diagonal blocks and not at all on the
# off-diagonal ones, so
#
#     H = K (x) 1_1  +  1_{set,0} (x) c sz ,
#
# with K acting on set (x) mode 0.  In the ordered basis
# (0,up), (0,dn), (1,up), (1,dn):
#
#           [  a  0  0  b ]
#     K  =  [  0 -a  b  0 ]
#           [  0  b -a  0 ]
#           [  b  0  0  a ]
#
# which is block diagonal in the pairs {(0,up), (1,dn)} and {(0,dn), (1,up)}:
#
#     K|_{(0,up),(1,dn)} = [[ a, b], [b,  a]]
#     K|_{(0,dn),(1,up)} = [[-a, b], [b, -a]] .
#
# Both pieces are (+/-a) 1 + b sx on their 2x2 subspace, and 1 and sx commute
# there, so their exponentials are elementary:
#
#     exp(-i t [[ a, b], [b,  a]]) = e^{-iat} [[ cos bt, -i sin bt],
#                                              [-i sin bt,  cos bt]]
#     exp(-i t [[-a, b], [b, -a]]) = e^{+iat} [[ cos bt, -i sin bt],
#                                              [-i sin bt,  cos bt]]
#
# The two commuting factors then give the full propagator
#
#     U(t) = exp(-iKt) (x) diag(e^{-ict}, e^{+ict}) ,
#
# assembled below entirely from those closed forms - no matrix exponential and
# no eigendecomposition anywhere.
ANALYTIC_A, ANALYTIC_B, ANALYTIC_C = 0.9, 0.4, 0.25

ANALYTIC_TERMS = [
    (0, 0, [(ANALYTIC_A, {0: "sz"}), (ANALYTIC_C, {1: "sz"})]),
    (1, 1, [(-ANALYTIC_A, {0: "sz"}), (ANALYTIC_C, {1: "sz"})]),
    (0, 1, [(ANALYTIC_B, {0: "sx"})]),
    (1, 0, [(ANALYTIC_B, {0: "sx"})]),
]


def _analytic_propagator(t):
    a, b, c = ANALYTIC_A, ANALYTIC_B, ANALYTIC_C
    cb, sb = np.cos(b * t), -1.0j * np.sin(b * t)

    # exp(-iKt) on (set, mode 0), in the basis (0,up), (0,dn), (1,up), (1,dn).
    K = np.zeros((4, 4), dtype=complex)
    pa, ma = np.exp(-1.0j * a * t), np.exp(1.0j * a * t)
    # pair {(0,up) = 0, (1,dn) = 3}
    K[0, 0] = pa * cb
    K[0, 3] = pa * sb
    K[3, 0] = pa * sb
    K[3, 3] = pa * cb
    # pair {(0,dn) = 1, (1,up) = 2}
    K[1, 1] = ma * cb
    K[1, 2] = ma * sb
    K[2, 1] = ma * sb
    K[2, 2] = ma * cb

    mode1 = np.diag([np.exp(-1.0j * c * t), np.exp(1.0j * c * t)])
    return np.kron(K, mode1)


def _analytic_problem(chi=8, seed=112358):
    modes = system_modes(2)
    modes[0] = tls_mode()
    modes[1] = tls_mode()
    A = ms_ttn(2, ntreeBuilder.mps_tree([2, 2], chi), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A, ms_sop_operator(_sop_from_terms(2, 2, ANALYTIC_TERMS), A, modes)


def test_hand_derived_propagator_agrees_with_the_assembled_matrix():
    """Cross-checks the derivation above against the same H built term by
    term, so a slip in the hand algebra cannot silently define the oracle."""
    H = _matrix_from_terms(2, 2, ANALYTIC_TERMS)
    for t in (0.0, 0.07, 0.31):
        w, V = np.linalg.eigh(H)
        reference = V @ np.diag(np.exp(-1.0j * w * t)) @ V.conj().T
        np.testing.assert_allclose(_analytic_propagator(t), reference, atol=1e-13)


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_multiset_tdvp_matches_hand_derived_propagator(num_threads, set_var_num_threads):
    A, h = _analytic_problem()
    psi0 = _state_vector(A)
    _evolve(A, h, num_threads, set_var_num_threads, DT, NSTEPS, krylov_dim=8)
    got = _state_vector(A)
    exact = _analytic_propagator(TIME) @ psi0
    err = float(np.max(np.abs(got - exact)))
    assert err < 1e-10, (
        f"(num_threads, set_var_num_threads) = ({num_threads}, "
        f"{set_var_num_threads}): max deviation from the closed form "
        f"propagator is {err}"
    )


# ---------------------------------------------------------------------------
# selection restricted variants (set freezing)
# ---------------------------------------------------------------------------


FREEZE_NSET, FREEZE_NMODES = 3, 3


def _freezing_problem():
    """A multiset state with one strictly empty set, so set freezing actually
    engages and the actions are driven through their selection-restricted
    variants (rather than the all-active ones)."""
    modes = system_modes(FREEZE_NMODES)
    for i in range(FREEZE_NMODES):
        modes[i] = boson_mode(2)

    H = multiset_SOP(FREEZE_NSET, FREEZE_NMODES)
    for alpha in range(FREEZE_NSET):
        H[alpha, alpha] += sOP("n", 0) + 0.2 * sOP("n", 1) + 0.3 * sOP("n", 2)
    H[0, 1] += 0.1
    H[1, 0] += 0.1

    A = ms_ttn(FREEZE_NSET, ntreeBuilder.mps_tree([2] * FREEZE_NMODES, 2), dtype=np.complex128)
    coefficients = np.zeros(FREEZE_NSET)
    coefficients[0] = 1.0
    configurations = [[0] * FREEZE_NMODES for _ in range(FREEZE_NSET)]
    configurations[0] = [1, 0, 0]
    A.set_state(coefficients, configurations)
    return A, ms_sop_operator(H, A, modes)


def _run_frozen(num_threads, set_var_num_threads, nsteps=4):
    A, h = _freezing_problem()
    sweep = tdvp(
        A,
        h,
        expansion="subspace",
        krylov_dim=4,
        num_threads=num_threads,
        set_var_num_threads=set_var_num_threads,
        freeze_sets=True,
        freeze_weight_absolute_tolerance=1e-14,
        freeze_predicted_absolute_tolerance=1e-14,
        freeze_estimator_actions=1,
    )
    sweep.dt = 0.01
    sweep.coefficient = -1.0j
    for _ in range(nsteps):
        sweep.step(A, h)
    return np.asarray(sweep.frozen_set_mask, dtype=bool), _state_vector(A)


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_frozen_set_evolution_is_thread_count_independent(num_threads, set_var_num_threads):
    """Set freezing binds a multiset_step_selection, which is what routes the
    actions through their selection-restricted variants - including rows the
    flattened dispatch never visits at all, which it still has to leave
    zeroed."""
    frozen_baseline, baseline = _run_frozen(1, 1)
    # non-vacuity: if nothing froze, every action would take its all-active
    # variant and this test would cover none of the restricted ones.
    assert frozen_baseline.any(), "no set froze - the restricted variants are not being exercised"

    frozen, got = _run_frozen(num_threads, set_var_num_threads)
    assert list(frozen) == list(frozen_baseline)
    err = float(np.max(np.abs(got - baseline)))
    assert err < 1e-10, (
        f"frozen-set TDVP state changed with (num_threads, "
        f"set_var_num_threads) = ({num_threads}, {set_var_num_threads}): "
        f"max deviation {err}"
    )




DENSE_TOPO = "(1(4(4))(4(4(4))(4(4)))(4(4)))"
DENSE_NSET = 2


def _dense_potential_operator(seed=4242):
    V = ms_ttn_matrix_complex(DENSE_NSET, DENSE_TOPO)
    rng = np.random.default_rng(seed)
    for i in range(DENSE_NSET):
        for j in range(DENSE_NSET):
            B = V[i, j]
            B.set_seed(11 + 3 * i + j)
            B.random()

            def rec(node, path):
                d = B.at(path)
                mat = np.asarray(d.as_matrix())
                d.set_matrix(rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
                if not node.is_leaf():
                    for c in range(node.data().nmodes()):
                        rec(node.child(c), path + [c])

            rec(B.node(0), [])
            V[i, j] = B
    opt = ttn_to_sop_options()
    opt.dense = True
    return ms_ttn_to_sop(V, opt)


def _dense_state(seed=97):
    A = ms_ttn(DENSE_NSET, DENSE_TOPO, dtype=complex)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


@pytest.mark.parametrize("num_threads,set_var_num_threads", THREADS)
def test_dense_section_evolution_matches_sparse_oracle(num_threads, set_var_num_threads):
    H_dense = _dense_potential_operator()
    H_sparse = ms_materialise_to_sparse(H_dense)

    A = _dense_state()
    _evolve(A, H_dense, num_threads, set_var_num_threads, DT, NSTEPS)
    got = _state_vector(A)

    B = _dense_state()
    _evolve(B, H_sparse, 1, 1, DT, NSTEPS)
    reference = _state_vector(B)

    err = float(np.max(np.abs(got - reference)))
    assert err < 1e-10, (
        f"dense-section TDVP state at (num_threads, set_var_num_threads) = "
        f"({num_threads}, {set_var_num_threads}) deviates from the sparse "
        f"oracle by {err}"
    )
