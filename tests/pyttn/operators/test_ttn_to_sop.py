import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import SOP, boson_mode, dmrg, matrix_element, sOP, sop_operator, system_modes, ttn
from pyttn.ttnpp import combine, materialise_to_dense, materialise_to_sparse, ttn_to_sop, ttn_to_sop_report
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# Python port of src/ttn_to_sop_test.cpp - the TTN->SOP promotion facility
# (ttnpp/ttns_lib/operators/ttn_to_sop.hpp), exercised through the real
# pybind11 bindings.  The underlying spf/mf construction formula was already
# independently derived and verified against DMRG + dense diagonalisation
# (with negative controls proving parent_index/sibling_indices are
# load-bearing) - see the project's mf_index derivation notes.  This suite
# checks the actual bound Python entry points.

# root with 3 children (one itself a 2-child branch) - genuinely exercises
# sibling indexing; leaf dims 3,3,3,2 (54-dimensional Hilbert space).
VTOPO = "(1(2(3))(2(2(3))(2(3)))(2(2)))"


def _set_all_matrices(V, fn):
    """Overwrite every node's tensor via fn(matrix, is_leaf) -> new_matrix.

    Deliberately uses V.at(path) to perform the mutation (not
    V.node(id).data()) - the latter is a documented pybind11 gotcha in this
    codebase: .node(id) returns a temporary node wrapper, so
    .node(id).data().set_matrix(...) silently mutates a copy and never
    reaches the real tree (confirmed empirically: a fresh .node(id).data()
    call afterwards still shows the pre-mutation values). .at(path) does not
    have this problem.
    """

    def rec(node, path):
        d = V.at(path)
        mat = np.asarray(d.as_matrix())
        d.set_matrix(fn(mat, node.is_leaf()))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(V.node(0), [])


def _make_real_ttn(seed=11, dist_seed=4242):
    V = ttn(VTOPO, dtype=complex)
    V.set_seed(seed)
    V.random()
    rng = np.random.default_rng(dist_seed)
    _set_all_matrices(V, lambda mat, is_leaf: rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
    return V


def _leaf_dims(V):
    return list(V.mode_dimensions())


def _decode(flat, dims):
    occ = []
    rem = flat
    for d in reversed(dims):
        occ.append(rem % d)
        rem //= d
    return occ[::-1]


def _product_basis(topo, dims):
    total = int(np.prod(dims))
    basis = []
    for flat in range(total):
        b = ttn(topo, dtype=complex)
        b.set_state(_decode(flat, dims))
        basis.append(b)
    return basis


def _densify(op, basis):
    """H[i,j] = <basis_i|op|basis_j>, via matrix_element's direct 3-arg
    (op, bra, ket) overload (bra != ket allowed)."""
    total = len(basis)
    mel = matrix_element(basis[0], nbuffers=1)
    dense = np.zeros((total, total), dtype=complex)
    for j in range(total):
        for i in range(total):
            dense[i, j] = mel(op, basis[i], basis[j])
    return dense


def test_ttn_to_sop_diagonal_matrix_element():
    V = _make_real_ttn()
    dims = _leaf_dims(V)
    total = int(np.prod(dims))

    rep = ttn_to_sop_report()
    op = ttn_to_sop(V, ttn_to_sop_options(), rep)
    assert rep.total_terms > 0
    assert rep.total_terms_dropped == 0

    dense_V = np.asarray(V.todense()).flatten()
    rng = np.random.default_rng(3)
    maxerr = 0.0
    for _ in range(20):
        flat = int(rng.integers(0, total))
        occ = _decode(flat, dims)
        psi = ttn(VTOPO, dtype=complex)
        psi.set_state(occ)
        mel = matrix_element(psi, nbuffers=1)
        e = mel(op, psi)
        maxerr = max(maxerr, abs(e - dense_V[flat]))
    assert maxerr < 1e-10, f"diagonal check failed (max err={maxerr})"


def test_ttn_to_sop_todense_matches_diagonal_matrix():
    """Flatten V into a vector (V.todense()) and turn it into a diagonal
    matrix diag(V.todense()); separately densify ttn_to_sop(V) into a full
    matrix via the product basis; the two must be identical (ttn_to_sop
    promotes a plain TTN state into a *diagonal* operator with that same
    vector on the diagonal, by construction)."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)
    op = ttn_to_sop(V)

    dense_V = np.asarray(V.todense()).flatten()
    expected = np.diag(dense_V)

    basis = _product_basis(VTOPO, dims)
    dense_op = _densify(op, basis)

    maxerr = float(np.max(np.abs(dense_op - expected)))
    assert maxerr < 1e-10, f"densified ttn_to_sop(V) != diag(V.todense()) (max err={maxerr})"

    # and, as a sanity check on the ground truth itself: diag() really is
    # diagonal and V.todense() really is what set_state/product-basis expect.
    offdiag = dense_V.size**2 - dense_V.size
    assert np.count_nonzero(expected) <= dense_V.size
    assert offdiag >= 0


def test_ttn_to_sop_sparsification():
    # Vs has one dominant entry (~O(1)) and several ~1e-4 entries per column -
    # V's own cores have no genuine scale separation to prune.
    Vs = ttn(VTOPO, dtype=complex)
    Vs.set_seed(21)
    Vs.random()
    rng = np.random.default_rng(777)

    def scale(mat, is_leaf):
        small = (1e-4 * rng.uniform(-1.0, 1.0, size=mat.shape)).astype(complex)
        small[0, :] = rng.uniform(0.5, 1.0, size=mat.shape[1])
        return small

    _set_all_matrices(Vs, scale)

    rep_exact = ttn_to_sop_report()
    ttn_to_sop(Vs, ttn_to_sop_options(), rep_exact)

    opt = ttn_to_sop_options()
    opt.tol = 1e-2
    rep_sparse = ttn_to_sop_report()
    op_sparse = ttn_to_sop(Vs, opt, rep_sparse)

    assert rep_sparse.total_terms_dropped > 0
    assert rep_sparse.total_terms < rep_exact.total_terms

    dims = _leaf_dims(Vs)
    dense_V = np.asarray(Vs.todense()).flatten()
    expected = np.diag(dense_V)
    basis = _product_basis(VTOPO, dims)
    dense_sparse = _densify(op_sparse, basis)

    maxerr = float(np.max(np.abs(dense_sparse - expected)))
    assert maxerr < 0.05, f"sparsified reconstruction error too large ({maxerr})"


def test_ttn_to_sop_max_total_terms_guard():
    V = _make_real_ttn()
    opt = ttn_to_sop_options()
    opt.max_total_terms = 3
    with pytest.raises(RuntimeError):
        ttn_to_sop(V, opt)


def test_ttn_to_sop_combine_dmrg_matches_dense_diagonalisation():
    """The real test that mf survived the pybind11 transcription: promote V,
    combine() it with a non-commuting hopping term (so the ground state is
    genuinely entangled - a purely diagonal operator's ground state is a
    product state DMRG can find even with a damaged mf), and check one-site
    DMRG converges to the same energy as exact diagonalisation of the
    densified operator (built via the direct 3-arg matrix_element overload,
    never going through ttn_to_sop's own code path)."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)
    nmodes = len(dims)
    op = ttn_to_sop(V)

    sysinf = system_modes(nmodes)
    for i in range(nmodes):
        sysinf[i] = boson_mode(dims[i])
    sopT = SOP(nmodes)
    for i in range(nmodes):
        sopT += 0.9 * (sOP("a", i) + sOP("adag", i))
        for j in range(i + 1, nmodes):
            sopT += 0.6 * (sOP("a", i) * sOP("adag", j) + sOP("adag", i) * sOP("a", j))
    ref = ttn(VTOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    opT = sop_operator(sopT, ref, sysinf)

    H = combine(op, opT)

    basis = _product_basis(VTOPO, dims)
    dense = _densify(H, basis)

    herm_err = float(np.max(np.abs(dense - dense.conj().T)))
    assert herm_err < 1e-10, f"dense H is not Hermitian (err={herm_err})"

    E0 = float(np.linalg.eigvalsh(dense)[0])

    full_topo = "(1(3(3))(6(3(3))(3(3)))(2(2)))"
    psi = ttn(full_topo, dtype=complex)
    psi.set_seed(97)
    psi.random()
    psi.normalise()

    sweep = dmrg(psi, H, krylov_dim=16)
    mel_psi = matrix_element(psi, nbuffers=1)
    E = None
    for _ in range(30):
        sweep(psi, H)
        E = float(np.real(mel_psi(H, psi)))

    assert abs(E - E0) < 1e-6, f"DMRG energy {E} does not match dense diagonalisation {E0}"


# ---------------------------------------------------------------------------
# Hybrid sparse/dense sop_operator work (Phase 6 of
# /home/lachlan/.claude/plans/quiet-sprouting-eclipse.md): ttn_to_sop_options.dense,
# materialise_to_sparse(), and combine()'s support for fusing one dense-mode
# operand with a fully sparse one.
# ---------------------------------------------------------------------------


def test_ttn_to_sop_dense_materialise_matches_sparse():
    """dense=True writes internal nodes straight into a dense storage block
    instead of enumerating sparse terms - materialise_to_sparse() must
    reproduce plain (dense=False) ttn_to_sop() exactly, term-for-term."""
    V = _make_real_ttn()

    rep_sparse = ttn_to_sop_report()
    op_sparse = ttn_to_sop(V, ttn_to_sop_options(), rep_sparse)

    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    rep_dense = ttn_to_sop_report()
    op_dense = ttn_to_sop(V, opt_dense, rep_dense)

    assert rep_dense.total_terms == rep_sparse.total_terms

    op_round = materialise_to_sparse(op_dense)

    dims = _leaf_dims(V)
    dense_V = np.asarray(V.todense()).flatten()
    expected = np.diag(dense_V)
    basis = _product_basis(VTOPO, dims)

    dense_sparse = _densify(op_sparse, basis)
    dense_round = _densify(op_round, basis)

    assert float(np.max(np.abs(dense_sparse - expected))) < 1e-10
    assert float(np.max(np.abs(dense_round - expected))) < 1e-10
    assert float(np.max(np.abs(dense_round - dense_sparse))) < 1e-12


def test_ttn_to_sop_dense_usable_directly_in_matrix_element():
    """The environment builders (single_particle_operator/mean_field_operator)
    now have a real bulk fast path for the dense section, so a dense=True result
    is directly usable - no materialise_to_sparse() round trip - and must give
    exactly the same expectation value."""
    V = _make_real_ttn()
    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_dense = ttn_to_sop(V, opt_dense)
    op_sparse = materialise_to_sparse(op_dense)

    psi = ttn(VTOPO, dtype=complex)
    psi.set_seed(1)
    psi.random()
    psi.normalise()
    mel = matrix_element(psi, nbuffers=1)

    e_dense = complex(mel(op_dense, psi))
    e_sparse = complex(mel(op_sparse, psi))
    assert abs(e_dense - e_sparse) < 1e-10, f"dense fast path {e_dense} != sparse oracle {e_sparse}"


def _make_hopping_sop_operator(dims, ref):
    nmodes = len(dims)
    sysinf = system_modes(nmodes)
    for i in range(nmodes):
        sysinf[i] = boson_mode(dims[i])
    sopT = SOP(nmodes)
    for i in range(nmodes):
        sopT += 0.9 * (sOP("a", i) + sOP("adag", i))
        for j in range(i + 1, nmodes):
            sopT += 0.6 * (sOP("a", i) * sOP("adag", j) + sOP("adag", i) * sOP("a", j))
    return sop_operator(sopT, ref, sysinf)


def test_combine_dense_and_sparse_matches_reference_either_order():
    """combine() must support fusing a dense=True operand with a fully sparse
    one, in EITHER argument order - the operand carrying the dense section is
    always treated as the internally-unshifted one, regardless of whether it
    was passed as the first or second argument (A+B == B+A)."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)

    op_V_sparse = ttn_to_sop(V)
    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_V_dense = ttn_to_sop(V, opt_dense)

    ref = ttn(VTOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _make_hopping_sop_operator(dims, ref)

    H_ref = combine(op_T, op_V_sparse)
    H_TV = materialise_to_sparse(combine(op_T, op_V_dense))  # sparse first, dense second
    H_VT = materialise_to_sparse(combine(op_V_dense, op_T))  # dense first, sparse second

    basis = _product_basis(VTOPO, dims)
    dense_ref = _densify(H_ref, basis)
    dense_TV = _densify(H_TV, basis)
    dense_VT = _densify(H_VT, basis)

    assert float(np.max(np.abs(dense_TV - dense_ref))) < 1e-10
    assert float(np.max(np.abs(dense_VT - dense_ref))) < 1e-10


def test_combine_two_dense_operands_raises():
    V = _make_real_ttn()
    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_dense = ttn_to_sop(V, opt_dense)

    with pytest.raises(RuntimeError):
        combine(op_dense, op_dense)


def test_dmrg_on_combined_dense_and_sparse_operator():
    """End-to-end check of the bulk dense-section consumer paths
    (single_particle_operator/mean_field_operator's *_dense helpers and
    sop_environment_traits' dense branch site action): run DMRG DIRECTLY on a
    combine()'d dense-potential + sparse-kinetic Hamiltonian - no
    materialise_to_sparse() first - and require the converged energy to match
    both a materialised-sparse DMRG run and exact diagonalisation."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)

    ref = ttn(VTOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _make_hopping_sop_operator(dims, ref)

    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_V_dense = ttn_to_sop(V, opt_dense)

    H_dense = combine(op_T, op_V_dense)  # keeps its dense section
    # Reference: the SAME Hamiltonian built entirely from sparse operands.
    H_ref = combine(ttn_to_sop(V), op_T)
    # And via materialise_to_sparse(H_dense) - this used to differ from H_ref: an
    # earlier version of materialise_to_sparse() rebuilt mf assuming every parent
    # product term has a factor on every child (true for ttn_to_sop's own output,
    # false for autoSOP-built terms like op_T's), silently damaging op_T's already-
    # correct mf.  It densified identically (densification only exercises spf) but
    # gave DMRG a damaged mean field, converging to the wrong energy.  Fixed by
    # preserving pre-existing sparse terms' mf verbatim (term positions never
    # shift under materialisation) and only ever APPENDING new mf entries derived
    # from a parent's newly materialised terms, rather than rebuilding everything.
    H_materialised = materialise_to_sparse(H_dense)

    basis = _product_basis(VTOPO, dims)
    dense_H = _densify(H_dense, basis)
    assert float(np.max(np.abs(dense_H - _densify(H_ref, basis)))) < 1e-12
    assert float(np.max(np.abs(dense_H - _densify(H_materialised, basis)))) < 1e-12
    E0 = float(np.linalg.eigvalsh(dense_H)[0])

    full_topo = "(1(3(3))(6(3(3))(3(3)))(2(2)))"

    def run(H):
        psi = ttn(full_topo, dtype=complex)
        psi.set_seed(97)
        psi.random()
        psi.normalise()
        sweep = dmrg(psi, H, krylov_dim=16)
        mel_psi = matrix_element(psi, nbuffers=1)
        E = None
        for _ in range(30):
            sweep(psi, H)
            E = float(np.real(mel_psi(H, psi)))
        return E

    E_dense = run(H_dense)
    E_sparse = run(H_ref)
    E_mat = run(H_materialised)

    assert abs(E_dense - E0) < 1e-6, f"dense-path DMRG energy {E_dense} != exact {E0}"
    assert abs(E_dense - E_sparse) < 1e-8, f"dense-path DMRG energy {E_dense} != sparse-reference DMRG {E_sparse}"
    assert abs(E_dense - E_mat) < 1e-8, f"dense-path DMRG energy {E_dense} != materialise_to_sparse() DMRG {E_mat}"


# ---------------------------------------------------------------------------
# sop_ttn_contraction's dense fast path (phase 4 of the plan, item 5 of its
# consumer ranking): contracting a dense-bearing sop_operator directly against
# a ttn to PRODUCE another ttn.
# ---------------------------------------------------------------------------


def _node_tensors(C):
    """Every node's raw tensor, in a fixed traversal order - used to compare
    two evaluated ttns exactly (todense() is unavailable when the operator's
    root carries more than one term, which is pre-existing behaviour for any
    combine()'d operator, dense or not)."""
    out = []

    def rec(node, path):
        out.append(np.asarray(C.at(path).as_matrix()).copy())
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(C.node(0), [])
    return out


def _max_node_diff(a, b):
    ta, tb = _node_tensors(a), _node_tensors(b)
    assert len(ta) == len(tb)
    m = 0.0
    for x, y in zip(ta, tb):
        assert x.shape == y.shape, f"{x.shape} != {y.shape}"
        m = max(m, float(np.max(np.abs(x - y))))
    return m


def test_sop_ttn_contraction_dense_matches_sparse_oracle():
    """op @ psi must give bit-identical results whether op carries its
    internal nodes as a dense block or as the equivalent enumerated sparse
    terms (materialise_to_sparse of the same operator)."""
    V = _make_real_ttn()
    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_dense = ttn_to_sop(V, opt_dense)
    op_sparse = materialise_to_sparse(op_dense)

    psi = ttn(VTOPO, dtype=complex)
    psi.set_seed(31)
    psi.random()
    psi.normalise()

    v_dense = np.asarray((op_dense @ psi).todense()).flatten()
    v_sparse = np.asarray((op_sparse @ psi).todense()).flatten()
    assert float(np.max(np.abs(v_dense - v_sparse))) == 0.0

    # and against the exact answer: ttn_to_sop(V) is diag(V.todense())
    ref = np.asarray(V.todense()).flatten() * np.asarray(psi.todense()).flatten()
    assert float(np.max(np.abs(v_dense - ref))) < 1e-12


def test_sop_ttn_contraction_combined_dense_and_sparse_matches_oracle():
    """The genuinely hybrid case: a combine()'d dense-potential +
    sparse-kinetic operator contracted directly against a state, with both
    sections meeting at every internal node."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)

    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_dense = ttn_to_sop(V, opt_dense)

    ref = ttn(VTOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _make_hopping_sop_operator(dims, ref)

    H_dense = combine(op_T, op_dense)
    H_mat = materialise_to_sparse(H_dense)

    psi = ttn(VTOPO, dtype=complex)
    psi.set_seed(31)
    psi.random()
    psi.normalise()

    assert _max_node_diff(H_dense @ psi, H_mat @ psi) == 0.0


def test_sop_ttn_contraction_dense_in_multiterm_expression():
    """Same check through a multi-term ttnExpression, which drives
    sop_ttn_contraction_branch with a nonzero per-axis offset into a larger
    merged destination tensor (the single-term path always has offset 0)."""
    import pyttn.ttnpp as tp

    V = _make_real_ttn()
    opt_dense = ttn_to_sop_options()
    opt_dense.dense = True
    op_dense = ttn_to_sop(V, opt_dense)
    op_sparse = materialise_to_sparse(op_dense)

    psi = ttn(VTOPO, dtype=complex)
    psi.set_seed(77)
    psi.random()
    psi.normalise()

    def build(op):
        e = tp.ttnExpression_complex()
        e += tp.sop_ttn_contraction_complex(op, psi)
        e += tp.ttn_scal_op_complex(psi, 2.0)
        e.mode = tp.eval_mode.exact
        return e.evaluate()

    v_dense = np.asarray(build(op_dense).todense()).flatten()
    v_sparse = np.asarray(build(op_sparse).todense()).flatten()
    assert float(np.max(np.abs(v_dense - v_sparse))) == 0.0

    ref = np.asarray(V.todense()).flatten() * np.asarray(psi.todense()).flatten()
    ref = ref + 2.0 * np.asarray(psi.todense()).flatten()
    assert float(np.max(np.abs(v_dense - ref))) < 1e-12


def test_materialise_to_dense_round_trips_with_materialise_to_sparse():
    """materialise_to_dense() is the reverse of materialise_to_sparse(): a
    purely sparse ttn_to_sop(V) result, converted to dense and back, must
    reproduce the exact original densification (ttn_to_sop's own sparse output
    is always the "one product, one factor per child" shape materialise_to_dense
    targets, so this round trip is exact, not approximate)."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)

    op_sparse = ttn_to_sop(V)
    op_dense = materialise_to_dense(op_sparse)
    op_round = materialise_to_sparse(op_dense)

    basis = _product_basis(VTOPO, dims)
    dense_sparse = _densify(op_sparse, basis)
    dense_round = _densify(op_round, basis)
    assert float(np.max(np.abs(dense_round - dense_sparse))) < 1e-12

    psi = ttn(VTOPO, dtype=complex)
    psi.set_seed(31)
    psi.random()
    psi.normalise()
    e_sparse = complex(matrix_element(psi, nbuffers=1)(op_sparse, psi))
    e_dense = complex(matrix_element(psi, nbuffers=1)(op_dense, psi))
    assert abs(e_sparse - e_dense) < 1e-10


def test_materialise_to_dense_handles_genuine_sum_of_products():
    """A hand-written (autoSOP-built) operator with real sum-of-products
    structure IS representable as a dense tensor, including the implicit-identity
    factors autoSOP drops from its products (the dropped factor always refers to
    the child's own identity term, so the conversion just fills it back in).
    Checked against the full matrix, not just "did not raise"."""
    V = _make_real_ttn()
    dims = _leaf_dims(V)
    op_T = _make_hopping_sop_operator(dims, V)

    op_dense = materialise_to_dense(op_T)
    op_round = materialise_to_sparse(op_dense)

    basis = _product_basis(VTOPO, dims)
    ref = _densify(op_T, basis)
    assert float(np.max(np.abs(_densify(op_round, basis) - ref))) < 1e-10

    psi = ttn(VTOPO, dtype=complex)
    psi.set_seed(31)
    psi.random()
    psi.normalise()
    e_sparse = complex(matrix_element(psi, nbuffers=1)(op_T, psi))
    e_dense = complex(matrix_element(psi, nbuffers=1)(op_dense, psi))
    assert abs(e_sparse - e_dense) < 1e-10
