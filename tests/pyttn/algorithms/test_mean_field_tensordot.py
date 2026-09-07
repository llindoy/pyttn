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

"""Oracle coverage for the ``contraction_332`` -> ``tensordot`` conversion.

Unit E4 of the tensor contraction redesign replaced every rank 3 / rank 3
"contract two of three modes" call in ``ttns_lib`` -

    ``contract(X, 0, 2, Y, 0, 2)``   (the mean field operator build, and the
    two site energy variance)

- with ``linalg::tensordot(X, Y, {0, 2}, {0, 2})``.  That contraction was the
  only user of the cuda-only ``npre x d^2`` batched-gemm working buffer
  (``requires_working_buffer<cuda_backend>`` / ``sop_environment::maximum_dimension``),
  which is what the conversion exists to remove.

Two independent things have to hold and are checked separately here.

1.  The rewritten call computes the SAME index map as the expression it
    replaced.  ``contraction_332`` with the uncontracted index 1 evaluated

        C[a, b] = sum_{t, k} A[t, a, k] B[t, b, k]

    as a batch of ``t`` gemms accumulated into ``C``; ``tensordot`` evaluates it
    as one gemm (blas) or one ``cutensorContract`` (cuda) over a different
    summation order.  ``test_tensordot_index_map_*`` pins the map itself,
    through the library's own ``linalg::tensordot`` (via the opt-in
    ``pyttn._linalg_selftest`` module), against both ``numpy.tensordot`` and an
    explicit transcription of the batched form above - including the
    conjugated-operand variants that the two site variance uses.  This is the
    part that a mis-ordered index list would break, and it is checked at the
    shapes the converted call sites actually produce.

2.  The converted call sites still produce the right physics.  The oracle for
    that is exact diagonalisation of the same Hamiltonian, which is independent
    of both the old and the new contraction:

    * ``test_dmrg_energy_matches_exact_diagonalisation`` runs a one site DMRG on
      a tree whose bond dimensions are exactly the Schmidt ranks of the full
      Hilbert space, so the variational manifold IS the full space and the sweep
      must reach the exact ground state.  Building the environment on the way
      down every sweep goes through ``mean_field_operator.hpp``'s sparse mean
      field sites (``h().mf(ind) +=`` and ``h().mf_id() =``).
    * ``test_adaptive_dmrg_energy_matches_exact_diagonalisation`` starts from a
      deliberately under-sized tree and lets subspace expansion grow it, which
      additionally drives every converted site in
      ``two_site_energy_variations.hpp`` (the orthogonal-complement projector in
      ``construct_two_site_energy_terms_upper``, and all four branches of the
      ``M Mconj`` / ``Mconj M`` matvec used by the variance eigensolve).
    * ``test_dense_mean_field_matches_sparse_oracle`` drives the *dense section*
      mean field sites, which a sparse ``SOP`` never reaches, by building the
      same operator once as a dense TTNO and once as its sparse equivalent and
      demanding the two agree.

Tolerances are stated on each assertion; they are convergence tolerances of the
sweep against an exact eigenvalue, not accuracy claims about the contraction,
which is exact up to floating point.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import backends  # noqa: E402

from pyttn import (  # noqa: E402
    SOP,
    dmrg,
    matrix_element,
    sOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
    ttn_to_sop,
    ttn_to_sop_options,
    to_sparse_ttno,
)

_linalg_selftest = pytest.importorskip(
    "pyttn._linalg_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

_CUDA_BUILT = bool(getattr(_linalg_selftest, "cuda_built", False))


def _selftest_cuda_available() -> bool:
    """Whether the selftest module can run its cuda battery here and now."""
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_linalg_selftest.cuda_device_available())
    except Exception:
        return False


_SELFTEST_BACKENDS = ["blas"] + (["cuda"] if _selftest_cuda_available() else [])


# ---------------------------------------------------------------------------
# 1.  the index map itself
# ---------------------------------------------------------------------------

#: ``(npre, na, nb, npost)`` triples covering the shapes the converted sites
#: produce.  ``npre`` is the product of the mode dimensions before the mode
#: being contracted out, ``npost`` the product of those after it (times the
#: hrank), and ``na``/``nb`` the free mode dimension of each operand - equal at
#: the symmetric (bra == ket) sites, different at the bra != ket ones.  The
#: degenerate ``na`` or ``nb`` == 1 rows are the two site variance matvec, whose
#: right operand is a single vector reshaped to ``(npre, 1, npost)``.
_SHAPES = [
    (1, 4, 4, 6),      # a node at the top of its subtree: nothing before the mode
    (3, 5, 5, 1),      # a node at the bottom: nothing after it but the hrank
    (2, 3, 4, 5),      # bra != ket, everything non trivial
    (4, 1, 3, 2),      # left operand degenerate
    (4, 3, 1, 2),      # right operand degenerate (the variance matvec)
    (2, 6, 6, 7),      # square and larger than the batch extent
]


def _batched_reference(a, b, conj_a, conj_b):
    """``contraction_332``'s own formula, transcribed directly.

    The expression this unit replaces evaluated the uncontracted-index-1 case as
    a batch of ``npre`` gemms accumulated into the result, i.e. exactly

        C[x, y] = sum_t sum_k A[t, x, k] B[t, y, k]

    with each operand conjugated where the call asked for it.  Written out as a
    loop over the batch here so that it shares no code - and no summation order
    - with either the library or ``numpy.tensordot``.
    """
    aa = np.conj(a) if conj_a else a
    bb = np.conj(b) if conj_b else b
    out = np.zeros((aa.shape[1], bb.shape[1]), dtype=np.result_type(aa, bb))
    for t in range(aa.shape[0]):
        out += aa[t] @ bb[t].T
    return out


def _random_operands(npre, na, nb, npost, dtype, seed):
    rng = np.random.default_rng(seed)

    def draw(shape):
        x = rng.uniform(-1.0, 1.0, size=shape)
        if np.dtype(dtype).kind == "c":
            x = x + 1.0j * rng.uniform(-1.0, 1.0, size=shape)
        return np.ascontiguousarray(x.astype(dtype))

    return draw((npre, na, npost)), draw((npre, nb, npost))


@pytest.mark.parametrize("backend", _SELFTEST_BACKENDS)
@pytest.mark.parametrize("conj_a, conj_b", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("npre, na, nb, npost", _SHAPES)
def test_tensordot_index_map_matches_contraction_332(backend, conj_a, conj_b, npre, na, nb, npost):
    """``tensordot(A, B, [0, 2], [0, 2])`` is the map ``contract(A, 0, 2, B, 0, 2)`` was.

    Checked against two mutually independent references: ``numpy.tensordot``,
    and the batch-of-gemms formula the replaced expression implemented.  The
    tolerance is a floating point one - the three differ only in summation order
    - and is scaled by the length of the contracted index.
    """
    a, b = _random_operands(npre, na, nb, npost, np.complex128, seed=20260904 + npre * 97 + na * 13 + nb)

    got = _linalg_selftest.tensordot_check(a, b, [0, 2], [0, 2], conj_a, conj_b, backend)

    assert got.shape == (na, nb), f"result shape {got.shape} is not the (A free, B free) numpy ordering"

    np_ref = np.tensordot(np.conj(a) if conj_a else a, np.conj(b) if conj_b else b, axes=([0, 2], [0, 2]))
    batched = _batched_reference(a, b, conj_a, conj_b)

    tol = 1e-12 * max(1.0, float(npre * npost))
    assert np.max(np.abs(got - np_ref)) < tol, f"library tensordot != numpy.tensordot (max {np.max(np.abs(got - np_ref)):.3e})"
    assert np.max(np.abs(got - batched)) < tol, f"library tensordot != contraction_332 formula (max {np.max(np.abs(got - batched)):.3e})"


@pytest.mark.parametrize("backend", _SELFTEST_BACKENDS)
@pytest.mark.parametrize("npre, na, nb, npost", _SHAPES)
def test_tensordot_workspace_is_sized_from_shapes_alone(backend, npre, na, nb, npost):
    """A workspace of exactly the advertised size gives the same answer.

    The converted call sites bind a buffer that they size from the expression's
    own requirement before it is ever evaluated - that derivability is what lets
    unit E5 size ``matrix_element_buffer`` from the shapes at ``initialise``
    time - so a bound-workspace evaluation has to agree with an unbound one.
    """
    a, b = _random_operands(npre, na, nb, npost, np.complex128, seed=770 + npre * 31 + na)

    unbound = _linalg_selftest.tensordot_check(a, b, [0, 2], [0, 2], False, False, backend)
    bound, working_size, requires = _linalg_selftest.tensordot_workspace_check(a, b, [0, 2], [0, 2], backend)

    assert np.max(np.abs(bound - unbound)) < 1e-13 * max(1.0, float(npre * npost))
    assert requires == (working_size != 0)
    if backend == "blas":
        # Neither operand's contracted modes {0, 2} form a block at either end of its
        # index list, so the general route would materialise BOTH of them - the sum of
        # the two operand sizes, copied on every evaluation.  This is exactly the
        # pattern the batched gemm strategy claims instead: each operand already is a
        # contiguous batch of row major (free x npost) matrices indexed by npre, so the
        # contraction is a loop of gemms into the same destination and needs no
        # transposition scratch at all.  Zero is therefore the whole requirement here,
        # and a non-zero answer means the batched route was not selected.
        assert working_size == 0, f"blas working_size {working_size} != 0 (the batched gemm route needs no scratch)"


# ---------------------------------------------------------------------------
# 2.  the converted call sites, against exact diagonalisation
# ---------------------------------------------------------------------------

N_SITES = 6

#: Bond dimensions here are exactly the Schmidt ranks of the full 2**6 space for
#: this partitioning, so the TTN manifold is the whole Hilbert space and a
#: converged sweep must reach the exact ground state rather than a variational
#: upper bound.  The tree is deliberately not a chain: it has a branch node with
#: two branch children, so the mean field build has to compose sibling
#: contributions rather than just pass one along.
_TOPO_EXACT = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"

#: The same tree with every internal bond squeezed to 2, which cannot hold the
#: ground state, plus the capacity to grow back to the exact bonds.
_TOPO_SMALL = "(1(2(2(2)(2))(2(2)(2)))(2(2)(2)))"
_TOPO_CAP = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

#: (coefficient, {site: single site operator name}).  Deliberately
#: inhomogeneous - every field and every coupling is different, and the coupling
#: graph is not just the leaf ordering - so that a contraction which transposed
#: or mis-paired an index could not be hidden by a symmetry of the Hamiltonian.
_TERMS = [
    (-0.83, {0: "sx"}),
    (-0.41, {1: "sx"}),
    (0.62, {2: "sx"}),
    (-1.17, {3: "sx"}),
    (0.29, {4: "sx"}),
    (-0.55, {5: "sx"}),
    (-1.00, {0: "sz", 1: "sz"}),
    (0.74, {1: "sz", 2: "sz"}),
    (-0.38, {2: "sz", 3: "sz"}),
    (0.91, {3: "sz", 4: "sz"}),
    (-0.66, {4: "sz", 5: "sz"}),
    # long range, and across the tree's top level split, so the root's mean
    # field operators carry non identity content
    (0.47, {0: "sz", 4: "sz"}),
    (-0.23, {1: "sx", 5: "sx"}),
    (0.31, {0: "sx", 2: "sz", 5: "sz"}),
]

_MATS = {"sx": SX, "sz": SZ}


def _kron(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _dense_hamiltonian():
    """The same term list as a 2**6 x 2**6 numpy matrix.

    The site-to-leaf ordering pyttn uses need not agree with the ordering of the
    Kronecker product here; the two differ at most by a permutation of the
    product basis, which is a similarity transformation and leaves the spectrum
    - the only thing compared - unchanged.
    """
    dim = 2**N_SITES
    H = np.zeros((dim, dim), dtype=complex)
    for coeff, sites in _TERMS:
        H += coeff * _kron([_MATS[sites[k]] if k in sites else I2 for k in range(N_SITES)])
    return H


def _exact_ground_energy():
    return float(np.min(np.linalg.eigvalsh(_dense_hamiltonian())))


def _sop_and_modes():
    sysinf = system_modes(N_SITES)
    for i in range(N_SITES):
        sysinf[i] = tls_mode()
    H = SOP(N_SITES)
    for coeff, sites in _TERMS:
        term = None
        for site in sorted(sites):
            op = sOP(sites[site], site)
            term = op if term is None else term * op
        H += coeff * term
    return H, sysinf


@pytest.mark.parametrize("backend", backends())
def test_dmrg_energy_matches_exact_diagonalisation(backend):
    """One site DMRG at exact bond dimension reproduces the exact ground state.

    Every sweep rebuilds the mean field environment through the converted sites
    in ``mean_field_operator.hpp``; a wrong contraction there gives the sweep the
    wrong effective Hamiltonian and it cannot land on the exact eigenvalue.
    """
    H, sysinf = _sop_and_modes()
    A = ttn(_TOPO_EXACT, dtype=np.complex128, backend=backend)
    A.set_seed(20260904)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)
    mel = matrix_element(A, nbuffers=1)

    sweep = dmrg(A, h, krylov_dim=16)
    for _ in range(40):
        sweep(A, h)

    E = float(np.real(complex(mel(h, A))))
    E_exact = _exact_ground_energy()
    # a converged sweep on a manifold that IS the full space; 1e-9 is the sweep's
    # convergence, not the contraction's accuracy
    assert E > E_exact - 1e-9, f"{backend}: dmrg energy {E!r} is below the exact ground state {E_exact!r}"
    assert abs(E - E_exact) < 1e-9, f"{backend}: dmrg energy {E!r} != exact {E_exact!r} (diff {E - E_exact:.3e})"


@pytest.mark.parametrize("backend", backends())
def test_adaptive_dmrg_energy_matches_exact_diagonalisation(backend):
    """Subspace expansion from an under-sized tree reaches the same eigenvalue.

    This is the two site energy variance path: the orthogonal complement
    projector in ``construct_two_site_energy_terms_upper`` and the ``M Mconj`` /
    ``Mconj M`` matvec of the variance eigensolve are all converted sites, and
    they decide which directions are spawned.  A wrong contraction there either
    spawns the wrong subspace (and the energy stalls above the exact one) or
    fails to spawn at all (and the bond dimension stays at its starting value).
    """
    H, sysinf = _sop_and_modes()
    A = ttn(_TOPO_SMALL, _TOPO_CAP, dtype=np.complex128, backend=backend)
    A.set_seed(20260905)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)
    mel = matrix_element(A, nbuffers=1)

    sweep = dmrg(A, h, krylov_dim=16, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    for _ in range(40):
        sweep(A, h)

    E = float(np.real(complex(mel(h, A))))
    E_exact = _exact_ground_energy()
    assert abs(E - E_exact) < 1e-8, f"{backend}: adaptive dmrg energy {E!r} != exact {E_exact!r} (diff {E - E_exact:.3e})"


# ---------------------------------------------------------------------------
# 3.  the dense section mean field sites
# ---------------------------------------------------------------------------

# A sparse SOP never reaches _evaluate_term_dense, so the two dense-section
# call sites need an operator that actually carries a dense block.  The
# construction is the one test_dense_subspace_expansion.py uses: a random full
# rank TTN turned into a TTNO with ttn_to_sop(dense=True), whose sparse
# equivalent from to_sparse_ttno() is the same operator through an entirely
# different code path.
_DENSE_TOPO = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"


def _dense_operator_pair(backend):
    V = ttn(_DENSE_TOPO, dtype=np.complex128, backend=backend)
    V.set_seed(4242)
    V.random()
    rng = np.random.default_rng(20260905)

    def rec(node, path):
        d = V.at(path)
        mat = np.asarray(d.as_matrix())
        d.set_matrix(np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=mat.shape).astype(np.complex128)))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(V.node(0), [])

    opt = ttn_to_sop_options()
    opt.dense = True
    dense = ttn_to_sop(V, opt)
    return dense, to_sparse_ttno(dense)


def _ground_energy(H, backend, seed):
    A = ttn(_TOPO_EXACT, dtype=np.complex128, backend=backend)
    A.set_seed(seed)
    A.random()
    A.normalise()
    mel = matrix_element(A, nbuffers=1)
    sweep = dmrg(A, H, krylov_dim=16)
    for _ in range(30):
        sweep(A, H)
    return float(np.real(complex(mel(H, A))))


# blas only: building the dense potential needs ttn_node_data.set_matrix() from a
# numpy array, which the cuda bindings do not accept ("Incompatible format for
# arrays assignment"), so the operator cannot be constructed on the device.  The
# two dense-section contractions are backend-generic template code shared with the
# sparse sites that ARE covered on cuda above, so what this loses is the cuda
# *dispatch* of the dense path, not its algebra.
@pytest.mark.parametrize("backend", ["blas"])
def test_dense_mean_field_matches_sparse_oracle(backend):
    """The dense-section mean field sites agree with the sparse path.

    ``_evaluate_term_dense`` contains two of the eleven converted contractions
    and is unreachable from any sparse ``SOP``; the sparse TTNO built from the
    same dense operator is an independent oracle for it, and the two must give
    the same ground state energy.
    """
    dense, sparse = _dense_operator_pair(backend)
    E_dense = _ground_energy(dense, backend, seed=31337)
    E_sparse = _ground_energy(sparse, backend, seed=31337)
    assert abs(E_dense - E_sparse) < 1e-9, f"{backend}: dense-path energy {E_dense!r} != sparse oracle {E_sparse!r}"
