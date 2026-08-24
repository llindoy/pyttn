import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

import pyttn.ttnpp as tp
from pyttn import SOP, boson_mode, sOP, sop_operator, system_modes, ttn
from pyttn.ttnpp import combine, materialise_to_sparse, ttn_to_sop
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# ALS (alternating least squares) driven by a sop_operator carrying a dense
# section.
#
# ALS is the one consumer that calls the bra != ket overloads of
# mean_field_operator.hpp and sop_environment_traits.hpp - its trial tensor and
# the target expression's own reference tensor are different objects at every
# node - so these tests exercise the dense generalisation of those two
# functions, which no other single-set algorithm reaches (DMRG/TDVP only ever
# use the bra == ket overloads).
#
# Oracle: the same fit driven by materialise_to_sparse() of the same operator,
# which goes entirely through the long-standing sparse path.
#
# The truncated variants are the load-bearing ones: with a trial big enough to
# represent H|psi> exactly, ALS converges to that exact answer regardless of
# small environment errors, so agreement would be nearly vacuous.  Fitting into
# a deliberately too-small trial makes the result a genuine function of the
# environments ALS builds, and therefore of the dense bra != ket paths.

TOPO = "(1(2(3))(2(2(3))(2(3)))(2(2)))"
# H|psi> has bond dimensions equal to the PRODUCT of H's and psi's at every
# bond, so a trial back at TOPO's own bond dimensions is a genuinely lossy fit.
TRUNC = TOPO


def _dense_potential(seed=4242):
    V = ttn(TOPO, dtype=complex)
    V.set_seed(11)
    V.random()
    rng = np.random.default_rng(seed)

    def rec(node, path):
        d = V.at(path)
        mat = np.asarray(d.as_matrix())
        d.set_matrix(rng.uniform(-1.0, 1.0, size=mat.shape).astype(complex))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(V.node(0), [])
    return V


def _dense_operator(V):
    opt = ttn_to_sop_options()
    opt.dense = True
    return ttn_to_sop(V, opt)


def _local_sparse_operator(dims, ref):
    n = len(dims)
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(dims[i])
    sop = SOP(n)
    sop += 0.3 * (sOP("a", 0) + sOP("adag", 0))
    return sop_operator(sop, ref, sysinf)


def _psi(seed=3):
    psi = ttn(TOPO, dtype=complex)
    psi.set_seed(seed)
    psi.random()
    psi.normalise()
    return psi


def _als_exact_trial(H, psi, nsweeps=10, seed=44):
    """Trial initialised at the exact H|psi> bond dimension."""
    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(H, psi)
    exact = target.evaluate()
    trial = tp.ttn_complex(exact)
    np.random.seed(seed)
    trial.random()
    sweep = tp.als_complex(trial, target)
    for _ in range(nsweeps):
        sweep(trial, target)
    return np.asarray(trial.todense()).ravel(), np.asarray(exact.todense()).ravel()


def _als_truncated(H, psi, nsweeps=8, seed=44):
    """Trial too small to represent H|psi> exactly, so the fit - and therefore
    the test - genuinely depends on the environments ALS builds."""
    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(H, psi)
    trial = ttn(TRUNC, dtype=complex)
    trial.set_seed(seed)
    trial.random()
    trial.normalise()
    sweep = tp.als_complex(trial, target)
    for _ in range(nsweeps):
        sweep(trial, target)
    return np.asarray(trial.todense()).ravel()


def test_als_on_dense_operator_matches_exact_contraction():
    V = _dense_potential()
    H = _dense_operator(V)
    psi = _psi()

    fitted, exact = _als_exact_trial(H, psi)
    fidelity = abs(np.vdot(fitted, exact)) / (np.linalg.norm(fitted) * np.linalg.norm(exact))
    assert fidelity > 1.0 - 1e-8


def test_als_on_dense_operator_matches_sparse_oracle():
    V = _dense_potential()
    H_dense = _dense_operator(V)
    H_sparse = materialise_to_sparse(H_dense)
    psi = _psi()

    v_dense = _als_truncated(H_dense, psi)
    v_sparse = _als_truncated(H_sparse, psi)

    assert np.linalg.norm(v_dense) > 1e-6
    assert np.max(np.abs(v_dense - v_sparse)) < 1e-12


def test_als_on_combined_dense_and_sparse_operator_matches_sparse_oracle():
    V = _dense_potential()
    dims = list(V.mode_dimensions())

    ref = ttn(TOPO, dtype=complex)
    ref.set_seed(5)
    ref.random()
    op_T = _local_sparse_operator(dims, ref)

    H_dense = combine(op_T, _dense_operator(V))
    H_sparse = materialise_to_sparse(H_dense)
    psi = _psi()

    v_dense = _als_truncated(H_dense, psi)
    v_sparse = _als_truncated(H_sparse, psi)

    assert np.linalg.norm(v_dense) > 1e-6
    assert np.max(np.abs(v_dense - v_sparse)) < 1e-12
