"""Coverage for the subspace-expansion spawning-criteria defaults.

The C++ engines ship with both spawning criteria disabled
(spawning_threshold = unoccupied_threshold = -1, minimum_unoccupied = 0), so
``tdvp``/``dmrg`` constructed with ``expansion="subspace"`` and no further
settings never actually spawned anything.  The Python wrappers now default
``spawning_threshold=1e-6``, ``unoccupied_threshold=1e-5`` and
``minimum_unoccupied=1`` whenever a subspace-expansion engine is built,
while still letting an explicit keyword, or a property set by hand after
construction, override them; these are checked directly against a
self-contained numpy exact-diagonalisation reference.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    boson_mode,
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
    SOP,
)

N = 6
J = 1.0
H_FIELD = 1.0


def _tfim_sop():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -H_FIELD * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _tfim_dense():
    """Exact 2**N x 2**N TFIM Hamiltonian, matching _tfim_sop()."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    ident = np.eye(2, dtype=complex)

    def embed(op, site):
        mats = [ident] * N
        mats[site] = op
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    dim = 2**N
    Hd = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        Hd += -H_FIELD * embed(sx, i)
    for i in range(N - 1):
        Hd += -J * embed(sz, i) @ embed(sz, i + 1)
    return Hd


def _dense_sz0():
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    ident = np.eye(2, dtype=complex)
    out = sz
    for _ in range(N - 1):
        out = np.kron(out, ident)
    return out


def _max_bond(A):
    m = [0]

    def rec(node, path):
        m[0] = max(m[0], int(np.asarray(A.at(path).as_matrix()).shape[-1]))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return m[0]


def _product_state_A(chi_cap=6):
    """A |000000> product state embedded in a tree whose bonds are allocated
    at 2 (all-bonds-2), but with a larger structural bond capacity so that
    subspace expansion has room to grow into."""
    occ = ntreeBuilder.mps_tree([2] * N, 2)
    cap = ntreeBuilder.mps_tree([2] * N, chi_cap)
    A = ttn(occ, cap, dtype=np.complex128)
    A.set_state([0] * N)
    return A


def _sz0_trajectory_dense(psi0, dt, nsteps):
    Hd = _tfim_dense()
    sz0 = _dense_sz0()
    evals, evecs = np.linalg.eigh(Hd)
    c0 = evecs.conj().T @ psi0
    traj = []
    for step in range(nsteps + 1):
        t = step * dt
        psit = evecs @ (np.exp(-1j * evals * t) * c0)
        traj.append(float(np.real(np.vdot(psit, sz0 @ psit))))
    return np.array(traj)


def _dense_state_from_ttn(A):
    """Contract a plain-MPS ttn down to its dense state vector, in leaf order."""

    def subtree(node):
        d = node.data()
        H = d.hrank(False)
        if node.is_leaf():
            F = d.dim(0, False)
            return np.array(d.as_matrix(), copy=True).reshape(F, H), F
        bond = [d.dim(c, False) for c in range(len(node))]
        R = np.array(d.as_matrix(), copy=True).reshape(int(np.prod(bond)), H)
        F = 1
        for c in range(len(node)):
            child, cF = subtree(node[c])
            rest = int(np.prod(bond[c + 1:])) if c + 1 < len(bond) else 1
            R = np.einsum("fbrh,pb->fprh", R.reshape(F, bond[c], rest, H), child).reshape(F * cF * rest, H)
            F *= cF
        return R, F

    R, F = subtree(A.node(0))
    return R.reshape(F, -1).sum(axis=1)


def test_tdvp_subspace_defaults_grow_bonds_and_match_dense():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    Sz0 = SOP(N)
    Sz0 += sOP("sz", 0)
    sz0_op = sop_operator(Sz0, A, sysinf)

    psi0 = _dense_state_from_ttn(A)
    dt = 0.05
    nsteps = 40

    sweep = tdvp(A, h_op, expansion="subspace", krylov_dim=12)
    mel = matrix_element(A, nbuffers=1)
    traj = [float(np.real(mel(sz0_op, A)))]
    for _ in range(nsteps):
        sweep.dt = dt
        sweep.coefficient = -1.0j
        sweep.step(A, h_op)
        traj.append(float(np.real(mel(sz0_op, A))))
    traj = np.array(traj)

    assert _max_bond(A) > 2, "subspace expansion with default thresholds should have grown bonds beyond the starting 2"

    traj_dense = _sz0_trajectory_dense(psi0, dt, nsteps)
    err = np.max(np.abs(traj - traj_dense))
    assert err < 1e-4, f"max|<sz0> - dense| = {err} exceeded 1e-4"


def test_tdvp_subspace_defaults_readable_back():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    sweep = tdvp(A, h_op, expansion="subspace", krylov_dim=12)
    assert sweep.spawning_threshold == pytest.approx(1e-6)
    assert sweep.unoccupied_threshold == pytest.approx(1e-5)
    assert sweep.minimum_unoccupied == 1


def test_tdvp_subspace_explicit_keywords_override_defaults():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    sweep = tdvp(
        A, h_op, expansion="subspace", krylov_dim=12,
        spawning_threshold=1e-3, unoccupied_threshold=1e-2, minimum_unoccupied=2,
    )
    assert sweep.spawning_threshold == pytest.approx(1e-3)
    assert sweep.unoccupied_threshold == pytest.approx(1e-2)
    assert sweep.minimum_unoccupied == 2


def test_tdvp_subspace_setattr_after_construction_overrides():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    sweep = tdvp(A, h_op, expansion="subspace", krylov_dim=12)
    sweep.spawning_threshold = 5e-2
    sweep.unoccupied_threshold = 5e-2
    sweep.minimum_unoccupied = 0
    assert sweep.spawning_threshold == pytest.approx(5e-2)
    assert sweep.unoccupied_threshold == pytest.approx(5e-2)
    assert sweep.minimum_unoccupied == 0


def test_tdvp_onesite_rejects_subspace_kwargs():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    with pytest.raises(ValueError):
        tdvp(A, h_op, expansion="onesite", spawning_threshold=1e-6)
    with pytest.raises(ValueError):
        tdvp(A, h_op, expansion="onesite", unoccupied_threshold=1e-5)
    with pytest.raises(ValueError):
        tdvp(A, h_op, expansion="onesite", minimum_unoccupied=1)


def test_tdvp_subspace_rejects_set_freezing_on_a_single_set_state():
    from pyttn.ttns.algorithms.tdvpExt import SubspaceExpansionTDVP

    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    with pytest.raises(TypeError):
        tdvp(A, h_op, expansion="subspace", freeze_sets=True)
    with pytest.raises(TypeError):
        SubspaceExpansionTDVP(A, h_op, freeze_sets=True)
    assert SubspaceExpansionTDVP(A, h_op).spawning_threshold == pytest.approx(1e-6)


def test_dmrg_subspace_defaults_readable_and_ground_energy():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    A.set_seed(31)
    A.random()
    A.normalise()
    h_op = sop_operator(H, A, sysinf)
    mel = matrix_element(A, nbuffers=1)

    sweep = dmrg(A, h_op, expansion="subspace", krylov_dim=12, subspace_krylov_dim=8, subspace_neigs=4)
    assert sweep.spawning_threshold == pytest.approx(1e-6)
    assert sweep.unoccupied_threshold == pytest.approx(1e-5)
    assert sweep.minimum_unoccupied == 1

    for _ in range(30):
        sweep(A, h_op)

    e_ttn = float(np.real(mel(h_op, A)))
    evals = np.linalg.eigvalsh(_tfim_dense())
    e_exact = float(evals[0])
    assert _max_bond(A) > 2
    assert e_ttn == pytest.approx(e_exact, abs=1e-6)


def test_dmrg_subspace_explicit_keywords_and_setattr_override():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    A.set_seed(31)
    A.random()
    A.normalise()
    h_op = sop_operator(H, A, sysinf)

    sweep = dmrg(
        A, h_op, expansion="subspace", krylov_dim=12,
        spawning_threshold=1e-3, unoccupied_threshold=1e-2, minimum_unoccupied=2,
    )
    assert sweep.spawning_threshold == pytest.approx(1e-3)
    assert sweep.unoccupied_threshold == pytest.approx(1e-2)
    assert sweep.minimum_unoccupied == 2

    sweep.spawning_threshold = 7e-2
    assert sweep.spawning_threshold == pytest.approx(7e-2)


def test_dmrg_onesite_rejects_subspace_kwargs():
    sysinf, H = _tfim_sop()
    A = _product_state_A(chi_cap=6)
    h_op = sop_operator(H, A, sysinf)
    with pytest.raises(ValueError):
        dmrg(A, h_op, expansion="onesite", minimum_unoccupied=1)


def _small_multiset_problem(chi_cap=6, nbose=4):
    # nbose=4 (rather than 2) so the bond between the two modes has room to grow
    # past its starting value of 2 - with a local dimension of 2 the Schmidt
    # rank between the two modes could never exceed 2, so nothing could ever
    # have been observed to spawn regardless of the thresholds used.
    nset, nmodes = 3, 2
    modes = system_modes(nmodes)
    for i in range(nmodes):
        modes[i] = boson_mode(nbose)
    hamiltonian = multiset_SOP(nset, nmodes)
    for alpha in range(nset):
        hamiltonian[alpha, alpha] += sOP("n", 0) + 0.2 * sOP("n", 1)
        hamiltonian[alpha, alpha] += 0.3 * (sOP("adag", 0) * sOP("a", 1) + sOP("a", 0) * sOP("adag", 1))
    hamiltonian[0, 1] += 0.1
    hamiltonian[1, 0] += 0.1
    occ = ntreeBuilder.mps_tree([nbose] * nmodes, 2)
    cap = ntreeBuilder.mps_tree([nbose] * nmodes, chi_cap)
    state = ms_ttn(nset, occ, cap, dtype=np.complex128)
    coefficients = np.zeros(nset)
    coefficients[0] = 1.0
    configurations = [[0] * nmodes for _ in range(nset)]
    configurations[0] = [1, 0]
    state.set_state(coefficients, configurations)
    operator = ms_sop_operator(hamiltonian, state, modes)
    return state, operator


def test_multiset_tdvp_subspace_defaults_grow_bonds():
    state, operator = _small_multiset_problem(chi_cap=6)
    sweep = tdvp(state, operator, expansion="subspace", krylov_dim=4)
    assert sweep.spawning_threshold == pytest.approx(1e-6)
    assert sweep.unoccupied_threshold == pytest.approx(1e-5)
    assert sweep.minimum_unoccupied == 1

    sweep.dt = 0.1
    sweep.coefficient = -1.0j
    for _ in range(60):
        sweep.step(state, operator)

    assert int(state.maximum_bond_dimension()) > 2
