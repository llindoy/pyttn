import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import (
    SOP,
    dmrg,
    matrix_element,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)

# Regression coverage for the generation-counter mechanism (ttn/ms_ttn.generation()) added
# alongside the ttn.truncate() fix: a monotonic counter, bumped by every tensor-mutating
# operation, that lets a sweeping_algorithm instance detect "this ttn was modified by something
# since I last synced my cached Hamiltonian environment" before reusing that cache.
#
# Before this fix, a sweeping_algorithm engine only ever refreshed its cached environment based
# on `!A.is_orthogonalised() or update_environment or not this engine's own m_env_set` - none of
# which detect "a *different* engine (or direct external code) mutated A since I last looked",
# since a normal sweep step always leaves A validly orthogonalised regardless of which engine
# performed it, and each engine's own m_env_set flag only tracks *that engine's* history, not A's.
#
# Two independent dmrg engines, alternately stepping (or one swapped for a fresh one partway
# through) the *same* ttn, must converge to the same energy as a single engine stepping
# continuously - a correctly-converged DMRG run reaches (up to ordinary numerical differences) the
# same energy regardless of how many engine objects were involved along the way, since the
# variational fixed point is a property of the Hamiltonian and bond dimension, not of engine
# identity. This is a real, comparatively strict check: an earlier version of this test instead
# compared "auto-detect via generation counter" against "explicitly forced update_environment=True"
# on the *same* interleaved sequence - which turned out to be too weak, since both branches can
# silently agree on the *same wrong* energy if refresh_frozen_environment() isn't actually invoked
# by either path. That's exactly what was happening here: prepare_environment() was gating
# refresh_frozen_environment() on `op.is_time_dependent()`, which is false for the static TFIM used
# below, so forcing prepare_environment() to run (update_environment=True) did not, by itself, force
# refresh_frozen_environment() to run too - both paths used an equally-stale/uninitialised
# mean-field cache for the frozen spine. See the fresh-engine-construction bugfix (which made
# refresh_frozen_environment() run unconditionally inside prepare_environment()) for the real fix;
# this test now checks the actual observable property that matters - reaching the correct energy -
# rather than internal consistency between two paths that could both be equally wrong.
#
# Note: nsteps must be enough for genuine convergence, not just enough to exercise the mechanism -
# confirmed empirically that the continuous-engine energy for this repro shape is already stable
# from nsteps=20 through 150 (i.e. 20 is a converged fixed point here, not a partial sweep).


def _tfim_sop(N, J=1.0, h=1.0):
    H = SOP(N)
    for i in range(N):
        H += -h * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return H


def _random_mps(N, chi, seed):
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, chi)
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    return A


def test_dmrg_engine_swap_mid_run_reaches_same_energy_as_continuous():
    """A brand-new engine constructed against an already-partially-converged ttn (no interleaving
    with any other engine, just a single hand-off partway through) must reach the same converged
    energy as one engine run continuously - this is the exact scenario the fresh-engine-construction
    bug (a fresh engine's own cached mean-field environment is only shape-initialised, never
    populated with real values for the frozen spine) reproduces most directly."""
    N = 10
    chi = 6
    seed = 4242
    nsteps = 40

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    A_ref = _random_mps(N, chi, seed)
    h_ref = sop_operator(H, A_ref, sysinf)
    sweep_ref = dmrg(A_ref, h_ref, krylov_dim=12)
    for _ in range(nsteps):
        sweep_ref.step(A_ref, h_ref)
    mel_ref = matrix_element(A_ref, nbuffers=1)
    e_ref = np.real(mel_ref(h_ref, A_ref))

    A = _random_mps(N, chi, seed)
    h_op = sop_operator(H, A, sysinf)
    sweepA = dmrg(A, h_op, krylov_dim=12)
    for _ in range(nsteps // 2):
        sweepA.step(A, h_op)
    sweepB = dmrg(A, h_op, krylov_dim=12)  # fresh engine, same params, continuing the same A
    for _ in range(nsteps // 2):
        sweepB.step(A, h_op)
    mel = matrix_element(A, nbuffers=1)
    e = np.real(mel(h_op, A))

    assert e == pytest.approx(e_ref, abs=1e-6)


def test_two_dmrg_engines_sharing_one_state_stay_consistent():
    """As above, but interleaving two engines every step throughout (not just one hand-off) -
    exercises the same bug for a *returning* engine whose own m_last_synced_generation is already
    up to date with its own history, but not with the *other* engine's intervening steps."""
    N = 10
    chi = 6
    seed = 4242
    nsteps = 40

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    A_ref = _random_mps(N, chi, seed)
    h_ref = sop_operator(H, A_ref, sysinf)
    sweep_ref = dmrg(A_ref, h_ref, krylov_dim=12)
    for _ in range(nsteps):
        sweep_ref.step(A_ref, h_ref)
    mel_ref = matrix_element(A_ref, nbuffers=1)
    e_ref = np.real(mel_ref(h_ref, A_ref))

    A = _random_mps(N, chi, seed)
    h_op = sop_operator(H, A, sysinf)
    sweep1 = dmrg(A, h_op, krylov_dim=12)
    sweep2 = dmrg(A, h_op, krylov_dim=12)
    for i in range(nsteps):
        if i % 2 == 0:
            sweep1.step(A, h_op)
        else:
            sweep2.step(A, h_op)
    mel = matrix_element(A, nbuffers=1)
    e = np.real(mel(h_op, A))

    assert e == pytest.approx(e_ref, abs=1e-6)


def test_truncate_invalidates_dmrg_environment():
    # a direct external mutation (truncate()) between two dmrg steps on the *same* engine must
    # also be correctly detected - the generation counter doesn't just serve multi-engine sharing,
    # it also catches out-of-band library-level calls like this one.
    N = 8
    chi = 4
    seed = 99

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    A = _random_mps(N, chi, seed)
    h_op = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h_op, krylov_dim=12)
    sweep.step(A, h_op)

    gen_before = A.generation()
    A.truncate(0.0, chi, True)
    assert A.generation() != gen_before

    # must not raise, and must produce a finite, sane energy - the environment shapes/values
    # need to be correctly re-derived for a (possibly bond-dimension-reduced) A before the next
    # local eigensolver step runs against it.
    sweep.step(A, h_op)
    mel = matrix_element(A, nbuffers=1)
    e = np.real(mel(h_op, A))
    assert np.isfinite(e)
