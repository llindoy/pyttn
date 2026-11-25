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

import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

import pyttn
from pyttn.simulation import compile_operator
from pyttn.ttnpp import krylov_initialise

from anderson_holstein import sisyphus_build, sisyphus_initial_state


def run_initial_step(A, h, sweep, dt, nstep=10):
    """Logarithmic timestep ramp for the first step of an adaptive run (matches TDVPSimulation's initial_ramp)."""
    tp = 0
    ts = np.logspace(np.log10(dt * 1e-5), np.log10(dt), nstep)
    for i in range(nstep):
        sweep.dt = ts[i] - tp
        sweep.step(A, h)
        tp = ts[i]
    sweep.dt = dt


def find_steady_state(A, h, trace_state, dt, max_steps, check_stride, tol, observables, adaptive=True, spawning_threshold=1e-6, unoccupied_threshold=1e-4, nunoccupied=0, verbose=True):
    """Relax a Liouville-space state onto the stationary state of the HEOM generator.

    Every eigenvalue of the generator has non-positive real part and the stationary
    state is the unique eigenvector with the largest (zero) real eigenvalue, so long
    real-time evolution from any state of non-zero overlap converges onto it - a
    continuous-time power iteration.  Convergence is declared when every monitored
    observable moves less than ``tol`` over a ``check_stride``-step window, and the
    quality of the resulting eigenvector is reported as the Rayleigh quotient
    :math:`\\lambda = -i\\langle\\rho|G|\\rho\\rangle/\\langle\\rho|\\rho\\rangle`, whose real
    part should sit at zero for the stationary state.

    :param A: The state to relax, modified in place
    :type A: ttn
    :param h: The compiled HEOM generator
    :type h: sop_operator
    :param trace_state: The trace state used to normalise the monitored observables
    :type trace_state: ttn
    :param dt: The relaxation timestep
    :type dt: float
    :param max_steps: The maximum number of relaxation steps
    :type max_steps: int
    :param check_stride: The number of steps between convergence checks
    :type check_stride: int
    :param tol: The convergence tolerance on the monitored observables
    :type tol: float
    :param observables: Named site operators monitored for convergence
    :type observables: dict[str, site_operator]
    :param adaptive: Whether to use the subspace expansion integrator, defaults to True
    :type adaptive: bool, optional
    :param spawning_threshold: The subspace expansion spawning threshold, defaults to 1e-6
    :type spawning_threshold: float, optional
    :param unoccupied_threshold: The subspace expansion unoccupied threshold, defaults to 1e-4
    :type unoccupied_threshold: float, optional
    :param nunoccupied: The minimum number of unoccupied functions retained, defaults to 0
    :type nunoccupied: int, optional
    :param verbose: Whether to print the convergence trajectory, defaults to True
    :type verbose: bool, optional
    :return: The number of steps taken and the final Rayleigh quotient
    :rtype: tuple[int, complex]
    """
    if adaptive:
        # fill the unoccupied single-particle functions with the short-time Krylov directions
        krylov_initialise(A, h, dt, order=2)
        sweep = pyttn.tdvp(A, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=10)
        sweep.spawning_threshold, sweep.unoccupied_threshold, sweep.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    else:
        sweep = pyttn.tdvp(A, h, krylov_dim=12)
    sweep.dt, sweep.coefficient = dt, -1.0j

    mel = pyttn.matrix_element(A)

    def measure():
        # mel(op, A, ref) returns <A|op|ref> = conj(<ref|op|A>) while mel(ref, A)
        # returns <ref|A>: conjugate the numerator so the ratio is invariant under
        # the arbitrary global phase an eigensolver state carries
        tr = mel(trace_state, A)
        return {k: np.conj(mel(op, A, trace_state)) / tr for k, op in observables.items()}

    prev = measure()
    steps = 0
    while steps < max_steps:
        for i in range(check_stride):
            if adaptive and steps + i == 0:
                run_initial_step(A, h, sweep, dt)
            else:
                sweep.step(A, h)
        steps += check_stride
        cur = measure()
        delta = max(abs(cur[k] - prev[k]) for k in cur)
        if verbose:
            vals = "  ".join(f"{k}={np.real(v):+.6f}" for k, v in cur.items())
            print(f"  relax t={steps * dt:8.2f}  max|dO|={delta:.2e}  {vals}", flush=True)
        if delta < tol:
            break
        prev = cur

    # Rayleigh quotient of the generator: lambda = -i <rho|G|rho>/<rho|rho>, the
    # eigenvalue estimate for the relaxed eigenvector
    lam = -1.0j * mel(h, A) / mel(A, A)
    return steps, lam


def resonator_correlation_function(Nimp, Nb, Gamma, W, Crf, Vrf, Ct, Vt, Cj, Vj, chi, resonator_dim, dt, chi0=8, beta=None, nstep=1, degree=1, Nk=6, max_children=2, method="heom", ss_dt=None, ss_max_steps=20000, ss_check_stride=50, ss_tol=1e-8, adaptive=True, spawning_threshold=1e-6, unoccupied_threshold=1e-4, nunoccupied=0, ofname="sisyphus_corr.h5", verbose=True):
    """The thermal resonator position autocorrelation function of the Sisyphus model,

    .. math::
        C_{qq}(t) = \\mathrm{Tr}\\left[\\hat q\\, e^{\\mathcal{L}t}\\left(\\hat q\\, \\rho_{ss}\\right)\\right] / \\mathrm{Tr}\\,\\rho_{ss},

    computed with the fermionic HEOM (or pseudomode) method in three stages: the
    stationary state :math:`\\rho_{ss}` of the generator - its eigenvector with the
    largest (zero) real eigenvalue - is found by relaxation (:func:`find_steady_state`);
    the position operator is applied to the system density, :math:`|B(0)\\rangle\\rangle =
    \\hat q\\,|\\rho_{ss}\\rangle\\rangle`; and :math:`|B(t)\\rangle\\rangle` is evolved under
    the same generator with :math:`C_{qq}(t) = \\langle\\langle I|\\hat q|B(t)\\rangle\\rangle
    / \\mathrm{Tr}\\,\\rho_{ss}` evaluated against the trace state at each step.  At
    :math:`t = 0` this gives the thermal variance :math:`\\langle q^2\\rangle` and at long
    times it decays to :math:`\\langle q\\rangle^2`.

    :param Nimp: The number of impurity orbitals
    :type Nimp: int
    :param Nb: Unused for the Liouville methods (retained for signature compatibility with :func:`sisyphus_dynamics`)
    :type Nb: int
    :param Gamma: The lead coupling strength
    :type Gamma: float
    :param W: The half-bandwidth of the lead
    :type W: float
    :param Crf: The resonator coupling capacitance
    :type Crf: float
    :param Vrf: The resonator voltage
    :type Vrf: float
    :param Ct: The transport capacitance
    :type Ct: float
    :param Vt: The transport voltage
    :type Vt: float
    :param Cj: The junction capacitance
    :type Cj: float
    :param Vj: The junction voltage
    :type Vj: float
    :param chi: The maximum bond dimension of the tree tensor network
    :type chi: int
    :param resonator_dim: The resonator Hilbert space dimension (the Liouville site carries its square)
    :type resonator_dim: int
    :param dt: The correlation-function timestep
    :type dt: float
    :param chi0: The initial bond dimension, defaults to 8
    :type chi0: int, optional
    :param beta: The inverse temperature of the lead, defaults to None
    :type beta: float, optional
    :param nstep: The number of correlation-function steps, defaults to 1
    :type nstep: int, optional
    :param degree: The degree of the tree used for the auxiliary modes, defaults to 1
    :type degree: int, optional
    :param Nk: The number of exponentials per bath channel, defaults to 6
    :type Nk: int, optional
    :param method: The Liouville method, defaults to "heom"
    :type method: {"heom", "pseudomode"}, optional
    :param ss_dt: The relaxation timestep, defaults to 5*dt
    :type ss_dt: float, optional
    :param ss_max_steps: The maximum number of relaxation steps, defaults to 20000
    :type ss_max_steps: int, optional
    :param ss_check_stride: Relaxation steps between convergence checks, defaults to 50
    :type ss_check_stride: int, optional
    :param ss_tol: The stationary-state convergence tolerance on the monitored observables, defaults to 1e-8
    :type ss_tol: float, optional
    :param adaptive: Whether to use the subspace expansion integrator, defaults to True
    :type adaptive: bool, optional
    :param spawning_threshold: The subspace expansion spawning threshold, defaults to 1e-6
    :type spawning_threshold: float, optional
    :param unoccupied_threshold: The subspace expansion unoccupied threshold, defaults to 1e-4
    :type unoccupied_threshold: float, optional
    :param nunoccupied: The minimum number of unoccupied functions retained, defaults to 0
    :type nunoccupied: int, optional
    :param ofname: The name of the output file, defaults to "sisyphus_corr.h5"
    :type ofname: str, optional
    :param verbose: Whether to print progress, defaults to True
    :type verbose: bool, optional
    :return: The times and the correlation function evaluated at them
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    if method == "unitary":
        raise ValueError("The thermal correlation function requires a Liouville method ('heom' or 'pseudomode'); the unitary method propagates pure states and has no stationary density matrix to correlate against.")
    if ss_dt is None:
        ss_dt = 5 * dt

    result, ops = sisyphus_build(Nimp, Nb, Gamma, W, Crf, Vrf, Ct, Vt, Cj, Vj, chi, resonator_dim, dt, chi0=chi0, beta=beta, nstep=nstep, degree=degree, method=method, Nk=Nk, max_children=max_children)

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    sisyphus_initial_state(result, A, resonator_dim, method)

    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    ref = result.trace_state

    op_q = compile_operator(ops["q"](), result, A=A)
    op_n = compile_operator(ops["n"](), result, A=A)
    op_nres = compile_operator(ops["nres"](), result, A=A)

    # stage 1: relax onto the stationary state - the generator eigenvector with the
    # largest (zero) real eigenvalue
    monitored = {"N": op_n, "q": op_q, "n_res": op_nres}
    if verbose:
        print("relaxing onto the stationary state:", flush=True)
    steps, lam = find_steady_state(A, h, ref, ss_dt, ss_max_steps, ss_check_stride, ss_tol, monitored, adaptive=adaptive, spawning_threshold=spawning_threshold, unoccupied_threshold=unoccupied_threshold, nunoccupied=nunoccupied, verbose=verbose)
    if verbose:
        print(f"steady state after {steps} steps; Rayleigh quotient lambda = {lam:.3e} (Re should be ~0)", flush=True)

    mel = pyttn.matrix_element(A)
    Z = mel(ref, A)  # Tr[rho_ss]; the correlation function is normalised by it below
    q_ss = np.conj(mel(op_q, A, ref)) / Z

    # stage 2: apply the position operator to the stationary density
    B = op_q @ A

    # stage 3: evolve q rho_ss under the generator, reading the correlation function
    # off against the trace state
    if adaptive:
        krylov_initialise(B, h, dt, order=2)
        sweep = pyttn.tdvp(B, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=10)
        sweep.spawning_threshold, sweep.unoccupied_threshold, sweep.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    else:
        sweep = pyttn.tdvp(B, h, krylov_dim=12)
    sweep.dt, sweep.coefficient = dt, -1.0j

    melB = pyttn.matrix_element(B)
    ts = np.zeros(nstep + 1)
    Cqq = np.zeros(nstep + 1, dtype=np.complex128)
    Cqq[0] = np.conj(melB(op_q, B, ref)) / Z
    if verbose:
        print(f"C_qq(0) = {Cqq[0]:.6f} (thermal <q^2>), <q>_ss = {np.real(q_ss):+.6f}", flush=True)
    for i in range(nstep):
        if adaptive and i == 0:
            run_initial_step(B, h, sweep, dt)
        else:
            sweep.step(B, h)
        ts[i + 1] = (i + 1) * dt
        Cqq[i + 1] = np.conj(melB(op_q, B, ref)) / Z

    if ofname is not None:
        import h5py

        with h5py.File(ofname, "w") as f:
            f["t"] = ts
            f["Cqq"] = Cqq
            f["q_ss"] = np.complex128(q_ss)
            f["trace_ss"] = np.complex128(Z)
            f["rayleigh_quotient"] = np.complex128(lam)
    return ts, Cqq


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Thermal resonator position autocorrelation function of the Sisyphus model with the fermionic HEOM method")
    parser.add_argument("--method", type=str, default="heom", choices=["heom", "pseudomode"])
    parser.add_argument("--max_children", type=int, default=2, help="cap on the number of children of any node of the system topology")
    parser.add_argument("--Nk", type=int, default=6, help="exponentials per bath channel")
    parser.add_argument("--Nimp", type=int, default=4)
    parser.add_argument("--Gamma", type=float, default=1)
    parser.add_argument("--W", type=float, default=5)
    parser.add_argument("--Crf", type=float, default=0.1)
    parser.add_argument("--Vrf", type=float, default=1)
    parser.add_argument("--Cj", type=float, default=1)
    parser.add_argument("--Vj", type=float, default=0.5)
    parser.add_argument("--Ct", type=float, default=0.1)
    parser.add_argument("--Vt", type=float, default=0.0)
    parser.add_argument("--Nhilb", type=int, default=8, help="resonator Hilbert dimension (the Liouville site carries its square)")
    parser.add_argument("--beta", type=float, default=100.0)
    parser.add_argument("--chi", type=int, default=64)
    parser.add_argument("--chi0", type=int, default=8)
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tmax", type=float, default=10.0)
    parser.add_argument("--ss_tol", type=float, default=1e-8)
    parser.add_argument("--ss_tmax", type=float, default=200.0, help="relaxation window")
    parser.add_argument("--fname", type=str, default="sisyphus_corr.h5")

    args = parser.parse_args()
    nstep = int(round(args.tmax / args.dt))
    ss_dt = 5 * args.dt
    ss_max_steps = int(round(args.ss_tmax / ss_dt))

    ts, Cqq = resonator_correlation_function(args.Nimp, 0, args.Gamma, args.W, args.Crf, args.Vrf, args.Ct, args.Vt, args.Cj, args.Vj, args.chi, args.Nhilb, args.dt, chi0=args.chi0, beta=args.beta, nstep=nstep, degree=args.degree, Nk=args.Nk, max_children=args.max_children, method=args.method, ss_dt=ss_dt, ss_max_steps=ss_max_steps, ss_tol=args.ss_tol, ofname=args.fname)
    print(f"C_qq(0) = {Cqq[0]:.6f}, C_qq(tmax) = {Cqq[-1]:.6f}")
