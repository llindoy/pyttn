# This files is part of the pyTTN package.
#(C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

"""Dynamics of the spin-boson model built with the labelled OQS interface, for every supported method (unitary, tedopa, heom, pseudomode, tempo), single-set, multiset or as a TEMPO propagator, through one model and one MethodBuilder/Simulation.from_build code path."""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from numba import jit
from scipy.integrate import quad

import pyttn
from pyttn import oqs, utils
from pyttn.simulation import InitialState, Observable, Simulation
from pyttn.ttns.sop import SystemInfo


@pyttn.operator
def Sx():
    return pyttn.op("sx", "spin")


@pyttn.operator
def Sy():
    return pyttn.op("sy", "spin")


@pyttn.operator
def Sz():
    return pyttn.op("sz", "spin")


# generate observables by name from this one table, so a driver can never record one spin operator under another's label
_SPIN_OBSERVABLES = {"Sx": Sx, "Sy": Sy, "Sz": Sz}


def sbm_dynamics(alpha, wc, s, eps, delta, chi, dt, method="unitary", Nb=64, Nw=10.0, lhd=32, geom="star", nbose=30,
                  L=30, K=6, Lmin=6, beta=None, nstep=1, ofname=None, degree=None, adaptive=True,
                  spawning_threshold=1e-6, unoccupied_threshold=1e-5, nunoccupied=1, multiset=False,
                  nmemory=64, tempo_tol=1e-10, tempo_order=2, propagator="auto"):
    """Run spin-boson dynamics for one of unitary/tedopa/heom/pseudomode/tempo, recording Sx, Sy, Sz (and Tr[rho] where relevant) to an HDF5 file.

    :param alpha: Kondo parameter of the bath spectral density
    :type alpha: float
    :param wc: Bath cutoff frequency
    :type wc: float
    :param s: Bath spectral density exponent
    :type s: float
    :param eps: System bias
    :type eps: float
    :param delta: System tunnelling splitting
    :type delta: float
    :param chi: Maximum bond dimension (unitary/tedopa/heom/pseudomode; ignored by tempo)
    :type chi: int
    :param dt: Integration timestep
    :type dt: float
    :param method: One of "unitary", "tedopa", "heom", "pseudomode", "tempo"
    :type method: str, optional
    :param Nb: Number of chain bath modes (unitary/tedopa)
    :type Nb: int, optional
    :param Nw: Frequency cutoff, as a multiple of wc (unitary/tedopa)
    :type Nw: float, optional
    :param lhd: Local Hilbert space dimension cap of a bath mode
    :type lhd: int, optional
    :param geom: Bath topology ("star" or "chain", unitary/tedopa)
    :type geom: str, optional
    :param nbose: Maximum boson occupation per chain mode (unitary/tedopa)
    :type nbose: int, optional
    :param L: Maximum boson occupation per pseudomode (heom/pseudomode)
    :type L: int, optional
    :param K: Number of exponential terms fitted to the bath correlation function (heom/pseudomode/tempo)
    :type K: int, optional
    :param Lmin: Minimum boson occupation per pseudomode (heom/pseudomode)
    :type Lmin: int, optional
    :param beta: Inverse temperature, zero temperature if None
    :type beta: float, optional
    :param nstep: Number of timesteps to run
    :type nstep: int, optional
    :param ofname: Output HDF5 file, named from the method and multiset flag if None
    :type ofname: str, optional
    :param degree: Trotter/tree-contraction order of the bath decomposition, method default if None
    :type degree: int, optional
    :param adaptive: Whether to grow the bond dimension by subspace expansion (single-set only)
    :type adaptive: bool, optional
    :param spawning_threshold: Subspace-expansion spawning threshold
    :type spawning_threshold: float, optional
    :param unoccupied_threshold: Subspace-expansion occupancy threshold
    :type unoccupied_threshold: float, optional
    :param nunoccupied: Minimum unoccupied basis vectors per subspace-expansion step
    :type nunoccupied: int, optional
    :param multiset: Promote "spin" to the set index and build an ms_ttn (unitary/heom/pseudomode only)
    :type multiset: bool, optional
    :param nmemory: TEMPO memory length, in steps
    :type nmemory: int, optional
    :param tempo_tol: TEMPO singular value truncation tolerance
    :type tempo_tol: float, optional
    :param tempo_order: TEMPO Trotter order
    :type tempo_order: int, optional
    :param propagator: TEMPO system propagation route ("auto", "dense" or "trotter")
    :type propagator: str, optional
    """
    if method == "tempo" and multiset:
        raise ValueError("TEMPO has no multiset form; drop --use_multiset for --method tempo.")

    @jit(nopython=True)
    def J(w):
        return np.abs(2 * np.pi * alpha * wc * np.power(w / wc, s) * np.exp(-np.abs(w / wc))) * np.where(w > 0, 1.0, -1.0)

    @pyttn.operator
    def H(_eps, _delta):
        return _eps / 2 * pyttn.op("sz", "spin") + _delta / 2 * pyttn.op("sx", "spin")

    sysinfo = SystemInfo()
    sysinfo["spin"] = pyttn.tls_mode()
    bath = oqs.BosonicBath(J, beta=beta)

    if method in ("unitary", "tedopa"):
        # renormalise delta for the polaron shift of the modes discarded above the chain cutoff
        renorm = quad(lambda x: bath.Sw(x) / (x * x), Nw * wc, 100 * Nw * wc)[0]
        delta = delta * np.exp(-1 / np.pi * renorm)

    model = oqs.OQSModel(system_info=sysinfo, system_generator=H(eps, delta))
    model.add_bath(bath, Sz() / 2.0, tag="phonon")

    # the bath numerics live on the method object, so the model above is shared by every method
    discrete = oqs.DiscreteOptions(oqs.OrthopolDiscretisation(Nb, bath.find_wmin(Nw * wc), Nw * wc), utils.EnergyTruncation(10 * wc, Lmax=nbose, Lmin=4), geom=geom, degree=degree or 1, lhd=lhd)
    expfit = oqs.ExpFitOptions(oqs.ESPRITDecomposition(K=K, tmax=nstep * dt, Nt=nstep), utils.EnergyTruncation(10 * wc, Lmax=L, Lmin=Lmin), degree=degree or 2, lhd=lhd)
    methods = {"unitary": oqs.Unitary(discrete), "tedopa": oqs.TEDOPA(discrete), "heom": oqs.HEOM(expfit), "pseudomode": oqs.Pseudomode(expfit),
               "tempo": oqs.TEMPO(oqs.InfluenceOptions(expfit.decomposition), dt=dt, nmemory=nmemory, tol=tempo_tol, order=tempo_order, propagator=propagator)}

    initial_state = InitialState.product({"spin": 0})
    observables = [Observable(label, op=op()) for label, op in _SPIN_OBSERVABLES.items()]
    ofname = ofname if ofname is not None else f"sbm_{method}{'_multiset' if multiset else ''}.h5"

    # multiset has no adaptive subspace expansion yet, so it always builds at a single fixed chi
    chi0 = chi if not adaptive or multiset else min(4 if method in ("unitary", "tedopa") else 16, chi)
    build = oqs.MethodBuilder(model, methods[method]).build(chi=None if method == "tempo" else (chi0, chi), multiset=multiset, initial_state=initial_state)

    # TEMPO truncates by tol, so only the tree methods take TDVP options
    kwargs = {}
    if method != "tempo":
        kwargs = {"expansion": "onesite", "integrator_kwargs": {"krylov_dim": 16 if method in ("unitary", "tedopa") else 12}}
        if adaptive and not multiset:
            kwargs["expansion"] = "subspace"
            kwargs["integrator_kwargs"].update(subspace_neigs=2, spawning_threshold=spawning_threshold, unoccupied_threshold=unoccupied_threshold, minimum_unoccupied=nunoccupied)
        if build.trace_state is not None:
            observables = observables + [Observable("norm")]  # Tr[rho](t), only meaningful in Liouville space

    sim = Simulation.from_build(build, dt=dt, nstep=nstep, observables=observables, output_file=ofname, output_stride=10, **kwargs)

    print(build.topology.tree)
    print(build.capacity.tree)
    sim.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dynamics of the spin boson model, for any of the unitary/tedopa/heom/pseudomode/tempo methods")

    parser.add_argument("alpha", type=float)
    parser.add_argument("--method", type=str, default="unitary", choices=["unitary", "tedopa", "heom", "pseudomode", "tempo"])
    parser.add_argument("--use_multiset", action="store_true", help="Promote 'spin' to the set index and build a multiset (ms_ttn) model instead of single-set - fixed bond dimension only, no --subspace expansion support, and no tempo form.")
    parser.add_argument("--wc", type=float, default=5)
    parser.add_argument("--s", type=float, default=1)
    parser.add_argument("--delta", type=float, default=1)
    parser.add_argument("--eps", type=float, default=0)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--chi", type=int, default=32)
    parser.add_argument("--lhd", type=int, default=32)

    parser.add_argument("--degree", type=int, default=None)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tmax", type=float, default=40)
    parser.add_argument("--fname", type=str, default=None)
    parser.add_argument("--subspace", action=argparse.BooleanOptionalAction, default=True, help="Grow the bond dimension by subspace expansion (single-set only); use --no-subspace to run at a fixed chi.")
    parser.add_argument("--nunoccupied", type=int, default=1)
    parser.add_argument("--spawning_threshold", type=float, default=1e-6)
    parser.add_argument("--unoccupied_threshold", type=float, default=1e-5)

    # unitary/tedopa (chain-mode discretisation) parameters
    parser.add_argument("--Nb", type=int, default=64)
    parser.add_argument("--Nw", type=float, default=10.0)
    parser.add_argument("--geom", type=str, default="star")
    parser.add_argument("--nbose", type=int, default=30)

    # heom/pseudomode/tempo (pole/exponential-fit decomposition) parameters
    parser.add_argument("--L", type=int, default=30)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--Lmin", type=int, default=6)

    # tempo-only parameters
    parser.add_argument("--nmemory", type=int, default=None, help="TEMPO memory length in steps (default: from --memory_time, or 64)")
    parser.add_argument("--memory_time", type=float, default=None, help="TEMPO memory length in time units, converted to steps via --dt; overridden by --nmemory")
    parser.add_argument("--tempo_tol", type=float, default=1e-10)
    parser.add_argument("--tempo_order", type=int, default=2)
    parser.add_argument("--propagator", type=str, default="auto", choices=["auto", "dense", "trotter"])

    args = parser.parse_args()
    nstep = int(args.tmax / args.dt)
    if args.nmemory is not None:
        nmemory = args.nmemory
    elif args.memory_time is not None:
        nmemory = int(round(args.memory_time / args.dt))
    else:
        nmemory = 64

    sbm_dynamics(args.alpha, args.wc, args.s, args.eps, args.delta, args.chi, args.dt, method=args.method, Nb=args.Nb,
                Nw=args.Nw, geom=args.geom, nbose=args.nbose, L=args.L, K=args.K, Lmin=args.Lmin, beta=args.beta,
                nstep=nstep, ofname=args.fname, degree=args.degree, adaptive=args.subspace, nunoccupied=args.nunoccupied,
                spawning_threshold=args.spawning_threshold, unoccupied_threshold=args.unoccupied_threshold, lhd=args.lhd,
                multiset=args.use_multiset, nmemory=nmemory, tempo_tol=args.tempo_tol, tempo_order=args.tempo_order,
                propagator=args.propagator)
