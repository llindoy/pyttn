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
from numba import jit

import pyttn
from pyttn import oqs
from pyttn.simulation import Observable, TDVPSimulation, compile_operator
from pyttn.ttns.sop import SystemInfo


def dqd_liouville_dynamics(Nk, Gamma, W, eps1, eps2, U, chi, dt, method="heom", chi0=16, beta=None, nstep=1, ofname="dqd_liouville.h5", degree=1, adaptive=True, spawning_threshold=1e-6, unoccupied_threshold=1e-4, nunoccupied=0):
    """Dynamics of the capacitively coupled double quantum dot with the fermionic HEOM or pseudomode method, built with the labelled OQS interface.  Each of the four spin channels' leads is declared once as a single fermionic bath; :class:`~pyttn.oqs.MethodBuilder` fits both the filled and empty channel correlation functions with sums of exponentials, vectorises the joint dot+auxiliary Fock space in the superfermion convention, and builds the trace state used for :math:`\\mathrm{Tr}[\\rho]` evaluation.  Filled-channel pseudomodes start occupied, which in the superfermion convention is the phased product state supplied by ``initial_product_state`` - HEOM auxiliary modes always start in their vacuum."""

    @jit(nopython=True)
    def V(w):
        return np.where(np.abs(w / W) < 1, Gamma * np.sqrt(W**2 - w**2) / (W), 0)

    # define the system operators
    @pyttn.operator
    def H():
        return (
            eps1 * pyttn.fop("n", "c_d1") + eps1 * pyttn.fop("n", "c_u1")
            + eps2 * pyttn.fop("n", "c_d2") + eps2 * pyttn.fop("n", "c_u2")
            + U * (pyttn.fop("n", "c_d1") + pyttn.fop("n", "c_u1")) * (pyttn.fop("n", "c_d2") + pyttn.fop("n", "c_u2"))
        )

    @pyttn.operator
    def cdag(site):
        return pyttn.fop("cdag", "c_" + site)

    @pyttn.operator
    def c(site):
        return pyttn.fop("c", "c_" + site)

    @pyttn.operator
    def n(site):
        return pyttn.fop("n", "c_" + site)

    sysinfo = SystemInfo({"c_d1": pyttn.fermion_mode(), "c_u1": pyttn.fermion_mode(), "c_d2": pyttn.fermion_mode(), "c_u2": pyttn.fermion_mode()})
    model = oqs.OQSModel(system_info=sysinfo, system_generator=H())

    # set up fermionic bath object and the exponential fit of its correlation functions
    bath = oqs.FermionicBath(V, beta=beta)
    decomp = oqs.ESPRITDecomposition(K=Nk, tmax=nstep * dt, Nt=nstep)
    lead_params = {"decomposition": decomp, "Ef": 0.0, "attachment": "branch", "degree": degree, "chi0": chi0, "chi": chi}

    # set up the coupling operators and add them to the bath
    labels = ["d1", "u1", "d2", "u2"]
    for label in labels:
        model.add_bath(bath, oqs.BathCoupling(cdag(label), c(label)), tag="lead_" + label, params=lead_params)

    result = oqs.MethodBuilder(model, method).build(min_chi=chi0, max_chi=chi, jordan_wigner_ordering="tree")
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)

    # initial state: dots empty, filled-channel bath modes occupied (with their
    # superfermion phases), empty-channel and hierarchy modes in their vacuum
    product = []
    bath_vecs = {f"lead_{label}": iter(result.baths[f"lead_{label}"].initial_product_state(method=method)) for label in labels}
    system_labels = {f"c_{label}" for label in labels}
    for leaf in result.topology.leaf_order():
        if leaf in system_labels:
            product.append(np.array([1, 0, 0, 0], dtype=np.complex128))
        else:
            tag = next(t for t in bath_vecs if leaf.startswith(t))
            product.append(next(bath_vecs[tag]))
    A.set_product(product)

    h = pyttn.sop_operator(result.generator, A, result.system_modes)

    observables = [Observable(name, op=compile_operator(op, result, A=A)) for name, op in (("n_d1", n("d1")), ("n_u1", n("u1")), ("n_u1 n_d1", n("u1") * n("d1")), ("n_d2", n("d2")), ("n_u2", n("u2")), ("n_u2 n_d2", n("u2") * n("d2")))]
    observables += [Observable("norm")]  # "norm" = Tr[rho](t)

    expansion, integrator_kwargs = ("subspace", {"krylov_dim": 12, "subspace_neigs": 2, "subspace_krylov_dim": 10}) if adaptive else ("onesite", {"krylov_dim": 12})
    sim = TDVPSimulation(A, h, dt=dt, nstep=nstep, coefficient=-1.0j, observables=observables, reference_states=result.trace_state, system_modes=result.system_modes, site_map=result.site_map, expansion=expansion, integrator_kwargs=integrator_kwargs, output_file=ofname, output_stride=10)
    if adaptive:
        sim.integrator.spawning_threshold, sim.integrator.unoccupied_threshold, sim.integrator.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    sim.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dynamics of the capacitively coupled double quantum dot with the fermionic HEOM or pseudomode method")
    parser.add_argument("--method", type=str, default="heom", choices=["heom", "pseudomode"])
    parser.add_argument("--Nk", type=int, default=5, help="number of exponentials per bath channel")
    parser.add_argument("--Gamma", type=float, default=1)
    parser.add_argument("--W", type=float, default=10)
    parser.add_argument("--eps1", type=float, default=-1.25 * np.pi)
    parser.add_argument("--eps2", type=float, default=-1.25 * np.pi)
    parser.add_argument("--U", type=float, default=2.5 * np.pi)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--chi", type=int, default=64)
    parser.add_argument("--chi0", type=int, default=16)
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tmax", type=float, default=5)
    parser.add_argument("--fname", type=str, default="dqd_liouville.h5")
    parser.add_argument("--subspace", type=bool, default=True)
    parser.add_argument("--nunoccupied", type=int, default=0)
    parser.add_argument("--spawning_threshold", type=float, default=1e-6)
    parser.add_argument("--unoccupied_threshold", type=float, default=1e-4)

    args = parser.parse_args()
    nstep = int(args.tmax / args.dt) + 1

    dqd_liouville_dynamics(args.Nk, args.Gamma, args.W, args.eps1, args.eps2, args.U, args.chi, args.dt, method=args.method, chi0=args.chi0, beta=args.beta, nstep=nstep, ofname=args.fname, degree=args.degree, adaptive=args.subspace, spawning_threshold=args.spawning_threshold, unoccupied_threshold=args.unoccupied_threshold, nunoccupied=args.nunoccupied)
