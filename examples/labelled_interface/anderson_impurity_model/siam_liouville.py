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


def siam_liouville_dynamics(Nk, Gamma, W, epsd, U, chi, dt, method="heom", chi0=16, beta=None, nstep=1, ofname="siam_liouville.h5", degree=1, adaptive=True, spawning_threshold=1e-6, unoccupied_threshold=1e-4, nunoccupied=0):
    """Dynamics of the single impurity Anderson model with the fermionic HEOM or pseudomode method, built with the labelled OQS interface.  Each spin channel's lead is declared once as a single fermionic bath; :class:`~pyttn.oqs.MethodBuilder` fits both the filled and empty channel correlation functions with sums of exponentials, vectorises the joint impurity+auxiliary Fock space in the superfermion convention, and builds the trace state used for :math:`\\mathrm{Tr}[\\rho]` evaluation.  Filled-channel pseudomodes start occupied, which in the superfermion convention is the phased product state supplied by ``initial_product_state`` - HEOM auxiliary modes always start in their vacuum."""

    @jit(nopython=True)
    def V(w):
        return np.where(np.abs(w / W) < 1, Gamma * np.sqrt(W**2 - w**2) / (W), 0)

    # define the system operators
    @pyttn.operator
    def H():
        return epsd * pyttn.fop("n", "c_d") + epsd * pyttn.fop("n", "c_u") + U * pyttn.fop("n", "c_d") * pyttn.fop("n", "c_u")

    @pyttn.operator
    def cdag(site):
        return pyttn.fop("cdag", "c_" + site)

    @pyttn.operator
    def c(site):
        return pyttn.fop("c", "c_" + site)

    @pyttn.operator
    def n(site):
        return pyttn.fop("n", "c_" + site)

    @pyttn.operator
    def docc():
        return pyttn.fop("n", "c_d") * pyttn.fop("n", "c_u")

    sysinfo = SystemInfo({"c_d": pyttn.fermion_mode(), "c_u": pyttn.fermion_mode()})
    model = oqs.OQSModel(system_info=sysinfo, system_generator=H())

    # set up fermionic bath object and the exponential fit of its correlation functions
    bath = oqs.FermionicBath(V, beta=beta)
    decomp = oqs.ESPRITDecomposition(K=Nk, tmax=nstep * dt, Nt=nstep)
    lead_params = {"decomposition": decomp, "Ef": 0.0, "attachment": "branch", "degree": degree, "chi0": chi0, "chi": chi}

    # set up the coupling operators and add them to the bath
    model.add_bath(bath, oqs.BathCoupling(cdag("d"), c("d")), tag="lead_d", params=lead_params)
    model.add_bath(bath, oqs.BathCoupling(cdag("u"), c("u")), tag="lead_u", params=lead_params)

    result = oqs.MethodBuilder(model, method).build(min_chi=chi0, max_chi=chi, jordan_wigner_ordering="tree")
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    print(result.topology.tree)
    # initial state: impurity empty, filled-channel bath modes occupied (with their
    # superfermion phases), empty-channel and hierarchy modes in their vacuum
    product = []
    bath_vecs = {tag: iter(result.baths[tag].initial_product_state(method=method)) for tag in ("lead_d", "lead_u")}
    for label in result.topology.leaf_order():
        if label in ("c_d", "c_u"):
            product.append(np.array([1, 0, 0, 0], dtype=np.complex128))
        else:
            tag = "lead_d" if label.startswith("lead_d") else "lead_u"
            product.append(next(bath_vecs[tag]))
    A.set_product(product)

    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    print(result.generator)
    observables = [Observable(label, op=compile_operator(op, result, A=A)) for label, op in (("n_d", n("d")), ("n_u", n("u")), ("docc", docc()))]
    observables += [Observable("norm")]  # "norm" = Tr[rho](t)

    expansion, integrator_kwargs = ("subspace", {"krylov_dim": 12, "subspace_neigs": 2, "subspace_krylov_dim": 10}) if adaptive else ("onesite", {"krylov_dim": 12})
    sim = TDVPSimulation(A, h, dt=dt, nstep=nstep, coefficient=-1.0j, observables=observables, reference_states=result.trace_state, system_modes=result.system_modes, site_map=result.site_map, expansion=expansion, integrator_kwargs=integrator_kwargs, output_file=ofname, output_stride=10)
    if adaptive:
        sim.integrator.spawning_threshold, sim.integrator.unoccupied_threshold, sim.integrator.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    sim.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dynamics of the single impurity Anderson model with the fermionic HEOM or pseudomode method")
    parser.add_argument("--method", type=str, default="heom", choices=["heom", "pseudomode"])
    parser.add_argument("--Nk", type=int, default=4, help="number of exponentials per bath channel")
    parser.add_argument("--Gamma", type=float, default=1)
    parser.add_argument("--W", type=float, default=10)
    parser.add_argument("--epsd", type=float, default=-1.25 * np.pi)
    parser.add_argument("--U", type=float, default=2.5 * np.pi)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--chi", type=int, default=32)
    parser.add_argument("--chi0", type=int, default=8)
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tmax", type=float, default=10.0)
    parser.add_argument("--fname", type=str, default=None)
    parser.add_argument("--subspace", type=bool, default=True)
    parser.add_argument("--spawning_threshold", type=float, default=1e-6)
    parser.add_argument("--unoccupied_threshold", type=float, default=1e-4)
    parser.add_argument("--nunoccupied", type=int, default=0)

    args = parser.parse_args()
    nstep = int(args.tmax / args.dt)
    ofname = args.fname if args.fname is not None else f"siam_{args.method}.h5"

    siam_liouville_dynamics(args.Nk, args.Gamma, args.W, args.epsd, args.U, args.chi, args.dt, method=args.method, chi0=args.chi0, beta=args.beta, nstep=nstep, ofname=ofname, degree=args.degree, adaptive=args.subspace, spawning_threshold=args.spawning_threshold, unoccupied_threshold=args.unoccupied_threshold, nunoccupied=args.nunoccupied)
