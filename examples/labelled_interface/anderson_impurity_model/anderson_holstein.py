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

import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from numba import jit

import pyttn
from pyttn import oqs
from pyttn.simulation import Observable, TDVPSimulation, compile_operator
from pyttn.ttns.sop import SystemInfo


def sisyphus_build(Nimp, Nb, Gamma, W, Crf, Vrf, Ct, Vt, Cj, Vj, chi, resonator_dim, dt, chi0=8, beta=None, nstep=1, geom="star", degree=1, method="unitary", Nk=6, max_children=2):
    """Declare the Sisyphus model and build it with the requested method, returning the :class:`~pyttn.oqs.method_builder.BuildResult` together with the system operator factories ``{"n", "q", "p", "nres", "cdag", "c"}`` used to construct observables.  See :func:`sisyphus_dynamics` for the model and method descriptions."""
    Ctot = Cj+Ct+Crf
    Ec = 1.0/(2*Ctot)
    @jit(nopython=True)
    def V(w):
        return np.where(np.abs(w / W) < 1, 2*Gamma / (Nimp*W), 0)


    #define the system operators
    @pyttn.operator
    def H():
        nimp = pyttn.fop("n", f"c_{0}")
        for i in range(1, Nimp):
            nimp += pyttn.fop("n", f"c_{i}")
        # nimp*nimp expanded without same-site products (n_i^2 = n_i for fermions):
        # same-site operator products in SOP terms are not supported
        nimp2 = pyttn.fop("n", f"c_{0}")
        for i in range(1, Nimp):
            nimp2 += pyttn.fop("n", f"c_{i}")
        for i in range(Nimp):
            for j in range(Nimp):
                if i != j:
                    nimp2 += pyttn.fop("n", f"c_{i}") * pyttn.fop("n", f"c_{j}")
        pres = pyttn.op("p", "resonator")
        return Ec*(nimp2 - 2*Crf*Vrf*nimp*pres - 2*(Ct*Vt + Cj*Vj)*nimp + Crf*Vrf*Crf*Vrf*pres*pres +2*Crf*Vrf*(Ct*Vt + Cj*Vj)*pres) + pyttn.op("n", "resonator")
    
    @pyttn.operator
    def cdag():
        cd = pyttn.fop("cdag", f"c_{0}")
        for i in range(1, Nimp):
            cd += pyttn.fop("cdag", f"c_{i}")
        return cd

    @pyttn.operator
    def c():
        cv = pyttn.fop("c", f"c_{0}")
        for i in range(1, Nimp):
            cv += pyttn.fop("c", f"c_{i}")
        return cv    
    
    @pyttn.operator
    def n():
        nimp = pyttn.fop("n", f"c_{0}")
        for i in range(1, Nimp):
            nimp += pyttn.fop("n", f"c_{i}")
        return nimp
    
    @pyttn.operator
    def q():
        return pyttn.op("q", "resonator")
    @pyttn.operator
    def p():
        return pyttn.op("p", "resonator")
    @pyttn.operator
    def nres():
        return pyttn.op("n", "resonator")
    
    sysdict = {}
    for i in range(Nimp):
        sysdict[f"c_{i}"] = pyttn.fermion_mode()
    sysdict["resonator"] = pyttn.boson_mode(resonator_dim)
    sysinfo = SystemInfo(sysdict)
    model = oqs.OQSModel(system_info=sysinfo, system_generator=H())
    # set up fermionic bath object
    bath = oqs.FermionicBath(V, beta=beta, wtol=1e-6)

    if method == "unitary":
        # decomposition objects for the filled and empty contributions to the bath respectively
        decomp_filled = oqs.OrthopolDiscretisation(Nb, *bath.estimate_bounds(wmax=W, sigma="+"))
        decomp_empty = oqs.OrthopolDiscretisation(Nb, *bath.estimate_bounds(wmax=W, sigma="-"))
        lead_params = {"decomposition": (decomp_filled, decomp_empty), "channels": "filled_empty", "Ef": 0.0, "attachment": "branch", "degree": degree, "chi0": chi0, "chi": chi, "geom": geom}
    else:
        # exponential fit of the filled and empty channel correlation functions; the
        # Liouville builder splits the channels internally
        decomp = oqs.ESPRITDecomposition(K=Nk, tmax=nstep * dt, Nt=nstep)
        lead_params = {"decomposition": decomp, "Ef": 0.0, "attachment": "branch", "degree": degree, "chi0": chi0, "chi": chi}

    # One independent lead per island orbital, each coupling only to its own orbital.  The
    # hybridisation density V is unchanged, so each orbital keeps the coupling strength it
    # had through the collective operator and the total hybridisation budget is the same -
    # what changes is that the leads no longer share a bath, so the orbitals are no longer
    # coupled to one another through it.  Note the mode count: this is Nimp independent
    # baths, so the unitary path carries Nimp * 2 * Nb discretised lead orbitals in total.
    for i in range(Nimp):
        @pyttn.operator
        def cdag_i(i=i):
            return pyttn.fop("cdag", f"c_{i}")

        @pyttn.operator
        def c_i(i=i):
            return pyttn.fop("c", f"c_{i}")

        model.add_bath(bath, oqs.BathCoupling(cdag_i(), c_i()), tag=f"env_{i}", params=lead_params)

    # The proposed system topology is a spanning tree of the interaction graph, and the
    # island's graph is *complete* - the charging term couples every pair of orbitals, and
    # the resonator sees all of them - so it spans to a star: every orbital, and hence every
    # bath hanging off it, becomes a direct child of the root.  Correlations between any two
    # orbitals then have to squeeze through the single root tensor, which is why that
    # topology converges so poorly in the bond dimension.  max_children caps the degree by
    # inserting logical nodes, which groups the orbitals hierarchically (by interaction
    # weight) and leaves only O(log Nimp) bonds between the most distant pair.
    #
    # Each orbital now also sits with its own bath beneath the node it was grouped onto, so
    # deriving the Jordan-Wigner ordering from that tree keeps every orbital adjacent to its
    # own lead and the hybridisation terms carry short strings; it also avoids naming the
    # Liouville auxiliary modes, which the builder generates and which are not known here.
    result = oqs.MethodBuilder(model, method).build(min_chi=chi0, max_chi=chi, max_children=max_children, jordan_wigner_ordering="tree")
    return result, {"n": n, "q": q, "p": p, "nres": nres, "cdag": cdag, "c": c}


def sisyphus_initial_state(result, A, resonator_dim, method):
    """Set the initial state of the tree: empty island orbitals, each lead in its zero temperature Fermi sea, and the resonator in its first excited state.

    The same code covers every method, because each bath hands back one vector per leaf it
    owns in whichever representation ``method`` propagates - length-2 basis states for the
    unitary path, and length-4 vectorised density matrices for the Liouville methods (where
    the fermionic modes use the superfermion convention and the resonator is the plain
    flattening ``vec(|1><1|)``)."""
    if method == "unitary":
        impurity = np.array([1, 0], dtype=np.complex128)
        res_vec = np.zeros(resonator_dim, dtype=np.complex128)
        res_vec[1] = 1.0
    else:
        impurity = np.array([1, 0, 0, 0], dtype=np.complex128)
        res_vec = np.zeros(resonator_dim * resonator_dim, dtype=np.complex128)
        res_vec[1 * resonator_dim + 1] = 1.0

    # one iterator per bath: leaf "env_3_17" belongs to bath "env_3"
    bath_vecs = {tag: iter(b.initial_product_state(method=method)) for tag, b in result.baths.items()}
    product = []
    for label in result.topology.leaf_order():
        if label == "resonator":
            product.append(res_vec.copy())
        elif label.startswith("c_"):
            product.append(impurity.copy())
        else:
            product.append(next(bath_vecs[label.rsplit("_", 1)[0]]))
    A.set_product(product)


def sisyphus_dynamics(Nimp, Nb, Gamma, W, Crf, Vrf, Ct, Vt, Cj, Vj, chi, resonator_dim, dt, chi0=8, beta=None, nstep=1, geom="star", ofname="sisyphus.h5", degree=1, adaptive=True, spawning_threshold=1e-5, unoccupied_threshold=1e-4, nunoccupied=0, init_state="up", method="unitary", Nk=6, max_children=2):
    """Dynamics of the Sisyphus model - Nimp spinless impurity orbitals, each tunnel-coupled to its own continuous lead and all capacitively coupled, through the total impurity charge, to a bosonic resonator - built with the labelled OQS interface.

    Every orbital carries an independent bath rather than sharing one collective lead, so ``Nb`` (or ``Nk``) counts modes *per orbital*: the unitary path carries ``Nimp * 2 * Nb`` discretised lead orbitals in total.

    With ``method="unitary"`` each lead is declared as a fermionic bath split internally into occupied/empty orbitals (``channels="filled_empty"``) and attached to the tree as two discretised branches under one node, propagating the joint wavefunction from a Fermi-sea initial state.  With ``method="heom"`` or ``method="pseudomode"`` the lead correlation functions are instead fitted with ``Nk`` exponentials per channel and the dynamics are run in Liouville space: :class:`~pyttn.oqs.MethodBuilder` vectorises the joint impurity+resonator+auxiliary space (fermionic modes in the superfermion convention, the resonator by plain flattening) and builds the trace state used to evaluate observables.

    The island's interaction graph is complete, so the proposed topology would be a star with every orbital (and its bath) a direct child of the root; ``max_children`` caps the node degree instead, which groups the orbitals hierarchically and is what makes the bond dimension converge.  The Jordan-Wigner ordering is derived from the resulting tree, keeping each orbital adjacent to its own lead.

    Note that the Liouville methods carry the resonator as a ``resonator_dim**2`` dimensional site, so a smaller ``resonator_dim`` than the unitary path is usually appropriate."""
    result, ops = sisyphus_build(Nimp, Nb, Gamma, W, Crf, Vrf, Ct, Vt, Cj, Vj, chi, resonator_dim, dt, chi0=chi0, beta=beta, nstep=nstep, geom=geom, degree=degree, method=method, Nk=Nk, max_children=max_children)
    n, q, p, nres = ops["n"], ops["q"], ops["p"], ops["nres"]
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)

    sisyphus_initial_state(result, A, resonator_dim, method)

    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    expansion, integrator_kwargs = ("subspace", {"krylov_dim": 12, "subspace_krylov_dim": 10, "subspace_neigs": 2}) if adaptive else ("onesite", {"krylov_dim": 12})
    if method == "unitary":
        nop = result.jordan_wigner(n())
        observables = [Observable("N", op=nop), Observable("p", op=p()), Observable("q", op=q()), Observable("n_res", op=nres())]
        sim_kwargs = {}
    else:
        # in Liouville space observables are evaluated against the trace state; "norm"
        # records Tr[rho](t).  n, p, q and number operators transpose trivially, so the
        # compiled Hilbert-space operators act on the ket space directly
        observables = [Observable(label, op=compile_operator(op, result, A=A)) for label, op in (("N", n()), ("p", p()), ("q", q()), ("n_res", nres()))]
        observables += [Observable("norm")]
        sim_kwargs = {"reference_states": result.trace_state}
    sim = TDVPSimulation(A, h, dt=dt, nstep=nstep, coefficient=-1.0j, observables=observables, system_modes=result.system_modes, site_map=result.site_map, expansion=expansion, integrator_kwargs=integrator_kwargs, output_file=ofname, output_stride=10, **sim_kwargs)
    if adaptive:
        sim.integrator.spawning_threshold, sim.integrator.unoccupied_threshold, sim.integrator.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    sim.run()


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool
    parser = argparse.ArgumentParser(description="Dynamics of the single impurity Anderson model.")

    parser.add_argument("--Gamma", type=float, default=1)
    parser.add_argument("--W", type=float, default=5)
    parser.add_argument("--Crf", type=float, default=0.1)
    parser.add_argument("--Vrf", type=float, default=1)
    parser.add_argument("--Cj", type=float, default=1)
    parser.add_argument("--Vj", type=float, default=0.5)
    parser.add_argument("--Ct", type=float, default=0.1)
    #parser.add_argument("--Vt", type=float, default=0)   
     
    parser.add_argument("--N", type=int, default=128)
    parser.add_argument("--Nimp",type=int, default=4)
    parser.add_argument("--Nhilb",type=int, default=32)
    parser.add_argument("--geom", type=str, default="chain")
    parser.add_argument("--beta", type=float, default=100.0)
    parser.add_argument("--chi", type=int, default=128)
    parser.add_argument("--chi0", type=int, default=16)
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tmax", type=float, default=50)
    parser.add_argument("--subspace", type=bool, default=True)
    parser.add_argument("--nunoccupied", type=int, default=0)
    parser.add_argument("--spawning_threshold", type=float, default=1e-6)
    parser.add_argument("--unoccupied_threshold", type=float, default=1e-4)
    parser.add_argument("--initial_state", type=str, default="up")
    parser.add_argument("--method", type=str, default="unitary", choices=["unitary", "heom", "pseudomode"])
    parser.add_argument("--Nk", type=int, default=6, help="exponentials per bath channel (Liouville methods only)")
    parser.add_argument("--max_children", type=int, default=2, help="cap on the number of children of any node of the system topology")
    parser.add_argument("--nprocs", type=int, default=4, help="parallel Vt points")

    args = parser.parse_args()
    nstep = int(args.tmax / args.dt) + 1

    def run(Vt):
        fname = f"sisyphus_{args.method}_{args.Gamma}_{Vt}.h5"
        sisyphus_dynamics(args.Nimp, args.N, args.Gamma, args.W, args.Crf, args.Vrf, args.Ct, Vt, args.Cj, args.Vj, args.chi, args.Nhilb, args.dt, chi0=args.chi0, beta=args.beta, nstep=nstep, geom=args.geom, ofname=fname, nunoccupied=args.nunoccupied, spawning_threshold=args.spawning_threshold, unoccupied_threshold=args.unoccupied_threshold, adaptive=args.subspace, degree=args.degree, init_state=args.initial_state, method=args.method, Nk=args.Nk, max_children=args.max_children)

    Vtmin = -12
    Vtmax = 12
    NVt = 32
    DVt = (Vtmax-Vtmin)/(NVt-1)

    Vt = [Vtmin + DVt*x for x in range(NVt)]
    p = Pool(args.nprocs)
    p.map(run, Vt)