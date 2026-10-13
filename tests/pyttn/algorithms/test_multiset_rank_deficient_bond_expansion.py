"""Multiset subspace expansion next to a rank deficient bond.

The cross-set terms of the multiset two-site variance reach a set through overlap matrices that are no exact
projectors, so its eigensolver can return more directions than the tensor on the other side of the bond
supports.  A bond expanded past that bound is rank deficient: the next decomposition of the supporting tensor
narrows it again and returns a rectangular bond matrix.  Two places were not written for one:

* the downward expansion of another set, which multiplied a cross-set term by the rectangular bond matrix of
  the source set and then by an environment block still sized for the old dimension
  ("Assertion failed ka == kb", multiset_two_site_energy_variations.hpp);
* the bond update after an upward decomposition, whose mean field blocks had been resized to the narrowed
  dimension: an exception out of the step, or one that the Krylov integrator took for a breakdown, in which
  case the step completed with a wrong bond matrix (set weights off by percent with the norm conserved).

A tight spawning threshold on a small Holstein chain reaches both within the first steps.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    boson_mode,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    system_modes,
    tdvp,
)

NSTEPS = 12


def _run(nset, nb, dt, g, unoccupied_threshold, minimum_unoccupied, extra, excited, nsteps=NSTEPS, fixed_bond=None):
    # one boson mode per set, nearest neighbour hopping between the sets, a displacement of the mode of the occupied set
    sysinf = system_modes(nset)
    for i in range(nset):
        sysinf[i] = boson_mode(nb)
    H = multiset_SOP(nset, nset)
    for s in range(nset - 1):
        H[s, s + 1] += 1.0
        H[s + 1, s] += 1.0
    for s in range(nset):
        for j in range(nset):
            H[s, s] += 1.0 * sOP("n", j)
        H[s, s] += g * (sOP("adag", s) + sOP("a", s))
        if extra != 0.0 and s + 1 < nset:
            H[s, s] += extra * (sOP("adag", s + 1) + sOP("a", s + 1))
    chi0 = 2 if fixed_bond is None else fixed_bond
    A = ms_ttn(nset, ntreeBuilder.mps_tree([nb] * nset, chi0), ntreeBuilder.mps_tree([nb] * nset, 24), dtype=np.complex128)
    coeff = np.zeros(nset)
    coeff[excited] = 1.0
    A.set_state(coeff, [[0] * nset for _ in range(nset)])
    h = ms_sop_operator(H, A, sysinf)
    if fixed_bond is None:
        sweep = tdvp(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=2)
        sweep.spawning_threshold = 1e-11
        sweep.unoccupied_threshold = unoccupied_threshold
        sweep.minimum_unoccupied = minimum_unoccupied
    else:
        sweep = tdvp(A, h, krylov_dim=8)
    sweep.dt = dt
    sweep.coefficient = -1.0j
    weights = []
    for _ in range(nsteps):
        sweep.step(A, h)
        weights.append(np.asarray(A.set_weights(), dtype=float))
    return np.array(weights), [int(x) for x in A.maximum_bond_dimension_per_set()]


CASES = {
    # the source set of a cross-set term has a rectangular bond matrix in the downward expansion
    "downward_expansion": dict(nset=8, nb=4, dt=0.2, g=1.0, unoccupied_threshold=1e-5, minimum_unoccupied=1, extra=0.0, excited=4),
    "downward_expansion_no_padding": dict(nset=8, nb=4, dt=0.2, g=1.0, unoccupied_threshold=-1.0, minimum_unoccupied=0, extra=0.7, excited=4),
    # the bond update after an upward decomposition that narrowed the bond
    "bond_update": dict(nset=6, nb=6, dt=0.2, g=1.0, unoccupied_threshold=1e-5, minimum_unoccupied=1, extra=0.0, excited=0),
    "bond_update_no_padding": dict(nset=6, nb=4, dt=0.05, g=1.0, unoccupied_threshold=-1.0, minimum_unoccupied=0, extra=0.7, excited=3),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_multiset_expansion_next_to_rank_deficient_bond(case):
    weights, bonds = _run(**CASES[case])
    assert max(bonds) > 2, "the model should have spawned"
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-10)


def test_tight_threshold_run_matches_fixed_bond_reference():
    # the bond update that met a rectangular bond matrix inside the Krylov integrator left the weights 6e-2 off this reference
    case = dict(nset=6, nb=4, dt=0.05, g=1.0, unoccupied_threshold=-1.0, minimum_unoccupied=0, extra=0.0, excited=0)
    weights, bonds = _run(nsteps=30, **case)
    reference, _ = _run(nsteps=30, fixed_bond=24, **case)
    assert max(bonds) > 2, "the model should have spawned"
    np.testing.assert_allclose(weights, reference, rtol=0, atol=1e-7)
