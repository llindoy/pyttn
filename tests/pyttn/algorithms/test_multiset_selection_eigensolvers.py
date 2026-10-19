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

"""A hand-picked set selection on the multiset sweeps.

Under a selection the dmrg and shift-invert dmrg engines update the selected sets only, each
coupled to the other selected sets alone, and rescale them to the joint weight they held: the
unselected sets are left untouched, the total norm is kept, and the selected sets come out as a
run on a state holding the selected sets alone would leave them, scaled to that weight.  The
selection goes through the set freezing bookkeeping, so the next step of any engine works.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    DMRG,
    TDVP,
    ShiftInvertDMRG,
    boson_mode,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    system_modes,
    ttn,
)
from pyttn.testing import backends

NSET, NMODES, DIM, CHI = 3, 4, 3, 4
SELECTED = [0, 1]


def _hamiltonian(sets):
    """The multiset Hamiltonian restricted to ``sets``: a driven boson chain per set, offset
    set by set, and couplings between every pair of sets (so that the unselected set would
    change the selected ones if it were coupled in)."""
    H = multiset_SOP(len(sets), NMODES)
    for i, a in enumerate(sets):
        for j, b in enumerate(sets):
            if a == b:
                H[i, i] += 0.3 * a
                for m in range(NMODES):
                    H[i, i] += (1.0 + 0.1 * a) * sOP("n", m)
                    H[i, i] += 0.4 * (sOP("adag", m) + sOP("a", m))
                for m in range(NMODES - 1):
                    H[i, i] += -0.3 * (sOP("adag", m) * sOP("a", m + 1) + sOP("a", m) * sOP("adag", m + 1))
            else:
                H[i, j] += 0.2 * (1 + a + b) * (sOP("adag", 0) + sOP("a", 0))
    return H


def _state(sets, backend):
    """A multiset state holding, for each of ``sets``, the same seeded random tree."""
    topo = ntreeBuilder.mps_tree([DIM] * NMODES, CHI)
    A = ms_ttn(len(sets), topo, dtype=np.complex128, backend=backend)
    for i, a in enumerate(sets):
        t = ttn(topo, dtype=np.complex128, backend=backend)
        t.set_seed(17 + a)
        t.random()
        t.normalise()
        A.assign_slice(i, t)
    A.orthogonalise()
    A.normalise()
    return A


def _sweep(kind, A, h):
    if kind == "dmrg":
        return DMRG(A, h, krylov_dim=8)
    sweep = ShiftInvertDMRG(A, h, krylov_dim=8)
    sweep.shift = 1.0
    sweep.linear_solver_tol = 1e-10
    sweep.linear_solver_max_iter = 2000
    return sweep


def _tdvp(A, h):
    """A real time tdvp sweep."""
    sweep = TDVP(A, h, krylov_dim=8)
    sweep.coefficient = -1.0j
    sweep.dt = 0.05
    return sweep


def _host(A):
    return A.to_host() if A.backend() == "cuda" else A


def _dense(A):
    """The sets of ``A`` as dense vectors, one row per set."""
    return np.asarray(_host(A).todense())


def _weights(A):
    """The squared norm of each set of ``A``."""
    return np.linalg.norm(_dense(A), axis=1) ** 2


def _snapshot(A, alpha):
    """The tensors of set ``alpha``, node by node, read on the host."""
    A = _host(A)
    return [np.array(node()[alpha].as_matrix(), copy=True) for node in A]


def _modes():
    modes = system_modes(NMODES)
    for m in range(NMODES):
        modes[m] = boson_mode(DIM)
    return modes


def _changed(before, after):
    return any(not np.array_equal(x, y) for x, y in zip(before, after))


@pytest.mark.parametrize("kind", ["dmrg", "shift_invert"])
@pytest.mark.parametrize("backend", backends())
def test_selection_updates_the_selected_sets_alone(kind, backend):
    modes = _modes()
    everything = list(range(NSET))
    A = _state(everything, backend)
    h = ms_sop_operator(_hamiltonian(everything), A, modes)
    sweep = _sweep(kind, A, h)

    ref = _state(SELECTED, backend)
    href = ms_sop_operator(_hamiltonian(SELECTED), ref, modes)
    ref_sweep = _sweep(kind, ref, href)

    unselected = [a for a in everything if a not in SELECTED]
    before = {a: _snapshot(A, a) for a in unselected}
    weights = _weights(A)
    selected_weight = weights[SELECTED].sum()
    assert abs(weights.sum() - 1.0) < 1e-12

    sweep._select_sets([a in SELECTED for a in everything])
    sweep(A, h)
    ref_sweep(ref, href)

    # the unselected sets are left untouched, bit for bit
    for a in unselected:
        for x, y in zip(before[a], _snapshot(A, a)):
            np.testing.assert_array_equal(x, y)

    # the total norm is kept: the selected sets hold the joint weight they held before
    after = _weights(A)
    assert abs(after.sum() - 1.0) < 1e-10
    assert abs(after[SELECTED].sum() - selected_weight) < 1e-10

    # the selected sets are those of the run on the selected sets alone, scaled to that weight
    got = _dense(A)[SELECTED].ravel()
    want = _dense(ref).ravel()
    want = want * np.sqrt(selected_weight) / np.linalg.norm(want)
    np.testing.assert_allclose(np.linalg.norm(got), np.linalg.norm(want), rtol=0, atol=1e-10)
    fidelity = abs(np.vdot(want, got)) / (np.linalg.norm(got) * np.linalg.norm(want))
    assert 1.0 - fidelity < 1e-10, f"fidelity {fidelity:.15f}"
    assert abs(complex(sweep.E()) - complex(ref_sweep.E())) < 1e-8

    # and the step changed them
    start = _dense(_state(everything, backend))[SELECTED].ravel()
    assert 1.0 - abs(np.vdot(start, got)) / (np.linalg.norm(start) * np.linalg.norm(got)) > 1e-6

    # the next step, without a selection, updates every set, and so does a tdvp step after it
    tdvp = _tdvp(A, h)
    for step in (sweep, tdvp):
        before = {a: _snapshot(A, a) for a in everything}
        step(A, h)
        for a in everything:
            assert _changed(before[a], _snapshot(A, a)), f"set {a} was not updated by the step after the selection"
        assert abs(_weights(A).sum() - 1.0) < 1e-10


@pytest.mark.parametrize("backend", backends())
def test_tdvp_steps_through_a_selection(backend):
    """A tdvp step under a selection evolves the selected sets alone, and the steps after it,
    of tdvp and of dmrg, update every set."""
    modes = _modes()
    everything = list(range(NSET))
    A = _state(everything, backend)
    h = ms_sop_operator(_hamiltonian(everything), A, modes)
    sweep = _tdvp(A, h)

    unselected = [a for a in everything if a not in SELECTED]
    before = {a: _snapshot(A, a) for a in everything}
    sweep._select_sets([a in SELECTED for a in everything])
    sweep(A, h)
    for a in unselected:
        for x, y in zip(before[a], _snapshot(A, a)):
            np.testing.assert_array_equal(x, y)
    # the frozen set is a constant source to the others, so this step does not keep the norm
    for a in SELECTED:
        assert _changed(before[a], _snapshot(A, a)), f"selected set {a} was not evolved"
    norm = _weights(A).sum()

    # a real time step keeps the norm it starts from, and a dmrg step leaves the state normalised
    for step, kept in ((sweep, norm), (_sweep("dmrg", A, h), 1.0)):
        before = {a: _snapshot(A, a) for a in everything}
        step(A, h)
        for a in everything:
            assert _changed(before[a], _snapshot(A, a)), f"set {a} was not updated by the step after the selection"
        assert abs(_weights(A).sum() - kept) < 1e-10
