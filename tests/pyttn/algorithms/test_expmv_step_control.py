import os
import subprocess
import sys
import textwrap
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from pyttn import tdvp, ntreeBuilder, multiset_sop_operator, ttn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_models as rm  # noqa: E402

# Step size control of the adaptive Krylov integrator (utils/iterative_linear_algebra/expmv.hpp) on the multiset
# Holstein ring: a sub-step whose error estimate is unreliable must not shrink the next one, and no sub-step may fall
# below the floor, otherwise the sub-steps collapse geometrically and a single bond update never completes.

NSET, NBOSE, CHI = 4, 6, 8


def _evolve(dt, nsteps, coefficient):
    modes, H = rm._holstein_ring(NSET, NBOSE)
    A = rm._ms_deterministic_state(NSET, NBOSE, ntreeBuilder.mps_tree([NBOSE] * NSET, CHI), "blas")
    h = multiset_sop_operator(H, A, modes)
    sweep = tdvp(A, h, krylov_dim=12)
    sweep.dt = dt
    sweep.coefficient = coefficient
    for _ in range(nsteps):
        sweep(A, h)
    return [float(ttn(A.slice(i)).norm() ** 2) for i in range(NSET)]


def test_growing_norm_evolution_completes():
    # exp(+Ht) grows the norm by many orders of magnitude, which drives the error estimate to give up on every
    # sub-step; before the step size floor this hung after ~68 steps.  Run it in a subprocess so a regression fails
    # instead of hanging the suite.
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r})
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        import numpy as np
        from test_expmv_step_control import _evolve
        pops = _evolve(0.05, 100, 1.0)
        assert all(np.isfinite(pops)), pops
        print("completed")
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "completed" in proc.stdout


def test_real_time_evolution_is_unitary_and_converged_in_dt():
    coarse = _evolve(0.05, 40, -1.0j)
    fine = _evolve(0.0125, 160, -1.0j)
    assert abs(sum(coarse) - 1.0) < 1e-12
    assert max(abs(a - b) for a, b in zip(coarse, fine)) < 1e-6
