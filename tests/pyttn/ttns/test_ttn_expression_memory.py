"""Memory of a zipup whose nodes differ in shape: the Hadamard product diag(u) v on a fork of two binary-digit chains joined at
a root (the quantics layout of a 2D field).  The zipup's scratch nodes serve every node in turn, and a raw branch merge forms
every child axis at the full product width, so either can reserve far more than any single tensor needs.  A sparse (sum of
product) operator is merged by the fused contraction, block by block against the carried factors; an operator with dense cores
is contracted with the carried factors directly."""

import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(
    """
    import os, resource, sys
    os.environ["OMP_NUM_THREADS"] = "1"
    # a hard cap, so that a regression fails with bad_alloc instead of exhausting the machine
    cap = int(sys.argv[3]) * 1024 * 1024
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    import numpy as np
    import pyttn
    from pyttn import ntree, ttn, ttn_to_sop

    chi, levels, dense = int(sys.argv[1]), int(sys.argv[2]), sys.argv[4] == "dense"

    def chain(n):
        if n == 1:
            return f"({chi}(2))"
        if n == 2:
            return f"({chi}({chi}(2))({chi}(2)))"
        return f"({chi}({chi}(2)){chain(n - 1)})"

    topo = ntree(f"(1{chain(levels)}{chain(levels)})")
    u = ttn(topo, dtype=np.complex128); u.set_seed(7); u.random(); u.normalise()
    v = ttn(topo, dtype=np.complex128); v.set_seed(8); v.random(); v.normalise()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # the expression refers to the operator, so it is held for as long as the expression is evaluated
    opt = pyttn.ttn_to_sop_options()
    opt.dense = dense
    op = ttn_to_sop(u, opt)
    expr = pyttn.ttnExpression()
    expr += pyttn.sop_ttn_contraction(op, v, 1.0)
    expr.mode = pyttn.eval_mode.zipup
    expr.tol = 1e-8
    expr.relative_truncation = True
    expr.minimum_truncated_bond = 1
    A = expr.evaluate()
    grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    du, dv, dA = (np.array(x.todense()).ravel() for x in (u, v, A))
    err = np.linalg.norm(dA - du * dv) / np.linalg.norm(du * dv)
    print(f"RESULT {grown:.1f} {err:.3e}")
    """
)


def _run(chi, levels, cap_mb, cores="sparse"):
    out = subprocess.run([sys.executable, "-c", _SCRIPT, str(chi), str(levels), str(cap_mb), cores], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, f"the Hadamard product failed:\n{out.stderr[-2000:]}"
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT")][-1]
    grown, err = (float(x) for x in line.split()[1:])
    return grown, err


def test_the_scratch_does_not_reserve_the_product_of_different_nodes_shapes():
    """At chi 26 the scratch reserved chi^6 elements (over 4 GB) where no node exceeds a few MB."""
    grown, err = _run(26, 5, 4096)
    assert err < 1e-12
    assert grown < 256.0, f"peak memory grew by {grown:.0f} MB"


@pytest.mark.skipif(os.environ.get("PYTTN_SKIP_SLOW") == "1", reason="slow")
@pytest.mark.parametrize("cores,limit", [("sparse", 1024.0), ("dense", 512.0)])
def test_a_large_raw_merge_is_replaced_by_the_fused_contraction(cores, limit):
    """On a 128 x 128 fork at chi 64 the raw merge of a chain node alone is 4 chi^4 elements (1 GB); the fused contraction of a
    sparse operator, and the contraction of an operator's dense cores with the carried factors, keep the child axis at the
    truncated width."""
    grown, err = _run(64, 7, 5120, cores)
    assert err < 1e-12
    assert grown < limit, f"peak memory grew by {grown:.0f} MB"
