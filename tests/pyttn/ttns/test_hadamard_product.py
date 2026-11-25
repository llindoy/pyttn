"""The elementwise (Hadamard) product term ttn_hadamard_op: coeff * (u o v), C(s) = u(s) v(s), on the three quantics layouts of a
2^5 x 2^5 grid pyttn-fluids uses (a fork of two chains, a comb with an x and a y leaf per level, a fused comb with one 4-dimensional
leaf per level)."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import pyttn
from pyttn import ntree, ttn, ttn_hadamard_op, ttn_scal_op, ttn_to_sop, sop_ttn_contraction, ttnExpression

LAYOUTS = {
    "fork": "(1(4(2)(4(2)(4(2)(4(2)(2)))))(4(2)(4(2)(4(2)(4(2)(2))))))",
    "comb": "(1(2)(2)(4(2)(2)(4(2)(2)(4(2)(2)(4(2)(2))))))",
    "fused": "(1(4)(4(4)(4(4)(4(4)(4)))))",
}


def _tree(layout, chi):
    """The layout with every bond set to chi (capped by the tree when the state is built)."""
    s = LAYOUTS[layout]
    out, i = [], 0
    # every "(4" opening an internal node, and every leaf-bond "(2)"/"(4)", carries a bond dimension: rewrite the internal ones
    while i < len(s):
        if s[i] == "(" and i > 0 and s[i + 1].isdigit():
            j = i + 1
            while s[j].isdigit():
                j += 1
            leaf_dim = s[j] == ")"
            out.append("(" + (s[i + 1 : j] if leaf_dim else str(chi)))
            i = j
        else:
            out.append(s[i])
            i += 1
    return ntree("".join(out))


def _random(layout, chi, seed):
    A = ttn(_tree(layout, chi), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _dense(A):
    return np.array(A.todense()).ravel()


def _evaluate(terms, mode="zipup", tol=0.0, nbond=0):
    e = ttnExpression()
    for t in terms:
        e += t
    e.mode = getattr(pyttn.eval_mode, mode)
    e.tol = tol
    e.nbond = nbond
    e.relative_truncation = True
    e.minimum_truncated_bond = 1
    return e.evaluate()


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("chi_u,chi_v", [(4, 4), (8, 16), (16, 8), (32, 32), (64, 64)])
def test_the_product_is_exact_without_truncation(layout, chi_u, chi_v):
    u, v = _random(layout, chi_u, 11), _random(layout, chi_v, 12)
    C = _evaluate([ttn_hadamard_op(u, v, 0.7 - 0.2j)])
    assert _rel(_dense(C), (0.7 - 0.2j) * _dense(u) * _dense(v)) < 1e-12


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_the_product_is_exact_in_every_evaluation_mode(layout):
    u, v = _random(layout, 8, 21), _random(layout, 8, 22)
    want = _dense(u) * _dense(v)
    for mode in ("exact", "zipup", "cbc"):
        C = _evaluate([ttn_hadamard_op(u, v)], mode=mode)
        assert _rel(_dense(C), want) < 1e-12, mode


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_the_product_matches_the_diagonal_operator_route(layout):
    """The term is the product diag(u) v of the operator route it replaces."""
    u, v = _random(layout, 16, 31), _random(layout, 24, 32)
    op = ttn_to_sop(u)
    A = _evaluate([sop_ttn_contraction(op, v)])
    B = _evaluate([ttn_hadamard_op(u, v)])
    assert _rel(_dense(B), _dense(A)) < 1e-12


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("nbond", [4, 8])
def test_a_capped_product_is_near_the_best_truncation(layout, nbond):
    """Capped as it is formed, the product is within a small factor of truncating the exact product to the same bond."""
    u, v = _random(layout, 16, 41), _random(layout, 16, 42)
    want = _dense(u) * _dense(v)
    exact = _evaluate([ttn_hadamard_op(u, v)])
    best = ttn(exact)
    best.truncate(tol=0.0, nchi=nbond)
    C = _evaluate([ttn_hadamard_op(u, v)], nbond=nbond)
    assert C.maximum_bond_dimension() <= nbond
    assert _rel(_dense(C), want) <= 2.0 * _rel(_dense(best), want) + 1e-12


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_a_tolerance_bounds_the_error(layout):
    u, v = _random(layout, 16, 51), _random(layout, 16, 52)
    want = _dense(u) * _dense(v)
    C = _evaluate([ttn_hadamard_op(u, v)], tol=1e-4)
    assert _rel(_dense(C), want) < 1e-2


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_products_mix_with_operator_and_scaled_terms(layout):
    """a (u o v) + b (O w) + c x in one expression."""
    u, v, w, x, y = (_random(layout, 8, s) for s in (61, 62, 63, 64, 65))
    op = ttn_to_sop(y)
    a, b, c = 0.3 + 0.1j, -1.2, 0.5j
    C = _evaluate([ttn_hadamard_op(u, v, a), sop_ttn_contraction(op, w, b), ttn_scal_op(x, c)])
    want = a * _dense(u) * _dense(v) + b * _dense(y) * _dense(w) + c * _dense(x)
    assert _rel(_dense(C), want) < 1e-12


def test_the_term_does_not_need_its_factors_operator_kept_alive():
    """The diagonal operator belongs to the term: nothing the caller holds has to outlive it."""
    u, v = _random("fork", 8, 71), _random("fork", 8, 72)
    e = ttnExpression()
    e += ttn_hadamard_op(u, v)
    import gc

    gc.collect()
    C = e.evaluate()
    assert _rel(_dense(C), _dense(u) * _dense(v)) < 1e-12


def _subtree_dims(A):
    """The physical dimension below every node (the product of its leaves) and the whole tree's."""
    below = {}

    def walk(node, path):
        if node.is_leaf():
            d = int(np.prod(A.at(path).dims()))
            below[tuple(path)] = d
            return d
        d = 1
        for c in range(node.data().nmodes()):
            d *= walk(node.child(c), path + [c])
        below[tuple(path)] = d
        return d

    total = walk(A.node(0), [])
    return below, total


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_a_result_has_no_wide_bonds(layout):
    """Every bond is at most the dimension on either side of it, so a ttn built with the result's bond dimensions holds its tensors."""
    u, v = _random(layout, 32, 81), _random(layout, 32, 82)
    C = _evaluate([ttn_hadamard_op(u, v)], tol=1e-10)
    ranks = {tuple(p): np.array(C.at(list(p)).as_matrix()).shape[1] for p in _subtree_dims(C)[0]}
    below, total = _subtree_dims(C)
    for path, r in ranks.items():
        if not path:
            continue
        assert r <= below[path], f"bond above {path} is {r}, wider than the {below[path]} states below it"
        assert r <= total // below[path], f"bond above {path} is {r}, wider than the {total // below[path]} states above it"


def test_term_factories_and_copies_take_the_backend_of_their_ttns():
    u, v = _random("fork", 4, 91), _random("fork", 4, 92)
    assert ttn_hadamard_op(u, v).backend() == u.backend()
    assert ttn_scal_op(u).backend() == u.backend()
    assert sop_ttn_contraction(ttn_to_sop(u), v).backend() == v.backend()
    assert ttn(u).backend() == u.backend()


_MEMORY = textwrap.dedent(
    """
    import os, resource, sys, time
    os.environ["OMP_NUM_THREADS"] = "1"
    cap = int(sys.argv[2]) * 1024 * 1024
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    import numpy as np
    import pyttn
    from pyttn import ntree, ttn, ttn_hadamard_op

    layout, chi = sys.argv[1], 64

    def chain(n):
        return f"({chi}(2))" if n == 1 else f"({chi}({chi}(2)){chain(n - 1)})"

    def comb(n):
        return f"({chi}({chi}(2))({chi}(2)))" if n == 1 else f"({chi}({chi}(2))({chi}(2)){comb(n - 1)})"

    def fused(n):
        return f"({chi}(4))" if n == 1 else f"({chi}({chi}(4)){fused(n - 1)})"

    spec = {"fork": f"(1{chain(7)}{chain(7)})", "comb": "(1" + comb(7)[len(f"({chi}"):], "fused": "(1" + fused(7)[len(f"({chi}"):]}[layout]
    u = ttn(ntree(spec), dtype=np.complex128); u.set_seed(1); u.random(); u.normalise()
    v = ttn(ntree(spec), dtype=np.complex128); v.set_seed(2); v.random(); v.normalise()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    e = pyttn.ttnExpression()
    e += ttn_hadamard_op(u, v)
    e.mode = pyttn.eval_mode.zipup
    e.tol = 1e-8
    e.relative_truncation = True
    e.minimum_truncated_bond = 1
    t0 = time.time()
    C = e.evaluate()
    print(f"RESULT {(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024:.1f} {time.time() - t0:.2f}")
    """
)


@pytest.mark.skipif(os.environ.get("PYTTN_SKIP_SLOW") == "1", reason="slow")
@pytest.mark.parametrize("layout", ["fork", "comb", "fused"])
def test_a_bond_64_product_on_a_128_x_128_grid_stays_small(layout):
    out = subprocess.run([sys.executable, "-c", _MEMORY, layout, "4096"], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    grown, seconds = (float(x) for x in [line for line in out.stdout.splitlines() if line.startswith("RESULT")][-1].split()[1:])
    assert grown < 768.0, f"{layout}: peak memory grew by {grown:.0f} MB"
    assert seconds < 60.0, f"{layout}: the product took {seconds:.1f} s"


from pyttn.testing import identical_states, requires_cuda  # noqa: E402


def _host(A):
    v = A.todense()
    if "cuda" in type(v).__module__:
        v = pyttn.ttnpp.linalg.vector_complex(v)
    return np.array(v).ravel()


@requires_cuda
@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("nbond", [0, 8])
def test_the_product_on_cuda_matches_the_cpu(layout, nbond):
    """The same factors on both backends give the same product, which stays on the device."""
    us, vs = identical_states(_tree(layout, 16), seed=5), identical_states(_tree(layout, 24), seed=6)
    C = {}
    for be in ("blas", "cuda"):
        e = ttnExpression(backend=be)
        e += ttn_hadamard_op(us[be], vs[be], 0.4 + 0.3j)
        e.mode = pyttn.eval_mode.zipup
        e.nbond = nbond
        e.relative_truncation = True
        e.minimum_truncated_bond = 1
        C[be] = e.evaluate()
    assert C["cuda"].backend() == "cuda"
    assert _rel(_host(C["cuda"]), _host(C["blas"])) < 1e-10
    if nbond == 0:
        assert _rel(_host(C["cuda"]), (0.4 + 0.3j) * _host(us["blas"]) * _host(vs["blas"])) < 1e-10


@requires_cuda
def test_ttn_to_sop_takes_a_cuda_ttn():
    us, vs = identical_states(_tree("fork", 8), seed=7), identical_states(_tree("fork", 8), seed=8)
    op = ttn_to_sop(us["cuda"])
    assert op.backend() == "cuda"
    e = ttnExpression(backend="cuda")
    e += sop_ttn_contraction(op, vs["cuda"])
    C = e.evaluate()
    assert _rel(_host(C), _host(us["blas"]) * _host(vs["blas"])) < 1e-10
