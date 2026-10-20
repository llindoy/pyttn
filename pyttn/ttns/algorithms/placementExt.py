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

import copy
import math
import time

import numpy as np

from pyttn import ttnpp

#: an element count no node reaches
NEVER = 2**62
#: ms below which a difference is not a win, so that a node with no work of its own (a frozen one) stays with the device
FLOOR = 0.05
#: a node whose sets together have more than this many default_gpu_threshold elements is not measured on the host
HOST_CANDIDATES = 16
#: the (max_dim, max_work) grouped gemm limits tried by the scan: smaller, default and larger small-kernel work, and cuBLAS only
GROUPED_GEMM_LIMITS = [(2**30, 2**18), (2**30, 2**21), (2**30, 2**23), (0, 2**21)]


def _host_wins(h, d, margin):
    return h * (1.0 + margin) + FLOOR < d


def _crossover(points, margin):
    """The largest set size up to which the host wins, from (elements, host_ms, device_ms, host_wins) points by size: the crossing of
    the two times, interpolated in log-log between the last host win and the next point."""
    wins = [k for k, p in enumerate(points) if p[3]]
    if not wins:
        return 0
    k = wins[-1]
    if k == len(points) - 1:
        return NEVER
    (e1, h1, d1, _), (e2, h2, d2, _) = points[k], points[k + 1]
    a1 = math.log((d1 + FLOOR) / ((h1 + FLOOR) * (1.0 + margin)))
    a2 = math.log((d2 + FLOOR) / ((h2 + FLOOR) * (1.0 + margin))) if math.isfinite(h2) else -math.inf
    t = a1 / (a1 - a2) if a1 > 0.0 >= a2 and math.isfinite(a2) else 0.5
    l1, l2 = math.log(max(e1, 1)), math.log(max(e2, 1))
    return int(math.exp(l1 + t * (l2 - l1)))


def _measure(B, H, dt, coefficient, margin, kwargs):
    """Per node (elements, host, device, host route, device route, host side, host route) of B at its current bonds, from one step
    with every node and its decompositions on the device, one with the decompositions on the host, and one with the nodes small
    enough to be candidates on the host; a mix of the two sides is checked against both in a fourth step."""
    from pyttn.ttns.algorithms.tdvpExt import tdvp

    n = B.ntensors()
    nset = B.nset() if hasattr(B, "nset") else 1
    sweep = tdvp(B, H, **kwargs)
    sweep.dt = dt
    sweep.coefficient = coefficient

    def run(device_from, host_decomposition_upto):
        B.placement_profile = {"device_from": device_from, "host_decomposition_upto": host_decomposition_upto}
        sweep.prepare_environment(B, H)
        ttnpp._placement_recording(n)
        t = time.perf_counter()
        try:
            sweep.step(B, H)
        finally:
            r = ttnpp._placement_recorded()
        r["seconds"] = time.perf_counter() - t
        return r

    dev = run([0] * n, [0] * n)
    route = run([0] * n, [NEVER] * n)
    limit = HOST_CANDIDATES * ttnpp.get_host_svd_costs()["default_gpu_threshold"]
    candidate = [dev["elements"][i] * nset <= limit for i in range(n)]
    host = run([NEVER if c else 0 for c in candidate], [0] * n)

    # nodes of the same size are one class: their times are pooled, so that the decision does not follow the noise of one node
    classes = {}
    for i in range(n):
        classes.setdefault(dev["elements"][i], []).append(i)
    out = [None] * n
    for e, members in classes.items():
        work = [0.5 * ((dev["visit"][i] - dev["decomposition"][i]) + (route["visit"][i] - route["decomposition"][i])) for i in members]
        dr = float(np.mean([dev["decomposition"][i] for i in members]))
        hr = float(np.mean([route["decomposition"][i] for i in members]))
        host_route = _host_wins(hr, dr, margin)
        d = float(np.mean(work)) + (hr if host_route else dr)
        on_host_candidate = all(candidate[i] for i in members)
        h = float(np.mean([host["visit"][i] for i in members])) if on_host_candidate else math.inf
        for i in members:
            out[i] = [e, h, d, hr, dr, on_host_candidate and _host_wins(h, d, margin), host_route]

    on_host = [o[5] for o in out]
    if any(on_host) and on_host != candidate:
        mixed = run([NEVER if x else 0 for x in on_host], [NEVER if o[6] else 0 for o in out])
        best_device, best_host = min(dev["seconds"], route["seconds"]), host["seconds"]
        if mixed["seconds"] > (1.0 + margin) * min(best_device, best_host):
            for o, c in zip(out, candidate):
                o[5] = c and best_host < best_device
    return out


def _scan_grouped_gemm(A, H, dt, coefficient, kwargs):
    """The time of a sweep step of a copy of A under each of GROUPED_GEMM_LIMITS, as (max_dim, max_work, seconds); leaves the limits
    as they were."""
    from pyttn.ttns.algorithms.tdvpExt import tdvp

    cuda = ttnpp.cuda
    previous = cuda.get_grouped_gemm_limits()
    out = []
    try:
        for max_dim, max_work in GROUPED_GEMM_LIMITS:
            cuda.set_grouped_gemm_limits(max_dim, max_work)
            B = copy.copy(A)
            sweep = tdvp(B, H, **kwargs)
            sweep.dt, sweep.coefficient = dt, coefficient
            sweep.prepare_environment(B, H)
            t = time.perf_counter()
            sweep.step(B, H)
            out.append((max_dim, max_work, time.perf_counter() - t))
    finally:
        cuda.set_grouped_gemm_limits(previous["max_dim"], previous["max_work"])
    return out


def profile_placement(A, H, dt, chis=None, nchi=3, coefficient=-1.0j, margin=0.1, scan_grouped_gemm=True, **kwargs):
    """Measure where each node of a cuda workload runs fastest and register the result on its state.

    The workload is the state A swept by ``tdvp(A, H, **kwargs)`` with time step dt.  For each class of nodes (those of the same size)
    the time of a node's sweep step (its updates, environment updates and decompositions) is measured on the device and on the
    host, and the time of its decompositions on the device and on the host route that copies a device node over and back, in steps
    run on copies of A, so that A is left as it is.  A node too large to be a candidate for the host (all of its sets together above 16 times ``default_gpu_threshold``) is
    measured on the device only, and a mix of host and device nodes that loses to both sides in a further step is not kept.  When a
    bond of A is below its capacity, copies grown to several bond dimensions are measured as well (``chis``, or ``nchi - 1`` of them
    spaced geometrically from A's median bond up to its largest capacity, each bond grown up to its own capacity at most), so that
    the sizes a node can grow into are known.  From these each node gets the size of its largest set from which it is placed on the
    device, and up to which its decompositions on the device are done on the host, the host having to win by the margin, with the
    crossings between measured sizes interpolated.  They are installed as ``A.placement_profile``, which A and its copies use while
    their ``gpu_threshold`` is unset, so that an explicit threshold still wins.  With ``scan_grouped_gemm`` a sweep step of a copy of A
    under the profile is then timed for several grouped gemm limits (see :func:`pyttn.ttnpp.cuda.set_grouped_gemm_limits`), and the
    fastest are set for the process.

    :param A: The state of the workload, on the cuda backend
    :type A: ttn | ms_ttn
    :param H: Its operator
    :type H: sop_operator | ms_sop_operator
    :param dt: The time step of the workload
    :type dt: float
    :param chis: The bond dimensions to grow the copies to, 0 meaning A as it is. (Default: None, the scan above)
    :type chis: list[int], optional
    :param nchi: The number of points of the scan, A as it is included. (Default: 3)
    :type nchi: int, optional
    :param coefficient: The coefficient of the evolution. (Default: -1j)
    :type coefficient: complex, optional
    :param margin: The relative margin by which the host must be faster to be chosen. (Default: 0.1)
    :type margin: float, optional
    :param scan_grouped_gemm: Whether to choose the grouped gemm limits. (Default: True)
    :type scan_grouped_gemm: bool, optional
    :param `**kwargs`: The arguments of the workload's tdvp engine (see :class:`pyttn.TDVP`)
    :returns: The profile installed on A, plus the ``chis`` measured, the ``seconds`` the measurement took, and per node the
        ``measured`` (largest set elements, host, device, host decomposition route, device decomposition route) times in ms, and
        with the scan the ``grouped_gemm_limits`` chosen and the ``grouped_gemm_times`` (max_dim, max_work, seconds) of each setting
    :rtype: dict
    """
    if A.backend() != "cuda":
        raise ValueError("Placement profiling applies to states on the cuda backend.")
    start = time.perf_counter()
    n = A.ntensors()
    if chis is None:
        bonds, caps = A.bond_dimensions(), A.bond_capacities()
        chi = {k: int(np.max(v)) for k, v in bonds.items()}
        grows = [k for k in chi if chi[k] < int(np.max(caps[k]))]
        chis = [0]
        if grows:
            lo, cap = int(np.median(list(chi.values()))), max(int(np.max(v)) for v in caps.values())
            chis += sorted({int(round(c)) for c in np.geomspace(max(lo, 1), cap, nchi)[1:]})

    samples = [dict() for _ in range(n)]
    for chi in chis:
        B = copy.copy(A)
        B.gpu_threshold = None
        if chi > 0:
            # grown on the host, where its many small orthogonal completions are cheap
            B.placement_profile = {"device_from": [NEVER] * n, "host_decomposition_upto": [0] * n}
            B.apply_residency_policy()
            B.pad_to_bond_dimension(chi)
        for i, o in enumerate(_measure(B, H, dt, coefficient, margin, kwargs)):
            samples[i][o[0]] = o[1:]

    profile = {"device_from": [], "host_decomposition_upto": []}
    for i in range(n):
        points = sorted(samples[i].items())
        host_upto = _crossover([(e, h, d, w) for e, (h, d, _, _, w, _) in points], margin)
        profile["device_from"].append(host_upto if host_upto in (0, NEVER) else host_upto + 1)
        profile["host_decomposition_upto"].append(_crossover([(e, h, d, w) for e, (_, _, h, d, _, w) in points], margin))
    A.placement_profile = profile
    measured = [[(e, *t[:4]) for e, t in sorted(samples[i].items())] for i in range(n)]
    result = dict(profile, chis=list(chis), measured=measured)
    if scan_grouped_gemm:
        times = _scan_grouped_gemm(A, H, dt, coefficient, kwargs)
        max_dim, max_work, _ = min(times, key=lambda x: x[2])
        ttnpp.cuda.set_grouped_gemm_limits(max_dim, max_work)
        result.update(grouped_gemm_limits={"max_dim": max_dim, "max_work": max_work}, grouped_gemm_times=times)
    result["seconds"] = time.perf_counter() - start
    return result
