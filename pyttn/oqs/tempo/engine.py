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

"""TEMPO: the time evolving matrix product operator algorithm, on a pyTTN tree.

The augmented density tensor is a chain with one leg per remembered time step, and each step
sums the oldest leg out, rolls the rest a place into the past, and applies the propagator and
influence functional as a single sum-of-products operator in a truncated sweep.
"""

from typing import Optional, Sequence, Union

import numpy as np

from pyttn.ttns import (
    SOP,
    matrix_element,
    generic_mode,
    ntreeBuilder,
    operator_dictionary,
    sOP,
    site_operator,
    sop_operator,
    system_modes,
    ttn,
)
from pyttn import ttnpp as tp
from pyttn.ttnpp import get_host_svd, set_host_svd

from pyttn.simulation.initial_state import local_density_matrix
from .chain import advance_chain, chain_nodes, chain_topology, host_matrix, raw_product
from pyttn.ttns import ntree

__all__ = ["Tempo"]


class Tempo:
    """The TEMPO propagator for a system linearly coupled to a Gaussian bath.

    :param H: The system Hamiltonian.
    :type H: np.ndarray
    :param coupling: The system half of the system-bath coupling, diagonal in the Hamiltonian's basis, or its vector of eigenvalues.
    :type coupling: np.ndarray
    :param eta: The influence coefficients eta[0] ... eta[nmemory], as returned by :func:`~.influence.influence_coefficients_exponential`.
    :type eta: np.ndarray
    :param dt: The time step.
    :type dt: float
    :param nmemory: The number of time steps held in the augmented density tensor, including the current one; at least three (OQuPy's dkmax is nmemory - 1).
    :type nmemory: int
    :param initial_state: The initial system state, as a density matrix, a state vector or a basis index.
    :type initial_state: np.ndarray or int
    :param nbond: The largest bond dimension kept when a step is truncated, 0 for uncapped. (Default: 0)
    :type nbond: int, optional
    :param tol: The singular value tolerance used when a step is truncated. (Default: 1e-12)
    :type tol: float, optional
    :param mode: The contraction used to apply the influence functional. (Default: "zipup")
    :type mode: {"zipup", "cbc"}, optional
    :param degeneracy_tol: Coupling eigenvalue differences closer than this are treated as degenerate. (Default: 1e-12)
    :type degeneracy_tol: float, optional
    :param splitting: How the free propagation is split around the influence functional; "symmetric" is OQuPy's second-order scheme, "first_order" applies a whole step after it. (Default: "symmetric")
    :type splitting: {"symmetric", "first_order"}, optional
    :param retruncate: Whether to retruncate every bond against its true singular values while moving the canonical centre back to the tail after each contraction. (Default: True)
    :type retruncate: bool, optional
    :param truncation: The criterion the contraction truncates with; "discarded_norm" is OQuPy's convention. (Default: "singular_values")
    :type truncation: {"singular_values", "discarded_norm"}, optional
    :param relative: Whether tol is relative to the largest singular value for "discarded_norm". (Default: False)
    :type relative: bool, optional
    :param svd: How the contraction's truncating decompositions are computed; "randomised" falls back to the exact SVD whenever its result does not meet the truncation criterion, and "gram" truncates the zipup's bonds from the eigendecomposition of each node's Gram matrix. (Default: "exact")
    :type svd: {"exact", "randomised", "gram"}, optional
    :param backend: The backend the augmented density tensor and its contraction run on. (Default: "blas")
    :type backend: {"blas", "cuda"}, optional
    :param gpu_threshold: On the cuda backend, a node with fewer tensor elements than this is placed on the host rather than the device; 0 keeps every node on the device. (Default: 0)
    :type gpu_threshold: int, optional
    :param host_svd: On the cuda backend, whether small decompositions run on the host via ``pyttn.set_host_svd`` for the run's duration, restored by :meth:`close`. (Default: True)
    :type host_svd: bool, optional
    """

    def __init__(
        self,
        H: np.ndarray,
        coupling: np.ndarray,
        eta: np.ndarray,
        dt: float,
        nmemory: int,
        initial_state: Union[np.ndarray, int],
        nbond: int = 0,
        tol: float = 1e-12,
        mode: str = "zipup",
        degeneracy_tol: float = 1e-12,
        splitting: str = "symmetric",
        retruncate: bool = True,
        truncation: str = "singular_values",
        relative: bool = False,
        svd: str = "exact",
        backend: str = "blas",
        gpu_threshold: int = 0,
        host_svd: bool = True,
    ):
        from scipy.linalg import expm

        H = np.asarray(H, dtype=complex)
        self._d = H.shape[0]
        self._d2 = self._d * self._d
        if nmemory < 1:
            raise ValueError("TEMPO needs at least one step of memory.")
        if len(eta) < nmemory + 1:
            raise ValueError(
                "Not enough influence coefficients for the requested memory: need nmemory+1 of them."
            )

        coupling = np.asarray(coupling, dtype=complex)
        if coupling.ndim == 2:
            offdiag = coupling - np.diag(np.diag(coupling))
            if np.max(np.abs(offdiag)) > 1e-12:
                raise ValueError(
                    "The coupling operator must be diagonal in the basis the Hamiltonian is given in. "
                    "Only commuting system-bath coupling is supported."
                )
            svals = np.real(np.diag(coupling))
        else:
            svals = np.real(coupling)
        if svals.shape[0] != self._d:
            raise ValueError("The coupling operator and the Hamiltonian must have the same dimension.")

        self._svals = svals
        self._dt = float(dt)
        self._nmemory = int(nmemory)
        self._eta = np.asarray(eta, dtype=complex)
        self._nbond = int(nbond)
        self._tol = float(tol)
        if mode not in ("zipup", "cbc"):
            raise ValueError("The contraction mode must be either 'zipup' or 'cbc'.")
        self._mode = getattr(tp.eval_mode, mode)
        self._zipup = (mode == "zipup")
        self._retruncate = bool(retruncate)
        if truncation not in ("singular_values", "discarded_norm"):
            raise ValueError("The truncation must be either 'singular_values' or 'discarded_norm'.")
        self._trunc_mode = getattr(tp.truncation_mode, truncation + "_truncation")
        self._relative = bool(relative)
        if svd not in ("exact", "randomised", "gram"):
            raise ValueError("The svd must be 'exact', 'randomised' or 'gram'.")
        if backend not in ("blas", "cuda"):
            raise ValueError("The backend must be either 'blas' or 'cuda'.")
        self._backend = backend
        # heterogeneous placement on the cuda backend: nodes with fewer elements than this stay on the host
        self._gpu_threshold = int(gpu_threshold) if backend == "cuda" else 0
        # small decompositions on the host: process-wide, so record what it was and restore it in close()
        self._host_svd_previous = None
        if backend == "cuda":
            self._host_svd_previous = bool(get_host_svd())
            set_host_svd(bool(host_svd))
        # the bound classes the engine constructs directly, taken from the backend's module
        self._tp = tp if backend == "blas" else tp.cuda
        # one expression for the whole run, so its scratch storage and the randomised decomposition's rank estimate carry over from step to step
        self._expr = self._tp.ttnExpression_complex()
        self._expr.mode = self._mode
        self._expr.nbond = self._nbond
        self._expr.tol = self._tol
        self._expr.truncation_mode = self._trunc_mode
        self._expr.relative_truncation = self._relative
        # a memory chain needs a bond of one wherever one is all the state carries
        self._expr.minimum_truncated_bond = 1
        # the influence functional is far from unitary, so weighting the truncations by its own bond weights keeps a worse subspace
        self._expr.operator_weights = False
        # the engine retruncates every bond itself while it moves the centre back, so the plain leaf-to-root zipup without the core's own
        # truncation sweep is both faster and more accurate than the canonical tree zipup here
        self._expr.tree_zipup = False
        self._expr.truncation_sweep = False
        self._expr.decomposition_mode = {"randomised": tp.decomposition_mode.randomised, "gram": tp.decomposition_mode.gram}.get(svd, tp.decomposition_mode.qr_first)

        # the Liouville basis, ordered so that index j = a*d + b is the element |a><b|
        self._pairs = [(a, b) for a in range(self._d) for b in range(self._d)]
        self._x = np.array([svals[a] - svals[b] for a, b in self._pairs])
        self._sp = np.array([svals[a] for a, b in self._pairs])
        self._sm = np.array([svals[b] for a, b in self._pairs])

        # the distinct coupling differences, which set the rank of the influence functional
        xs = np.sort(np.unique(np.round(self._x / max(degeneracy_tol, 1e-300)) * max(degeneracy_tol, 1e-300)))
        self._xvals = xs
        self._branch = [np.isclose(self._x, c, atol=degeneracy_tol) for c in xs]

        if splitting not in ("symmetric", "first_order"):
            raise ValueError("The splitting must be either 'symmetric' or 'first_order'.")
        self._P = self._liouville_propagator(expm(-1j * H * self._dt))
        if splitting == "symmetric":
            self._P_edge = self._liouville_propagator(expm(-0.5j * H * self._dt))
            self._P_first = self._P_edge
        else:
            self._P_edge = self._P
            self._P_first = np.eye(self._d2, dtype=complex)

        self._sysinf = system_modes(self._nmemory)
        for i in range(self._nmemory):
            self._sysinf[i] = generic_mode(self._d2)

        self._nstep = 0
        self._build_state(local_density_matrix(initial_state, self._d, "system"))
        self._influence_cache = {}
        self._readout = None
        self._probes = None
        self._spare = None

    # ---------------------------------------------------------------- state

    def _liouville_propagator(self, U: np.ndarray) -> np.ndarray:
        """U rho U^dagger in the |a><b| basis, index a*d + b."""
        P = np.zeros((self._d2, self._d2), dtype=complex)
        for i, (a, b) in enumerate(self._pairs):
            for j, (ap, bp) in enumerate(self._pairs):
                P[i, j] = U[a, ap] * np.conj(U[b, bp])
        return P

    def _chain(self, bonds) -> str:
        """A topology string for the chain of memory legs, see :func:`~.chain.chain_topology`."""
        return chain_topology(self._nmemory, self._d2, bonds)

    def _build_state(self, rho: np.ndarray):
        """The augmented density tensor starts with only its newest leg populated."""
        if self._nmemory < 3:
            raise ValueError("TEMPO on a tree needs at least three steps of memory.")
        initial = [1] * (self._nmemory - 1)
        # bond matrix collapsing would merge the root into its first child and break the one-leg-per-node pattern the roll relies on, so no capacity tree is needed here
        self._A = ttn(self._chain(initial), collapse_bond_matrices=False, dtype=complex, backend=self._backend)
        self._A.minimum_truncated_bond = 1
        if self._gpu_threshold:
            self._A.gpu_threshold = self._gpu_threshold
        vecs = []
        for slot in range(self._nmemory):
            if slot == 0:
                vecs.append(self._P_first @ rho.reshape(-1))
            else:
                v = np.zeros(self._d2, dtype=complex)
                v[0] = 1.0
                vecs.append(v)
        self._A.set_product([np.ascontiguousarray(v) for v in vecs], random_internal=False)
        # the newest leg has already accumulated its own self interaction
        self._apply_diagonal(0, self._self_factor())
        self._index_nodes()
        self._A.set_orthogonality_centre(self._backbone[-1])

    def _self_factor(self) -> np.ndarray:
        """exp(-x_j (eta_0 s^+_j - conj(eta_0) s^-_j)), the influence of a step with itself."""
        e0 = self._eta[0]
        return np.exp(-self._x * (e0 * self._sp - np.conj(e0) * self._sm))

    # ------------------------------------------------------- local operators

    def _apply_diagonal(self, slot: int, diag: np.ndarray):
        op = site_operator(
            np.ascontiguousarray(np.diag(diag).astype(np.complex128)), optype="matrix", mode=slot,
            backend=self._backend,
        )
        self._A.apply_operator(op)

    def _diag_op(self, diag: np.ndarray, mode: int):
        return site_operator(
            np.ascontiguousarray(np.diag(diag).astype(np.complex128)), optype="matrix", mode=mode,
            backend=self._backend,
        )

    def _matrix_op(self, M: np.ndarray, mode: int):
        return site_operator(
            np.ascontiguousarray(M.astype(np.complex128)), optype="matrix", mode=mode, backend=self._backend
        )

    def _host(self, M) -> np.ndarray:
        """A node's matrix as a numpy array, see :func:`~.chain.host_matrix`."""
        return host_matrix(M, self._backend)

    # ------------------------------------------------------------ node layout

    def _index_nodes(self):
        """The node ids of the chain and the roll that moves every leg one place into the past."""
        self._backbone, self._leaf, self._roll = chain_nodes(self._A, self._nmemory)

    def _advance_window(self):
        """Sum the oldest leg out and fold it into the second oldest, then roll every tensor one place into the past."""
        advance_chain(self._A, self._backbone, self._leaf, self._roll, self._d2, self._backend)

    # ------------------------------------------------ the per step operator

    def _step_operator(self, nactive: int):
        """Build the sum-of-products operator that creates the new time step and applies the influence functional, nactive being the number of legs holding a time step once it has been created."""
        key = nactive
        if key in self._influence_cache:
            return self._influence_cache[key]

        ops = operator_dictionary(self._nmemory, backend=self._backend)
        H = SOP(self._nmemory)
        self_f = self._self_factor()
        for c, (xc, sel) in enumerate(zip(self._xvals, self._branch)):
            head = np.where(sel, 1.0, 0.0).astype(complex) * self_f
            y1 = self._eta[1] * self._sp - np.conj(self._eta[1]) * self._sm
            f1 = np.exp(-xc * y1)
            for m in range(2, nactive):
                y = self._eta[m] * self._sp - np.conj(self._eta[m]) * self._sm
                ops.insert(m, "f%d" % c, self._diag_op(np.exp(-xc * y), m))
            for v in range(self._d2):
                M0 = np.zeros((self._d2, self._d2), dtype=complex)
                M0[:, 0] = head * self._P[:, v]
                M1 = np.zeros((self._d2, self._d2), dtype=complex)
                M1[v, v] = f1[v]
                ops.insert(0, "p%d_%d" % (c, v), self._matrix_op(M0, 0))
                ops.insert(1, "q%d_%d" % (c, v), self._matrix_op(M1, 1))
                term = sOP("p%d_%d" % (c, v), 0) * sOP("q%d_%d" % (c, v), 1)
                for m in range(2, nactive):
                    term = term * sOP("f%d" % c, m)
                H += term
        op = sop_operator(H, self._A, self._sysinf, ops)
        self._influence_cache[key] = op
        return op

    # ------------------------------------------------------------- the sweep

    def step(self):
        """Advance the augmented density tensor by one time step."""
        nactive = min(self._nstep + 2, self._nmemory)
        self._advance_window()
        op = self._step_operator(nactive)
        if self._zipup:
            self._A.set_orthogonality_centre(self._A.zipup_start())
        expr = self._expr
        expr.clear_terms()
        expr += self._tp.sop_ttn_contraction_complex(op, self._A)
        # the zipup starts from the chain end nearest the tail (see zipup_start) and records the centre where it leaves it; two
        # trees alternate to reuse storage
        if self._spare is None:
            result = expr.evaluate()
        else:
            expr.evaluate(self._spare)
            result = self._spare
        self._spare = self._A
        self._A = result
        # moving the centre back to the tail, where the next fold needs it, retruncates every bond on the way against its true singular values
        self._A.truncation_mode = self._trunc_mode
        self._A.minimum_truncated_bond = 1
        if self._retruncate:
            self._A.set_orthogonality_centre(self._backbone[-1], tol=self._tol, nchi=self._nbond)
        else:
            self._A.set_orthogonality_centre(self._backbone[-1])
        self._nstep += 1

    def rho(self) -> np.ndarray:
        """The system density matrix at the current time.

        :return: The density matrix.
        :rtype: np.ndarray
        """
        v = self._contract_history()
        return (self._P_edge @ v).reshape(self._d, self._d)

    def _contract_history(self) -> np.ndarray:
        """Sum every leg but the newest by overlap against cached bond-one product states, leaving the newest leg's amplitudes."""
        if self._probes is None:
            ones = np.ones(self._d2, dtype=complex)
            self._probes = []
            for j in range(self._d2):
                e = np.zeros(self._d2, dtype=complex)
                e[j] = 1.0
                vecs = [ones] * self._nmemory
                vecs[0] = e
                topology = self._chain([1] * (self._nmemory - 1))
                probe = ttn(topology, collapse_bond_matrices=False, dtype=complex, backend=self._backend)
                self._probes.append(raw_product(probe, ntree(topology).leaf_indices(), vecs, self._backend))
            self._readout = matrix_element(self._probes[0], nbuffers=1)
        return np.array([self._readout(p, self._A) for p in self._probes])

    @property
    def time(self) -> float:
        """The time the augmented density tensor has been propagated to; a freshly built propagator is already at one step rather than zero.

        :return: The current time.
        :rtype: float
        """
        return (self._nstep + 1) * self._dt

    def randomised_statistics(self) -> dict:
        """Counts from the randomised decomposition over the run so far: accepted, declined to the exact SVD, rank increases, and requests that were not eligible.

        :return: The statistics dictionary.
        :rtype: dict
        """
        return dict(self._expr.randomised_statistics())

    @property
    def maximum_bond_dimension(self) -> int:
        """The largest bond dimension currently carried by the augmented density tensor.

        :return: The maximum bond dimension.
        :rtype: int
        """
        return self._A.maximum_bond_dimension()

    def close(self):
        """Restore the process-wide host SVD setting the constructor changed on the cuda backend; harmless to call more than once or on the blas backend."""
        if self._host_svd_previous is not None:
            set_host_svd(self._host_svd_previous)
            self._host_svd_previous = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
