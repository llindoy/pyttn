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

"""TEMPO for a system of several modes, each coupled mode replaced in the system's tree by its own chain of memory legs."""

from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pyttn.ttns import (
    SOP,
    generic_mode,
    matrix_element,
    ntree,
    operator_dictionary,
    sOP,
    site_operator,
    sop_operator,
    system_modes,
    ttn,
)
from pyttn import ttnpp as tp
from pyttn.ttnpp import get_host_svd, set_host_svd
from pyttn.ttnpp import convert_to_dense
from pyttn.simulation.initial_state import InitialState, MixedState, assemble_sum_of_products, initial_state_terms, local_density_matrix
from pyttn.ttns.operators.labelled_Op import lOp
from pyttn.ttns.operators.opLayerExt import OpLayer
from pyttn.ttns.sop import lCSOP, lSOP
from pyttn.ttns.sop.system_information import SystemInfo

from .chain import advance_chain, chain_nodes, chain_topology, host_matrix, raw_product

__all__ = ["TreeTempo"]

# the dense propagator exponentiates the whole system Liouvillian, so it is only offered where that matrix is small; beyond it the Trotterised propagator is the only route
_DENSE_LIMIT = 256


def _interleave(S: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """Reorder a (ket block, bra block) superoperator into one paired leaf of dimension d^2 per mode."""
    n = len(dims)
    shape = list(dims) * 4
    perm = []
    for i in range(n):
        perm += [i, n + i]
    perm = perm + [2 * n + p for p in perm]
    D = int(np.prod(dims)) ** 2
    return np.ascontiguousarray(S.reshape(shape).transpose(perm).reshape(D, D))


def _liouville_propagator(U: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """The paired-Liouville matrix of U rho U^dagger, interleaved onto one leaf of dimension d^2 per mode."""
    return _interleave(np.kron(U, U.conj()), dims)


def _left_superoperator(Op: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """The paired-Liouville matrix of O rho, interleaved onto one leaf of dimension d^2 per mode."""
    identity = np.eye(Op.shape[0], dtype=complex)
    return _interleave(np.kron(Op, identity), dims)


def _dense_operator(op, sysinfo: SystemInfo, labels: Sequence[str]) -> np.ndarray:
    """The dense matrix of a labelled operator over the product basis of ``labels``, in that order."""
    sub = SystemInfo({label: dict(sysinfo[label]) for label in labels})
    raw = sub.build_system_modes(list(labels))
    site_map = raw["primitive_label_to_index"]
    compiled = op.compile(site_map, len(site_map))
    return np.array(convert_to_dense(compiled, raw["system_modes"]), dtype=complex)


class _MemoryChain:
    """One mode's memory chain: its influence coefficients, its difference classes, and its nodes."""

    def __init__(self, label: str, dim: int, svals: np.ndarray, eta: np.ndarray, degeneracy_tol: float):
        self.label = label
        self.dim = dim                                             # the mode's Hilbert dimension
        self.d2 = dim * dim
        self.svals = svals                                         # (dim, nbath) coupling eigenvalues
        self.eta = eta                                             # (nbath, nmemory+) influence coefficients
        pairs = [(a, b) for a in range(dim) for b in range(dim)]
        self.sp = np.array([svals[a] for a, _ in pairs])            # (d2, nbath) ket eigenvalues
        self.sm = np.array([svals[b] for _, b in pairs])            # (d2, nbath) bra eigenvalues
        self.x = self.sp - self.sm

        # the distinct difference vectors, which set the number of terms in the influence operator
        scale = max(degeneracy_tol, 1e-300)
        rounded = np.round(self.x / scale) * scale
        self.xvals, inverse = np.unique(rounded, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        self.branch = [inverse == c for c in range(self.xvals.shape[0])]

        e0 = self.eta[:, 0]
        self.self_factor = np.exp(-np.sum(self.x * (e0 * self.sp - np.conj(e0) * self.sm), axis=1))

        self.mode: List[int] = []                                   # the tree mode index of each leg
        self.backbone: List[int] = []
        self.legs: List[int] = []
        self.roll: List[tuple] = []
        self.cache: Dict[int, object] = {}
        self.copy_operator = None

    def past_factor(self, xc: np.ndarray, m: int) -> np.ndarray:
        """The diagonal exp(-sum_j x_c^j (eta^j_m s+^j - conj(eta^j_m) s-^j)) a leg m steps in the past carries."""
        em = self.eta[:, m]
        y = em * self.sp - np.conj(em) * self.sm
        return np.exp(-(y @ xc))


class _DensePropagator:
    """The system propagator as one dense gate, for a system small enough to exponentiate."""

    def __init__(self, H: np.ndarray, dims: Sequence[int], labels: Sequence[str], dt: float, splitting: str, sysinfo: SystemInfo, ordering: Sequence[str], backend: str):
        from scipy.linalg import expm

        self.full_matrix = _liouville_propagator(expm(-1j * H * dt), dims)
        if splitting == "symmetric":
            self.edge_matrix = _liouville_propagator(expm(-0.5j * H * dt), dims)
            self.first_matrix = self.edge_matrix
        else:
            self.edge_matrix = self.full_matrix
            self.first_matrix = None
        self._labels = list(labels)
        self._dims = [d * d for d in dims]
        self._sysinfo = sysinfo
        self._ordering = list(ordering)
        self._backend = backend

    def _layer(self, matrix: Optional[np.ndarray]) -> list:
        if matrix is None:
            return []
        gate = lOp(np.ascontiguousarray(matrix), self._labels, self._dims)
        return [[gate.resolve(self._sysinfo, self._ordering, backend=self._backend)]]

    def layers(self, which: str) -> list:
        """The gate layers of one of the propagations, each as a list of operators applied together.

        :param which: Which propagation, one of "first", "full" or "edge".
        :type which: str
        :return: The layers, in the order they act.
        :rtype: list[list]
        """
        return self._layer({"first": self.first_matrix, "full": self.full_matrix, "edge": self.edge_matrix}[which])


class _TrotterPropagator:
    """The system propagator as symmetric Trotter gate layers, for a system too large to exponentiate."""

    def __init__(self, generator, sysinfo: SystemInfo, dt: float, order: int, splitting: str, ordering: Sequence[str], backend: str):
        try:
            from pyttn.ttns import TrotterSequence
        except ImportError as exc:
            raise NotImplementedError(
                "The Trotterised propagator needs pyttn.TrotterSequence, which this pyTTN build does "
                "not provide; use propagator='dense' on a system small enough to exponentiate."
            ) from exc

        kwargs = {"order": order, "ordering": list(ordering), "liouville": True, "coefficient": -1j, "backend": backend}
        self._full = TrotterSequence(generator, sysinfo, dt, **kwargs)
        self._edge = TrotterSequence(generator, sysinfo, 0.5 * dt, **kwargs) if splitting == "symmetric" else self._full
        self._first = self._edge if splitting == "symmetric" else None
        # the readout has no dense matrix to fold into the amplitudes, so it propagates a duplicate
        self.full_matrix = None
        self.edge_matrix = None
        self.first_matrix = None

    def layers(self, which: str) -> list:
        """The gate layers of one of the propagations, each as a list of operators applied together.

        :param which: Which propagation, one of "first", "full" or "edge".
        :type which: str
        :return: The layers, in the order they act.
        :rtype: list[list]
        """
        sequence = {"first": self._first, "full": self._full, "edge": self._edge}[which]
        return [] if sequence is None else sequence.operators


class TreeTempo:
    """The TEMPO propagator for a tree-structured system, each coupled mode carrying its own memory chain.

    :param topology: The system's tree topology, one leaf per composite mode.
    :type topology: TopoTree
    :param system_info: The system's Hilbert-space information, whose composite labels are the topology's leaves.
    :type system_info: SystemInfo
    :param generator: The system Hamiltonian, labelled by the system's modes.
    :type generator: lSOP or lCSOP
    :param couplings: The coupling eigenvalues and influence coefficients of every bath, keyed by the mode it couples to, as a list of (eigenvalues, eta) pairs.
    :type couplings: dict[str, list[tuple[np.ndarray, np.ndarray]]]
    :param dt: The time step.
    :type dt: float
    :param nmemory: The number of time steps each chain holds, including the current one; at least three.
    :type nmemory: int
    :param initial_state: The initial state of each mode keyed by label, as a basis index, a state vector or a density matrix, a single one of those for a one-mode system, or a list of (coefficient, {label: entry}) terms the initial state is the sum of.
    :type initial_state: dict[str, int or np.ndarray] or np.ndarray or list[tuple[complex, dict]]
    :param nbond: The largest bond dimension kept when an application is truncated, 0 for uncapped. (Default: 0)
    :type nbond: int, optional
    :param tol: The singular value tolerance used when an application is truncated. (Default: 1e-12)
    :type tol: float, optional
    :param mode: The contraction used to apply the influence functional and the gates. (Default: "zipup")
    :type mode: {"zipup", "cbc"}, optional
    :param degeneracy_tol: Coupling eigenvalue differences closer than this are treated as degenerate. (Default: 1e-12)
    :type degeneracy_tol: float, optional
    :param splitting: How the free propagation is split around the influence functional; "symmetric" is OQuPy's second-order scheme, "first_order" applies a whole step after it. (Default: "symmetric")
    :type splitting: {"symmetric", "first_order"}, optional
    :param retruncate: Whether to retruncate every bond against its true singular values while moving the canonical centre back to each chain's tail after a step. (Default: True)
    :type retruncate: bool, optional
    :param truncation: The criterion an application truncates with; "discarded_norm" is OQuPy's convention. (Default: "singular_values")
    :type truncation: {"singular_values", "discarded_norm"}, optional
    :param relative: Whether tol is relative to the largest singular value for "discarded_norm". (Default: False)
    :type relative: bool, optional
    :param svd: How the truncating decompositions are computed; "randomised" falls back to the exact SVD whenever its result does not meet the truncation criterion, and "gram" truncates the zipup's bonds from the eigendecomposition of each node's Gram matrix. (Default: "exact")
    :type svd: {"exact", "randomised", "gram"}, optional
    :param propagator: How the system is propagated; "auto" takes the dense route whenever the system Liouvillian is small enough to exponentiate. (Default: "auto")
    :type propagator: {"auto", "dense", "trotter"}, optional
    :param order: The order of the symmetric Trotter sequence, for the Trotterised propagator only. (Default: 2)
    :type order: int, optional
    :param propagation: How a propagation is applied; "contraction" contracts a whole-tree operator, "gates" applies each layer to the leg-0 legs and the logical nodes alone through the active-node restriction.  The two measure equally fast - the contraction was never dominated by the memory nodes - and only the contraction honours a non-default truncation criterion, so it is the default and is taken anyway when one is asked for. (Default: "contraction")
    :type propagation: {"gates", "contraction"}, optional
    :param backend: The backend the state and its contractions run on. (Default: "blas")
    :type backend: {"blas", "cuda"}, optional
    :param gpu_threshold: On the cuda backend, a node with fewer tensor elements than this is placed on the host rather than the device; 0 keeps every node on the device. (Default: 0)
    :type gpu_threshold: int, optional
    :param host_svd: On the cuda backend, whether small decompositions run on the host via ``pyttn.set_host_svd`` for the run's duration, restored by :meth:`close`. (Default: True)
    :type host_svd: bool, optional
    :param profile: Whether a step accumulates the wall time of its parts, readable through :attr:`timings`. (Default: False)
    :type profile: bool, optional
    """

    def __init__(
        self,
        topology,
        system_info: SystemInfo,
        generator,
        couplings: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
        dt: float,
        nmemory: int,
        initial_state: Union[Dict[str, np.ndarray], np.ndarray],
        nbond: int = 0,
        tol: float = 1e-12,
        mode: str = "zipup",
        degeneracy_tol: float = 1e-12,
        splitting: str = "symmetric",
        retruncate: bool = True,
        truncation: str = "singular_values",
        relative: bool = False,
        svd: str = "exact",
        propagator: str = "auto",
        order: int = 2,
        propagation: str = "contraction",
        backend: str = "blas",
        gpu_threshold: int = 0,
        host_svd: bool = True,
        profile: bool = False,
    ):
        if nmemory < 3:
            raise ValueError("The TreeTEMPO implemented here expects at least three steps of memory.")
        if not couplings:
            raise ValueError("TreeTempo needs at least one bath.")
        if mode not in ("zipup", "cbc"):
            raise ValueError("The contraction mode must be either 'zipup' or 'cbc'.")
        if truncation not in ("singular_values", "discarded_norm"):
            raise ValueError("The truncation must be either 'singular_values' or 'discarded_norm'.")
        if svd not in ("exact", "randomised", "gram"):
            raise ValueError("The svd must be 'exact', 'randomised' or 'gram'.")
        if splitting not in ("symmetric", "first_order"):
            raise ValueError("The splitting must be either 'symmetric' or 'first_order'.")
        if backend not in ("blas", "cuda"):
            raise ValueError("The backend must be either 'blas' or 'cuda'.")
        if propagator not in ("auto", "dense", "trotter"):
            raise ValueError("The propagator must be one of 'auto', 'dense' or 'trotter'.")
        if propagation not in ("gates", "contraction"):
            raise ValueError("The propagation must be either 'gates' or 'contraction'.")

        self._system_info = system_info
        self._nmemory = int(nmemory)
        self._dt = float(dt)
        self._nbond = int(nbond)
        self._tol = float(tol)
        self._mode = getattr(tp.eval_mode, mode)
        self._trunc_mode = getattr(tp.truncation_mode, truncation + "_truncation")
        self._relative = bool(relative)
        self._retruncate = bool(retruncate)
        self._splitting = splitting
        self._backend = backend
        self._gpu_threshold = int(gpu_threshold) if backend == "cuda" else 0
        self._host_svd_previous = None
        if backend == "cuda":
            self._host_svd_previous = bool(get_host_svd())
            set_host_svd(bool(host_svd))
        self._tp = tp if backend == "blas" else tp.cuda

        self._system_labels = list(topology.leaf_order())
        for label in couplings:
            if label not in self._system_labels:
                raise ValueError(f"The coupled mode '{label}' is not a leaf of the system topology.")
        self._dims = {label: int(system_info.local_dim(label)) for label in self._system_labels}

        self._chains: Dict[str, _MemoryChain] = {}
        for label, baths in couplings.items():
            dim = self._dims[label]
            svals = np.array([np.real(np.asarray(s, dtype=complex)) for s, _ in baths]).T
            if svals.shape[0] != dim:
                raise ValueError(f"The coupling eigenvalues of mode '{label}' do not match its dimension {dim}.")
            eta = np.array([np.asarray(e, dtype=complex)[: self._nmemory] for _, e in baths])
            if eta.shape[1] < self._nmemory:
                raise ValueError("Not enough influence coefficients for the requested memory: need nmemory of them.")
            self._chains[label] = _MemoryChain(label, dim, svals, eta, degeneracy_tol)

        # only the whole-tree contraction threads the truncation criterion through to its decompositions
        self._gate_propagation = propagation == "gates" and truncation == "singular_values" and not relative
        self._profile = bool(profile)
        self._timings = dict.fromkeys(("advance", "copy", "influence", "truncate", "propagate", "centre"), 0.0)
        self._propagator_ops: Dict[str, list] = {}

        self._build_tree(topology)
        self._build_modes()
        self._build_propagator(generator, propagator, order)
        self._nstep = 0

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
        self._spare = None
        self._readout = None
        self._probe = None
        self._trace_probe = None
        self._readout_cache = {}
        self._build_state(initial_state)

    # ---------------------------------------------------------------- topology

    def _build_tree(self, topology):
        """extend the system topology with every coupled mode's leaf replaced by its memory chain."""
        tree = topology.tree
        leaf_paths = {tuple(path): label for path, label in zip(tree.leaf_indices(), topology.leaf_order())}
        if tree.root().is_leaf():
            leaf_paths = {(): topology.leaf_order()[0]}

        self._labels: List[str] = []
        self._chain_base: Dict[str, tuple] = {}

        def extend(node, path, extended) -> str:
            """The subtree's topology string, recording where each chain's root lands in the extended tree."""
            if node.is_leaf():
                label = leaf_paths[tuple(path)]
                dim = self._dims[label]
                if label in self._chains:
                    self._chain_base[label] = tuple(extended)
                    self._labels.append(label)
                    self._labels.extend(self._past_label(label, m) for m in range(1, self._nmemory))
                    return chain_topology(self._nmemory, dim * dim)
                self._labels.append(label)
                return "(%d)" % (dim * dim)
            if node.size() == 1:
                # a node with a single child carries no leg and no branching, so it is spliced out
                return extend(node.at([0]), list(path) + [0], extended)
            children = "".join(extend(node.at([i]), list(path) + [i], list(extended) + [i]) for i in range(node.size()))
            return "(1" + children + ")"

        self._topology_string = extend(tree.root(), [], [])
        self._tree = ntree(self._topology_string)
        if self._tree.nleaves() != len(self._labels):
            raise RuntimeError("The extended topology and its labels disagree; this is a bug.")

    @staticmethod
    def _past_label(label: str, m: int) -> str:
        """The label of the leg holding a mode's index m steps in the past."""
        return "%s__t%d" % (label, m)

    def _build_modes(self):
        """One mode per leaf of the extended tree, and the leg dimensions the operators are built from."""
        self._index = {label: i for i, label in enumerate(self._labels)}
        self._nmodes = len(self._labels)
        self._sysinf = system_modes(self._nmodes)
        for label, i in self._index.items():
            if label in self._chains:
                dim = self._chains[label].d2
            elif "__t" in label:
                dim = self._chains[label.split("__t")[0]].d2
            else:
                dim = self._dims[label] ** 2
            self._sysinf[i] = generic_mode(dim)
        for chain in self._chains.values():
            chain.mode = [self._index[chain.label]] + [self._index[self._past_label(chain.label, m)] for m in range(1, self._nmemory)]

    def _propagator_operators(self, which: str) -> list:
        """The gate layers of a propagation as tree tensor network operators, built once and reused."""
        if which not in self._propagator_ops:
            built = []
            for ops in self._propagator.layers(which):
                layer = OpLayer(dtype=np.complex128, backend=self._backend)
                for op in ops:
                    layer.append(op)
                built.append(layer.build(self._A))
            self._propagator_ops[which] = built
        return self._propagator_ops[which]

    def _propagate(self, which: str):
        """Apply one of the propagations, either as gates or as a whole-tree contraction."""
        if self._gate_propagation:
            # force_ttno keeps a one or two body layer out of the specialised in-place paths, which ignore the active-node restriction and walk between the chains instead
            for ops in self._propagator.layers(which):
                self._A.set_orthogonality_centre(0)
                self._A.apply_operators(ops, mode=self._mode, tol=self._tol, nbond=self._nbond, force_ttno=True)
            return
        for op in self._propagator_operators(which):
            self._contract(op)

    def _build_propagator(self, generator, propagator: str, order: int):
        """The dense or Trotterised system propagator over the leg-0 legs and the uncoupled leaves."""
        dims = [self._dims[label] for label in self._system_labels]
        dsq = int(np.prod(dims)) ** 2
        if propagator == "auto":
            propagator = "dense" if dsq <= _DENSE_LIMIT else "trotter"
        if propagator == "dense" and dsq > _DENSE_LIMIT:
            raise ValueError(
                f"The dense propagator needs a system Liouvillian of at most {_DENSE_LIMIT} elements per side, "
                f"but this system has {dsq}; use propagator='trotter'."
            )
        self._propagator_kind = propagator
        if propagator == "dense":
            H = _dense_operator(generator, self._system_info, self._system_labels)
            self._propagator = _DensePropagator(H, dims, self._system_labels, self._dt, self._splitting, self._system_info, self._labels, self._backend)
        else:
            self._propagator = _TrotterPropagator(generator, self._system_info, self._dt, order, self._splitting, self._labels, self._backend)

    def _copy_operator(self, chain: _MemoryChain):
        """The operator copying a chain's current index onto its fresh leg, leg 1 keeping the index the influence functional pairs with."""
        if chain.copy_operator is None:
            ops = operator_dictionary(self._nmodes, backend=self._backend)
            H = SOP(self._nmodes)
            for v in range(chain.d2):
                M0 = np.zeros((chain.d2, chain.d2), dtype=complex)
                M0[v, 0] = 1.0
                M1 = np.zeros((chain.d2, chain.d2), dtype=complex)
                M1[v, v] = 1.0
                pname, qname = "%s_c%d" % (chain.label, v), "%s_k%d" % (chain.label, v)
                ops.insert(chain.mode[0], pname, self._matrix_op(M0, chain.mode[0]))
                ops.insert(chain.mode[1], qname, self._matrix_op(M1, chain.mode[1]))
                H += sOP(pname, chain.mode[0]) * sOP(qname, chain.mode[1])
            chain.copy_operator = sop_operator(H, self._A, self._sysinf, ops)
        return chain.copy_operator

    def _normalise_initial_state(self, initial_state) -> List[Tuple[complex, Dict[str, np.ndarray]]]:
        """Coerce an initial state into a list of (coefficient, {label: density matrix}) terms, one entry per system mode in each term."""
        if isinstance(initial_state, (InitialState, MixedState, dict)):
            return initial_state_terms(initial_state, self._system_labels, self._dims)
        terms = initial_state if isinstance(initial_state, list) else [(1.0, initial_state)]
        normalised = []
        for coefficient, entries in terms:
            if not isinstance(entries, dict):
                if len(self._system_labels) != 1:
                    raise ValueError("A single initial local state is only accepted for a one-mode system; pass a dict keyed by mode label.")
                entries = {self._system_labels[0]: entries}
            missing = [label for label in self._system_labels if label not in entries]
            if missing:
                raise ValueError(f"No initial state was given for the modes {missing}.")
            normalised.append((complex(coefficient), {label: local_density_matrix(entries[label], self._dims[label], label) for label in self._system_labels}))
        return normalised

    def _leaf_vectors(self, rho: Dict[str, np.ndarray]) -> List[np.ndarray]:
        """One term's product state: each mode's vectorised density matrix on its leg 0, the vacuum on every past leg."""
        vectors = []
        for label in self._labels:
            if "__t" in label:
                dim = self._chains[label.split("__t")[0]].d2
                v = np.zeros(dim, dtype=complex)
                v[0] = 1.0
                vectors.append(v)
            else:
                dim = self._dims[label]
                if rho[label].shape != (dim, dim):
                    raise ValueError(f"The initial density matrix of mode '{label}' has shape {rho[label].shape}, not ({dim}, {dim}).")
                vectors.append(rho[label].reshape(-1))
        return vectors

    def _build_state(self, initial_state):
        """The initial state: a sum of products of vectorised density matrices, the opening half step, and each chain's self interaction."""
        self._initial_state_terms = self._normalise_initial_state(initial_state)
        # bond matrix collapsing would merge nodes and break the one-leg-per-node pattern the roll relies on
        ttn_kwargs = {"collapse_bond_matrices": False}
        if len(self._initial_state_terms) == 1:
            self._A = ttn(self._tree, dtype=complex, backend=self._backend, **ttn_kwargs)
            self._A.set_product([np.ascontiguousarray(v) for v in self._leaf_vectors(self._initial_state_terms[0][1])], random_internal=False)
        else:
            terms = [(coefficient, dict(zip(self._labels, self._leaf_vectors(rho)))) for coefficient, rho in self._initial_state_terms]
            options = {"mode": self._mode, "tol": self._tol, "nbond": self._nbond, "truncation_mode": self._trunc_mode, "relative_truncation": self._relative, "minimum_truncated_bond": 1}
            self._A = assemble_sum_of_products(self._tree, self._labels, terms, backend=self._backend, ttn_kwargs=ttn_kwargs, options=options)
        if self._gpu_threshold:
            self._A.gpu_threshold = self._gpu_threshold
        self._A.truncation_mode = self._trunc_mode
        self._A.minimum_truncated_bond = 1

        for chain in self._chains.values():
            chain.backbone, chain.legs, chain.roll = chain_nodes(self._A, self._nmemory, self._chain_base[chain.label])

        self._propagate("first")
        for chain in self._chains.values():
            self._apply_diagonal(chain.mode[0], chain.self_factor)
        self._A.set_orthogonality_centre(self._last_backbone())

    def reset(self, initial_state) -> None:
        """Rebuild the state from a new initial state, which is only possible before the first step.

        :param initial_state: The new initial state, in any form the constructor accepts
        :type initial_state: InitialState or MixedState or dict or list[tuple[complex, dict]]

        :raises RuntimeError: If the propagator has already been stepped
        """
        if self._nstep != 0:
            raise RuntimeError(f"This propagator has already taken {self._nstep} steps, so its initial state can no longer be replaced; build a new one instead.")
        self._spare = None
        self._readout = None
        self._probe = None
        self._trace_probe = None
        self._readout_cache = {}
        self._build_state(initial_state)

    def _small_system(self) -> bool:
        """Return whether the readout is cheaper through the dense density matrix, which needs a dense closing step and few probes."""
        return self._propagator.edge_matrix is not None and int(np.prod([self._dims[label] ** 2 for label in self._system_labels])) <= 16

    def _last_backbone(self) -> int:
        """The node the canonical centre rests at between steps, the last chain's last backbone node."""
        return list(self._chains.values())[-1].backbone[-1]

    def _apply_diagonal(self, mode: int, diag: np.ndarray):
        """Multiply a leg by a diagonal matrix in place."""
        op = site_operator(np.ascontiguousarray(np.diag(diag).astype(np.complex128)), optype="matrix", mode=mode, backend=self._backend)
        self._A.apply_operator(op)

    def _diag_op(self, diag: np.ndarray, mode: int):
        return site_operator(np.ascontiguousarray(np.diag(diag).astype(np.complex128)), optype="matrix", mode=mode, backend=self._backend)

    def _matrix_op(self, M: np.ndarray, mode: int):
        return site_operator(np.ascontiguousarray(M.astype(np.complex128)), optype="matrix", mode=mode, backend=self._backend)

    def _influence_operator(self, chain: _MemoryChain, nactive: int):
        """The influence functional of one chain, as a sum over the distinct coupling difference vectors of products of diagonal factors."""
        if nactive in chain.cache:
            return chain.cache[nactive]

        ops = operator_dictionary(self._nmodes, backend=self._backend)
        H = SOP(self._nmodes)
        for c, (xc, sel) in enumerate(zip(chain.xvals, chain.branch)):
            head = np.where(sel, 1.0, 0.0).astype(complex) * chain.self_factor
            name = "%s_h%d" % (chain.label, c)
            ops.insert(chain.mode[0], name, self._diag_op(head, chain.mode[0]))
            term = sOP(name, chain.mode[0])
            for m in range(1, nactive):
                fname = "%s_f%d" % (chain.label, c)
                ops.insert(chain.mode[m], fname, self._diag_op(chain.past_factor(xc, m), chain.mode[m]))
                term = term * sOP(fname, chain.mode[m])
            H += term
        op = sop_operator(H, self._A, self._sysinf, ops)
        chain.cache[nactive] = op
        return op

    def _contract(self, op):
        """Apply a sum-of-products operator to the state in one truncated contraction."""
        expr = self._expr
        expr.clear_terms()
        expr += self._tp.sop_ttn_contraction_complex(op, self._A)

        if self._spare is None:
            result = expr.evaluate()
        else:
            expr.evaluate(self._spare)
            result = self._spare
        self._spare = self._A
        self._A = result
        self._A.truncation_mode = self._trunc_mode
        self._A.minimum_truncated_bond = 1

    def _clock(self):
        """The wall clock a profiled step reads, or None when profiling is off."""
        if not self._profile:
            return None
        return perf_counter()

    def _tick(self, key: str, start):
        """Charge the time since ``start`` to one part of the step."""
        if start is not None:
            self._timings[key] += perf_counter() - start

    def step(self):
        """Advance every chain and the system by one time step."""
        nactive = min(self._nstep + 2, self._nmemory)

        # the previous index has to reach the fresh leg before the propagation, so that leg 1 keeps the record of the previous time while leg 0 carries the state the difference class is read from
        for chain in self._chains.values():
            mark = self._clock()
            self._A.set_orthogonality_centre(chain.backbone[-1])
            self._tick("centre", mark)
            mark = self._clock()
            advance_chain(self._A, chain.backbone, chain.legs, chain.roll, chain.d2, self._backend)
            self._tick("advance", mark)
            mark = self._clock()
            self._contract(self._copy_operator(chain))
            self._tick("copy", mark)

        mark = self._clock()
        self._propagate("full")
        self._tick("propagate", mark)

        for chain in self._chains.values():
            mark = self._clock()
            self._A.set_orthogonality_centre(chain.legs[self._nmemory - 1])
            self._tick("centre", mark)
            mark = self._clock()
            self._contract(self._influence_operator(chain, nactive))
            self._tick("influence", mark)

        # moving the centre back to each chain's tail, where the next fold needs it, retruncates every bond on the way against its true singular values
        for chain in self._chains.values():
            mark = self._clock()
            if self._retruncate:
                self._A.set_orthogonality_centre(chain.backbone[-1], tol=self._tol, nchi=self._nbond)
            else:
                self._A.set_orthogonality_centre(chain.backbone[-1])
            self._tick("truncate", mark)
        self._nstep += 1

    def _bond_one_state(self) -> ttn:
        """A fresh bond-one state on the run's topology, used to build readout probes."""
        return ttn(ntree(self._topology_string), collapse_bond_matrices=False, dtype=complex, backend=self._backend)

    def _probe_state(self, system_vectors: Dict[str, np.ndarray]) -> ttn:
        """A product probe with the given vector on each system leg and the all ones vector on every past leg."""
        vectors = []
        for label in self._labels:
            if "__t" in label:
                vectors.append(np.ones(self._chains[label.split("__t")[0]].d2, dtype=complex))
            else:
                vectors.append(system_vectors[label])
        return raw_product(self._bond_one_state(), self._tree.leaf_indices(), vectors, self._backend)

    def _overlap(self, probe: ttn, state: ttn) -> complex:
        if self._readout is None:
            self._readout = matrix_element(probe, nbuffers=1)
        return self._readout(probe, state)

    def _evaluate(self, op, state: ttn) -> ttn:
        """Apply an operator to a state in one truncated contraction, leaving the state alone and returning the result."""
        expr = self._tp.ttnExpression_complex()
        expr.mode = self._mode
        expr.nbond = self._nbond
        expr.tol = self._tol
        expr.truncation_mode = self._trunc_mode
        expr.relative_truncation = self._relative
        expr.minimum_truncated_bond = 1
        expr.decomposition_mode = self._expr.decomposition_mode
        expr.operator_weights = False
        expr.tree_zipup = self._expr.tree_zipup
        expr.truncation_sweep = self._expr.truncation_sweep
        expr += self._tp.sop_ttn_contraction_complex(op, state)
        result = expr.evaluate()
        result.truncation_mode = self._trunc_mode
        result.minimum_truncated_bond = 1
        return result

    def _edge_state(self) -> ttn:
        """The state with the propagation the readout closes with applied to it, cached for the current step."""
        if self._readout_cache.get("edge", (None,))[0] != self._nstep:
            state = self._A
            for op in self._propagator_operators("edge"):
                state = self._evaluate(op, state)
            self._readout_cache["edge"] = (self._nstep, state)
        return self._readout_cache["edge"][1]

    def rho(self) -> np.ndarray:
        """The system density matrix at the current time.

        :return: The density matrix, in the product basis of the system's modes taken in the order of :attr:`system_labels`, which is the leaf order of the topology the run was built from.
        :rtype: np.ndarray
        """
        dims = [self._dims[label] for label in self._system_labels]
        dsys = int(np.prod(dims))
        if dsys * dsys > _DENSE_LIMIT:
            raise ValueError(f"The dense density matrix of this system has {dsys * dsys} elements, beyond the {_DENSE_LIMIT} this readout allows; use expect().")

        if self._probe is None:
            self._probe = []
            for index in np.ndindex(*[d * d for d in dims]):
                vectors = {}
                for label, i, d in zip(self._system_labels, index, dims):
                    e = np.zeros(d * d, dtype=complex)
                    e[i] = 1.0
                    vectors[label] = e
                self._probe.append(self._probe_state(vectors))

        # the dense propagator's closing step is a matrix, so it multiplies the amplitudes instead of being applied to a second tree
        state = self._A if self._propagator.edge_matrix is not None else self._edge_state()
        v = np.array([self._overlap(p, state) for p in self._probe])
        if self._propagator.edge_matrix is not None:
            v = self._propagator.edge_matrix @ v

        n = len(dims)
        v = v.reshape([x for d in dims for x in (d, d)])
        v = v.transpose(list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2)))
        return v.reshape(dsys, dsys)

    def expect(self, op, labels: Optional[Sequence[str]] = None) -> complex:
        """The expectation value of a system operator at the current time.

        :param op: The operator, as a labelled operator, as a dict of dense matrices keyed by mode label, or as a dense matrix over ``labels``.
        :type op: lSOP or lCSOP or dict[str, np.ndarray] or np.ndarray
        :param labels: The modes a dense matrix acts on, in its own index order.
        :type labels: Sequence[str], optional
        :return: The expectation value.
        :rtype: complex
        """
        small = self._small_system()
        if isinstance(op, dict):
            labels = self._system_labels if small else [label for label in self._system_labels if label in op]
            matrix = np.array([[1.0]], dtype=complex)
            for label in labels:
                matrix = np.kron(matrix, np.asarray(op.get(label, np.eye(self._dims[label])), dtype=complex))
        elif isinstance(op, np.ndarray):
            if labels is None:
                raise ValueError("A dense operator needs the labels of the modes it acts on.")
            labels = list(labels)
            matrix = np.asarray(op, dtype=complex)
        else:
            labels = self._system_labels if small else [label for label in self._system_labels if label in op.sites() or any(p in op.sites() for p in self._system_info.primitive_labels(label))]
            matrix = _dense_operator(op, self._system_info, labels)

        if small and labels == self._system_labels:
            if self._readout_cache.get("rho", (None,))[0] != self._nstep:
                self._readout_cache["rho"] = (self._nstep, self.rho())
            return complex(np.trace(matrix @ self._readout_cache["rho"][1]))

        dims = [self._dims[label] for label in labels]
        gate = lOp(np.ascontiguousarray(_left_superoperator(matrix, dims)), labels, [d * d for d in dims])
        layer = OpLayer(dtype=np.complex128, backend=self._backend)
        layer.append(gate.resolve(self._system_info, self._labels, backend=self._backend))
        state = self._evaluate(layer.build(self._A), self._edge_state())

        return self._overlap(self.trace_state, state)

    @property
    def time(self) -> float:
        """The time the state has been propagated to; a freshly built propagator is already at one step rather than zero.

        :return: The current time.
        :rtype: float
        """
        return (self._nstep + 1) * self._dt

    @property
    def dt(self) -> float:
        """The time step this propagator advances by.

        :return: The time step.
        :rtype: float
        """
        return self._dt

    @property
    def state(self) -> ttn:
        """The current tensor network state: the raw augmented amplitude tensor, not the physical density matrix.

        :return: The state.
        :rtype: ttn
        """
        return self._A

    @property
    def initial_state(self) -> Union[Dict[str, np.ndarray], List[Tuple[complex, Dict[str, np.ndarray]]]]:
        """The initial density matrix of every system mode keyed by label for a single product, or the (coefficient, {label: matrix}) terms for a sum.

        :return: The initial density matrices, or the initial state's terms.
        :rtype: dict[str, np.ndarray] or list[tuple[complex, dict[str, np.ndarray]]]
        """
        if len(self._initial_state_terms) == 1:
            return dict(self._initial_state_terms[0][1])
        return [(coefficient, dict(rho)) for coefficient, rho in self._initial_state_terms]

    def initial_expectation(self, op: Union[Dict[str, np.ndarray], "lSOP", "lCSOP"]) -> complex:
        """The exact expectation value of a system operator on the initial state at t = 0, from :attr:`initial_state` rather than the propagated state.

        :param op: The operator, as a dict of dense matrices keyed by mode label, or as a labelled operator.
        :type op: dict[str, np.ndarray] or lSOP or lCSOP
        :return: The expectation value.
        :rtype: complex
        """
        if isinstance(op, dict):
            return sum(weight * self._product_expectation(op, local) for weight, local in self._initial_state_terms)

        labelled = op.expand() if isinstance(op, lCSOP) else op
        total = complex(0.0)
        for weight, local in self._initial_state_terms:
            for term in labelled.expr:
                term_labels = [label for label in self._system_labels if label in {labelled.index_to_label[o.mode] for o in term.ops}]
                if not term_labels:
                    total += weight * complex(term.coeff) * self._trace_product(self._system_labels, local)
                    continue
                matrix = _dense_operator(lSOP(term, labelled.index_to_label), self._system_info, term_labels)
                rho = np.array([[1.0]], dtype=complex)
                for label in term_labels:
                    rho = np.kron(rho, local[label])
                untouched = [label for label in self._system_labels if label not in term_labels]
                total += weight * complex(np.trace(rho @ matrix)) * self._trace_product(untouched, local)
        return total

    def _trace_product(self, labels: Sequence[str], local: Dict[str, np.ndarray]) -> complex:
        """The product of tr(rho_l) over the given labels."""
        value = complex(1.0)
        for label in labels:
            value *= complex(np.trace(local[label]))
        return value

    def _product_expectation(self, op: Dict[str, np.ndarray], local: Dict[str, np.ndarray]) -> complex:
        """The expectation of a {label: matrix} product operator on one product term of the initial state."""
        value = complex(1.0)
        for label in self._system_labels:
            rho = local[label]
            if label in op:
                value *= complex(np.trace(rho @ np.asarray(op[label], dtype=complex)))
            else:
                value *= complex(np.trace(rho))
        return value

    @property
    def propagator_kind(self) -> str:
        """Which system propagator the run uses, "dense" or "trotter".

        :return: The propagator's name.
        :rtype: str
        """
        return self._propagator_kind

    @property
    def maximum_bond_dimension(self) -> int:
        """The largest bond dimension currently carried by the state.

        :return: The maximum bond dimension.
        :rtype: int
        """
        return self._A.maximum_bond_dimension()

    def head_bond_dimension(self, label: str) -> int:
        """The bond between a chain's head node and the node holding the leg one step further into the past.

        :param label: The mode whose chain to measure.
        :type label: str
        :return: The bond dimension.
        :rtype: int
        """
        chain = self._chains[label]
        return host_matrix(self._A[chain.backbone[1]].as_matrix(), self._backend).shape[1]

    @property
    def system_labels(self) -> List[str]:
        """The system's modes in the order :meth:`rho` takes their product basis.

        :return: The labels, in the leaf order of the topology the run was built from.
        :rtype: list[str]
        """
        return list(self._system_labels)

    @property
    def topology(self):
        """The topology the state lives on, the system's tree with each coupled mode's leaf replaced by its memory chain.

        :return: The labelled topology.
        :rtype: TopoTree
        """
        from pyttn.ttns.ttns.topology_tree import TopoTree

        return TopoTree(ntree(self._topology_string), list(self._labels))

    @property
    def site_map(self) -> Dict[str, int]:
        """The mode index of every leaf of the state's tree, the memory legs included.

        :return: The map from leaf label to mode index.
        :rtype: dict[str, int]
        """
        return dict(self._index)

    @property
    def system_modes(self):
        """The mode information of the state's tree, one mode per leaf.

        :return: The modes.
        :rtype: system_modes
        """
        return self._sysinf

    @property
    def trace_state(self) -> ttn:
        """The product state whose overlap with the state is the trace of the density matrix, the identity on every system leg and the all ones vector on every memory leg.

        :return: The trace state.
        :rtype: ttn
        """
        if self._trace_probe is None:
            vectors = {label: np.identity(self._dims[label], dtype=complex).reshape(-1) for label in self._system_labels}
            self._trace_probe = self._probe_state(vectors)
        return self._trace_probe

    @property
    def timings(self) -> dict:
        """The wall time each part of a step has taken so far, accumulated only when the run was built with ``profile=True``.

        :return: Seconds spent moving the canonical centre, advancing chains, copying, applying the influence functional, truncating, and propagating the system.
        :rtype: dict
        """
        return dict(self._timings)

    def randomised_statistics(self) -> dict:
        """Counts from the randomised decomposition over the run so far: accepted, declined to the exact SVD, rank increases, and requests that were not eligible.

        :return: The statistics dictionary.
        :rtype: dict
        """
        return dict(self._expr.randomised_statistics())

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
