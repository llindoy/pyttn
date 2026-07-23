# This files is part of the pyttn package.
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

import abc
from typing import List, Optional, Union

import numpy as np

from pyttn.linalg import Matrix
from pyttn.ttnpp import ttn_complex

try:
    from pyttn.ttnpp import ttn_real

    _real_ttn_import = True
except ImportError:
    _real_ttn_import = False

try:
    from pyttn.ttnpp.cuda import ttn_complex as ttn_complex_cuda

    _cuda_import = True
    if _real_ttn_import:
        from pyttn.ttnpp.cuda import ttn_real as ttn_real_cuda
except ImportError:
    _cuda_import = False

from .ntreeExt import ntree
from .topology_tree import TopoTree

# Every accessor below is named to avoid colliding with ttn's own (int/path-indexed)
# API (dim, node, at, ...) - these classes are real ttn subclasses (see module
# docstring below), so any name clash would silently shadow existing behaviour
# relied on elsewhere (matrix_element, tdvp, dmrg, ...).


def _reflect_topology(state) -> ntree:
    """Build a fresh ntree matching a live ttn's *current* structure - leaf values are
    physical dimensions, non-leaf values are current bond dimensions (hrank) to their
    parent (the same convention ``ttn``'s own topology ntrees use everywhere else).

    Structure (is_leaf/children) is read via the node-wrapper API (``node``/``child``);
    tensor dims are read via ``at(path)`` instead of chaining ``.data()`` off a node-wrapper
    result - pybind11 does not keep a node-wrapper's underlying reference valid once the
    wrapper itself is garbage collected, which a chained ``node(...).data()`` call triggers
    immediately (no other reference survives the expression) - reading dims via a fresh
    ``at(path)`` call every time sidesteps this entirely.
    """

    def value_at(path, is_leaf):
        d = state.at(path)
        return d.dimen(False) if is_leaf else d.hrank(False)

    root_node = state.node(0)
    tree = ntree(str(value_at([], root_node.is_leaf())))

    def build(live_n, path, t_n):
        n_children = len(live_n)
        for i in range(n_children):
            child = live_n.child(i)
            child_path = path + [i]
            t_n.insert(value_at(child_path, child.is_leaf()))
            new_t_n = t_n[t_n.size() - 1]
            build(child, child_path, new_t_n)

    build(root_node, [], tree.root())
    return tree


def _bump_capacity(topology_tree: ntree, max_chi: Union[int, dict], skip_paths: Optional[set] = None) -> ntree:
    """Deep copy of ``topology_tree`` with every non-leaf value raised to at least
    ``max_chi`` (uniform int) or ``max_chi[path]`` (a ``{path: chi}`` dict, path as a tuple)."""
    skip_paths = skip_paths or set()
    new_tree = ntree(topology_tree)
    for node in new_tree.dfs():
        if node.is_leaf():
            continue
        path = tuple(node.index())
        if path in skip_paths:
            continue
        if isinstance(max_chi, dict):
            if path in max_chi:
                node.value = max(node.value, max_chi[path])
        else:
            node.value = max(node.value, max_chi)
    return new_tree


class _ViewMixin:
    """Adds topology-aware, label-based accessors on top of a concrete ttn subclass.

    Mixed into :class:`TTNViewComplex`/:class:`TTNViewReal` (and their cuda
    counterparts) - see :class:`TTNView` for the user-facing factory.
    """

    def __init__(self, *args, topology: Optional[TopoTree] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if topology is not None and self.nmodes() != len(topology.leaf_order()):
            raise ValueError(f"state/topology mismatch: state has {self.nmodes()} modes but topology has {len(topology.leaf_order())} leaves.")
        # Stored *unreconciled* - reconciliation is done lazily by the `topology` property
        # below, not eagerly here. Two independent reasons: (1) ttn construction
        # unconditionally collapses single-child internal nodes (e.g. a "basis rotation"
        # node with exactly one child - a completely standard mlmctdh_tree(...,
        # basis_nodes_dims) shape), regardless of collapse_bond_matrices, which would
        # desync a topology recorded at construction time; (2) merely *traversing* the tree
        # structure via node(0)/child(i) - even read-only, even with no .data() access at
        # all - has been observed to silently break ttn.norm() on a non-orthogonalised tree
        # afterwards (a subtree/orthogonality-cache side effect in the C++ layer, not
        # something under our control) - so this traversal must not happen on every
        # construction (e.g. every result of `a @ b`, every copy/deepcopy) "just in case"
        # label-based access is later needed; only do it once something here actually asks
        # for the labelling.
        self._raw_topology = topology
        self._reconciled_topology: Optional[TopoTree] = None

    @property
    def topology(self) -> Optional[TopoTree]:
        """The :class:`TopoTree` describing this state's current tree structure, labelled.

        Reconciled (and cached) against the live tree structure on first access - see the
        note in ``__init__`` for why this must be lazy rather than eager.
        """
        if self._raw_topology is None:
            return None
        if self._reconciled_topology is None:
            self._reconciled_topology = TopoTree(_reflect_topology(self), list(self._raw_topology.leaf_order()))
        return self._reconciled_topology

    @topology.setter
    def topology(self, value: Optional[TopoTree]) -> None:
        self._raw_topology = value
        self._reconciled_topology = None

    @property
    def leaf_labels(self) -> List[str]:
        """Leaf labels, in the tree's own traversal (mode) order."""
        return self.topology.leaf_order()

    def mode_index(self, label: str) -> int:
        """The mode index (0-indexed, tree traversal order) of a leaf label."""
        return self.topology.site_map()[label]

    def leaf_path(self, label: str) -> List[int]:
        """The path (child indices from the root) to a leaf label."""
        return self.topology.leaf_paths()[label]

    def leaf_dim(self, label: str) -> int:
        """The local Hilbert space dimension of a leaf label."""
        return self.dim(self.mode_index(label))

    def __copy__(self):
        # the inherited ttn_complex/ttn_real __copy__ (if any) always reconstructs the
        # *registered* base type, silently dropping the Python subclass and .topology -
        # go through the copy constructor via type(self) instead to preserve both.
        return type(self)(self, topology=self.topology)

    def __deepcopy__(self, memo):
        topology_copy = TopoTree(ntree(self.topology.tree), list(self.topology.leaf_order())) if self.topology is not None else None
        return type(self)(self, topology=topology_copy)

    def leaf_node(self, label: str):
        """The :class:`ttnNode` (child/is_leaf-aware wrapper) at a leaf label."""
        n = self.node(0)
        for i in self.leaf_path(label):
            n = n.child(i)
        return n

    def leaf_tensor(self, label: str) -> Matrix:
        """The matricised tensor (upwards bond x product of downward bonds) at a leaf label."""
        return self.at(self.leaf_path(label)).as_matrix()

    def set_leaf_tensor(self, label: str, value: Union[Matrix, np.ndarray]) -> None:
        """Set the matricised tensor at a leaf label."""
        self.at(self.leaf_path(label)).set_matrix(value)

    def __rmatmul__(self, op):
        # the inherited ttn_complex/ttn_real __rmatmul__ constructs its *result* as a
        # plain, unregistered instance of the base type (it has no notion of the Python
        # subclass) - re-wrap it so `result = op @ view` still carries .topology/leaf_*.
        result = super().__rmatmul__(op)
        return type(self)(result, topology=self.topology)

    def __imatmul__(self, op):
        # despite being the augmented-assignment operator, the inherited __imatmul__ does
        # not mutate self in place either - it returns a new, plain-base-type instance that
        # Python then rebinds the variable to (`view @= op` is `view = view.__imatmul__(op)`)
        # - re-wrap for the same reason as __rmatmul__ above.
        result = super().__imatmul__(op)
        return type(self)(result, topology=self.topology)

    def set_max_bond_dimension(self, max_chi: Union[int, dict], skip_paths: Optional[set] = None) -> None:
        """Increase the maximum bond dimension (capacity) of internal bonds, preserving all
        currently-set tensor data (and the current orthogonality centre, if any).

        Bond dimensions are never *decreased* below their current value; leaves' physical
        dimensions are never changed. Since ``ttn`` has no way to grow capacity in place
        (:meth:`resize` always clears the tensor network first), this snapshots every
        tensor, rebuilds the tree with the enlarged capacity, then restores the snapshot -
        entirely on the Python side, no C++ changes needed.

        :param max_chi: Either a single int (uniform target for every internal bond) or a
            dict mapping a node path (tuple of child indices from the root) to its own
            target capacity.
        :param skip_paths: Paths to leave untouched (only meaningful when ``max_chi`` is an int).
        """
        current_topology = _reflect_topology(self)

        snapshot = {}

        def collect(n, path):
            # tensor data read via at(path), not chained off the node-wrapper `n` - see
            # _reflect_topology's docstring for why.
            d = self.at(path)
            snapshot[tuple(path)] = np.array(d.as_matrix(), copy=True)
            n_children = len(n)
            for i in range(n_children):
                child = n.child(i)
                collect(child, path + [i])

        root_node = self.node(0)
        collect(root_node, [])

        new_capacity = _bump_capacity(current_topology, max_chi, skip_paths)

        ortho = self.orthogonality_centre() if self.has_orthogonality_centre() else None
        # collapse_bond_matrices=False: current_topology/new_capacity already exactly
        # describe the (possibly mirrored-branch, e.g. ttndo) live structure - the default
        # collapsing pass can restructure identical sibling branches asymmetrically, which
        # would desync it from `snapshot`.
        self.resize(current_topology, new_capacity, purification=self.is_purification(), ttndo=self.is_ttndo(), collapse_bond_matrices=False)

        for path, mat in snapshot.items():
            self.at(list(path)).set_matrix(mat)

        if ortho is not None:
            self.force_set_orthogonality_centre(ortho)

        if self.topology is not None:
            self.topology = TopoTree(current_topology, list(self.topology.leaf_order()))


class _TTNDOMixin(_ViewMixin):
    """Adds standard/tilde-branch accessors for a ttn constructed with ``ttndo=True``."""

    def __init__(self, *args, topology: Optional[TopoTree] = None, **kwargs):
        super().__init__(*args, topology=topology, **kwargs)
        if topology is None:
            return
        if not self.is_ttndo():
            raise ValueError("TTNDOView requires a ttn constructed with ttndo=True.")
        n = len(self.leaf_labels)
        if n % 2 != 0:
            raise ValueError(f"A ttndo topology must have an even number of leaves (standard + tilde); got {n}.")
        self._nstandard = n // 2

    @property
    def standard_labels(self) -> List[str]:
        """Labels of the standard ("ket") branch's leaves."""
        return self.leaf_labels[:self._nstandard]

    @property
    def tilde_labels(self) -> List[str]:
        """Labels of the tilde ("bra") branch's leaves."""
        return self.leaf_labels[self._nstandard:]

    def tilde_label(self, label: str) -> str:
        """The tilde-branch label mirroring a standard-branch label."""
        tilde_index = self.ttndo_tilde_index(self.mode_index(label))
        return self.leaf_labels[tilde_index]

    def standard_tensor(self, label: str) -> Matrix:
        """The tensor at a standard-branch leaf label."""
        return self.leaf_tensor(label)

    def tilde_tensor(self, label: str) -> Matrix:
        """The tensor at the tilde-branch leaf mirroring a standard-branch label."""
        return self.leaf_tensor(self.tilde_label(label))


class TTNViewComplex(_ViewMixin, ttn_complex):
    pass


if _real_ttn_import:
    class TTNViewReal(_ViewMixin, ttn_real):
        pass

if _cuda_import:
    class TTNViewComplexCuda(_ViewMixin, ttn_complex_cuda):
        pass

    if _real_ttn_import:
        class TTNViewRealCuda(_ViewMixin, ttn_real_cuda):
            pass


class TTNDOViewComplex(_TTNDOMixin, ttn_complex):
    pass


if _real_ttn_import:
    class TTNDOViewReal(_TTNDOMixin, ttn_real):
        pass

if _cuda_import:
    class TTNDOViewComplexCuda(_TTNDOMixin, ttn_complex_cuda):
        pass

    if _real_ttn_import:
        class TTNDOViewRealCuda(_TTNDOMixin, ttn_real_cuda):
            pass


def _dispatch(concrete_complex, concrete_real, concrete_complex_cuda, concrete_real_cuda, args, dtype, backend, kwargs):
    if backend == "blas":
        if args and isinstance(args[0], ttn_complex):
            return concrete_complex(*args, **kwargs)
        if _real_ttn_import and args and isinstance(args[0], ttn_real):
            return concrete_complex(*args, **kwargs) if (dtype == np.complex128 or dtype is complex) else concrete_real(*args, **kwargs)
        if dtype == np.complex128 or dtype is complex or not _real_ttn_import:
            return concrete_complex(*args, **kwargs)
        if dtype == np.float64 or dtype is float:
            return concrete_real(*args, **kwargs)
        raise RuntimeError("Invalid dtype for TTNView")
    if _cuda_import and backend == "cuda":
        if args and isinstance(args[0], ttn_complex_cuda):
            return concrete_complex_cuda(*args, **kwargs)
        if _real_ttn_import and args and isinstance(args[0], ttn_real_cuda):
            return concrete_complex_cuda(*args, **kwargs) if (dtype == np.complex128 or dtype is complex) else concrete_real_cuda(*args, **kwargs)
        if dtype == np.complex128 or dtype is complex or not _real_ttn_import:
            return concrete_complex_cuda(*args, **kwargs)
        if dtype == np.float64 or dtype is float:
            return concrete_real_cuda(*args, **kwargs)
        raise RuntimeError("Invalid dtype for TTNView")
    raise RuntimeError("Invalid backend for TTNView")


class TTNView(metaclass=abc.ABCMeta):
    """A :class:`~pyttn.ttn` (real ``ttn_complex``/``ttn_real`` subclass, not a separate
    proxy object) that additionally carries the :class:`TopoTree` used to build it, giving
    label-based (rather than raw flat-index/path) access to its nodes.

    Because the returned object genuinely *is* a ``ttn``, it can be passed directly to
    everywhere a ``ttn`` is expected - :func:`pyttn.matrix_element`, :func:`pyttn.sop_operator`,
    :func:`pyttn.tdvp`, :func:`pyttn.dmrg`, etc. - exactly like a plain ``ttn``.
    """

    @abc.abstractmethod
    def __init__(self):
        pass

    def __new__(cls, *args, topology: Optional[TopoTree] = None, dtype=np.complex128, backend: str = "blas", **kwargs) -> "TTNView":
        """Factory function for constructing a topology-aware tree tensor network state.

        :param `*args`: Forwarded to the underlying :class:`ttn` constructor (e.g. an
            ``(ntree, ntree)`` topology/capacity pair, an existing ``ttn`` to copy, ...).
        :param topology: The :class:`TopoTree` used to build ``args`` (enables the
            label-based accessors: :attr:`leaf_labels`, :meth:`leaf_tensor`, ...).
        :param dtype: The dtype to use.  (Default: np.complex128)
        :param backend: The computational backend to use.  (Default: "blas")
        :param `**kwargs`: Additional keyword arguments forwarded to the :class:`ttn` constructor.
        """
        return _dispatch(TTNViewComplex, TTNViewReal if _real_ttn_import else None, TTNViewComplexCuda if _cuda_import else None, TTNViewRealCuda if (_cuda_import and _real_ttn_import) else None, args, dtype, backend, dict(kwargs, topology=topology))

    @classmethod
    def construct(cls, topology: TopoTree, capacity: Optional[TopoTree] = None, dtype=np.complex128, **kwargs) -> "TTNView":
        """Construct a new (zero-initialised) topology-aware state from a :class:`TopoTree`.

        Defaults to ``collapse_bond_matrices=False`` (override via ``kwargs`` if you want the
        default ``ttn`` collapsing behaviour) - unlike a bare ``ttn``, every accessor here
        (``leaf_tensor``, ``leaf_path``, ``set_max_bond_dimension``, ...) depends on the live
        tree's structure matching ``topology`` exactly; the default collapsing pass can merge
        away now-redundant internal (e.g. bond-truncation) nodes for a low-entanglement state,
        silently desyncing the two - and for a fresh, all-zero state, *every* internal node
        looks redundant, so this would trigger essentially always.

        :param topology: Topology (and, if ``capacity`` is omitted, capacity too).
        :param capacity: Optional separate maximum-bond-dimension topology.
        :param kwargs: Forwarded to the :class:`ttn` constructor (e.g. ``ttndo=True``).
        """
        kwargs.setdefault("collapse_bond_matrices", False)
        cap = capacity.tree if capacity is not None else ntree(topology.tree)
        return cls(topology.tree, cap, topology=topology, dtype=dtype, **kwargs)


class TTNDOView(TTNView):
    """A :class:`TTNView` over a TTNDO (``state.is_ttndo()``) - a root joining two mirrored
    "standard"/"tilde" branches - adding accessors that map between the two branches directly
    via :meth:`ttn.ttndo_tilde_index` (robust to any tilde-label naming convention, since it
    goes via the underlying leaf-index mapping rather than string matching).
    """

    def __new__(cls, *args, topology: Optional[TopoTree] = None, dtype=np.complex128, backend: str = "blas", **kwargs) -> "TTNDOView":
        return _dispatch(TTNDOViewComplex, TTNDOViewReal if _real_ttn_import else None, TTNDOViewComplexCuda if _cuda_import else None, TTNDOViewRealCuda if (_cuda_import and _real_ttn_import) else None, args, dtype, backend, dict(kwargs, topology=topology))


TTNView.register(TTNViewComplex)
TTNView.register(TTNDOViewComplex)
if _real_ttn_import:
    TTNView.register(TTNViewReal)
    TTNView.register(TTNDOViewReal)
if _cuda_import:
    TTNView.register(TTNViewComplexCuda)
    TTNView.register(TTNDOViewComplexCuda)
    if _real_ttn_import:
        TTNView.register(TTNViewRealCuda)
        TTNView.register(TTNDOViewRealCuda)

TTNDOView.register(TTNDOViewComplex)
if _real_ttn_import:
    TTNDOView.register(TTNDOViewReal)
if _cuda_import:
    TTNDOView.register(TTNDOViewComplexCuda)
    if _real_ttn_import:
        TTNDOView.register(TTNDOViewRealCuda)
