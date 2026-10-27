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

import inspect
from abc import ABCMeta, abstractmethod
from typing import Callable, Dict, List, Union

from pyttn.ttnpp import (
    ms_tci_complex,
    ms_ttn_matrix_complex,
    pivot_strategy,
    tci_complex,
    tci_options_complex,
)

try:
    from pyttn.ttnpp import ms_tci_real, ms_ttn_matrix_real, tci_options_real, tci_real

    _real_import = True
except ImportError:
    _real_import = False

from pyttn.ttns.ttns.ttnExt import ttn

# TCI is blas-only for now (no native CUDA implementation exists yet) -
# unlike dmrg/tdvp's Ext.py wrappers, there is deliberately no cuda branch
# here to dispatch to.

_TCI_OPTION_FIELDS = (
    "tol",
    "nbond",
    "max_sweeps",
    "n_random_pivots",
    "clean_sweeps",
    "nesting_sweeps",
    "search",
    "max_superblock_size",
    "cache",
    "seed",
    "normalize_error",
    "n_global_starts",
    "global_search_rounds",
    "max_global_pivots",
    "pool_size",
)


def _make_options(options_cls, **kwargs):
    opts = options_cls()
    for key, val in kwargs.items():
        if key not in _TCI_OPTION_FIELDS:
            raise TypeError(f"Unrecognised tci_options field '{key}'.")
        setattr(opts, key, val)
    return opts


def _tci_blas(prototype, f, **kwargs):
    if prototype.complex_dtype() or not _real_import:
        opts = _make_options(tci_options_complex, **kwargs)
        return tci_complex(prototype, f, opts)
    else:
        opts = _make_options(tci_options_real, **kwargs)
        return tci_real(prototype, f, opts)


class TCI(metaclass=ABCMeta):
    """The base class for tree cross interpolation implementations: maps f(i_1,...,i_d) -> value to TTN"""

    def __new__( cls, prototype: ttn, f: Callable[[List[int]], Union[float, complex]], tol: float = 1e-10, nbond: int = 0, max_sweeps: int = 20, n_random_pivots: int = 0, clean_sweeps: int = 2, nesting_sweeps: int = 2, search: "pivot_strategy" = pivot_strategy.full, max_superblock_size: int = 0, cache: bool = True, seed: int = 0, normalize_error: bool = True, n_global_starts: int = 4, global_search_rounds: int = 2, max_global_pivots: int = 4, pool_size: int = 0,) -> "TCI":
        """A factory method for constructing a tree_cross_interpolation object.

        :param prototype: A Tree Tensor Network with the desired topology and leaf dimensions. Its bond dimensions are irrelevant - they are resized freely as the sweep discovers ranks (a topology built with ntreeBuilder.mps_tree/mlmctdh_tree at chi=1 is a natural choice).
        :type prototype: ttn
        :param f: A callable f(multi_index: List[int]) -> value, taking one integer index per leaf (in the ttn's own leaf ordering) and returning the tensor entry at that multi-index.
        :type f: Callable[[List[int]], Union[float, complex]]
        :param tol: Pivot-magnitude tolerance used by prrLU at every edge, relative to the largest |f| seen (see normalize_error). (Default: 1e-10)
        :type tol: float, optional
        :param nbond: Hard cap on the bond dimension of any edge; 0 = unlimited. (Default: 0)
        :type nbond: int, optional
        :param max_sweeps: Most sweeps (each followed by a global error search) performed by run() before the nesting sweeps. (Default: 20)
        :type max_sweeps: int, optional
        :param n_random_pivots: Number of random pivot proposals added to each side of every edge's superblock on each sweep of run(). (Default: 0)
        :type n_random_pivots: int, optional
        :param clean_sweeps: Number of consecutive clean sweeps (every edge error below tol and the global search grows no edge) run() requires to converge. (Default: 2)
        :type clean_sweeps: int, optional
        :param nesting_sweeps: Number of pure-nested cleanup sweeps performed by run() after convergence. (Default: 2)
        :type nesting_sweeps: int, optional
        :param search: Pivot search strategy used by prrLU - pivot_strategy.full or pivot_strategy.rook. (Default: pivot_strategy.full)
        :type search: pivot_strategy, optional
        :param max_superblock_size: Guard against evaluating a superblock larger than this many entries; 0 = unlimited. (Default: 0)
        :type max_superblock_size: int, optional
        :param cache: Whether function evaluations are memoised across the sweep. (Default: True)
        :type cache: bool, optional
        :param seed: Seed for the random pivot proposals. (Default: 0)
        :type seed: int, optional
        :param normalize_error: Measure pivot errors against the largest |f| evaluated so far instead of each edge's first pivot. (Default: True)
        :type normalize_error: bool, optional
        :param n_global_starts: Number of starting points of the global error search run after each sweep; 0 disables it. (Default: 4)
        :type n_global_starts: int, optional
        :param global_search_rounds: Rounds of one-leaf-at-a-time climbing of the interpolation error from each starting point. (Default: 2)
        :type global_search_rounds: int, optional
        :param max_global_pivots: Most points the global search inserts as global pivots per sweep. (Default: 4)
        :type max_global_pivots: int, optional
        :param pool_size: Spare pivots kept per edge past its accepted rank during the sweeps of run(), promoted into its pivots when a neighbouring edge selects one. (Default: 0)
        :type pool_size: int, optional
        :returns: The tree cross interpolation object
        :rtype: TCI
        """
        if not isinstance(prototype, ttn):
            raise RuntimeError("prototype must be a ttn object.")

        kwargs: Dict = dict(  # noqa: C408
            tol=tol,
            nbond=nbond,
            max_sweeps=max_sweeps,
            n_random_pivots=n_random_pivots,
            clean_sweeps=clean_sweeps,
            nesting_sweeps=nesting_sweeps,
            search=search,
            max_superblock_size=max_superblock_size,
            cache=cache,
            seed=seed,
            normalize_error=normalize_error,
            n_global_starts=n_global_starts,
            global_search_rounds=global_search_rounds,
            max_global_pivots=max_global_pivots,
            pool_size=pool_size,
        )

        if prototype.backend() == "blas":
            return _tci_blas(prototype, f, **kwargs)
        else:
            raise RuntimeError(
                "Invalid backend for prototype - tree_cross_interpolation currently only "
                "supports the blas backend."
            )

    @abstractmethod
    def initialise(self, prototype: ttn, f: Callable[[List[int]], Union[float, complex]], options=None):
        """Reinitialise this object for a new prototype ttn and function."""

    @abstractmethod
    def clear(self):
        """Reset this object to its default-constructed (empty) state."""

    @abstractmethod
    def set_function(self, f: Callable[[List[int]], Union[float, complex]]):
        """Replace the function being interpolated (clears the function-evaluation cache)."""

    @abstractmethod
    def set_initial_pivot(self, multi_index: List[int]):
        """Reset every edge's pivot set to the single global pivot given."""

    @abstractmethod
    def insert_global_pivot(self, multi_index: List[int]) -> int:
        """Insert a full multi-index as a global pivot at every edge whose interpolation error there exceeds tol.

        :returns: The number of edges whose rank grew.
        :rtype: int
        """

    @abstractmethod
    def global_search(self) -> int:
        """Search for multi-indices where the interpolant is worst and insert those above tol as global pivots.

        :returns: The number of edges whose rank grew.
        :rtype: int
        """

    @abstractmethod
    def step(self, n_random_pivots: int) -> float:
        """Perform one full sweep with the given number of random enrichment proposals per edge.

        :returns: The largest per-edge relative pivot error observed.
        :rtype: float
        """

    @abstractmethod
    def run(self) -> bool:
        """Sweep to convergence, each sweep followed by a global error search, then perform the configured number of pure-nested cleanup sweeps.

        :returns: True if every edge's error fell below tol and the global search grew no edge before max_sweeps was exhausted.
        :rtype: bool
        """

    @abstractmethod
    def construct(self, A: ttn = None):
        """Assemble the current pivot sets into an interpolating ttn.

        :param A: If given, the ttn to write the result into in place (its topology must match the prototype). If omitted, a freshly constructed ttn is returned.
        :type A: ttn, optional
        """

    @abstractmethod
    def bond_dimensions(self) -> Dict[int, int]:
        """The current rank of every non-root edge, keyed by tree node id."""

    @abstractmethod
    def nfunction_evaluations(self) -> int:
        """The total number of (uncached) calls made to the interpolated function so far."""

    @abstractmethod
    def last_pivot_error(self) -> float:
        """The largest per-edge relative pivot error observed on the most recent step()/run()."""

    @abstractmethod
    def nsweeps(self) -> int:
        """The total number of sweeps performed so far."""

    @abstractmethod
    def converged(self) -> bool:
        """Whether the most recent run() reached tol before exhausting max_sweeps."""

    @abstractmethod
    def sample_error(self, n: int) -> float:
        """Construct the current interpolant and compare it against f at n random multi-indices."""

    @abstractmethod
    def backend(self) -> str:
        """The backend type of this object."""


TCI.register(tci_complex)
if _real_import:
    TCI.register(tci_real)

tci = TCI


def ms_ttn_matrix(nset: int, topology: str, dtype=complex):
    """Factory function for constructing an ms_ttn_matrix bound to the given dtype.

    :param nset: The number of sets (both matrix dimensions - always square).
    :type nset: int
    :param topology: The (per-entry) ttn topology - bond dimensions are placeholders.
    :type topology: str
    :param dtype: The dtype to use.  (Default: complex)
    :type dtype: {float, complex}, optional
    :returns: An nset x nset matrix of independent, freshly constructed ttns.
    :rtype: ms_ttn_matrix_complex | ms_ttn_matrix_real
    """
    if dtype is complex or not _real_import:
        return ms_ttn_matrix_complex(nset, topology)
    elif dtype is float:
        return ms_ttn_matrix_real(nset, topology)
    else:
        raise RuntimeError("Invalid dtype for ms_ttn_matrix.")


def _ms_tci_dtype(f) -> "type":
    try:
        nparams = len(inspect.signature(f).parameters)
    except (TypeError, ValueError):
        # builtins / some callables (e.g. functools.partial in older Pythons)
        # don't support introspection - fall through to the ambiguous-arity error.
        nparams = -1
    if nparams == 2:
        return "vector"
    elif nparams == 3:
        return "matrix"
    raise TypeError(
        "Could not determine whether f is a vector-mode f(i, multi_index) or "
        "matrix-mode f(i, j, multi_index) callable from its signature "
        f"({nparams} parameters found, expected 2 or 3). Pass mode='vector' or "
        "mode='matrix' explicitly to MSTCI to bypass this detection."
    )


class MSTCI(metaclass=ABCMeta):
    """Multiset tree cross interpolation"""

    def __new__(
        cls,
        nset: int,
        topology: str,
        f: Union[Callable[[int, List[int]], Union[float, complex]], Callable[[int, int, List[int]], Union[float, complex]]],
        dtype=complex,
        mode: str = None,
        tol: float = 1e-10,
        nbond: int = 0,
        max_sweeps: int = 20,
        n_random_pivots: int = 0,
        clean_sweeps: int = 2,
        nesting_sweeps: int = 2,
        search: "pivot_strategy" = pivot_strategy.full,
        max_superblock_size: int = 0,
        cache: bool = True,
        seed: int = 0,
        normalize_error: bool = True,
        n_global_starts: int = 4,
        global_search_rounds: int = 2,
        max_global_pivots: int = 4,
        pool_size: int = 0,
    ) -> "MSTCI":
        """A factory method for constructing an ms_tree_cross_interpolation object.

        :param nset: The number of sets.
        :type nset: int
        :param topology: The (per-set or per-set-pair) ttn topology - bond dimensions are placeholders, resized freely as the sweep discovers ranks.
        :type topology: str
        :param f: A callable f(i, multi_index) -> value (VECTOR mode) or f(i, j, multi_index) -> value (MATRIX mode). The mode is auto-detected from f's arity unless mode is given explicitly.
        :type f: Callable
        :param dtype: The dtype to use.  (Default: complex)
        :type dtype: {float, complex}, optional
        :param mode: Force 'vector' or 'matrix' mode instead of auto-detecting from f's signature.  (Default: None, auto-detect)
        :type mode: {'vector', 'matrix'}, optional
        :param tol: Pivot-magnitude tolerance used by prrLU at every edge of every underlying sweep, relative to the largest |f| seen (see normalize_error). (Default: 1e-10)
        :type tol: float, optional
        :param nbond: Hard cap on the bond dimension of any edge; 0 = unlimited. (Default: 0)
        :type nbond: int, optional
        :param max_sweeps: Most sweeps (each followed by a global error search) performed by run() before the nesting sweeps. (Default: 20)
        :type max_sweeps: int, optional
        :param n_random_pivots: Number of random pivot proposals added to each side of every edge's superblock on each sweep of run(). (Default: 0)
        :type n_random_pivots: int, optional
        :param clean_sweeps: Number of consecutive clean sweeps (every edge error below tol and the global search grows no edge) run() requires to converge. (Default: 2)
        :type clean_sweeps: int, optional
        :param nesting_sweeps: Number of pure-nested cleanup sweeps performed by run() after convergence. (Default: 2)
        :type nesting_sweeps: int, optional
        :param search: Pivot search strategy used by prrLU. (Default: pivot_strategy.full)
        :type search: pivot_strategy, optional
        :param max_superblock_size: Guard against evaluating a superblock larger than this many entries; 0 = unlimited. (Default: 0)
        :type max_superblock_size: int, optional
        :param cache: Whether function evaluations are memoised across each underlying sweep. (Default: True)
        :type cache: bool, optional
        :param seed: Seed for the random pivot proposals. (Default: 0)
        :type seed: int, optional
        :param normalize_error: Measure pivot errors against the largest |f| evaluated so far instead of each edge's first pivot. (Default: True)
        :type normalize_error: bool, optional
        :param n_global_starts: Number of starting points of the global error search run after each sweep; 0 disables it. (Default: 4)
        :type n_global_starts: int, optional
        :param global_search_rounds: Rounds of one-leaf-at-a-time climbing of the interpolation error from each starting point. (Default: 2)
        :type global_search_rounds: int, optional
        :param max_global_pivots: Most points the global search inserts as global pivots per sweep. (Default: 4)
        :type max_global_pivots: int, optional
        :param pool_size: Spare pivots kept per edge past its accepted rank during the sweeps of run(), promoted into its pivots when a neighbouring edge selects one. (Default: 0)
        :type pool_size: int, optional
        :returns: The multiset tree cross interpolation object, already initialised (call .run() next).
        :rtype: MSTCI
        """
        resolved_mode = mode if mode is not None else _ms_tci_dtype(f)
        if resolved_mode not in ("vector", "matrix"):
            raise ValueError("mode must be 'vector' or 'matrix' (or None to auto-detect).")

        opts = _make_options(tci_options_complex if (dtype is complex or not _real_import) else tci_options_real,
                              tol=tol, nbond=nbond, max_sweeps=max_sweeps, n_random_pivots=n_random_pivots,
                              clean_sweeps=clean_sweeps, nesting_sweeps=nesting_sweeps, search=search, max_superblock_size=max_superblock_size,
                              cache=cache, seed=seed, normalize_error=normalize_error,
                              n_global_starts=n_global_starts, global_search_rounds=global_search_rounds,
                              max_global_pivots=max_global_pivots, pool_size=pool_size)

        obj = ms_tci_complex() if (dtype is complex or not _real_import) else ms_tci_real()
        if resolved_mode == "vector":
            obj.initialise_vector(nset, topology, f, opts)
        else:
            obj.initialise_matrix(nset, topology, f, opts)
        return obj

    @abstractmethod
    def is_vector_mode(self) -> bool:
        """Whether this object was initialised in VECTOR mode (f(i, multi_index))."""

    @abstractmethod
    def is_matrix_mode(self) -> bool:
        """Whether this object was initialised in MATRIX mode (f(i, j, multi_index))."""

    @abstractmethod
    def nset(self) -> int:
        """The number of sets."""

    @abstractmethod
    def step(self, n_random_pivots: int) -> float:
        """Sweep every underlying engine once.

        :returns: The largest per-edge pivot error observed across all of them.
        :rtype: float
        """

    @abstractmethod
    def run(self) -> bool:
        """Sweep every underlying engine to convergence.

        :returns: True only if every engine converged.
        :rtype: bool
        """

    @abstractmethod
    def construct_vector(self):
        """Assemble the current fits into an ms_ttn (vector mode only)."""

    @abstractmethod
    def construct_matrix(self):
        """Assemble the current fits into an ms_ttn_matrix (matrix mode only)."""

    @abstractmethod
    def nfunction_evaluations(self) -> int:
        """Total number of (uncached) function calls across every underlying engine."""

    @abstractmethod
    def last_pivot_error(self) -> float:
        """The largest per-edge relative pivot error observed across every engine on the most recent step()/run()."""

    @abstractmethod
    def converged(self) -> bool:
        """Whether every underlying engine converged on the most recent run()."""

    @abstractmethod
    def backend(self) -> str:
        """The backend type of this object."""


MSTCI.register(ms_tci_complex)
if _real_import:
    MSTCI.register(ms_tci_real)

ms_tci = MSTCI
