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

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pyttn.lazy import lazy
from pyttn.ttns import ms_ttn, ttn
from pyttn.ttnpp import eval_mode

from ..ttns.topology import collapse_bond_dimensions
from .build_result import BuildResult

__all__ = ["InitialState", "MixedState", "OuterTerm", "ProductTerm", "assemble_sum_of_products", "initial_state_terms", "local_density_matrix", "mixed_product_terms", "mixed_state_from_entries", "mixed_state_trace", "outer", "pad_bond_dimensions", "pad_to_topology", "resolve_terms", "state_from_build", "state_from_initial_state", "multiset_state_from_initial_state", "topology_max_bond", "validate_initial_state"]

Entry = Union[int, Sequence[float], np.ndarray]
# the evaluation options an assembled sum uses unless the caller overrides them, "nbond" being added from the capacity tree
_DEFAULT_OPTIONS = {"mode": eval_mode.cbc, "tol": 1e-12}
# caller options that make the evaluation lossy, so an assembled state is then not expected to carry the full weight
_TRUNCATING_OPTIONS = ("tol", "nbond", "minimum_truncated_bond", "truncation_mode", "relative_truncation")
_WEIGHT_TOLERANCE = 1e-12
Term = Tuple[complex, Dict[str, Entry]]


class InitialState:
    """A pure state, as a sum of products of local basis indices and state vectors over the system's mode labels, the build filling in every other leaf of the tree.

    :param terms: The (coefficient, {label: entry}) terms of the sum, where an entry is a basis index or a state vector
    :type terms: list[tuple[complex, dict]], optional
    """

    def __init__(self, terms: Optional[Sequence[Term]] = None):
        self.terms: List[Term] = []
        for coefficient, entries in terms or []:
            if not isinstance(entries, dict):
                raise TypeError(f"An InitialState term is a (coefficient, {{label: entry}}) pair; got entries of type '{type(entries).__name__}'.")
            for label, entry in entries.items():
                if _is_matrix(entry):
                    raise ValueError(f"A local density matrix was given for mode '{label}', but an InitialState is a pure state; build a mixed state with MixedState.product({{'{label}': rho}}), or from outer products of pure states with outer(psi, phi).")
            self.terms.append((complex(coefficient), dict(entries)))

    @classmethod
    def product(cls, entries: Optional[Dict[str, Entry]] = None, coefficient: Union[float, complex] = 1.0) -> "InitialState":
        """Construct a single product term, with every unnamed mode left in its lowest state.

        :param entries: The local state of each named mode, as a basis index or a state vector
        :type entries: dict[str, int or np.ndarray], optional
        :param coefficient: The coefficient of this term. (Default: 1.0)
        :type coefficient: float or complex, optional
        :return: The single-term initial state
        :rtype: InitialState
        """
        return cls([(coefficient, entries or {})])

    def outer(self, other: Optional["InitialState"] = None) -> "MixedState":
        """The mixed state ``|self><other|``, with ``other`` defaulting to ``self``.

        :param other: The bra state, defaulting to this state itself
        :type other: InitialState or dict, optional
        :return: The rank-one mixed state
        :rtype: MixedState
        """
        return outer(self, other)

    def labels(self) -> List[str]:
        """Every mode label named by any term of this state.

        :return: The named labels, in first-appearance order
        :rtype: list[str]
        """
        seen: List[str] = []
        for _, entries in self.terms:
            for label in entries:
                if label not in seen:
                    seen.append(label)
        return seen

    def __add__(self, other: "InitialState") -> "InitialState":
        if not isinstance(other, InitialState):
            return NotImplemented
        return InitialState(self.terms + other.terms)

    def __sub__(self, other: "InitialState") -> "InitialState":
        if not isinstance(other, InitialState):
            return NotImplemented
        return self + (-1.0) * other

    def __mul__(self, scalar: Union[float, complex]) -> "InitialState":
        if isinstance(scalar, InitialState):
            raise TypeError("Two InitialStates cannot be multiplied; a product of local states is one InitialState.product({...}) term, and a scalar multiple is written 'c * state'.")
        return InitialState([(complex(scalar) * coefficient, entries) for coefficient, entries in self.terms])

    __rmul__ = __mul__

    def __neg__(self) -> "InitialState":
        return (-1.0) * self

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        return f"InitialState({self.terms!r})"


def _as_vector(entry: Entry, dim: int, label: str) -> np.ndarray:
    """Convert an index or a state vector into a complex vector."""
    if isinstance(entry, (int, np.integer)):
        if not 0 <= int(entry) < dim:
            raise ValueError(f"The basis index {int(entry)} given for mode '{label}' is outside its local dimension {dim}.")
        vector = np.zeros(dim, dtype=np.complex128)
        vector[int(entry)] = 1.0
        return vector
    vector = np.asarray(entry, dtype=np.complex128).reshape(-1)
    if vector.size != dim:
        raise ValueError(f"The state vector given for mode '{label}' has {vector.size} entries, but that mode's local dimension is {dim}.")
    return vector


def local_density_matrix(entry: Entry, dim: int, label: str) -> np.ndarray:
    """Convert an index, a state vector, a (ket, bra) pair or a matrix into a local density operator.

    :param entry: The local state, as a basis index, a state vector, a (ket, bra) pair or a density matrix
    :type entry: int or np.ndarray or tuple
    :param dim: The mode's local Hilbert space dimension
    :type dim: int
    :param label: The mode's label, used in error messages
    :type label: str
    :return: The local density operator
    :rtype: np.ndarray
    """
    if isinstance(entry, tuple):
        ket, bra = entry
        return np.outer(_as_vector(ket, dim, label), np.conj(_as_vector(bra, dim, label)))
    array = np.asarray(entry, dtype=np.complex128) if not isinstance(entry, (int, np.integer)) else None
    if array is not None and array.ndim == 2:
        if array.shape != (dim, dim):
            raise ValueError(f"The local density matrix given for mode '{label}' has shape {array.shape}, but that mode's local dimension is {dim}.")
        return array
    vector = _as_vector(entry, dim, label)
    return np.outer(vector, np.conj(vector))


def _is_matrix(entry: Entry) -> bool:
    """Whether term is a density matrix rather than a pure state."""
    return not isinstance(entry, (int, np.integer, tuple)) and np.asarray(entry).ndim == 2


def _is_mixed(entry: Entry) -> bool:
    """Whether a term is a density operator, either as a matrix or as a (ket, bra) pair."""
    return isinstance(entry, tuple) or _is_matrix(entry)


@dataclass
class OuterTerm:
    """One ``coefficient * |ket><bra|`` term of a mixed state, held unexpanded.

    :param coefficient: The coefficient of this term
    :type coefficient: complex
    :param ket: The ket state
    :type ket: InitialState
    :param bra: The bra state
    :type bra: InitialState
    """

    coefficient: complex
    ket: InitialState
    bra: InitialState


@dataclass
class ProductTerm:
    """One term of a mixed state that is a product of local density operators.

    :param coefficient: The coefficient of this term
    :type coefficient: complex
    :param entries: The local density operator of each named mode, as a matrix, a basis index or a state vector
    :type entries: dict[str, np.ndarray or int]
    """

    coefficient: complex
    entries: Dict[str, Entry]


def outer(ket, bra=None) -> "MixedState":
    """The mixed state ``|ket><bra|``, with ``bra`` defaulting to ``ket``.

    :param ket: The ket state, or a dict taken as one product term
    :type ket: InitialState or dict
    :param bra: The bra state, or a dict taken as one product term, defaulting to ``ket``
    :type bra: InitialState or dict, optional
    :return: The rank-one mixed state
    :rtype: MixedState
    """
    ket = InitialState.product(ket) if isinstance(ket, dict) else ket
    bra = ket if bra is None else (InitialState.product(bra) if isinstance(bra, dict) else bra)
    for name, state in (("ket", ket), ("bra", bra)):
        if not isinstance(state, InitialState):
            raise TypeError(f"outer()'s {name} must be an InitialState or a dict of local states; got a '{type(state).__name__}'.")
    return MixedState([OuterTerm(1.0, ket, bra)])


class MixedState:
    """A density operator, as a sum of outer products of pure states and of products of local density operators over the system's mode labels, the build filling in every other leaf of the tree.

    :param terms: The terms of the sum
    :type terms: list[OuterTerm or ProductTerm], optional

    .. note::
       Hermiticity and positivity are not enforced, so states such as ``mu * rho`` can be built.
    """

    def __init__(self, terms: Optional[Sequence[Union[OuterTerm, ProductTerm]]] = None):
        self.terms: List[Union[OuterTerm, ProductTerm]] = []
        for term in terms or []:
            if not isinstance(term, (OuterTerm, ProductTerm)):
                raise TypeError(f"A MixedState term is an OuterTerm or a ProductTerm; got a '{type(term).__name__}'. Build terms with outer(psi, phi) or MixedState.product({{...}}).")
            self.terms.append(term)

    @classmethod
    def product(cls, entries: Optional[Dict[str, Entry]] = None, coefficient: Union[float, complex] = 1.0) -> "MixedState":
        """Construct a single term that is a product of local density operators, with every unnamed mode left in its lowest state.

        :param entries: The local density operator of each named mode, as a matrix, or as a basis index or state vector meaning the state it projects onto
        :type entries: dict[str, np.ndarray or int], optional
        :param coefficient: The coefficient of this term. (Default: 1.0)
        :type coefficient: float or complex, optional
        :return: The single-term mixed state
        :rtype: MixedState
        """
        return cls([ProductTerm(complex(coefficient), dict(entries or {}))])

    def labels(self) -> List[str]:
        """Every mode label named by any term of this state.

        :return: The named labels, in first-appearance order
        :rtype: list[str]
        """
        seen: List[str] = []
        for term in self.terms:
            named = term.entries if isinstance(term, ProductTerm) else term.ket.labels() + term.bra.labels()
            for label in named:
                if label not in seen:
                    seen.append(label)
        return seen

    def __add__(self, other: "MixedState") -> "MixedState":
        if not isinstance(other, MixedState):
            return NotImplemented
        return MixedState(self.terms + other.terms)

    def __sub__(self, other: "MixedState") -> "MixedState":
        if not isinstance(other, MixedState):
            return NotImplemented
        return self + (-1.0) * other

    def __mul__(self, scalar: Union[float, complex]) -> "MixedState":
        if isinstance(scalar, (MixedState, InitialState)):
            raise TypeError("Two states cannot be multiplied; write |psi><phi| as outer(psi, phi), a product of local density operators as MixedState.product({...}), and a scalar multiple as 'c * state'.")
        factor = complex(scalar)
        scaled = [OuterTerm(factor * term.coefficient, term.ket, term.bra) if isinstance(term, OuterTerm) else ProductTerm(factor * term.coefficient, term.entries) for term in self.terms]
        return MixedState(scaled)

    __rmul__ = __mul__

    def __neg__(self) -> "MixedState":
        return (-1.0) * self

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        return f"MixedState({self.terms!r})"


def mixed_state_from_entries(entries: Dict[str, Entry], coefficient: Union[float, complex] = 1.0) -> Union[InitialState, MixedState]:
    """One product term read from a dict of local states, mixed if any entry is a density matrix and pure otherwise.

    :param entries: The local state of each named mode, as a basis index, a state vector or a density matrix
    :type entries: dict[str, int or np.ndarray]
    :param coefficient: The coefficient of the term. (Default: 1.0)
    :type coefficient: float or complex, optional
    :return: The single-term state
    :rtype: InitialState or MixedState
    """
    if any(_is_matrix(entry) for entry in entries.values()):
        return MixedState.product(entries, coefficient=coefficient)
    return InitialState.product(entries, coefficient=coefficient)


def mixed_product_terms(state: Union[InitialState, MixedState]) -> List[Term]:
    """Expand a mixed state, or the outer product of a pure state with itself, into (coefficient, {label: entry}) density operator terms.

    :param state: The state to expand
    :type state: InitialState or MixedState
    :return: The terms of the corresponding density operator, whose entries are local matrices or (ket, bra) pairs
    :rtype: list[tuple[complex, dict]]
    """
    if isinstance(state, InitialState):
        state = outer(state)

    expanded: List[Term] = []
    for term in state.terms:
        if isinstance(term, ProductTerm):
            expanded.append((term.coefficient, {label: entry if _is_matrix(entry) else (entry, entry) for label, entry in term.entries.items()}))
            continue
        for ket_coefficient, ket in term.ket.terms or [(1.0, {})]:
            for bra_coefficient, bra in term.bra.terms or [(1.0, {})]:
                entries = {label: (ket.get(label, 0), bra.get(label, 0)) for label in set(ket) | set(bra)}
                expanded.append((term.coefficient * ket_coefficient * np.conj(bra_coefficient), entries))
    return expanded


def _local_overlap(ket: Entry, bra: Entry) -> complex:
    """The overlap <bra|ket> of two local pure entries."""
    if isinstance(ket, (int, np.integer)) and isinstance(bra, (int, np.integer)):
        return complex(int(ket) == int(bra))
    if isinstance(bra, (int, np.integer)):
        return complex(np.asarray(ket, dtype=np.complex128).reshape(-1)[int(bra)])
    if isinstance(ket, (int, np.integer)):
        return complex(np.conj(np.asarray(bra, dtype=np.complex128).reshape(-1)[int(ket)]))
    return complex(np.vdot(np.asarray(bra, dtype=np.complex128).reshape(-1), np.asarray(ket, dtype=np.complex128).reshape(-1)))


def _local_trace(entry: Entry) -> complex:
    """The trace of one local density operator entry."""
    if _is_matrix(entry):
        return complex(np.trace(np.asarray(entry, dtype=np.complex128)))
    if isinstance(entry, (int, np.integer)):
        return 1.0 + 0.0j
    vector = np.asarray(entry, dtype=np.complex128).reshape(-1)
    return complex(np.vdot(vector, vector))


def mixed_state_trace(state: Union[InitialState, MixedState]) -> complex:
    """The trace of a mixed state, evaluated analytically from its terms.

    :param state: The state to take the trace of
    :type state: InitialState or MixedState
    :return: The trace
    :rtype: complex
    """
    total = 0.0 + 0.0j
    for coefficient, entries in mixed_product_terms(state):
        contribution = coefficient
        for entry in entries.values():
            contribution *= _local_trace(entry) if _is_matrix(entry) else _local_overlap(*entry)
        total += contribution
    return total


def as_state(state) -> Union[InitialState, MixedState]:
    """Coerce a dict of local states into a single product term, passing a pure or mixed state through unchanged.

    :param state: The state to coerce
    :type state: InitialState or MixedState or dict
    :return: The state itself, or the single-term state a dict describes
    :rtype: InitialState or MixedState
    """
    if isinstance(state, dict):
        return mixed_state_from_entries(state)
    if not isinstance(state, (InitialState, MixedState)):
        raise TypeError(f"An initial state is an InitialState, a MixedState, or a dict of local states keyed by mode label; got a '{type(state).__name__}'.")
    return state


def validate_initial_state(state, system_labels: Sequence[str], local_dims: Dict[str, int], liouville: bool) -> Union[InitialState, MixedState]:
    """Check that a state names only the given system labels, that every local entry fits that mode's dimension, and that a mixed state is only asked of a Liouville-family method.

    :param state: The state to check
    :type state: InitialState or MixedState or dict
    :param system_labels: The mode labels the state may name
    :type system_labels: list[str]
    :param local_dims: Each nameable mode's local Hilbert space dimension
    :type local_dims: dict[str, int]
    :param liouville: Whether the method propagates a density operator rather than a wavefunction
    :type liouville: bool
    :return: The coerced state
    :rtype: InitialState or MixedState

    :raises ValueError: If a label is not a system label, if a local entry does not fit its mode, or if a mixed state is given to a Hilbert-space method
    """
    state = as_state(state)
    if isinstance(state, MixedState) and not liouville:
        raise ValueError("A MixedState was given, but this build propagates a wavefunction rather than a density operator, so it has no mixed state to start from; give a pure InitialState here, or build the same model with a method that propagates a density operator.")

    for label in state.labels():
        if label not in system_labels:
            raise ValueError(f"'{label}' is not a system mode of this build, so an initial state may not name it; the system modes are {list(system_labels)}. Every other leaf is owned by the method that built the tree and is filled in automatically (use initial_state=[...] basis indices over every leaf to override them explicitly).")

    for _, entries in mixed_product_terms(state):
        for label, entry in entries.items():
            local_density_matrix(entry, int(local_dims[label]), label)
    return state


def initial_state_terms(state, system_labels: Sequence[str], local_dims: Dict[str, int], normalise: bool = True) -> List[Tuple[complex, Dict[str, np.ndarray]]]:
    """Expand a pure or mixed state into (coefficient, {label: local density matrix}) terms covering every system mode, with unnamed modes in their lowest state.

    :param state: The state to expand
    :type state: InitialState or MixedState or dict
    :param system_labels: Every system mode label, each of which appears in every returned term
    :type system_labels: list[str]
    :param local_dims: Each mode's local Hilbert space dimension
    :type local_dims: dict[str, int]
    :param normalise: Whether to scale the terms so that the state has unit trace. (Default: True)
    :type normalise: bool, optional
    :return: The terms of the density operator
    :rtype: list[tuple[complex, dict[str, np.ndarray]]]

    :raises ValueError: If the state has zero trace and ``normalise`` is set
    """
    state = validate_initial_state(state, system_labels, local_dims, liouville=True)
    lowest = {}
    for label in system_labels:
        dim = int(local_dims[label])
        rho = np.zeros((dim, dim), dtype=np.complex128)
        rho[0, 0] = 1.0
        lowest[label] = rho

    terms = []
    for coefficient, entries in mixed_product_terms(state):
        local = dict(lowest)
        local.update({label: local_density_matrix(entry, int(local_dims[label]), label) for label, entry in entries.items()})
        terms.append((complex(coefficient), local))

    if not normalise:
        return terms
    trace = sum(coefficient * np.prod([np.trace(rho) for rho in local.values()]) for coefficient, local in terms)
    if abs(trace) == 0.0:
        raise ValueError("The initial state has zero trace, so it cannot be normalised; give a state with non-zero trace.")
    return [(coefficient / trace, local) for coefficient, local in terms]


def hilbert_leaf_vectors(label: str, entry: Entry, dim: int) -> List[Tuple[complex, Dict[str, np.ndarray]]]:
    """A Hilbert-space build's local contribution: the state vector itself, on the mode's own leaf."""
    if _is_mixed(entry):
        raise ValueError(f"A local density matrix was given for mode '{label}', but this build propagates a wavefunction rather than a density operator, so it has no mixed local state to start from.")
    return [(1.0, {label: _as_vector(entry, dim, label)})]


def paired_liouville_leaf_vectors(label: str, entry: Entry, dim: int) -> List[Tuple[complex, Dict[str, np.ndarray]]]:
    """A paired Liouville build's local contribution: the row-major vectorised local density operator on the mode's own leaf."""
    return [(1.0, {label: local_density_matrix(entry, dim, label).reshape(-1)})]


def resolve_terms(build, terms: Sequence[Tuple[complex, Dict[str, Entry]]], system_labels: Optional[Sequence[str]] = None) -> List[Tuple[complex, Dict[str, np.ndarray]]]:
    """Expand raw (coefficient, {label: entry}) terms into per-leaf vectors, via the build's own local_state and method_leaf_state hooks.

    :param build: The build whose local_state/method_leaf_state hooks resolve each term
    :type build: BuildResult
    :param terms: The (coefficient, {label: entry}) terms to resolve
    :type terms: list[tuple[complex, dict]]
    :param system_labels: The labels resolved through build.local_state, ``build.system_state_labels`` when omitted
    :type system_labels: list[str], optional
    :return: The (coefficient, {leaf label: vector}) terms
    :rtype: list[tuple[complex, dict[str, np.ndarray]]]

    :raises NotImplementedError: If the build carries no initial-state hooks
    """
    if system_labels is None:
        system_labels = list(build.system_state_labels or [])
    if build.local_state is None:
        raise NotImplementedError("This build carries no initial-state hooks (BuildResult.local_state is unset), so an initial state cannot be resolved against it; pass initial_state=[...] basis indices over every leaf, or a ready made A=, instead.")

    owned = {leaf: np.asarray(vector, dtype=np.complex128) for leaf, vector in (build.method_leaf_state or {}).items()}

    resolved: List[Tuple[complex, Dict[str, np.ndarray]]] = []
    for coefficient, entries in terms:
        products: List[Tuple[complex, Dict[str, np.ndarray]]] = [(complex(coefficient), dict(owned))]
        for label in system_labels:
            contributions = build.local_state(label, entries.get(label, 0))
            expanded = []
            for weight, vectors in contributions:
                for previous_weight, previous in products:
                    expanded.append((previous_weight * complex(weight), {**previous, **vectors}))
            products = expanded
        resolved.extend(products)
    return resolved


def _resolved_terms(build, state: Union[InitialState, "MixedState"]) -> List[Tuple[complex, Dict[str, np.ndarray]]]:
    """Expand a pure or mixed state into per-leaf vectors, with every system label resolved through the build's local-state hook and every method-owned leaf taken from its own hook."""
    system_labels = list(build.system_state_labels or [])
    if build.local_state is None:
        raise NotImplementedError("This build carries no initial-state hooks (BuildResult.local_state is unset), so an initial state cannot be resolved against it; pass initial_state=[...] basis indices over every leaf, or a ready made A=, instead.")
    validate_initial_state(state, system_labels, build.system_state_dims or {}, liouville=build.trace_state is not None)

    terms = mixed_product_terms(state) if build.trace_state is not None else (state.terms or [(1.0, {})])
    return resolve_terms(build, terms, system_labels=system_labels)


def _product_state(tree, leaf_order: Sequence[str], vectors: Dict[str, np.ndarray], dtype, backend: str, ttn_kwargs: dict):
    """A rank-one ttn on ``tree`` holding the product of the given per-leaf vectors."""
    missing = [leaf for leaf in leaf_order if leaf not in vectors]
    if missing:
        raise ValueError(f"No initial state was resolved for the leaves {missing}; the builder's method_leaf_state hook must cover every leaf of the topology that is not a system mode.")
    state = ttn(tree, dtype=dtype, backend=backend, **ttn_kwargs)
    state.set_product([np.ascontiguousarray(vectors[leaf]) for leaf in leaf_order], random_internal=False)
    return state


def assemble_sum_of_products(tree, leaf_order: Sequence[str], terms: Sequence[Tuple[complex, Dict[str, np.ndarray]]], dtype=np.complex128, backend: str = "blas", ttn_kwargs: Optional[dict] = None, capacity=None, options: Optional[dict] = None):
    """Evaluate a sum of product states into a fresh ttn on ``tree``, compressing it with this module's default evaluation options unless ``options`` overrides them.

    :param tree: The tree the state is built on
    :type tree: ntree
    :param leaf_order: The leaf labels of ``tree``, in the order its leaves are visited
    :type leaf_order: list[str]
    :param terms: The (coefficient, {leaf label: vector}) terms of the sum
    :type terms: list[tuple[complex, dict[str, np.ndarray]]]
    :param dtype: The dtype of the assembled state. (Default: np.complex128)
    :type dtype: type, optional
    :param backend: The compute backend of the assembled state. (Default: "blas")
    :type backend: str, optional
    :param ttn_kwargs: Additional keyword arguments forwarded to every ttn constructed here
    :type ttn_kwargs: dict, optional
    :param capacity: The bond dimension capacity tree the result is given, ``tree``'s own when omitted
    :type capacity: ntree, optional
    :param options: Attributes to set on the ttnExpression evaluating the sum, each overriding this module's default for it
    :type options: dict, optional
    :return: The assembled state
    :rtype: ttn

    :raises ValueError: If ``options`` names something the expression does not carry
    """
    ttn_kwargs = ttn_kwargs or {}
    if not terms:
        raise ValueError("A sum of product states needs at least one term.")

    collapsed = collapse_bond_dimensions(tree)
    # the term states are referenced by the expression, so they have to outlive its evaluation
    products = [_product_state(collapsed, leaf_order, vectors, dtype, backend, ttn_kwargs) for _, vectors in terms]
    coefficients = [complex(coefficient) for coefficient, _ in terms]

    with lazy():
        expression = coefficients[0] * products[0]
        for coefficient, product in zip(coefficients[1:], products[1:]):
            expression = expression + coefficient * product

    resolved = dict(_DEFAULT_OPTIONS)
    if capacity is not None:
        resolved["nbond"] = _largest_value(capacity)
    resolved.update(options or {})
    for name, value in resolved.items():
        if not hasattr(expression, name):
            raise ValueError(f"'{name}' is not an option of {type(expression).__name__}; the evaluation options are its own attributes, such as 'mode', 'tol' and 'nbond'.")
        setattr(expression, name, value)

    result = ttn(tree, capacity, dtype=dtype, backend=backend, **ttn_kwargs) if capacity is not None else ttn(tree, dtype=dtype, backend=backend, **ttn_kwargs)
    expression.evaluate(result)
    result.orthogonalise()
    return result


def _is_basis_vector(vector: np.ndarray) -> Optional[int]:
    """The basis index a vector holds if it is a unit basis vector, and None otherwise."""
    index = int(np.argmax(np.abs(vector)))
    unit = np.zeros_like(vector)
    unit[index] = 1.0
    return index if np.array_equal(vector, unit) else None


def _normalised_state(state: Union[InitialState, MixedState], liouville: bool = False) -> Union[InitialState, MixedState]:
    """Return a copy of a state with every local entry scaled to unit norm or unit trace, leaving a Liouville build's rank-one terms to the state's global trace correction.

    :param state: The state to normalise
    :type state: InitialState or MixedState
    :param liouville: Whether this state feeds a density-operator build. (Default: False)
    :type liouville: bool, optional
    :return: The normalised state
    :rtype: InitialState or MixedState
    """
    if isinstance(state, InitialState):
        if liouville:
            return state
        return InitialState([(coefficient, {label: _normalised_entry(entry, label) for label, entry in entries.items()}) for coefficient, entries in state.terms])
    terms = []
    for term in state.terms:
        if isinstance(term, ProductTerm):
            terms.append(term if liouville else ProductTerm(term.coefficient, {label: _normalised_entry(entry, label) for label, entry in term.entries.items()}))
        elif liouville and term.ket is term.bra:
            terms.append(term)
        else:
            terms.append(OuterTerm(term.coefficient, _normalised_state(term.ket), _normalised_state(term.bra)))
    return MixedState(terms)


def _normalised_entry(entry: Entry, label: str) -> Entry:
    """Scale a local entry to unit norm (a state vector) or unit trace (a density matrix), leaving a basis index alone."""
    if isinstance(entry, (int, np.integer)):
        return entry
    array = np.asarray(entry, dtype=np.complex128)
    if array.ndim == 2:
        trace = complex(np.trace(array))
        if abs(trace) == 0.0:
            raise ValueError(f"The local density matrix given for mode '{label}' has zero trace, so it cannot be normalised; pass normalise=False to use it as it stands.")
        return array / trace
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        raise ValueError(f"The state vector given for mode '{label}' has zero norm, so it cannot be normalised; pass normalise=False to use it as it stands.")
    return array / norm


def state_from_initial_state(build, state: Union[InitialState, MixedState], dtype=np.complex128, normalise: bool = True, options: Optional[dict] = None, pad: bool = True):
    """Assemble a pure or mixed initial state on a build's topology and capacity, with every method-owned leaf filled in by the build.

    :param build: The build whose topology, capacity and initial-state hooks the state is assembled against
    :type build: BuildResult
    :param state: The pure or mixed state over the build's system modes
    :type state: InitialState or MixedState
    :param dtype: The dtype of the assembled state. (Default: np.complex128)
    :type dtype: type, optional
    :param normalise: Whether to scale the state to unit norm, or to unit trace on a Liouville-family build. (Default: True)
    :type normalise: bool, optional
    :param options: Attributes to set on the ttnExpression that sums the state's terms, each overriding the default evaluation option for it
    :type options: dict, optional
    :param pad: Whether an assembled sum is padded up to the build's proposed bond dimensions, so that it starts on the same manifold as a single product term. (Default: True)
    :type pad: bool, optional
    :return: The assembled state
    :rtype: ttn

    :raises ValueError: If a term names a mode that is not a system mode of this build, or if the sum comes out with less weight than it was given without any truncating option having been asked for
    """
    liouville = build.trace_state is not None
    if normalise:
        state = _normalised_state(state, liouville=liouville)
    resolved = _resolved_terms(build, state)
    leaf_order = build.topology.leaf_order()

    scale = 1.0 + 0.0j
    if normalise:
        weight = mixed_state_trace(state if liouville else outer(state))
        if abs(weight) == 0.0:
            raise ValueError("The initial state has zero trace (or zero norm on a Hilbert-space build), so it cannot be normalised; pass normalise=False, or give a state with non-zero weight.")
        scale = complex(1.0 / (weight if liouville else np.sqrt(weight)))

    if len(resolved) == 1 and abs(scale - 1.0) <= _WEIGHT_TOLERANCE:
        return _single_product_state(build, resolved[0][1], leaf_order, dtype)

    scaled = [(scale * coefficient, vectors) for coefficient, vectors in resolved]
    state = assemble_sum_of_products(build.topology.tree, leaf_order, scaled, dtype=dtype, backend=build.backend, capacity=build.capacity.tree, options=options)
    if not any(name in (options or {}) for name in _TRUNCATING_OPTIONS):
        _check_representable(state, abs(scale) * _resolved_norm(resolved))
    if pad:
        pad_to_topology(state, build)
    return state


def pad_to_topology(state, build) -> None:
    """Pad a state up to the bond dimensions the build proposed, so that it starts on the same manifold as a single product term.

    :param state: The state to pad, modified in place
    :type state: ttn or ms_ttn
    :param build: The build whose topology and capacity hold the target bond dimensions
    :type build: BuildResult
    """
    state.pad_to(build.topology.tree, build.capacity.tree)


def pad_bond_dimensions(state, reference) -> None:
    """Grow every bond of a state up to the reference state's bond dimension, with unoccupied orthonormal functions that leave the state it holds unchanged.

    :param state: The state to pad, modified in place
    :type state: ttn or ms_ttn
    :param reference: The state whose bond dimensions are the target, of the same topology
    :type reference: ttn or ms_ttn
    """
    state.pad_to(reference)


def _largest_value(tree) -> int:
    """The largest value held by any node of a tree of bond dimensions."""
    largest = 1
    stack = [tree.root()]
    while stack:
        node = stack.pop()
        largest = max(largest, int(node.value))
        for i in range(node.size()):
            stack.append(node.at(i))
    return largest


def topology_max_bond(topology, dtype=np.complex128) -> int:
    """The largest bond dimension a tree of bond dimensions actually gives rise to, after the local dimensions have capped it.

    :param topology: The tree of bond dimensions
    :type topology: ntree
    :param dtype: The dtype of the empty state used to read the capped dimensions off
    :type dtype: type, optional
    :return: The largest bond dimension
    :rtype: int
    """
    return int(ttn(topology, dtype=dtype).maximum_bond_dimension())


def _single_product_state(build, vectors: Dict[str, np.ndarray], leaf_order: Sequence[str], dtype):
    """A single product term on the build's topology and capacity, set by basis index wherever every leaf holds a basis vector."""
    state = ttn(build.topology.tree, build.capacity.tree, dtype=dtype, backend=build.backend)
    indices = [_is_basis_vector(vectors[leaf]) for leaf in leaf_order]
    if all(index is not None for index in indices):
        state.set_state(indices, random_internal=False)
    else:
        state.set_product([np.ascontiguousarray(vectors[leaf]) for leaf in leaf_order], random_internal=False)
    return state


def _resolved_norm(terms: Sequence[Tuple[complex, Dict[str, np.ndarray]]]) -> float:
    """The exact norm of a sum of product states, from the overlaps of their per-leaf vectors."""
    total = 0.0 + 0.0j
    for ket_coefficient, ket in terms:
        for bra_coefficient, bra in terms:
            contribution = ket_coefficient * np.conj(bra_coefficient)
            for leaf, vector in ket.items():
                contribution *= np.vdot(bra[leaf], vector)
            total += contribution
    return float(np.sqrt(abs(total)))


def _check_representable(state, exact_norm: float) -> None:
    """Raise if an assembled sum came out with less weight than the terms it was given, which no untruncated evaluation should do."""
    if exact_norm <= 0.0:
        return
    defect = 1.0 - min(state.norm() / exact_norm, 1.0) ** 2
    if defect > _WEIGHT_TOLERANCE:
        raise ValueError(f"The initial state could not be represented on this build's tree: assembling it lost a relative weight of {np.sqrt(abs(defect)):.3e} at the bond dimensions {state.bond_dimensions()}, whose capacities are {state.bond_capacities()}. Rebuild with a larger max_chi, or give a state of lower rank.")


def _set_mode_local_dim(build: BuildResult, set_label: str, liouville: bool) -> int:
    """The Hilbert-space dimension a set-mode entry is validated/vectorised against: sqrt(nset) on a Liouville build (paired grouping), nset otherwise."""
    if not liouville:
        return build.nset
    dim = int(round(build.nset ** 0.5))
    if dim * dim != build.nset:
        raise NotImplementedError(f"The promoted set mode '{set_label}' has nset={build.nset}, which is not a perfect square, so it cannot be a paired Liouville-space composite (label, label~); an InitialState/MixedState cannot be routed to its slices in this build's convention.")
    return dim


def _check_set_mode_not_fermionic(build: BuildResult, set_label: str) -> None:
    """Raise if the promoted set mode has fermionic primitive content, whose vectorisation this module does not implement."""
    primitives = (build.set_mode_info or (None, {}))[1]
    if any(mode.fermionic() for mode in primitives.values()):
        raise NotImplementedError(f"The promoted set mode '{set_label}' is fermionic, and a fermionic local state is vectorised in the phased superfermion convention rather than as a plain vec(rho); give the initial state as a ready made A=, instead.")


def _set_mode_amplitudes(build: BuildResult, set_label: str, entry: Entry, liouville: bool, dim: int) -> np.ndarray:
    """The length-nset vector of slice amplitudes a set-mode entry (index/vector, or a density matrix on a Liouville build) expands to."""
    if liouville:
        return local_density_matrix(entry, dim, set_label).reshape(-1)
    return _as_vector(entry, dim, set_label)


def multiset_state_from_initial_state(build: BuildResult, initial_state=None, dtype=np.complex128, normalise: bool = True, options: Optional[dict] = None, pad: bool = True):
    """Assemble a multiset initial state on a build's topology, routing each product term to the slice its set-mode entry names.

    :param build: The multiset build (``build.nset`` set) whose topology, capacity and initial-state hooks the state is assembled against
    :type build: BuildResult
    :param initial_state: The pure or mixed state over the build's system modes (the promoted set mode included), the build's own default when omitted
    :type initial_state: InitialState or MixedState or dict, optional
    :param dtype: The dtype of the assembled state. (Default: np.complex128)
    :type dtype: type, optional
    :param normalise: Whether to scale the state to unit norm, or to unit trace on a Liouville-family build. (Default: True)
    :type normalise: bool, optional
    :param options: Attributes to set on the ttnExpression assembling any slice that needs a genuine sum of terms
    :type options: dict, optional
    :param pad: Whether a slice assembled from a sum is padded up to the build's proposed bond dimensions, so that every slice starts on the same manifold. (Default: True)
    :type pad: bool, optional
    :return: The assembled multiset state
    :rtype: ms_ttn

    :raises NotImplementedError: If this build has no set_mode_info, or if the set mode's local state cannot be vectorised in this build's convention
    :raises ValueError: If a term names a mode that is not a system mode of this build
    """
    if initial_state is None:
        initial_state = build.initial_state
    if isinstance(initial_state, dict):
        initial_state = mixed_state_from_entries(initial_state)
    if initial_state is None and build.local_state is not None:
        initial_state = InitialState.product()
    if not isinstance(initial_state, (InitialState, MixedState)):
        raise NotImplementedError("A multiset initial state is assembled from an InitialState, a MixedState or a dict of local states; a list of basis indices over every leaf has no single meaning across slices for a multiset build - pass one of those, or a ready made A=.")
    if build.set_mode_info is None:
        raise NotImplementedError("This multiset build carries no set_mode_info (the promoted set-mode label is unknown), so an initial state cannot be routed to its slices; pass a ready made A= instead.")

    if normalise:
        initial_state = _normalised_state(initial_state)

    set_label = build.set_mode_info[0]
    liouville = build.trace_state is not None
    _check_set_mode_not_fermionic(build, set_label)
    dim = _set_mode_local_dim(build, set_label, liouville)

    system_labels = [set_label] + list(build.system_state_labels or [])
    local_dims = dict(build.system_state_dims or {})
    local_dims[set_label] = dim
    validate_initial_state(initial_state, system_labels, local_dims, liouville=liouville)

    raw_terms = mixed_product_terms(initial_state) if liouville else (initial_state.terms or [(1.0, {})])

    by_slice: Dict[int, List[Tuple[complex, Dict[str, Entry]]]] = {}
    for coefficient, entries in raw_terms:
        remaining = {label: entry for label, entry in entries.items() if label != set_label}
        amplitudes = _set_mode_amplitudes(build, set_label, entries.get(set_label, 0), liouville, dim)
        for k, amplitude in enumerate(amplitudes):
            if amplitude == 0.0:
                continue
            by_slice.setdefault(k, []).append((complex(coefficient) * complex(amplitude), remaining))

    return _assemble_slices(build, by_slice, dtype=dtype, options=options, pad=pad)


def _assemble_slices(build: BuildResult, by_slice: Dict[int, List[Tuple[complex, Dict[str, Entry]]]], dtype, options: Optional[dict], pad: bool = True):
    """Build every slice of a multiset state: single-term (and unpopulated) slices batched through ms_ttn.set_product, multi-term slices overwritten one at a time via assign_slice."""
    nset = build.nset
    leaf_order = build.topology.leaf_order()

    coefficients: List[complex] = [0.0 + 0.0j] * nset
    products: List[Optional[List[np.ndarray]]] = [None] * nset
    summed: Dict[int, List[Tuple[complex, Dict[str, np.ndarray]]]] = {}

    for k in range(nset):
        terms_k = by_slice.get(k) or [(0.0 + 0.0j, {})]
        resolved = resolve_terms(build, terms_k) if len(terms_k) == 1 else None
        if resolved is not None and len(resolved) == 1:
            coefficient, vectors = resolved[0]
            missing = [leaf for leaf in leaf_order if leaf not in vectors]
            if missing:
                raise ValueError(f"No initial state was resolved for the leaves {missing} of slice {k}; the builder's method_leaf_state hook must cover every leaf of the topology that is not a system mode.")
            coefficients[k] = coefficient
            products[k] = [np.ascontiguousarray(vectors[leaf]) for leaf in leaf_order]
        else:
            summed[k] = resolve_terms(build, terms_k)

    placeholder = None
    for k in summed:
        if placeholder is None:
            placeholder = resolve_terms(build, [(1.0, {})])[0][1]
            placeholder = [np.ascontiguousarray(placeholder[leaf]) for leaf in leaf_order]
        products[k] = placeholder

    A = ms_ttn(nset, build.topology.tree, build.capacity.tree, dtype=dtype, backend=build.backend)
    A.set_product(np.array(coefficients, dtype=dtype), products, random_internal=False)

    for k, terms_k in summed.items():
        slice_state = assemble_sum_of_products(build.topology.tree, leaf_order, terms_k, dtype=dtype, backend=build.backend, capacity=build.capacity.tree, options=options)
        A.assign_slice(k, slice_state)

    # only a slice assembled from a sum comes out below the proposed bond dimensions
    if pad and summed:
        pad_to_topology(A, build)

    return A


def state_from_build(build, initial_state=None, dtype=np.complex128, normalise: bool = True, options: Optional[dict] = None, pad: bool = True):
    """Construct the initial state of a build's topology, from an InitialState, a list of basis indices over every leaf (dense builds only, ignoring the other options), or the build's own default."""
    if build.state_kind == "multiset":
        return multiset_state_from_initial_state(build, initial_state=initial_state, dtype=dtype, normalise=normalise, options=options, pad=pad)
    if initial_state is None:
        initial_state = build.initial_state
    if isinstance(initial_state, dict):
        initial_state = mixed_state_from_entries(initial_state)
    if initial_state is None and build.local_state is not None:
        initial_state = InitialState.product()
    if isinstance(initial_state, (InitialState, MixedState)):
        return state_from_initial_state(build, initial_state, dtype=dtype, normalise=normalise, options=options, pad=pad)

    A = ttn(build.topology.tree, build.capacity.tree, dtype=dtype, backend=build.backend)
    A.set_state(list(initial_state) if initial_state is not None else [0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    return A
