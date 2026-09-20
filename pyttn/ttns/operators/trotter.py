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

from functools import reduce
from typing import Optional, Union

import numpy as np
from scipy.linalg import expm

from pyttn.ttnpp import convert_to_dense, eval_mode

from ..sop.labelled_SOP import lCSOP
from ..sop.labelled_sSOP import lSOP
from ..sop.sSOPExt import coeff as _coeff, sNBO, sOP
from ..sop.system_information import SystemInfo

from .labelled_Op import lOp
from .opLayerExt import OpLayer

__all__ = ["TrotterSequence"]


# exp(tau * B) is reused whenever the same block is asked for at the same tau - within one
# sequence (a symmetric sequence repeats every tau) and across sequences built from the same
# generator, dt and order.
_EXPM_CACHE: dict = {}
_EXPM_HITS = 0
_EXPM_MISSES = 0

# eval_mode.exact applies a layer without any truncation at all - it honours neither tol nor
# nbond - so a sequence of layers would multiply the state's bond dimensions up without bound.
_DEFAULT_APPLY_OPTIONS = {"mode": eval_mode.zipup, "tol": 1e-13}


_FERMIONIC_MESSAGE = (
    "TrotterSequence does not support fermionic modes - a Jordan-Wigner string makes a term's "
    "support the whole ordering, so the terms are not few-body and cannot be coloured."
)


def _reject_fermionic_modes(terms: list, system_info: SystemInfo) -> None:
    """Raise if any term acts on a composite mode holding a fermionic primitive mode."""
    fermionic = set(system_info.fermionic_primitive_labels())
    if not fermionic:
        return
    touched = {label for _, matrices in terms for label in matrices}
    offending = sorted(
        label for label in touched if any(p in fermionic for p in system_info.primitive_labels(label))
    )
    if offending:
        raise NotImplementedError(f"{_FERMIONIC_MESSAGE}  Offending modes: {offending}.")


def _cached_expm(block, tau):
    """Return exp(tau*block), reusing a previously computed exponential where possible."""
    global _EXPM_HITS, _EXPM_MISSES
    key = (block.shape, block.tobytes(), complex(tau))
    if key in _EXPM_CACHE:
        _EXPM_HITS += 1
        return _EXPM_CACHE[key]
    _EXPM_MISSES += 1
    result = np.ascontiguousarray(expm(tau * block), dtype=np.complex128)
    _EXPM_CACHE[key] = result
    return result


def _primitive_to_composite(system_info: SystemInfo) -> dict:
    """Map every primitive label to the composite mode (tree leaf) that contains it."""
    out = {}
    for composite, primitives in system_info.items():
        for primitive in primitives:
            out[primitive] = composite
    return out


def _local_matrix(system_info: SystemInfo, composite: str, ops: list, coeff=None, dtype=np.complex128):
    """Dense matrix of a product of named operators on one composite mode, in the library's own index order."""
    sub = SystemInfo({composite: dict(system_info[composite])})
    raw = sub.build_system_modes([composite])
    index = raw["primitive_label_to_index"]

    # a fresh sNBO has a zero coefficient, so the unit coefficient has to be set explicitly.
    term = sNBO(dtype=dtype)
    term.coeff = _coeff(1.0, dtype=dtype) if coeff is None else coeff
    for primitive, name, fermionic in ops:
        term.insert_back(sOP(name, index[primitive], fermionic))
    return np.array(convert_to_dense(term, raw["system_modes"]), dtype=np.complex128)


def _terms_from_labelled(generator: Union[lSOP, lCSOP], system_info: SystemInfo) -> list:
    """Reduce a labelled operator to a list of (1.0, {composite label: local matrix}) terms."""
    if isinstance(generator, lCSOP):
        generator = generator.expand()

    dtype = np.complex128 if generator.complex_dtype() else np.float64
    primitive_map = _primitive_to_composite(system_info)

    terms = []
    for term in generator.expr:
        if term.coeff.is_time_dependent():
            raise ValueError(
                "TrotterSequence cannot exponentiate a time-dependent coefficient; supply the "
                "generator with numerical coefficients."
            )
        grouped = {}
        for op in term.ops:
            if op.fermionic:
                raise NotImplementedError(_FERMIONIC_MESSAGE)
            label = generator.index_to_label[op.mode]
            composite = primitive_map.get(label, label if label in system_info else None)
            if composite is None:
                raise ValueError(f"The generator refers to a label '{label}' that is not in the SystemInfo.")
            grouped.setdefault(composite, []).append((label, op.op, op.fermionic))

        if not grouped:
            raise ValueError("TrotterSequence cannot handle a constant (identity) term in the generator.")

        # the term's coefficient is folded into the first factor so that the product of the
        # per-label matrices reproduces the whole term.
        matrices = {}
        for i, (composite, ops) in enumerate(sorted(grouped.items())):
            matrices[composite] = _local_matrix(
                system_info, composite, ops, coeff=term.coeff if i == 0 else None, dtype=dtype
            )
        terms.append((1.0, matrices))
    return terms


def _terms_from_list(generator, system_info: SystemInfo) -> list:
    """Validate an explicit list of (coefficient, {label: local matrix}) terms."""
    primitive_map = _primitive_to_composite(system_info)
    terms = []
    for coefficient, matrices in generator:
        resolved = {}
        for label, matrix in matrices.items():
            composite = label if label in system_info else primitive_map.get(label)
            if composite is None:
                raise ValueError(f"The generator refers to a label '{label}' that is not in the SystemInfo.")
            M = np.asarray(matrix, dtype=np.complex128)
            d = system_info.local_dim(composite)
            if M.shape != (d, d):
                raise ValueError(
                    f"The matrix given for label '{label}' has shape {M.shape}, but composite mode "
                    f"'{composite}' has local dimension {d}."
                )
            if composite in resolved:
                raise ValueError(f"A single term supplies two matrices for composite mode '{composite}'.")
            resolved[composite] = M
        if not resolved:
            raise ValueError("TrotterSequence cannot handle a constant (identity) term in the generator.")
        terms.append((complex(coefficient), resolved))
    return terms


def _merge_blocks(terms: list, position: dict) -> list:
    """Sum every term of identical support into one dense block, exactly."""
    blocks = {}
    for coefficient, matrices in terms:
        support = tuple(sorted(matrices, key=lambda label: position[label]))
        block = reduce(np.kron, [matrices[label] for label in support])
        block = complex(coefficient) * block
        if support in blocks:
            blocks[support] = blocks[support] + block
        else:
            blocks[support] = block
    return [(support, blocks[support]) for support in sorted(blocks, key=lambda s: [position[l] for l in s])]


def _colour(supports: list) -> list:
    """Greedily colour the support-overlap graph largest-degree-first, returning the colour classes."""
    sets = [set(support) for support in supports]
    degree = [sum(1 for j, other in enumerate(sets) if j != i and sets[i] & other) for i in range(len(sets))]
    order = sorted(range(len(sets)), key=lambda i: (-degree[i], supports[i]))

    classes: list = []
    for i in order:
        for members in classes:
            if not any(sets[i] & sets[j] for j in members):
                members.append(i)
                break
        else:
            classes.append([i])
    return [sorted(members, key=lambda i: supports[i]) for members in classes]


def _sequence(nclasses: int, order: int) -> list:
    """Return the symmetric sequence of (colour class, fraction of dt) steps for the requested order."""
    if nclasses == 0:
        return []

    def first_order(fraction):
        return [(c, fraction) for c in range(nclasses)]

    def strang(fraction):
        return [(c, 0.5 * fraction) for c in range(nclasses)] + [
            (c, 0.5 * fraction) for c in reversed(range(nclasses))
        ]

    if order == 1:
        raw = first_order(1.0)
    elif order == 2:
        raw = strang(1.0)
    else:
        raise ValueError(f"Unsupported Trotter order {order}; expected 1 or 2.")

    # adjacent appearances of the same colour class are one exponential of the summed tau.
    merged: list = []
    for c, fraction in raw:
        if merged and merged[-1][0] == c:
            merged[-1] = (c, merged[-1][1] + fraction)
        else:
            merged.append((c, fraction))
    return merged


def _paired_superoperator(block, dims, coefficient):
    """Map a Hilbert-space block to coefficient*(h (x) 1 - 1 (x) h^T) on interleaved paired leaves."""
    D = int(np.prod(dims))
    identity = np.eye(D, dtype=np.complex128)
    S = coefficient * (np.kron(block, identity) - np.kron(identity, block.T))
    return _interleave(S, dims)


def _paired_side(block, dims, scalar, ket: bool):
    """One side of a Hamiltonian block's superoperator, acting on the ket leg or transposed on the bra leg of interleaved paired leaves."""
    D = int(np.prod(dims))
    identity = np.eye(D, dtype=np.complex128)
    factor = _cached_expm(block, scalar)
    S = np.kron(factor, identity) if ket else np.kron(identity, factor.T)
    return _interleave(S, dims)


def _paired_dissipator(jump, dims, rate):
    """Lindblad dissipator rate*(L rho L^dag - {L^dag L, rho}/2) on interleaved paired leaves."""
    D = int(np.prod(dims))
    identity = np.eye(D, dtype=np.complex128)
    LdL = jump.conj().T @ jump
    S = rate * (
        np.kron(jump, jump.conj())
        - 0.5 * np.kron(LdL, identity)
        - 0.5 * np.kron(identity, LdL.T)
    )
    return _interleave(S, dims)


def _interleave(S, dims):
    """Reorder a (ket block, bra block) superoperator into one paired leaf of dimension d^2 per mode."""
    n = len(dims)
    shape = list(dims) * 4
    perm = []
    for i in range(n):
        perm += [i, n + i]
    perm = perm + [2 * n + p for p in perm]
    D = int(np.prod(dims)) ** 2
    return np.ascontiguousarray(S.reshape(shape).transpose(perm).reshape(D, D))


class TrotterSequence:
    """A symmetric product of few-body gate layers approximating exp(dt*coefficient*G) for a sum-of-products generator G.

    Terms of identical support are summed into one dense block first, which is exact.  The blocks
    are then partitioned into colour classes by greedy colouring of the support-overlap graph, so
    that the blocks within a class act on disjoint leaves and their exponentials multiply exactly;
    only the ordering of the classes carries Trotter error.

    :param generator: The generator, either as a labelled operator or as a list of
        ``(coefficient, {label: local matrix})`` terms
    :type generator: lSOP or lCSOP or list
    :param system_info: The system information for the space the gates act on
    :type system_info: SystemInfo
    :param dt: The time step the sequence represents
    :type dt: float
    :param order: The order of the sequence - 1 or 2 (Strang).  (Default: 2)
    :type order: int, optional
    :param ordering: The composite labels in tree leaf order.  (Default: the SystemInfo's own order)
    :type ordering: list[str], optional
    :param coefficient: The factor multiplying the generator, ``-1j`` for a Hamiltonian.  (Default: -1j)
    :type coefficient: complex, optional
    :param liouville: Whether to promote a Hilbert-space generator to paired-Liouville
        superoperators on leaves of dimension d^2.  (Default: False)
    :type liouville: bool, optional
    :param dissipators: Lindblad jump operators as ``(rate, {label: local matrix})`` pairs, added
        to the superoperator blocks.  Requires ``liouville=True``.
    :type dissipators: list, optional
    :param dtype: The dtype of the emitted layers.  (Default: numpy.complex128)
    :type dtype: Union[complex, numpy.complex128], optional
    :param backend: The backend of the emitted layers.  Either "blas" or "cuda".  (Default: "blas")
    :type backend: str, optional
    :param apply_options: Options forwarded to :meth:`pyttn.ttn.apply_operators` by :meth:`apply`
        and :meth:`step`.  The default truncates each layer at a tolerance of 1e-13, because
        ``eval_mode.exact`` never truncates and a sequence of layers would otherwise multiply the
        state's bond dimensions up without bound.
    :type apply_options: dict, optional
    :param factorise: Whether a Liouville-space Hamiltonian block is emitted as separate ket and bra gate layers, which lowers the operator bond for very large bond dimension models once the layers are compressed. (Default: False)
    :type factorise: bool, optional
    """

    def __init__(
        self,
        generator,
        system_info: SystemInfo,
        dt: float,
        order: int = 2,
        ordering: Optional[list] = None,
        coefficient: complex = -1j,
        liouville: bool = False,
        dissipators: Optional[list] = None,
        dtype=np.complex128,
        backend: str = "blas",
        apply_options: Optional[dict] = None,
        factorise: bool = False,
    ):
        if dissipators and not liouville:
            raise ValueError("Dissipators are only meaningful in Liouville space; pass liouville=True.")

        if isinstance(generator, (lSOP, lCSOP)):
            terms = _terms_from_labelled(generator, system_info)
        else:
            terms = _terms_from_list(generator, system_info)
        _reject_fermionic_modes(terms, system_info)

        self._hilbert_info = system_info
        self._system_info = system_info.liouville_space(grouping="paired", suffix="~") if liouville else system_info
        self._ordering = list(ordering) if ordering is not None else self._system_info.composite_labels()
        position = {label: i for i, label in enumerate(self._ordering)}

        missing = [label for label in self._system_info.composite_labels() if label not in position]
        if missing:
            raise ValueError(f"The ordering is missing the composite modes {missing}.")

        raw_blocks = _merge_blocks(terms, position)
        # the Hilbert-space block of every support that factorises into a ket and a bra gate
        self._hilbert_blocks: dict = {}
        if liouville:
            promoted = []
            for support, block in raw_blocks:
                dims = [self._hilbert_info.local_dim(label) for label in support]
                promoted.append((support, _paired_superoperator(block, dims, coefficient)))
                self._hilbert_blocks[support] = block
            raw_blocks = promoted
            for rate, matrices in dissipators or []:
                support, jump = self._jump_operator(matrices, position)
                dims = [self._hilbert_info.local_dim(label) for label in support]
                raw_blocks = _add_block(raw_blocks, support, _paired_dissipator(jump, dims, complex(rate)), position)
                self._hilbert_blocks.pop(support, None)
        else:
            raw_blocks = [(support, complex(coefficient) * block) for support, block in raw_blocks]

        self._blocks = raw_blocks
        self._supports = [support for support, _ in raw_blocks]
        self._classes = _colour(self._supports)
        self._sequence = _sequence(len(self._classes), order)

        self._dt = float(dt)
        self._order = int(order)
        self._dtype = dtype
        self._backend = backend
        self._apply_options = dict(_DEFAULT_APPLY_OPTIONS if apply_options is None else apply_options)

        self._factorise = bool(factorise) and liouville and bool(self._hilbert_blocks)
        self._coefficient = complex(coefficient)

        self._ops: list = []
        self._layers: list = []
        self._taus: list = []
        self._layer_classes: list = []
        for c, fraction in self._sequence:
            tau = fraction * self._dt
            # a factorised class emits its ket gates and then its bra gates as separate layers, since gates sharing a support cannot share a layer
            sides: list = [[], []]
            for i in self._classes[c]:
                support, block = self._blocks[i]
                dims = [self._system_info.local_dim(label) for label in support]
                hdims = [self._hilbert_info.local_dim(label) for label in support]
                if self._factorise and support in self._hilbert_blocks:
                    hblock = self._hilbert_blocks[support]
                    matrices = [_paired_side(hblock, hdims, self._coefficient * tau, True),
                                _paired_side(hblock, hdims, -self._coefficient * tau, False)]
                else:
                    matrices = [_cached_expm(block, tau)]
                for side, matrix in enumerate(matrices):
                    gate = lOp(matrix, list(support), dims)
                    sides[side].append(gate.resolve(self._system_info, self._ordering, dtype=dtype, backend=backend))
            for ops in sides:
                if not ops:
                    continue
                layer = OpLayer(dtype=dtype, backend=backend)
                for op in ops:
                    layer.append(op)
                self._ops.append(ops)
                self._layers.append(layer)
                self._taus.append(tau)
                self._layer_classes.append(c)

    def _jump_operator(self, matrices, position):
        """Resolve a dissipator's labelled matrices into one support-ordered dense jump operator."""
        primitive_map = _primitive_to_composite(self._hilbert_info)
        resolved = {}
        for label, matrix in matrices.items():
            composite = label if label in self._hilbert_info else primitive_map.get(label)
            if composite is None:
                raise ValueError(f"A dissipator refers to a label '{label}' that is not in the SystemInfo.")
            resolved[composite] = np.asarray(matrix, dtype=np.complex128)
        support = tuple(sorted(resolved, key=lambda label: position[label]))
        return support, reduce(np.kron, [resolved[label] for label in support])

    @classmethod
    def build(cls, generator, system_info: SystemInfo, dt: float, order: int = 2, backend: str = "blas", **kwargs) -> "TrotterSequence":
        """Build the sequence for a generator, time step and order.

        :param generator: The generator, as for the constructor
        :type generator: lSOP or lCSOP or list
        :param system_info: The system information for the space the gates act on
        :type system_info: SystemInfo
        :param dt: The time step the sequence represents
        :type dt: float
        :param order: The order of the symmetric sequence.  (Default: 2)
        :type order: int, optional
        :param backend: The backend of the emitted layers.  (Default: "blas")
        :type backend: str, optional
        :param `**kwargs`: Any other constructor argument
        :returns: The sequence
        :rtype: TrotterSequence
        """
        return cls(generator, system_info, dt, order=order, backend=backend, **kwargs)

    @property
    def layers(self) -> list:
        """The gate layers, in the order they are applied."""
        return list(self._layers)

    @property
    def operators(self) -> list:
        """The resolved operators of each layer, in the order they are applied."""
        return [list(ops) for ops in self._ops]

    @property
    def factorise(self) -> bool:
        """Whether the Liouville blocks are emitted as separate ket and bra gates."""
        return self._factorise

    @property
    def taus(self) -> list:
        """The time step each layer exponentiates."""
        return list(self._taus)

    @property
    def layer_classes(self) -> list:
        """The colour class each layer comes from."""
        return list(self._layer_classes)

    @property
    def class_supports(self) -> list:
        """The supports of the blocks in each colour class."""
        return [[self._supports[i] for i in members] for members in self._classes]

    @property
    def supports(self) -> list:
        """The support of every block, one entry per block."""
        return list(self._supports)

    @property
    def blocks(self) -> list:
        """The merged ``(support, generator block)`` pairs the sequence exponentiates."""
        return [(support, block.copy()) for support, block in self._blocks]

    @property
    def dt(self) -> float:
        """The time step the whole sequence represents."""
        return self._dt

    @property
    def order(self) -> int:
        """The order of the sequence."""
        return self._order

    @property
    def system_info(self) -> SystemInfo:
        """The system information of the space the gates act on."""
        return self._system_info

    @property
    def apply_options(self) -> dict:
        """The options :meth:`apply` forwards to :meth:`pyttn.ttn.apply_operators`."""
        return dict(self._apply_options)

    @property
    def ordering(self) -> list:
        """The composite labels in tree leaf order."""
        return list(self._ordering)

    def __len__(self) -> int:
        """The number of layers."""
        return len(self._layers)

    def apply(self, A, **apply_kwargs) -> None:
        """Apply the whole sequence to a state, advancing it by one time step.

        :param A: The state, whose leaves are ordered as this sequence's ordering
        :type A: ttn
        :param `**apply_kwargs`: Options forwarded to :meth:`pyttn.ttn.apply_operators`,
            overriding this sequence's own ``apply_options``
        """
        options = dict(self._apply_options)
        options.update(apply_kwargs)
        for ops in self._ops:
            A.apply_operators(ops, **options)

    def step(self, A, nsteps: int = 1, **apply_kwargs) -> None:
        """Advance a state by a whole number of time steps.

        :param A: The state to advance
        :type A: ttn
        :param nsteps: The number of steps to take.  (Default: 1)
        :type nsteps: int, optional
        :param `**apply_kwargs`: Options forwarded to :meth:`pyttn.ttn.apply_operators`
        """
        for _ in range(int(nsteps)):
            self.apply(A, **apply_kwargs)

    @staticmethod
    def cache_info() -> dict:
        """The exponential cache's hit, miss and entry counts.

        :returns: The counters
        :rtype: dict
        """
        return {"hits": _EXPM_HITS, "misses": _EXPM_MISSES, "size": len(_EXPM_CACHE)}

    @staticmethod
    def cache_clear() -> None:
        """Discard every cached exponential and reset the counters."""
        global _EXPM_HITS, _EXPM_MISSES
        _EXPM_CACHE.clear()
        _EXPM_HITS = 0
        _EXPM_MISSES = 0

    def __repr__(self) -> str:
        return (
            f"TrotterSequence(nblocks={len(self._blocks)}, nclasses={len(self._classes)}, "
            f"nlayers={len(self._layers)}, dt={self._dt}, order={self._order})"
        )


def _add_block(blocks: list, support, block, position: dict) -> list:
    """Add a block to the list, summing it into an existing block of the same support."""
    for i, (existing, matrix) in enumerate(blocks):
        if existing == support:
            blocks[i] = (existing, matrix + block)
            return blocks
    blocks.append((support, block))
    return sorted(blocks, key=lambda entry: [position[label] for label in entry[0]])
