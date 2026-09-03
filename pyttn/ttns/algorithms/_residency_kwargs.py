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

"""Shared handling for the heterogeneous residency policy's factory kwargs.

The tdvp/dmrg/shift-invert sweeping engines' cuda backend exposes a
heterogeneous host/device residency policy through two properties,
``gpu_threshold`` and ``gpu_return_threshold`` (see
``python/ttns/algorithms/common_bindings.hpp::bind_sweeping_common<cuda>``).
They are bound only on the cuda engines - the blas backend is a single memory
space, so the policy is meaningless there - and the C++ constructors do not
accept them at all, so a factory function that wants to expose them as
constructor-style kwargs has to pop them out of ``**kwargs`` before the C++
constructor sees them and apply them afterwards, as properties, on a cuda
engine only.

This module is that shared logic, used by both
:mod:`pyttn.ttns.algorithms.tdvpExt` and :mod:`pyttn.ttns.algorithms.dmrgExt`
so the three-kwarg semantics (including the blas-side validation) live in one
place rather than being duplicated across the six factory helpers.

Heterogeneous placement is opt in: the C++ default of ``gpu_threshold = 0``
runs every operation on the device exactly as it did before the policy
existed.
"""

from typing import Optional, Tuple

#: The planned heterogeneous placement band: a node is placed on the device
#: once it holds at least this many elements.  Matches the value documented
#: for ``gpu_threshold`` in common_bindings.hpp.
GPU_THRESHOLD_BAND = 1 << 15

#: The return half of the planned band: a node is placed on the host once it
#: holds fewer than this many elements.  Equal to the C++ default of
#: ``gpu_return_threshold``, kept as an explicit constant here since
#: ``gpu_only=False`` sets it deliberately rather than merely relying on that
#: default.
GPU_RETURN_THRESHOLD_BAND = 1 << 14


def pop_residency_kwargs(backend: str, kwargs: dict) -> Optional[Tuple[int, Optional[int]]]:
    """Pop and resolve the residency kwargs from a factory's ``**kwargs``.

    Removes ``gpu_threshold``, ``gpu_return_threshold`` and ``gpu_only`` from
    ``kwargs`` in place (the C++ constructor does not accept any of them) and
    resolves them to the values that should be applied to the constructed
    engine afterwards.

    :param backend: The backend ("blas" or "cuda") of the ttn/operator the
        engine is being constructed for.
    :type backend: str
    :param kwargs: The factory's keyword-argument dict, mutated in place.
    :type kwargs: dict
    :returns: On the cuda backend, ``(gpu_threshold, gpu_return_threshold)``
        to apply to the constructed engine as properties after construction,
        where ``gpu_return_threshold`` is ``None`` if it should be left at
        the C++ default.  ``None`` (not a tuple) on the blas backend, where
        the policy does not exist and nothing should be applied.
    :rtype: Optional[Tuple[int, Optional[int]]]
    :raises ValueError: if ``gpu_only=True`` conflicts with an explicit
        nonzero ``gpu_threshold``, or if the blas backend is asked for an
        actual host placement (``gpu_only=False`` or a nonzero
        ``gpu_threshold``).
    """
    gpu_threshold = kwargs.pop("gpu_threshold", 0)
    gpu_return_threshold = kwargs.pop("gpu_return_threshold", None)
    gpu_only = kwargs.pop("gpu_only", None)

    if gpu_only is True and gpu_threshold != 0:
        raise ValueError(
            f"gpu_only=True conflicts with an explicit gpu_threshold={gpu_threshold} "
            "(nonzero); gpu_only=True means the residency policy is off, i.e. "
            "gpu_threshold=0, so pass only one of the two."
        )
    if gpu_only is False and gpu_threshold == 0:
        # opt into the planned heterogeneous band, unless the caller already
        # gave an explicit return threshold of their own
        gpu_threshold = GPU_THRESHOLD_BAND
        if gpu_return_threshold is None:
            gpu_return_threshold = GPU_RETURN_THRESHOLD_BAND

    if backend == "blas":
        if gpu_threshold != 0:
            raise ValueError(
                "gpu_only=False / a nonzero gpu_threshold requests heterogeneous host "
                "placement, but the blas backend has no such policy (it is a single "
                "memory space, always resident there); pass gpu_threshold=0 / "
                "gpu_only=True (the default) or omit them, or construct on "
                "backend='cuda'."
            )
        # gpu_only=True, gpu_threshold=0 and gpu_return_threshold (any value,
        # since it is meaningless while the policy is off) are all accepted
        # and silently ignored, so a script can flip backend= without editing
        # its kwargs.
        return None

    return gpu_threshold, gpu_return_threshold


def apply_residency_kwargs(obj, resolved: Optional[Tuple[int, Optional[int]]]):
    """Apply a :func:`pop_residency_kwargs` result to a newly constructed engine.

    :param obj: The constructed sweeping engine (tdvp/dmrg/shift-invert, ttn
        or ms_ttn).
    :param resolved: The ``(gpu_threshold, gpu_return_threshold)`` pair
        returned by :func:`pop_residency_kwargs`, or ``None`` (blas: nothing
        to apply).
    :type resolved: Optional[Tuple[int, Optional[int]]]
    :returns: ``obj``, so this can wrap a construction expression in place.
    """
    if resolved is None:
        return obj
    gpu_threshold, gpu_return_threshold = resolved
    # the defaults ask for exactly what a fresh engine already is (policy off),
    # so leave it untouched rather than writing the C++ default back
    if gpu_threshold == 0 and gpu_return_threshold is None:
        return obj
    # gpu_threshold first: gpu_return_threshold may never sit above it (except
    # while the policy is off), and this is always a safe order since both
    # values resolved together already satisfy that.
    obj.gpu_threshold = gpu_threshold
    if gpu_return_threshold is not None:
        obj.gpu_return_threshold = gpu_return_threshold
    return obj
