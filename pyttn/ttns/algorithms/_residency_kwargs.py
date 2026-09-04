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

"""Shared handling for the heterogeneous TTN storage"""

from typing import Optional, Tuple

#Default tensor size for moving to GPU
GPU_THRESHOLD_BAND = 1 << 15

#: When to place on GPU
GPU_RETURN_THRESHOLD_BAND = 1 << 14


def pop_residency_kwargs(backend: str, kwargs: dict) -> Optional[Tuple[int, Optional[int]]]:
    """Remove residency parameters from kwargs and return as tuple

    :param backend: The backend ("blas" or "cuda") of the ttn/operator
    :type backend: str
    :param kwargs: The factory's keyword-argument dict.
    :type kwargs: dict
    :returns: On cuda backend, ``(gpu_threshold, gpu_return_threshold)``.  On blas backend None.
    :rtype: Optional[Tuple[int, Optional[int]]]
    :raises ValueError: if ``gpu_only=True`` and ``gpu_threshold!=0`` (conflicting requests)
    """
    gpu_threshold = kwargs.pop("gpu_threshold", 0)
    gpu_return_threshold = kwargs.pop("gpu_return_threshold", None)
    gpu_only = kwargs.pop("gpu_only", None)

    if gpu_only is True and gpu_threshold != 0:
        raise ValueError("Cannot have gpu only and an explicit transfer threshold")
    
    if gpu_only is False and gpu_threshold == 0:
        gpu_threshold = GPU_THRESHOLD_BAND
        if gpu_return_threshold is None:
            gpu_return_threshold = GPU_RETURN_THRESHOLD_BAND

    if backend == "blas":
        if gpu_threshold != 0:
            raise ValueError("gpu threshold doesn't make sense on blas backend")
        return None

    return gpu_threshold, gpu_return_threshold


def apply_residency_kwargs(obj, resolved: Optional[Tuple[int, Optional[int]]]):
    """Add the residency parameters to a new object."""
    if resolved is None:
        return obj
    gpu_threshold, gpu_return_threshold = resolved

    if gpu_threshold == 0 and gpu_return_threshold is None:
        return obj
    obj.gpu_threshold = gpu_threshold
    if gpu_return_threshold is not None:
        obj.gpu_return_threshold = gpu_return_threshold
    return obj
