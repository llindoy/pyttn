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

import warnings

from pyttn.ttnpp import get_openmp_num_threads
from pyttn.ttns.algorithms._state_kind import state_kind

#: the thread keywords that nthreads replaced: one for the operator terms, one for the sets
DEPRECATED_THREAD_KWARGS = ("num_threads", "set_var_num_threads")


def resolve_nthreads(A, kwargs: dict) -> None:
    """Set kwargs["nthreads"], mapping the deprecated thread keywords onto it.

    The engines split the terms of the operator and the sets of a multiset ttn over one thread
    count.  ``num_threads`` and ``set_var_num_threads`` are deprecated aliases: a given one raises
    a DeprecationWarning and, when ``nthreads`` is not given, the larger of them is used.  With
    none given, ``nthreads`` is the OpenMP thread count for a multiset ttn on the blas backend
    and 1 otherwise.

    :param A: The ttn or ms_ttn the sweeping engine is being constructed for
    :type A: ttn | ms_ttn
    :param kwargs: The factory's keyword arguments, modified in place
    :type kwargs: dict
    """
    legacy = []
    for name in DEPRECATED_THREAD_KWARGS:
        value = kwargs.pop(name, None)
        if value is not None:
            warnings.warn(f"{name} is deprecated, use nthreads (one thread count for both the operator terms and the sets).", DeprecationWarning, stacklevel=4)
            legacy.append(int(value))
    if kwargs.get("nthreads") is not None:
        return
    if legacy:
        kwargs["nthreads"] = max(legacy)
    elif state_kind(A) == "multiset" and A.backend() == "blas":
        kwargs["nthreads"] = max(1, int(get_openmp_num_threads()))
    else:
        kwargs["nthreads"] = 1
