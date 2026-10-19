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

from pyttn.ttnpp import get_openmp_num_threads
from pyttn.ttns.algorithms._state_kind import state_kind


def resolve_set_var_num_threads(A, kwargs: dict) -> None:
    """Deal with set var num threads.

    :param A: The ttn or ms_ttn the sweeping engine is being constructed for
    :type A: ttn | ms_ttn
    :param kwargs: The factory's keyword arguments, modified in place
    :type kwargs: dict
    """
    if kwargs.get("set_var_num_threads") is not None:
        return
    if state_kind(A) == "multiset" and A.backend() == "blas":
        kwargs["set_var_num_threads"] = max(1, int(get_openmp_num_threads()))
    else:
        kwargs["set_var_num_threads"] = 1
