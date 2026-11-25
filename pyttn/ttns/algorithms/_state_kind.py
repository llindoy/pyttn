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

# This module imports nothing from pyttn, so any module may import it without changing the package's import order.
from typing import Optional


def state_kind(obj) -> Optional[str]:
    """Return the kind of state an object is or acts on.

    :param obj: A ttn, ms_ttn, sop_operator, multiset_sop_operator, or any other object
    :return: "dense" or "multiset", as the C++ node policy reports it, or None for any other object
    :rtype: str or None
    """
    return getattr(obj, "state_kind", None)


def select_engine(engines: dict, A, H, message: str):
    """Return the engine class for a state and the operator acting on it.

    :param engines: The engine classes keyed by (state_kind, backend)
    :type engines: dict
    :param A: The state
    :param H: The operator, which must act on the same kind of state as A
    :param message: The message of the RuntimeError raised when no engine fits
    :type message: str
    :return: The engine class
    """
    kind = state_kind(A)
    engine = engines.get((kind, A.backend()))
    if engine is None or state_kind(H) != kind:
        raise RuntimeError(message)
    return engine
