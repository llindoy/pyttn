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

# This module imports only the compiled module, so any module may import it without changing the package's import order.
import numpy as np

import pyttn.ttnpp as _tp

try:
    import pyttn.ttnpp.cuda as _tpc
except ImportError:
    _tpc = None

#: the prefix of the bound algorithm names of each kind of state (state_binding_prefix in the C++ bindings)
KIND_PREFIX = {"dense": "", "multiset": "multiset_"}

_MODULES = [("blas", _tp)] + ([("cuda", _tpc)] if _tpc is not None else [])


def backend_modules(submodule: str = None) -> dict:
    """Return the compiled module, or its named submodule, of each backend."""
    return {backend: getattr(mod, submodule) if submodule else mod for backend, mod in _MODULES if not submodule or hasattr(mod, submodule)}


def bound_classes(name: str, submodule: str = None) -> dict:
    """Return the classes bound as name_complex and name_real, keyed by (backend, whether complex)."""
    r = {}
    for backend, mod in backend_modules(submodule).items():
        for is_complex, suffix in ((True, "_complex"), (False, "_real")):
            cls = getattr(mod, name + suffix, None)
            if cls is not None:
                r[(backend, is_complex)] = cls
    return r


def engine_table(base: str) -> dict:
    """Return the engines bound as <kind prefix><base>, keyed by (kind, backend) and by (kind, backend, "real") for real states."""
    table = {}
    for kind, prefix in KIND_PREFIX.items():
        for (backend, is_complex), cls in bound_classes(prefix + base).items():
            table[(kind, backend) if is_complex else (kind, backend, "real")] = cls
    return table


def is_instance(obj, classes: dict) -> bool:
    """Return whether an object is one of the bound classes."""
    return isinstance(obj, tuple(classes.values()))


def register(abc, classes: dict) -> None:
    """Register every bound class with an abstract base class."""
    for cls in classes.values():
        abc.register(cls)


def of_dtype(classes: dict, backend: str, is_complex: bool):
    """Return the bound class of a backend and dtype, the complex one when there is no real one."""
    return classes.get((backend, is_complex), classes[(backend, True)])


def infer_backend(args, backend=None) -> str:
    """Return backend if given, otherwise the backend of the first argument that has one, otherwise blas."""
    if backend is not None:
        return backend
    for a in args:
        if callable(getattr(a, "backend", None)):
            return a.backend()
    return "blas"


def construct(classes: dict, backend, args, kwargs, dtype, what: str):
    """Construct the bound class of a backend (that of the arguments when None): that of a copied object's dtype (a real one made complex when dtype is), otherwise that of dtype."""
    backend = infer_backend(args, backend)
    if (backend, True) not in classes:
        raise RuntimeError("Invalid backend type for " + what)
    cplx, real = classes[(backend, True)], classes.get((backend, False))
    is_complex = dtype == np.complex128 or dtype is complex
    if args and isinstance(args[0], cplx):
        return cplx(*args, **kwargs)
    if args and real is not None and isinstance(args[0], real):
        return cplx(*args, **kwargs) if is_complex else real(*args, **kwargs)
    if is_complex or real is None:
        return cplx(*args, **kwargs)
    if dtype == np.float64 or dtype is float:
        return real(*args, **kwargs)
    raise RuntimeError("Invalid dtype for " + what)


def select_operator(operators: dict, states: dict, sops: dict, A, h, what: str):
    """Return the bound operator class of A's backend and dtype, for an A among the states and an h among the string operators of that dtype."""
    if (A.backend(), True) not in operators:
        raise RuntimeError("Invalid backend type for " + what)
    for is_complex in (False, True):
        key = (A.backend(), is_complex)
        if key in operators and isinstance(A, states.get(key, ())) and isinstance(h, sops.get(("blas", is_complex), ())):
            return operators[key]
    raise RuntimeError("Invalid argument for the creation of a " + what + ".")
