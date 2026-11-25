# This files is part of the pyTTN package.
# (C) Copyright 2025 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("pyttn")
except PackageNotFoundError:  # running from a source tree with no install
    __version__ = "0.1.0"

# The add-on alias finder must be in place before anything else is imported, so
# that `pyttn.circuit` etc. resolve to the pyttn_<name> distributions (see
# pyttn/_addons.py).
from . import _addons as _addons  # noqa: E402,I001

_addons.install_finder()

from . import ttns  # noqa: E402
from .ttns import *  # noqa: F401,F403,E402
from . import linalg, models, oqs, utils  # noqa: E402
from .ttns.algorithms.placementExt import profile_placement  # noqa: E402

from .lazy import lazy  # noqa: E402

from pyttn.ttnpp import set_logging_level, set_logger, get_logger, init_logger  # noqa: E402
from pyttn.ttnpp import (  # noqa: E402
    set_blas_num_threads,
    get_blas_num_threads,
    set_internal_dispatch_num_threads,
    get_internal_dispatch_num_threads,
    get_openmp_num_threads,
    set_host_svd,
    get_host_svd,
    set_host_svd_costs,
    get_host_svd_costs,
    calibrate_placement,
    set_placement_calibration,
    compute_scope,
    compute_side,
    active_compute_side,
    set_dense_core_block_bytes,
    get_dense_core_block_bytes,
)

__all__: list[str] = [
    *ttns.__all__,
    "set_dense_core_block_bytes",
    "get_dense_core_block_bytes",
    "set_blas_num_threads",
    "get_blas_num_threads",
    "set_internal_dispatch_num_threads",
    "get_internal_dispatch_num_threads",
    "get_openmp_num_threads",
    "set_host_svd",
    "get_host_svd",
    "set_host_svd_costs",
    "get_host_svd_costs",
    "calibrate_placement",
    "set_placement_calibration",
    "profile_placement",
    "compute_scope",
    "compute_side",
    "active_compute_side",
    "set_logging_level",
    "set_logger",
    "get_logger",
    "init_logger",
    "models",
    "oqs",
    "linalg",
    "utils",
    "lazy",
    "__version__",
]

# Add-on aliases are appended only when importable: an absent one in __all__
# would make `from pyttn import *` raise through __getattr__ below.
__all__ += [name for name in _addons.installed() if name not in __all__]


def __getattr__(name: str):
    """Resolve the add-on subpackages lazily on first attribute access.

    ``pyttn.circuit`` is optional and comparatively
    heavy, so ``import pyttn`` does not import it; PEP 562 defers it to first
    use.  An absent add-on raises :class:`ModuleNotFoundError` naming the
    distribution and how to obtain it, rather than a bare AttributeError.
    """
    if name in _addons.REGISTRY:
        module = _addons.load(name)
        globals()[name] = module  # cache so __getattr__ runs once per name
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals()) | set(_addons.REGISTRY))
