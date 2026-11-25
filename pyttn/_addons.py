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

"""Add-on packages exposed as ``pyttn.<name>`` subpackages.
"""

import importlib
import importlib.util
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Optional

#: alias to top-level package of the distribution that provides it.
REGISTRY: dict[str, str] = {
    "circuit": "pyttn_circuit",
}

_ENTRY_POINT_GROUP = "pyttn.addons"

#: How to obtain each bundled add-on, quoted back at the user on failure.
_HINT: dict[str, str] = {
    "circuit": (
        "`pip install 'pyttn[circuit]'`, or `pip install pyttn-circuit`, or "
        "rebuild pyttn with PYTTN_BUILD_CIRCUIT=1."
    ),
}

_PREFIX = __package__ + "."  # "pyttn."
_extra: Optional[dict[str, str]] = None


def _entry_point_registry() -> dict[str, str]:
    """Add-ons advertised through the ``pyttn.addons`` entry point group."""
    global _extra
    if _extra is None:
        _extra = {}
        try:
            from importlib.metadata import entry_points

            try:
                eps = entry_points(group=_ENTRY_POINT_GROUP)
            except TypeError:  # python < 3.10 has no selection interface
                eps = entry_points().get(_ENTRY_POINT_GROUP, ())
            for ep in eps:
                if ep.name not in REGISTRY:
                    _extra[ep.name] = ep.value
        except Exception:  # metadata is best-effort only
            _extra = {}
    return _extra


def registry() -> dict[str, str]:
    """The alias -> package mapping, built-in add-ons taking precedence.

    :returns: Mapping from ``pyttn.<alias>`` name to top-level package name.
    :rtype: dict
    """
    return {**_entry_point_registry(), **REGISTRY}


class _AliasLoader:
    """Loader that installs an already-imported module under a second name."""

    def __init__(self, target: ModuleType, original_spec: Optional[ModuleSpec]):
        self._target = target
        self._original_spec = original_spec

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        return self._target

    def exec_module(self, module: ModuleType) -> None:
        if self._original_spec is not None:
            module.__spec__ = self._original_spec

    def is_package(self, fullname: str) -> bool:
        return hasattr(self._target, "__path__")

    def get_source(self, fullname: str) -> None:
        return None

    def __repr__(self) -> str:
        return f"<pyttn add-on alias loader for {self._target.__name__!r}>"


class AddonAliasFinder:
    """Resolves ``pyttn.<alias>[.<sub>...]`` to ``pyttn_<alias>[.<sub>...]``."""

    def find_spec(self, fullname, path=None, target=None) -> Optional[ModuleSpec]:
        if not fullname.startswith(_PREFIX):
            return None
        alias, _, tail = fullname[len(_PREFIX) :].partition(".")
        dist = registry().get(alias)
        if dist is None:
            return None

        if tail:
            if sys.modules.get(_PREFIX + alias) is not sys.modules.get(dist):
                return None
        elif self._real_subpackage_exists(fullname, path, target):
            return None

        real = f"{dist}.{tail}" if tail else dist
        try:
            module = importlib.import_module(real)
        except ModuleNotFoundError as exc:
            if exc.name == real or (exc.name or "").startswith(dist):
                return None
            raise

        is_pkg = hasattr(module, "__path__")
        spec = ModuleSpec(
            fullname,
            _AliasLoader(module, getattr(module, "__spec__", None)),
            origin=getattr(module, "__file__", None),
            is_package=is_pkg,
        )
        if is_pkg:
            spec.submodule_search_locations = module.__path__
        return spec

    @staticmethod
    def _real_subpackage_exists(fullname, path, target) -> bool:
        """Whether some other finder can supply ``pyttn.<alias>`` itself."""
        for finder in sys.meta_path:
            if isinstance(finder, AddonAliasFinder):
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            try:
                if find(fullname, path, target) is not None:
                    return True
            except ImportError:
                continue
        return False

    def invalidate_caches(self) -> None:
        return None

    def __repr__(self) -> str:
        return "<pyttn add-on alias finder>"


_FINDER: Optional[AddonAliasFinder] = None


def install_finder() -> AddonAliasFinder:
    """Put the alias finder at the front of :data:`sys.meta_path` (idempotent).

    :returns: The installed finder.
    :rtype: AddonAliasFinder
    """
    global _FINDER
    if _FINDER is None or _FINDER not in sys.meta_path:
        _FINDER = _FINDER or AddonAliasFinder()
        sys.meta_path.insert(0, _FINDER)
    return _FINDER


def available(alias: str) -> bool:
    """Whether the add-on providing ``pyttn.<alias>`` can be imported.

    :param alias: The add-on name, e.g. ``"circuit"``.
    :type alias: str
    :returns: True if the distribution is importable.
    :rtype: bool
    """
    dist = registry().get(alias)
    if dist is None:
        return False
    if dist in sys.modules:
        return True
    try:
        return importlib.util.find_spec(dist) is not None
    except (ImportError, ValueError):
        return False


def installed() -> tuple[str, ...]:
    """Aliases whose add-on is importable, in registry order.

    :returns: The available add-on names.
    :rtype: tuple
    """
    return tuple(a for a in registry() if available(a))


def load(alias: str) -> ModuleType:
    """Import ``pyttn.<alias>``, or raise with an actionable message.

    :param alias: The add-on name, e.g. ``"circuit"``.
    :type alias: str
    :returns: The add-on module.
    :rtype: ModuleType
    :raises ModuleNotFoundError: If the add-on is unknown or not installed.
    """
    if alias not in registry():
        raise ModuleNotFoundError(
            f"{alias!r} is not a known pyttn add-on "
            f"(known: {', '.join(sorted(registry()))})",
            name=f"{_PREFIX}{alias}",
        )
    try:
        return importlib.import_module(f"{_PREFIX}{alias}")
    except ModuleNotFoundError as exc:
        dist = registry()[alias]
        if exc.name not in (f"{_PREFIX}{alias}", dist):
            raise  # a dependency is missing, not the add-on itself
        hint = _HINT.get(alias, f"`pip install {dist.replace('_', '-')}`.")
        raise ModuleNotFoundError(
            f"pyttn.{alias} is not installed - it ships as the separate "
            f"'{dist.replace('_', '-')}' distribution.  {hint}",
            name=f"{_PREFIX}{alias}",
        ) from None
