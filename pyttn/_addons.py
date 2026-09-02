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

The open quantum system, quantum circuit and molecular layers of pyTTN live in
their own distributions (``pyttn-oqs``, ``pyttn-circuit``, ``pyttn-molecule``),
each installing a *top-level* package ``pyttn_<name>``.  They are top-level rather
than real subpackages so that two distributions never claim ownership of files
inside ``pyttn/`` - an add-on can be installed standalone against an existing
pyttn, or bundled into the pyttn build through the ``addons/`` submodules and the
``PYTTN_BUILD_<NAME>`` flags in ``setup.py``.

Users still write ``import pyttn.oqs`` / ``pyttn.circuit`` / ``pyttn.molecule``.
This module installs a :data:`sys.meta_path` finder that resolves
``pyttn.<name>[.<sub>...]`` to the already-imported ``pyttn_<name>[.<sub>...]``
module *object* - the same object, not a re-execution - so module-level caches,
registries and ``isinstance`` checks agree between the two spellings.
"""

import importlib
import importlib.util
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

#: alias -> top-level package of the distribution that provides it.
REGISTRY: dict[str, str] = {
    "oqs": "pyttn_oqs",
    "circuit": "pyttn_circuit",
    "molecule": "pyttn_molecule",
}

#: Entry point group through which third-party add-ons can register further
#: aliases (``[project.entry-points."pyttn.addons"] myaddon = "pyttn_myaddon"``).
#: The bundled three do not rely on this: a fixed registry means ``import pyttn``
#: never pays for a metadata scan, and resolves from a bare source checkout.
_ENTRY_POINT_GROUP = "pyttn.addons"

#: How to obtain each bundled add-on, quoted back at the user on failure.
_HINT: dict[str, str] = {
    "oqs": (
        "pyttn.oqs normally ships with pyttn; this build was made with "
        "PYTTN_BUILD_OQS=0.  Rebuild pyttn with PYTTN_BUILD_OQS=1, or "
        "`pip install pyttn-oqs`."
    ),
    "circuit": (
        "`pip install 'pyttn[circuit]'`, or `pip install pyttn-circuit`, or "
        "rebuild pyttn with PYTTN_BUILD_CIRCUIT=1."
    ),
    "molecule": (
        "`pip install 'pyttn[molecule]'`, or `pip install pyttn-molecule`, or "
        "rebuild pyttn with PYTTN_BUILD_MOLECULE=1."
    ),
}

_PREFIX = __package__ + "."  # "pyttn."
_extra: dict[str, str] | None = None


def _entry_point_registry() -> dict[str, str]:
    """Add-ons advertised through the ``pyttn.addons`` entry point group."""
    global _extra
    if _extra is None:
        _extra = {}
        try:
            from importlib.metadata import entry_points

            for ep in entry_points(group=_ENTRY_POINT_GROUP):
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

    def __init__(self, target: ModuleType, original_spec: ModuleSpec | None):
        self._target = target
        self._original_spec = original_spec

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        # Hand back the module already in sys.modules under its real name.  This
        # is what guarantees `pyttn.circuit is pyttn_circuit`.
        return self._target

    def exec_module(self, module: ModuleType) -> None:
        # Nothing to execute - but importlib's _init_module_attrs has just
        # overwritten module.__spec__ with the alias spec (unlike __name__,
        # __loader__, __package__ and __path__, which it leaves alone when set).
        # Left that way importlib.reload() would silently become a no-op, since
        # it re-resolves through __spec__.name.  Put the real spec back.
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

    def find_spec(self, fullname, path=None, target=None) -> ModuleSpec | None:
        if not fullname.startswith(_PREFIX):
            return None
        alias, _, tail = fullname[len(_PREFIX) :].partition(".")
        dist = registry().get(alias)
        if dist is None:
            return None

        if tail:
            # Only alias below a package we aliased ourselves.  If pyttn.<alias> is a
            # real subpackage its submodules are not ours.
            if sys.modules.get(_PREFIX + alias) is not sys.modules.get(dist):
                return None
        elif self._real_subpackage_exists(fullname, path, target):
            # A genuine pyttn/<alias> directory (or an editable-install mapping)
            # must always win; the alias is only ever a fallback.
            return None

        real = f"{dist}.{tail}" if tail else dist
        try:
            module = importlib.import_module(real)
        except ModuleNotFoundError as exc:
            # The add-on itself is absent -> no spec, so the caller gets a normal
            # ModuleNotFoundError for the aliased name.  A missing *dependency* of
            # an installed add-on must not be swallowed.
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
            # module_from_spec keeps the target's existing __path__ (the real
            # on-disk location) whatever is recorded here; this is for
            # introspection of the alias spec only.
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


_FINDER: AddonAliasFinder | None = None


def install_finder() -> AddonAliasFinder:
    """Put the alias finder at the front of :data:`sys.meta_path` (idempotent).

    It has to run before the path finder: once ``pyttn.oqs`` *is* the
    ``pyttn_oqs`` module object, the path finder would happily resolve
    ``pyttn.oqs.heom`` from that module's real ``__path__`` and execute a second,
    distinct copy of ``pyttn_oqs.heom`` (duplicate classes, broken isinstance).
    A real ``pyttn/<alias>`` subpackage still wins at the top level because
    :meth:`AddonAliasFinder.find_spec` asks the other finders first.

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

    Does not import it.

    :param alias: The add-on name, e.g. ``"oqs"``.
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
