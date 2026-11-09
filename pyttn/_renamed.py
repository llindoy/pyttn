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

import functools
import warnings


def _warn(old: str, new: str) -> None:
    """Warn that the name old is deprecated in favour of new."""
    warnings.warn(f"'{old}' is deprecated, use '{new}' instead.", DeprecationWarning, stacklevel=3)


def renamed_keywords(**renames):
    """Return a decorator that passes each deprecated keyword old of renames on as its new name, with a DeprecationWarning, when that name is None or omitted."""
    def decorate(f):
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            for old, new in renames.items():
                if old in kwargs:
                    if kwargs.get(new) is not None:
                        raise TypeError(f"{f.__qualname__}() got both '{new}' and its deprecated alias '{old}'.")
                    _warn(old, new)
                    kwargs[new] = kwargs.pop(old)
            return f(*args, **kwargs)
        return wrapper
    return decorate


def renamed_property(old: str, new: str) -> property:
    """Return a read-only property old that returns the attribute new, with a DeprecationWarning."""
    def get(self):
        _warn(old, new)
        return getattr(self, new)
    return property(get, doc=f"Deprecated alias of {new}.")
