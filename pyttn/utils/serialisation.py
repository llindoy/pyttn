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

import inspect
import json
from enum import Enum

import numpy as np


def json_safe(obj):
    """Recursively convert obj into a structure made only of JSON-representable types

    :param obj: The object to convert
    :return: A dict/list/str/int/float/bool/None structure safe to pass to json.dump
    :rtype: dict | list | str | int | float | bool | None
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if inspect.isroutine(obj):
        return getattr(obj, "__name__", repr(obj))
    if hasattr(obj, "config_dict") and callable(obj.config_dict):
        return obj.config_dict()
    if hasattr(obj, "__dict__"):
        return {"__type__": type(obj).__name__, **{k.lstrip("_"): json_safe(v) for k, v in vars(obj).items()}}
    return repr(obj)


def dump_json(obj, fname: str, indent: int = 2) -> None:
    """Write json_safe(obj) to fname as pretty-printed JSON

    :param obj: The object to serialise
    :param fname: The output file name
    :type fname: str
    :param indent: The JSON indentation width. (Default: 2)
    :type indent: int, optional
    """
    with open(fname, "w") as f:
        json.dump(json_safe(obj), f, indent=indent)
