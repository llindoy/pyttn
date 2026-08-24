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

from pyttn.ttnpp import (
    combine,
    materialise_to_dense,
    materialise_to_sparse,
    ms_combine,
    ms_materialise_to_dense,
    ms_materialise_to_sparse,
    ms_ttn_to_sop,
    ms_ttn_to_sop_report,
    ttn_to_sop,
    ttn_to_sop_options_complex,
    ttn_to_sop_report,
)

try:
    from pyttn.ttnpp import ttn_to_sop_options_real

    _real_import = True
except ImportError:
    _real_import = False

__all__ = [
    "ttn_to_sop",
    "ttn_to_sop_options",
    "ttn_to_sop_report",
    "combine",
    "materialise_to_dense",
    "materialise_to_sparse",
    "ms_combine",
    "ms_materialise_to_dense",
    "ms_materialise_to_sparse",
    "ms_ttn_to_sop",
    "ms_ttn_to_sop_report",
]
def ttn_to_sop_options(dtype=complex):
    """Factory function for constructing a ttn_to_sop_options object bound to the given dtype.

    :param dtype: The dtype to use - must match the ttn(s) being promoted/combined.  (Default: complex)
    :type dtype: {float, complex}, optional
    :returns: A default-constructed options object (tol=0, max_total_terms=0 - exact, unlimited).
    :rtype: ttn_to_sop_options_complex | ttn_to_sop_options_real
    """
    if dtype is complex or not _real_import:
        return ttn_to_sop_options_complex()
    elif dtype is float:
        return ttn_to_sop_options_real()
    else:
        raise RuntimeError("Invalid dtype for ttn_to_sop_options.")
