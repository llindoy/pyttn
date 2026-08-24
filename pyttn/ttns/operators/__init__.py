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

from . import opsExt as ops
from .mssopOperatorExt import (
    ms_sop_operator,
    multiset_sop_operator,
    MultisetSOPOperator
)
from .productOperatorExt import ProductOperator, product_operator
from .siteOperatorsExt import SiteOperator, site_operator
from .sopOperatorExt import SOPOperator, sop_operator
from .opExt import op, Op
from .build import build_operator
from .ttnToSopExt import (
    combine,
    materialise_to_dense,
    materialise_to_sparse,
    ms_combine,
    ms_materialise_to_dense,
    ms_materialise_to_sparse,
    ms_ttn_to_sop,
    ms_ttn_to_sop_report,
    ttn_to_sop,
    ttn_to_sop_options,
    ttn_to_sop_report,
)

__all__: list[str] = [
    "Op",
    "op",
    "ops",
    "SiteOperator",
    "site_operator",
    "ProductOperator",
    "product_operator",
    "SOPOperator",
    "sop_operator",
    "MultisetSOPOperator",
    "multiset_sop_operator",
    "ms_sop_operator",
    "build_operator",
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


