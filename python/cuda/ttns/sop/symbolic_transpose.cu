/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

#include <linalg/linalg.cuh>
#include "../../../ttns/sop/symbolic_transpose.tpp"
#include "../../../pyttn_typedef.hpp"
#include "../../../common_bindings.hpp"

void initialise_symbolic_transpose(py::module &m)
{
    auto cls = initialise_symbolic_transpose_types(m);
    initialise_symbolic_transpose_dict_types<linalg::cuda_backend>(cls);
}
