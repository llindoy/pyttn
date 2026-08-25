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
#include "../../../ttns/operators/ttn_to_sop.tpp"
#include "../../../pyttn_typedef.hpp"

// Only the materialisation surface is registered for cuda.  ttn_to_sop()/ms_ttn_to_sop()
// stay blas-only: the former reads a ttn's node coefficients element by element on the
// host, the latter takes an ms_ttn_matrix, which only the blas-only tci bindings register.
// The blas entry point itself lives in the host-compiled ttn_to_sop_ttn.cpp, which the
// cuda build also compiles.
void initialise_ttn_to_sop_ttn_cuda(py::module &m)
{
    initialise_ttn_to_sop_materialise_types<pyttn_real_type, linalg::cuda_backend>(m);
}
