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
#include "../../../ttns/algorithms/bond_capacity_probe.tpp"
#include "../../../pyttn_typedef.hpp"

void initialise_bond_capacity_probe_msttn(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    init_bond_capacity_probe<complex_type, ttns::ms_ttn, linalg::blas_backend>(m);
#ifdef BUILD_REAL_TTN
    init_bond_capacity_probe<pyttn_real_type, ttns::ms_ttn, linalg::blas_backend>(m);
#endif
}

void initialise_bond_capacity_probe_msttn_cuda(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    init_bond_capacity_probe<complex_type, ttns::ms_ttn, linalg::cuda_backend>(m);
#ifdef BUILD_REAL_TTN
    init_bond_capacity_probe<pyttn_real_type, ttns::ms_ttn, linalg::cuda_backend>(m);
#endif
}
