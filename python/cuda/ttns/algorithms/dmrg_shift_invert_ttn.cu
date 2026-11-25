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
#include "../../../ttns/algorithms/dmrg.tpp"
#include "../../../pyttn_typedef.hpp"

void initialise_shift_invert_dmrg_ttn(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    init_dmrg<complex_type, ttns::ttn, linalg::blas_backend, ttns::_one_site_shift_invert_dmrg, false, true>(m, std::string("one_site_shift_invert_dmrg_complex"));
    init_dmrg<complex_type, ttns::ttn, linalg::blas_backend, ttns::_adaptive_one_site_shift_invert_dmrg, true, true>(m, std::string("adaptive_one_site_shift_invert_dmrg_complex"));
    init_dmrg<complex_type, ttns::ms_ttn, linalg::blas_backend, ttns::_one_site_shift_invert_dmrg, false, true>(m, std::string("multiset_one_site_shift_invert_dmrg_complex"));
}

void initialise_shift_invert_dmrg_ttn_cuda(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    init_dmrg<complex_type, ttns::ttn, linalg::cuda_backend, ttns::_one_site_shift_invert_dmrg, false, true>(m, std::string("one_site_shift_invert_dmrg_complex"));
    init_dmrg<complex_type, ttns::ttn, linalg::cuda_backend, ttns::_adaptive_one_site_shift_invert_dmrg, true, true>(m, std::string("adaptive_one_site_shift_invert_dmrg_complex"));
    init_dmrg<complex_type, ttns::ms_ttn, linalg::cuda_backend, ttns::_one_site_shift_invert_dmrg, false, true>(m, std::string("multiset_one_site_shift_invert_dmrg_complex"));
}
