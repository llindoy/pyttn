/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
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

#ifndef PYTTN_LINALG_UTILS_SERIALISATION_CUH_
#define PYTTN_LINALG_UTILS_SERIALISATION_CUH_

#ifdef CEREAL_LIBRARY_FOUND

#include <common/exception_handling.hpp>
#include "../linalg_forward_decl.hpp"
#include "serialisation.hpp"

#include <cereal/cereal.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/array.hpp>
#include <cereal/types/complex.hpp>
#include <cereal/details/helpers.hpp>


namespace cereal
{
    template <typename archive>
    void save(archive &ar, const cuda::std::complex<float> &val) { ar(cereal::make_nvp("real", val.real()), cereal::make_nvp("imag", val.imag())); }
    template <typename archive>
    void load(archive &ar, cuda::std::complex<float> &val)
    {
        float v;
        ar(cereal::make_nvp("real", v));
        val.real(v);
        ar(cereal::make_nvp("imag", v));
        val.imag(v);
    }

    template <typename archive>
    void save(archive &ar, const cuda::std::complex<double> &val) { ar(cereal::make_nvp("real", val.real()), cereal::make_nvp("imag", val.imag())); }
    template <typename archive>
    void load(archive &ar, cuda::std::complex<double> &val)
    {
        double v;
        ar(cereal::make_nvp("real", v));
        val.real(v);
        ar(cereal::make_nvp("imag", v));
        val.imag(v);
    }
} // namespace cereal

#endif // CEREAL_LIBRARY_FOUND

#endif // PYTTN_LINALG_UTILS_SERIALISATION_CUH_//
