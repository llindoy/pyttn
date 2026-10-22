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

#ifndef PYTTN_TTNS_LIB_SOP_DVR_DVR_SERIALISATION_HPP_
#define PYTTN_TTNS_LIB_SOP_DVR_DVR_SERIALISATION_HPP_

#include "dvr_basis.hpp"
#include "exponential_dvr.hpp"
#include "hermite_dvr.hpp"
#include "legendre_dvr.hpp"
#include "sine_dvr.hpp"

// Registered only in the translation unit that registers serialisation (see site_operators/serialisation_helper.hpp).
#include <ttns_lib/operators/site_operators/serialisation_helper.hpp>
#ifdef TTNS_SERIALISATION_REGISTRATION_TU
#include <cereal/archives/binary.hpp>
#include <cereal/archives/json.hpp>
#include <cereal/archives/portable_binary.hpp>

#define PYTTN_REGISTER_DVR_BASIS(basis_name, type)                                  \
    CEREAL_REGISTER_TYPE(ttns::dvr::basis_name<type>)                                 \
    CEREAL_REGISTER_POLYMORPHIC_RELATION(ttns::basis_info, ttns::dvr::basis_name<type>)

PYTTN_REGISTER_DVR_BASIS(hermite_dvr, double)
PYTTN_REGISTER_DVR_BASIS(sine_dvr, double)
PYTTN_REGISTER_DVR_BASIS(legendre_dvr, double)
PYTTN_REGISTER_DVR_BASIS(exponential_dvr, double)

#endif // TTNS_SERIALISATION_REGISTRATION_TU

#endif // PYTTN_TTNS_LIB_SOP_DVR_DVR_SERIALISATION_HPP_
