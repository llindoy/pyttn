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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_TRAITS_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_TRAITS_HPP_

namespace ttns
{
    // Generic traits used to make ttnExpressionTerm (see ttnAlgebra/ttnExpression.hpp) agnostic to
    // whether it wraps a full ttn/ms_ttn or a lightweight multiset_ttn_slice view.  
    template <typename ttn_type>
    class ttn_traits;

}

#endif // PYTTN_TTNS_LIB_TTN_TTN_TRAITS_HPP_
