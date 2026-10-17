/**
 * This file is part of the pyTTN package.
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

#ifndef PYTTN_LINALG_BACKENDS_DISPATCH_HPP_
#define PYTTN_LINALG_BACKENDS_DISPATCH_HPP_

#include <utility>
#include <common/force_inline.hpp>

#include "../linalg_forward_decl.hpp"
#include "compute_scope.hpp"

namespace linalg
{
    //Selects the implementation of the linear algebra operations used for a backend.  This is the only place the side
    //an operation runs on is decided.  Callers write the operations once against the ops object they are given:
    //
    //    dispatch<backend>([&](auto ops){ ops.gemm(..., A.read(), ..., C.write(), ...); });
    //
    //Pointers taken with read()/write()/read_write() inside the function are on the side the active computeScope
    //selects, which is the side the ops object runs on.  Consecutive operations are grouped in one function so the side
    //is selected once.
    template <typename backend>
    struct dispatcher
    {
        //backends without a device run every operation with their own algebra
        template <typename F>
        static PYTTN_FORCE_INLINE decltype(auto) run(F &&f) { return std::forward<F>(f)(backend_algebra<backend>{}); }
    };

    template <typename backend, typename F>
    PYTTN_FORCE_INLINE decltype(auto) dispatch(F &&f) { return dispatcher<backend>::run(std::forward<F>(f)); }
}

#endif
