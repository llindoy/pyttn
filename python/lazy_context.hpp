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

#ifndef PYTHON_BINDING_LAZY_CONTEXT_HPP_
#define PYTHON_BINDING_LAZY_CONTEXT_HPP_

#include <pybind11/pybind11.h>

namespace python_bindings
{
    // Depth counter (not a bool) so that nested `with pyttn.lazy():` blocks compose correctly -
    // entering decrements back to a still-active outer scope rather than deactivating it. This is
    // the single source of truth for whether ttn/ms_ttn's `+`/`-`/`*`/`@` operators (bound directly
    // in ttn.tpp/ms_ttn.tpp) build a lazy expression or eagerly evaluate - previously this state
    // lived in a Python contextvars.ContextVar and the operators themselves were monkey-patched on
    // after module load; both now live here instead. thread_local means concurrent Python threads
    // are correctly isolated from one another, but unlike contextvars.ContextVar this does NOT
    // automatically follow asyncio task/coroutine boundaries within a single OS thread.
    inline thread_local int g_lazy_depth = 0;

    inline void enter_lazy() { ++g_lazy_depth; }
    inline void leave_lazy() { --g_lazy_depth; }
    inline bool is_lazy_active() { return g_lazy_depth > 0; }

    // Bind exactly once, on the top-level module - this state is backend/dtype-agnostic, unlike
    // the templated ttn/ms_ttn bindings that each include this header.
    inline void bind_lazy_context(pybind11::module &m)
    {
        m.def("_lazy_enter", &enter_lazy);
        m.def("_lazy_leave", &leave_lazy);
        m.def("_lazy_active", &is_lazy_active);
    }
}

#endif // PYTHON_BINDING_LAZY_CONTEXT_HPP_
