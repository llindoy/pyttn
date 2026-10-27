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

#ifndef PYTHON_BINDING_APPLY_OPTIONS_BINDINGS_HPP_
#define PYTHON_BINDING_APPLY_OPTIONS_BINDINGS_HPP_

#include <ttns_lib/operators/apply_op.hpp>

#include <pybind11/pybind11.h>
#include <string>

namespace py = pybind11;

namespace python_bindings
{
    // Call f on the setting of apply_options named by a keyword of apply_operator, apply_operators and apply_ttno; false for an unknown name
    template <typename T, typename F>
    bool visit_apply_option(ttns::apply_options<T> &a, const std::string &k, F &&f)
    {
        auto &e = a.expr;
        if (k == "mode"){f(e.eval);}
        else if (k == "nbond"){f(e.trunc.nbond);}
        else if (k == "tol"){f(e.trunc.tol);}
        else if (k == "nsweeps"){f(e.als.nsweeps);}
        else if (k == "als_guess"){f(e.als.guess);}
        else if (k == "full_contraction"){f(e.full_contraction);}
        else if (k == "nthreads"){f(e.nthreads);}
        else if (k == "intermediate_bond_factor"){f(e.compress.inter_bond_factor);}
        else if (k == "decomposition_mode"){f(e.decomp.dmode);}
        else if (k == "randomised_min_dimension"){f(e.decomp.rsvd.min_dimension);}
        else if (k == "randomised_max_fraction"){f(e.decomp.rsvd.max_fraction);}
        else if (k == "randomised_oversampling"){f(e.decomp.rsvd.oversampling);}
        else if (k == "randomised_power_iterations"){f(e.decomp.rsvd.power_iterations);}
        else if (k == "randomised_cap_factor"){f(e.decomp.rsvd.cap_factor);}
        else if (k == "restrict_active"){f(a.restrict_active);}
        else if (k == "force_ttno"){f(a.force_ttno);}
        else if (k == "tol_op"){f(a.op_opts.tol_op);}
        else if (k == "nbond_op"){f(a.op_opts.nbond_op);}
        else if (k == "dense"){f(a.op_opts.dense);}
        else{return false;}
        return true;
    }

    // The apply_options the keyword arguments of an application set, every other setting keeping its default
    template <typename T>
    ttns::apply_options<T> apply_options_from(const py::kwargs &kw)
    {
        ttns::apply_options<T> a;
        for (auto item : kw)
        {
            const std::string k = py::cast<std::string>(item.first);
            const bool known = visit_apply_option(a, k, [&](auto &field){ field = item.second.template cast<std::decay_t<decltype(field)>>(); });
            if (!known){throw py::type_error("Unexpected keyword argument '" + k + "' for an operator application.");}
        }
        return a;
    }

    // Bind the setting of an op_application's apply_options named name as a read/write property
    template <typename T, typename Cls>
    void bind_apply_option(Cls &cls, const char *name, const char *doc)
    {
        using app_type = typename Cls::type;
        cls.def_property(name,
            [name](app_type &o){ py::object r; visit_apply_option(o.options(), name, [&](auto &field){ r = py::cast(field); }); return r; },
            [name](app_type &o, py::object v){ visit_apply_option(o.options(), name, [&](auto &field){ field = v.template cast<std::decay_t<decltype(field)>>(); }); },
            doc);
    }
}

#endif // PYTHON_BINDING_APPLY_OPTIONS_BINDINGS_HPP_
