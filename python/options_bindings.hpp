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

#ifndef PYTHON_BINDING_OPTIONS_BINDINGS_HPP_
#define PYTHON_BINDING_OPTIONS_BINDINGS_HPP_

#include <pybind11/pybind11.h>
#include <string>

namespace py = pybind11;

// Options set from keyword arguments and bound as properties through a visitor visit(object, name, f)
namespace python_bindings
{
    // An option written through a setter of its own, read through its current value
    template <typename V, typename S>
    struct setter_option
    {
        V value;
        S set;
    };
    template <typename V, typename S>
    setter_option<V, S> make_setter_option(V v, S s) { return {v, s}; }

    template <typename V>
    void assign_option(V &field, py::handle v) { field = v.cast<V>(); }
    template <typename V, typename S>
    void assign_option(setter_option<V, S> &o, py::handle v) { o.set(v.cast<V>()); }
    template <typename V>
    py::object read_option(const V &field) { return py::cast(field); }
    template <typename V, typename S>
    py::object read_option(const setter_option<V, S> &o) { return py::cast(o.value); }

    // Set the options named by the keyword arguments through visit(name, f), raising a TypeError for a name it does not know or a value of the wrong type
    template <typename Visit>
    void set_options(const py::kwargs &kw, Visit &&visit, const std::string &what)
    {
        for (auto item : kw)
        {
            const std::string k = py::cast<std::string>(item.first);
            try
            {
                if (!visit(k, [&](auto &&field){ assign_option(field, item.second); })){throw py::type_error("Unexpected keyword argument '" + k + "' for " + what + ".");}
            }
            catch (const py::cast_error &){throw py::type_error("Keyword argument '" + k + "' for " + what + " has the wrong type.");}
        }
    }

    // Bind the option named name of an object, found by visit(object, name, f), as a read/write property
    template <typename Cls, typename Visit>
    void bind_option(Cls &cls, const char *name, const char *doc, Visit visit)
    {
        using type = typename Cls::type;
        cls.def_property(name,
            [name, visit](type &o){ py::object r; visit(o, name, [&](auto &&field){ r = read_option(field); }); return r; },
            [name, visit](type &o, py::object v)
            {
                try{visit(o, name, [&](auto &&field){ assign_option(field, v); });}
                catch (const py::cast_error &){throw py::type_error(std::string("The value assigned to ") + name + " has the wrong type.");}
            },
            doc);
    }
}

#endif // PYTHON_BINDING_OPTIONS_BINDINGS_HPP_
