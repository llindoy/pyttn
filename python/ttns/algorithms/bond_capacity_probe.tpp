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

#ifndef PYTHON_BINDING_BOND_CAPACITY_PROBE_TPP
#define PYTHON_BINDING_BOND_CAPACITY_PROBE_TPP

#include "bond_capacity_probe.hpp"

namespace py = pybind11;

// Bound under one shared Python name ("bond_capacity_probe") across all ttn/ms_ttn x real/complex x blas/cuda instantiations 
template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_bond_capacity_probe(py::module &m)
{
    using namespace ttns;
    using _ttn = ttn_class<T, backend>;
    using _op = typename sop_environment_traits<_ttn>::environment_type;
    using real_type = typename linalg::get_real_type<T>::type;

    m.def(
        "bond_capacity_probe",
        [](const _ttn &psi0, const _op &H, const ntree<std::size_t> &capacity,
           std::size_t max_order, real_type tol, std::size_t min_dim, std::size_t probe_nbond)
        { return bond_capacity_probe<T, backend, ttn_class>(psi0, H, capacity, max_order, tol, min_dim, probe_nbond); },
        py::arg("psi0"), py::arg("H"), py::arg("capacity"),
        py::arg("max_order") = std::size_t(2), py::arg("tol") = real_type(1e-10),
        py::arg("min_dim") = std::size_t(2), py::arg("probe_nbond") = std::size_t(0),
        R"mydelim(
        Probe the bond dimensions genuinely needed to represent H^k|psi0> for k=1..max_order (each
        application zipup-truncated to tol, optionally hard-capped at probe_nbond), and return a
        new ntree matching capacity's own structure whose every internal, non-root node is
        clamp(min_dim, max_bond_seen_over_the_whole_sequence, capacity_value) - leaves and the root
        are copied from capacity untouched. 

        :param psi0: The initial state.
        :type psi0: ttn or ms_ttn
        :param H: The Hamiltonian operator, matching psi0's own kind (single-set vs multiset).
        :type H: sop_operator or multiset_sop_operator
        :param capacity: The bond-dimension ceiling ntree (matching psi0's own construction) to clamp against.
        :type capacity: ntree
        :param max_order: The highest power of H to apply. (Default: 2)
        :type max_order: int, optional
        :param tol: The singular-value truncation tolerance used for every application of H. (Default: 1e-10)
        :type tol: float, optional
        :param min_dim: The minimum bond dimension every internal node is floored to. (Default: 2)
        :type min_dim: int, optional
        :param probe_nbond: An optional hard bond-dimension cap applied during the probe itself, separate from capacity's own ceiling. (Default: 0, uncapped)
        :type probe_nbond: int, optional

        :returns: An ntree with the same structure as capacity, internal nodes clamped to the observed bond-dimension requirements.
        :rtype: ntree
        )mydelim");
}

#endif
