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

#ifndef PYTHON_BINDING_KRYLOV_INITIALISE_TPP
#define PYTHON_BINDING_KRYLOV_INITIALISE_TPP

#include "krylov_initialise.hpp"
#include "../../pyttn_typedef.hpp"

namespace py = pybind11;

template <typename T, template <typename, typename> class ttn_class, typename backend>
void init_krylov_initialise(py::module &m)
{
    using namespace ttns;
    using _ttn = ttn_class<T, backend>;
    using _op = typename node_policy<_ttn>::operator_type;
    using real_type = typename linalg::get_real_type<T>::type;

    m.def(
        "krylov_initialise",
        [](_ttn &A, const _op &H, real_type dt, std::size_t order, real_type tol, std::size_t max_chi, real_type step_tol)
        { krylov_initialise<T, backend, ttn_class>(A, H, dt, order, tol, max_chi, step_tol); },
        py::arg("A"), py::arg("H"), py::arg("dt"),
        py::arg("order") = std::size_t(2), py::arg("tol") = real_type(1e-14), py::arg("max_chi") = std::size_t(0), py::arg("step_tol") = real_type(1e-10),
        R"mydelim(
        Fill the unoccupied single-particle functions of a tree tensor network with the directions populated by
        the short-time dynamics under H.  The state is first compressed to its exact rank, the identity-free Taylor
        expansion :math:`\phi = \sum_{k=1}^{\mathrm{order}} \frac{(-i\,dt)^k}{k!} H^k |\psi_0\rangle` is evaluated,
        each power of H and each partial sum being truncated to the relative tolerance step_tol,
        and the direct sum :math:`|\psi_0\rangle + 0\,|\phi\rangle` is truncated to the bond capacity (and to
        max_chi where given) and orthogonalised back into A.  The state represented by A is unchanged; only its
        bond dimensions and unoccupied directions are modified.

        :param A: The tree tensor network to initialise.  Modified in place.
        :type A: ttn or ms_ttn
        :param H: The Hamiltonian, matching A's own kind (single-set or multiset).
        :type H: sop_operator or multiset_sop_operator
        :param dt: The time step used to weight the terms of the Taylor expansion.
        :type dt: float
        :param order: The number of applications of H to include. (Default: 2)
        :type order: int, optional
        :param tol: The singular-value truncation tolerance used when compressing the state. (Default: 1e-14)
        :type tol: float, optional
        :param max_chi: The maximum bond dimension to grow any bond to.  When 0 the bond capacity of A is used. (Default: 0)
        :type max_chi: int, optional
        :param step_tol: The relative singular-value truncation tolerance applied after each application of H and each accumulation into the Taylor expansion. (Default: 1e-10)
        :type step_tol: float, optional
        )mydelim");
}

template <template <typename, typename> class ttn_class, typename backend>
void initialise_krylov_initialise(py::module &m)
{
    init_krylov_initialise<std::complex<pyttn_real_type>, ttn_class, backend>(m);
#ifdef BUILD_REAL_TTN
    init_krylov_initialise<pyttn_real_type, ttn_class, backend>(m);
#endif
}

#endif
