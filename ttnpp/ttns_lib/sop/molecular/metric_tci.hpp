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

#ifndef PYTTN_TTNS_LIB_SOP_MOLECULAR_METRIC_TCI_HPP_
#define PYTTN_TTNS_LIB_SOP_MOLECULAR_METRIC_TCI_HPP_

#include "../../ttn/ttn.hpp"
#include "../../ttn/ttnAlgebra/tree_cross_interpolation.hpp"
#include "wilson_g_matrix.hpp"

namespace ttns
{
    namespace molecular
    {

        // Drives a tree cross interpolation fit of a molecular metric element without leaving C++:
        // the oracle's std::function is handed straight to tree_cross_interpolation, so the whole
        // sweep runs natively. U is the interpolation value type (typically std::complex<T>); T is
        // the real type of the oracle.
        template <typename U, typename T, typename backend = linalg::blas_backend>
        struct metric_fitter
        {
            using tci_type = tree_cross_interpolation<U, backend>;
            using ttn_type = ttn<U, backend>;

            // Fits G_ij over the oracle's grids onto the topology of prototype; returns the engine
            // itself so its diagnostics remain available alongside construct().
            static tci_type fit_metric_element(const wilson_g_matrix<T> &oracle, std::size_t i, std::size_t j,
                                               const ttn_type &prototype, const tci_options<U> &opts)
            {
                ASSERT(prototype.nmodes() == oracle.ncoordinates(), "Failed to fit molecular metric element.  The prototype ttn must have one leaf per internal coordinate.");
                tci_type engine;
                CALL_AND_HANDLE(engine.initialise(prototype, oracle.template metric_function<U>(i, j), opts), "Failed to initialise tree cross interpolation of a molecular metric element.");
                CALL_AND_HANDLE(engine.run(), "Failed to run tree cross interpolation of a molecular metric element.");
                return engine;
            }

            // As above, for the local Omega of coordinate i.
            static tci_type fit_omega(const wilson_g_matrix<T> &oracle, std::size_t i,
                                      const ttn_type &prototype, const tci_options<U> &opts)
            {
                ASSERT(prototype.nmodes() == oracle.ncoordinates(), "Failed to fit molecular Omega.  The prototype ttn must have one leaf per internal coordinate.");
                tci_type engine;
                CALL_AND_HANDLE(engine.initialise(prototype, oracle.template omega_function<U>(i), opts), "Failed to initialise tree cross interpolation of a molecular Omega.");
                CALL_AND_HANDLE(engine.run(), "Failed to run tree cross interpolation of a molecular Omega.");
                return engine;
            }
        };

    } // namespace molecular
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_MOLECULAR_METRIC_TCI_HPP_
