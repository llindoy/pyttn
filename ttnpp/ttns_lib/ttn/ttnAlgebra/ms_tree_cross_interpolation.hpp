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

#ifndef PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TREE_CROSS_INTERPOLATION_HPP_
#define PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TREE_CROSS_INTERPOLATION_HPP_

#include "tree_cross_interpolation.hpp"
#include "../ms_ttn_matrix.hpp"

#include <functional>
#include <string>
#include <vector>

namespace ttns
{

    // Multiset tree cross interpolation: applies single-set tree_cross_interpolation independently per set index
    template <typename T, typename backend = linalg::blas_backend>
    class ms_tree_cross_interpolation
    {
    public:
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = std::size_t;
        using backend_type = backend;
        using ttn_type = ttn<T, backend>;
        using ms_ttn_type = ms_ttn<T, backend>;
        using ms_ttn_matrix_type = ms_ttn_matrix<T, backend>;
        using engine_type = tree_cross_interpolation<T, backend>;

        using vector_function_type = std::function<T(size_type, const std::vector<size_type> &)>;
        using matrix_function_type = std::function<T(size_type, size_type, const std::vector<size_type> &)>;

        ms_tree_cross_interpolation() : m_nset(0), m_is_matrix(false) {}

        // VECTOR mode: f(i, multi_index) -> value.
        template <typename topology_type>
        ms_tree_cross_interpolation(size_type nset, const topology_type &topology, vector_function_type f, tci_options<T> opts = tci_options<T>())
        {
            initialise(nset, topology, f, opts);
        }

        template <typename topology_type>
        void initialise(size_type nset, const topology_type &topology, vector_function_type f, tci_options<T> opts = tci_options<T>())
        {
            ASSERT(bool(f), "Failed to initialise multiset tree cross interpolation.  The function object is not callable.");
            m_nset = nset;
            m_is_matrix = false;
            m_topology = ntree<size_type>(topology);
            m_engines.assign(nset, engine_type());
            ttn_type prototype(m_topology);
            for (size_type i = 0; i < nset; ++i)
            {
                vector_function_type fcopy = f;
                m_engines[i].initialise(prototype, [fcopy, i](const std::vector<size_type> &idx) -> T
                                         { return fcopy(i, idx); },
                                         opts);
            }
        }

        // MATRIX mode: f(i, j, multi_index) -> value.
        template <typename topology_type>
        ms_tree_cross_interpolation(size_type nset, const topology_type &topology, matrix_function_type f, tci_options<T> opts = tci_options<T>())
        {
            initialise(nset, topology, f, opts);
        }

        template <typename topology_type>
        void initialise(size_type nset, const topology_type &topology, matrix_function_type f, tci_options<T> opts = tci_options<T>())
        {
            ASSERT(bool(f), "Failed to initialise multiset tree cross interpolation.  The function object is not callable.");
            m_nset = nset;
            m_is_matrix = true;
            m_topology = ntree<size_type>(topology);
            m_engines.assign(nset * nset, engine_type());
            ttn_type prototype(m_topology);
            for (size_type i = 0; i < nset; ++i)
            {
                for (size_type j = 0; j < nset; ++j)
                {
                    matrix_function_type fcopy = f;
                    m_engines[i * nset + j].initialise(prototype, [fcopy, i, j](const std::vector<size_type> &idx) -> T
                                                        { return fcopy(i, j, idx); },
                                                        opts);
                }
            }
        }

        void clear()
        {
            *this = ms_tree_cross_interpolation();
        }

        bool is_matrix_mode() const { return m_is_matrix; }
        bool is_vector_mode() const { return m_nset > 0 && !m_is_matrix; }
        size_type nset() const { return m_nset; }

        // Sweep every engine once; returns the largest per-edge pivot error
        // observed across all of them.
        real_type step(size_type n_random_pivots)
        {
            real_type maxerr(0.0);
            for (auto &e : m_engines)
            {
                maxerr = std::max(maxerr, e.step(n_random_pivots));
            }
            return maxerr;
        }

        // Sweeps every engine to convergence.  Returns true only if every engine converged.
        bool run()
        {
            bool all_converged = true;
            for (auto &e : m_engines)
            {
                bool c = e.run();
                all_converged = all_converged && c;
            }
            return all_converged;
        }

        // VECTOR mode accessors.
        engine_type &engine(size_type i)
        {
            ASSERT(is_vector_mode(), "Failed to access multiset tree cross interpolation engine by single index.  This object is in matrix (f(i,j,inds)) mode.");
            return m_engines[i];
        }
        const engine_type &engine(size_type i) const
        {
            ASSERT(is_vector_mode(), "Failed to access multiset tree cross interpolation engine by single index.  This object is in matrix (f(i,j,inds)) mode.");
            return m_engines[i];
        }

        ms_ttn_type construct_vector() const
        {
            ASSERT(is_vector_mode(), "Failed to construct ms_ttn from multiset tree cross interpolation.  This object was initialised in matrix (f(i,j,inds)) mode - use construct_matrix() instead.");
            ms_ttn_type out(m_nset, m_topology);
            for (size_type i = 0; i < m_nset; ++i)
            {
                out.set_slice(i, m_engines[i].construct());
            }
            return out;
        }

        // MATRIX mode accessors.
        engine_type &engine(size_type i, size_type j)
        {
            ASSERT(is_matrix_mode(), "Failed to access multiset tree cross interpolation engine by (row,col) index.  This object is in vector (f(i,inds)) mode.");
            return m_engines[i * m_nset + j];
        }
        const engine_type &engine(size_type i, size_type j) const
        {
            ASSERT(is_matrix_mode(), "Failed to access multiset tree cross interpolation engine by (row,col) index.  This object is in vector (f(i,inds)) mode.");
            return m_engines[i * m_nset + j];
        }

        ms_ttn_matrix_type construct_matrix() const
        {
            ASSERT(is_matrix_mode(), "Failed to construct ms_ttn_matrix from multiset tree cross interpolation.  This object was initialised in vector (f(i,inds)) mode - use construct_vector() instead.");
            ms_ttn_matrix_type out(m_nset, m_topology);
            for (size_type i = 0; i < m_nset; ++i)
            {
                for (size_type j = 0; j < m_nset; ++j)
                {
                    out(i, j) = m_engines[i * m_nset + j].construct();
                }
            }
            return out;
        }

        size_type nfunction_evaluations() const
        {
            size_type total = 0;
            for (auto &e : m_engines)
            {
                total += e.nfunction_evaluations();
            }
            return total;
        }

        real_type last_pivot_error() const
        {
            real_type worst(0.0);
            for (auto &e : m_engines)
            {
                worst = std::max(worst, e.last_pivot_error());
            }
            return worst;
        }

        bool converged() const
        {
            bool all = true;
            for (auto &e : m_engines)
            {
                all = all && e.converged();
            }
            return all;
        }

    protected:
        size_type m_nset;
        bool m_is_matrix;
        ntree<size_type> m_topology;
        std::vector<engine_type> m_engines;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TREE_CROSS_INTERPOLATION_HPP_
