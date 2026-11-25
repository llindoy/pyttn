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

#ifndef PYTTN_TTNS_LIB_OBSERVABLES_TTNDO_TRACE_HPP_
#define PYTTN_TTNS_LIB_OBSERVABLES_TTNDO_TRACE_HPP_

#include "../core/observable_node.hpp"
#include "../core/matrix_element_core.hpp"
#include "../core/matrix_element_buffer.hpp"
#include "../operators/site_operators/site_operator.hpp"
#include "../ttn/ttn.hpp"

#include <linalg/backends/compute_scope.hpp>

namespace ttns
{
    // Evaluates Tr[rho] (and Tr[O rho], for an operator O acting on one standard-branch leaf) for a ttn constructed with ttndo=True 
    template <typename T, typename backend = linalg::blas_backend>
    class ttndo_trace
    {
    protected:
        using matrix_type = linalg::matrix<T, backend>;
        using observable_node = typename tree<observable_node_data<T, backend>>::node_type;

        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;

        using op_base = ops::primitive<T, backend>;
        using engine = matrix_element_engine<T, backend>;
        using state_type = ttn<T, backend>;

        // The side of a node's work.  The state owns the policy, this engine only opens the
        // scope it asks for.  With the policy off no node has a side and the work runs on the device.
        using side_scope = linalg::side_scope<backend>;

        // A contraction that touches a node of the standard branch and its tilde partner runs on
        // the side of the larger of the two, ties going to the standard branch node.
        static inline std::optional<linalg::compute_side> pair_side(const state_type &A, size_type ind, size_type tind)
        {
            if (A.node_element_count(tind) > A.node_element_count(ind)){return A.node_side(tind);}
            return A.node_side(ind);
        }

    protected:
        tree<observable_node_data<T, backend>> m_matel;
        matrix_element_buffer<T, backend> m_buf;
        // the plans of the blocks of m_matel, invalidated whenever its blocks move
        plan_storage<T, backend, plan_kind::block> m_core_store;
        linalg::matrix<T> m_hmat;
        matrix_type m_opT;     // the transpose of the operator of a trace
        size_type m_subtree_size = 0; // number of nodes in one branch, not counting the shared root

    public:
        ttndo_trace() {}
        ttndo_trace(const state_type &A, size_type numbuff = 1, bool use_capacity = false)
        {
            CALL_AND_HANDLE(resize(A, numbuff, use_capacity), "Failed to construct ttndo_trace object.  Failed to allocate internal buffers.");
        }
        ttndo_trace(const ttndo_trace &o) = default;
        ttndo_trace(ttndo_trace &&o) = default;
        ttndo_trace &operator=(const ttndo_trace &o) = default;
        ttndo_trace &operator=(ttndo_trace &&o) = default;

        void clear()
        {
            CALL_AND_HANDLE(m_matel.clear(), "Failed to clear ttndo_trace object.");
            m_core_store = decltype(m_core_store)();
            m_buf.clear();
            m_hmat.clear();
            m_subtree_size = 0;
        }

        void resize(const state_type &A, size_type numbuff = 1, bool use_capacity = false)
        {
            try
            {
                ASSERT(A.is_ttndo(), "ttndo_trace requires a ttn constructed with ttndo=True.");
                ASSERT(A.size() >= 3 && (A.size() - 1) % 2 == 0, "Invalid ttndo topology - expected a root with two identically-sized branches.");
                m_subtree_size = (A.size() - 1) / 2;

                CALL_AND_HANDLE(A.apply_residency_policy(), "Failed to apply the residency placement policy of the state.");

                use_capacity = use_capacity && A.allocate_full();

                if (!has_same_structure(A, m_matel))
                {
                    m_matel.clear();
                    CALL_AND_HANDLE(m_matel.construct_topology(A), "Failed to construct the topology of the matrix element buffer tree.");
                }

                size_t maxcapacity = 0;
                for (size_t ind = 0; ind < A.size(); ++ind)
                {
                    if (numbuff > m_matel[ind]().size())
                    {
                        if (m_matel[ind]().size() == 0)
                        {
                            CALL_AND_HANDLE(m_matel[ind]().resize(numbuff), "Failed to resize matrix element container.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(m_matel[ind]().expand_buffer(numbuff), "Failed to resize matrix element container.");
                        }
                    }
                    size_t ncap = A[ind].maxhrank(use_capacity) * A[ind].maxhrank(use_capacity);
                    if (m_matel[ind]().matrix_capacity() < ncap)
                    {
                        CALL_AND_HANDLE(m_matel[ind]().reallocate_matrices(ncap), "Failed to reallocate mel tensors.");
                    }
                    auto melsize = m_matel[ind]().matrix_size();
                    if (melsize[0] < A[ind].maxhrank() || melsize[1] < A[ind].maxhrank())
                    {
                        CALL_AND_HANDLE(m_matel[ind]().resize_matrices(A[ind].maxhrank(), A[ind].maxhrank()), "Failed to reallocate mel tensors.");
                    }

                    size_t capacity = matrix_element_buffer<T, backend>::get_capacity(A[ind], A[ind], use_capacity);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }
                if (numbuff > m_buf.buf || maxcapacity > m_buf.cap)
                {
                    m_buf.reallocate(maxcapacity, numbuff);
                    m_buf.resize(1, maxcapacity);
                }
                m_core_store.resize(A.size());
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize internal buffers of the ttndo_trace object.");
            }
        }

    public:
        // Tr[rho]
        real_type operator()(const state_type &A)
        {
            T res;
            CALL_AND_RETHROW(res = trace_internal(A, size_type(-1), nullptr));
            return std::real(res);
        }

        T operator()(site_operator<T, backend> &op, const state_type &A)
        {
            CALL_AND_RETHROW(return trace_internal(A, op.mode(), &op));
        }

        T operator()(site_operator<T, backend> &op, size_type mode, const state_type &A)
        {
            CALL_AND_RETHROW(return trace_internal(A, mode, &op));
        }

    protected:
        T gather_result(const matrix_type &o) { return o(0, 0); }

        // Each node of the standard branch S against its tilde partner t as a transposed block statement, s^T (x_j E_j) t, the leaf
        // of the operator's mode with O^T (O s)^T t = s^T O^T t, which a site operator cannot apply, so O^T is formed densely.
        T trace_internal(const state_type &A, size_type mode, const site_operator<T, backend> *op)
        {
            logging::debug("ttndo_trace: computing trace.");
            CALL_AND_RETHROW(resize(A));
            if (op != nullptr && op->is_identity()){op = nullptr;}
            if (op != nullptr)
            {
                ASSERT(mode < A.nmodes(), "The mode that the input operator acts on is out of bounds.");
                linalg::matrix<T> o = op->shared_op()->todense(), ot = linalg::trans(o);
                CALL_AND_HANDLE(m_opT = ot, "Failed to form the transposed operator.");
            }

            try
            {
                size_type r = 0;
                for (size_t i = 0; i < m_subtree_size; ++i)
                {
                    size_t ind = m_subtree_size - i; // walk the standard branch bottom-up: S, S-1, ..., 1
                    size_t tind = ind + m_subtree_size;
                    side_scope _side(pair_side(A, ind, tind));
                    const auto &s = A[ind];
                    const auto &t = A[tind];

                    CALL_AND_RETHROW(m_buf.resize(s(0).shape(0), s(0).shape(1)));

                    const matrix_type *o = op != nullptr && s.is_leaf() && s.leaf_index() == mode ? &m_opT : nullptr;
                    CALL_AND_HANDLE(engine::template contract<false>(m_buf, &m_core_store, s(0), t(0), m_matel[ind], r, nullptr, nullptr, o), "Failed to compute node contraction.");
                }

                T retval;
                {
                    side_scope _side(A.node_side(0));
                    const auto &root = A[0](0);
                    size_type d1 = A[1](0).hrank();
                    size_type d2 = A[1 + m_subtree_size](0).hrank();
                    auto Mflat = m_matel[1]()[r].reinterpret_shape(d1 * d2, 1);
                    CALL_AND_HANDLE(m_matel[0]()[r].resize(1, 1), "Failed to resize root matel object.");
                    CALL_AND_HANDLE(m_matel[0]()[r] = linalg::trans(root.as_matrix()) * Mflat, "Failed to combine standard/tilde branch results at the shared root.");

                    CALL_AND_HANDLE(retval = gather_result(m_matel[0]()[r]), "Failed to return result.");
                }
                return retval;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing ttndo trace.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute ttndo trace.");
            }
        }

    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OBSERVABLES_TTNDO_TRACE_HPP_//
