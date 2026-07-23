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
#include "../core/kronecker_product_operator_helper.hpp"
#include "../operators/site_operators/site_operator.hpp"
#include "../ttn/ttn.hpp"

namespace ttns
{
    // Evaluates Tr[rho] (and Tr[O rho], for an operator O acting on one
    // standard-branch leaf) for a ttn constructed with ttndo=True - i.e. a
    // root with two mirrored subtrees ("standard"/ket and "tilde"/bra,
    // per pyttn.oqs's Liouville-space vectorisation convention where the
    // tilde copy carries an operator's *plain* transpose, not its adjoint -
    // see SuperOp.right in pyttn/ttns/sop/super_operator.py). There is no
    // separate rank-1 trace_state as for the "paired" representation - the
    // contraction between corresponding standard/tilde nodes directly
    // computes the trace, by construction.
    //
    // Reuses matrix_element_core.hpp's two-tree branch machinery
    // (kronecker_product_operator_mel, unmodified - it only combines
    // children's already-computed observable matrices with the parent
    // node's own tensor via a *separate* final contraction line, which is
    // where the only real difference from matrix_element lives: that final
    // contraction uses linalg::trans (plain transpose) instead of
    // linalg::adjoint (conjugate transpose), matching the plain-transpose
    // vectorisation convention above rather than an inner product.
    template <typename T, typename backend = linalg::blas_backend>
    class ttndo_trace
    {
    protected:
        using matrix_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<matrix_type>;
        using observable_node = typename tree<observable_node_data<T, backend>>::node_type;

        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;

        using op_base = ops::primitive<T, backend>;
        using state_type = ttn<T, backend>;

    protected:
        tree<observable_node_data<T, backend>> m_matel;
        matrix_element_buffer<T, backend> m_buf;
        linalg::matrix<T> m_hmat;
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
                    if (melsize[0] < A[ind].maxhrank() && melsize[1] < A[ind].maxhrank())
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
            CALL_AND_RETHROW(return trace_internal(A, op.mode(), op.op()));
        }

        T operator()(site_operator<T, backend> &op, size_type mode, const state_type &A)
        {
            CALL_AND_RETHROW(return trace_internal(A, mode, op.op()));
        }

    protected:
        T gather_result(const matrix_type &o) { return o(0, 0); }

        // walks the standard branch bottom-up, contracting each node against its
        // tilde mirror (see ttn::ttndo_tilde_index/the class-level note on
        // conventions above), then combines the two branches' final results
        // through the shared root's own tensor.
        T trace_internal(const state_type &A, size_type mode, std::shared_ptr<op_base> op)
        {
            logging::debug("ttndo_trace: computing trace.");
            CALL_AND_RETHROW(resize(A));

            try
            {
                size_type r = 0;
                for (size_t i = 0; i < m_subtree_size; ++i)
                {
                    size_t ind = m_subtree_size - i; // walk the standard branch bottom-up: S, S-1, ..., 1
                    size_t tind = ind + m_subtree_size;
                    const auto &s = A[ind];
                    const auto &t = A[tind];

                    // s and t are exact structural mirrors (same current bond dims), so either's shape suffices here.
                    CALL_AND_RETHROW(m_buf.resize(s(0).shape(0), s(0).shape(1)));

                    if (!s.is_leaf())
                    {
                        CALL_AND_HANDLE(compute_branch_ttndo(s(0), t(0), m_buf.HA, m_buf.temp, m_matel[ind], r), "Failed to compute branch contraction.");
                    }
                    else if (op != nullptr && s.leaf_index() == mode)
                    {
                        CALL_AND_HANDLE(compute_leaf_ttndo(op, s(0), t(0), m_buf.temp, m_matel[ind], r), "Failed to compute leaf contraction.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(compute_leaf_ttndo(s(0), t(0), m_matel[ind], r), "Failed to compute leaf contraction.");
                    }
                }

                // combine the two branches through the shared root's own tensor -
                // the standard branch's own result (at node 1) is already indexed
                // by (bond-to-root-of-standard, bond-to-root-of-tilde), which is
                // exactly root's own (reshaped) physical index.
                {
                    const auto &root = A[0](0);
                    size_type d1 = A[1](0).hrank();
                    size_type d2 = A[1 + m_subtree_size](0).hrank();
                    auto Mflat = m_matel[1]()[r].reinterpret_shape(d1 * d2, 1);
                    CALL_AND_HANDLE(m_matel[0]()[r].resize(1, 1), "Failed to resize root matel object.");
                    CALL_AND_HANDLE(m_matel[0]()[r] = linalg::trans(root.as_matrix()) * Mflat, "Failed to combine standard/tilde branch results at the shared root.");
                }

                T retval;
                CALL_AND_HANDLE(retval = gather_result(m_matel[0]()[r]), "Failed to return result.");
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

    protected:
        using hdata = ttn_node_data<T, backend>;

        static inline void compute_leaf_ttndo(const hdata &s, const hdata &t, observable_node &res, size_type r)
        {
            CALL_AND_HANDLE(res()[r].resize(s.hrank(), t.hrank()), "Failed to resize matel object.");
            CALL_AND_HANDLE(res()[r] = linalg::trans(s.as_matrix()) * t.as_matrix(), "Failed to apply the leaf node contraction.");
        }

        static inline void compute_leaf_ttndo(std::shared_ptr<op_base> op, const hdata &s, const hdata &t, triad_type &temp, observable_node &res, size_type r)
        {
            if (op->is_identity())
            {
                CALL_AND_HANDLE(compute_leaf_ttndo(s, t, res, r), "Failed to treat the case where the operator is the identity operator.");
                return;
            }
            ASSERT(op->size() == s.dimen(), "The dimension of the operator must be the same as the dimension of the primitive dimensions of the ttn node.");
            CALL_AND_HANDLE(res()[r].resize(s.hrank(), t.hrank()), "Failed to resize matel object.");
            size_type ti = omp_get_thread_num();
            auto &HA = temp[ti];
            CALL_AND_HANDLE(op->apply(s.as_matrix(), HA), "Failed to evaluate the action of the operator on the standard-branch leaf.");
            CALL_AND_HANDLE(res()[r] = linalg::trans(HA) * t.as_matrix(), "Failed to apply the leaf node contraction.");
        }

        static inline void compute_branch_ttndo(const hdata &s, const hdata &t, triad_type &HA, triad_type &temp, observable_node &res, size_type r)
        {
            ASSERT(!res.is_leaf(), "Cannot apply branch contraction to a leaf node.");
            CALL_AND_HANDLE(res()[r].resize(s.hrank(), t.hrank()), "Failed to resize matel object.");

            using kpo = kronecker_product_operator_mel<T, backend>;
            size_type ti = omp_get_thread_num();
            if (s.dims() == t.dims())
            {
                CALL_AND_HANDLE(kpo::apply(res, r, t, temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
            }
            else
            {
                CALL_AND_HANDLE(kpo::apply_rectangular(res, r, t, temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
            }
            auto _HA = HA[ti].reinterpret_shape(s.shape(0), t.shape(1));
            CALL_AND_HANDLE(res()[r] = linalg::trans(s.as_matrix()) * _HA, "Failed to apply matrix product to obtain result.");
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OBSERVABLES_TTNDO_TRACE_HPP_//
