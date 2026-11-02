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

#ifndef PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_HPP_
#define PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_HPP_

#include <memory>
#include <list>
#include <vector>
#include <deque>
#include <array>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <limits>

#include <linalg/linalg.hpp>
#include <linalg/backends/compute_scope.hpp>
#include <linalg/backends/dispatch.hpp>
#include <linalg/algebra/indexed/dense_core.hpp>
#include <common/exception_handling.hpp>
#include <common/work_dispatcher.hpp>

#include "../ttn.hpp"
#include "../ttnTraits.hpp"
#include "../ttn_node_utils.hpp"
#include "../multiset_ttn_slice.hpp"
#include "../orthogonality/decomposition_engine.hpp"
#include "../orthogonality/root_to_leaf_decomposition.hpp"
#include "../../operators/sop_operator.hpp"
#include "../../operators/ttn_to_sop.hpp"
#include "../../core/als_env_node.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include "../../core/prepare_inputs.hpp"
#include "../../core/sop_environment_core.hpp"
#include "../../sweeping_algorithm/als.hpp"

namespace ttns
{

    namespace ttn_algebra_detail
    {
        template <typename U, typename = void>
        struct can_declare_centre : std::false_type {};
        template <typename U>
        struct can_declare_centre<U, std::void_t<decltype(std::declval<U &>().force_set_orthogonality_centre(std::size_t(0)))>> : std::true_type {};
    } // namespace ttn_algebra_detail

    template <typename T, typename backend>
    class ttnExpressionTermBase
    {
    public:
        using size_type = typename backend::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        ttnExpressionTermBase(const T &coeff) : m_coeff(coeff) {}
        virtual ~ttnExpressionTermBase() = default;

        // the leaf node node_index of this term, as the transpose of its matrix, into r
        virtual void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> &HA, linalg::matrix<T, backend> &r, const matrix_element_buffer<T, backend> &buf) = 0;
        // Make the buffers this term only reads, and that other terms evaluated concurrently may share, valid on both sides.
        virtual void prepare_shared_reads() const {}
        // The action of the dense section of this term's operator at a branch node.
        using factor_list = std::vector<const linalg::matrix<T, backend> *>;
        virtual void add_dense_branch(size_type /*node_index*/, const std::vector<size_type> & /*offset*/, const std::vector<size_type> & /*dest_dims*/, const factor_list & /*factors*/,
                                      linalg::reinterpreted_tensor<T, 2, backend> & /*r*/, linalg::indexed::dense_workspace<T, backend> & /*ws*/) const {}
        // Whether this term's operator has a dense section at a branch node, and whether it has anything else there.
        virtual bool has_dense_branch(size_type /*node_index*/) const { return false; }
        virtual bool has_sparse_branch(size_type /*node_index*/) const { return true; }

        // One product of child operators in the sparse part of this term's operator at a branch node.
        struct branch_block
        {
            std::vector<size_type> o;
            T coeff;
        };
        // Lists the sparse part of this term at a branch node as blocks of operand_node.
        virtual bool branch_blocks(size_type /*node_index*/, std::vector<branch_block> & /*blocks*/) const { return false; }
        virtual void result_size(size_type node_index, std::vector<size_type> &size) const = 0;
        virtual size_type size() const = 0;

        virtual bool valid_topology(const ttn<T, backend> &o) const = 0;

        virtual bool valid_topology_and_dimensions(const ttn<T, backend> &o) const = 0;
        virtual bool valid_topology_and_dimensions(const multiset_ttn_slice<T, backend, false> &o) const = 0;


        virtual bool residency_policy(std::optional<size_type> &, size_type &) const { return false; }
        virtual void apply_residency_policy() const {}

        virtual bool is_node_active(size_type /*node_index*/) const { return true; }

        // Whether this term acts on the plain ttn r itself, so that an evaluation into r runs in place.
        virtual bool acts_on(const ttn<T, backend> & /*r*/) const { return false; }

        // Whether this term acts on a ttn, or a multiset ttn slice, whose orthogonality centre is the node node_index.
        virtual bool acts_on_ttn_canonical_at(size_type /*node_index*/) const { return false; }

        // Whether this term acts on a ttn, or a multiset ttn slice.
        virtual bool operand_centre(size_type & /*centre*/) const { return false; }

        // The node tensor of the ttn, or multiset ttn slice, this term acts on, null when the term has none.
        virtual const ttn_node_data<T, backend> *operand_node(size_type /*node_index*/) const { return nullptr; }

        // The core of this term's operator at node node_index as a dense node tensor.
        virtual bool operator_core(size_type /*node_index*/, ttn_node_data<T, backend> & /*core*/) const { return false; }

        virtual void copy_node(size_type /*node_index*/, ttn<T, backend> & /*r*/) const { RAISE_EXCEPTION("This term type does not support the active-node restriction."); }
        virtual void copy_node(size_type /*node_index*/, multiset_ttn_slice<T, backend, false> & /*r*/) const { RAISE_EXCEPTION("This term type does not support the active-node restriction."); }

        virtual void evaluate_scalar_operation(ttn<T, backend> &) const { RAISE_EXCEPTION("Term is not a scalar operation."); }
        virtual void evaluate_scalar_operation(multiset_ttn_slice<T, backend, false> &) const { RAISE_EXCEPTION("Term is not a scalar operation."); }

        virtual bool is_contraction() const = 0;

        virtual void setup_output_network_topology(ttn<T, backend> &o) const = 0;

        using als_slice_type = als_env_slice<T, backend>;
        using als_buffer_type = matrix_element_buffer<T, backend>;
        using als_plans_type = als_plan_storage<T, backend>;
        using als_hnode = typename ttn<T, backend>::node_type;

        virtual size_type als_nterms(size_type /*node_index*/) const { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual void als_update_env_up(size_type /*node_index*/, const als_hnode &/*trial_node*/, als_slice_type /*env*/, als_buffer_type &/*buffer*/, als_plans_type * /*plans*/) { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual void als_update_env_down(size_type /*node_index*/, const als_hnode &/*trial_parent_node*/, als_slice_type /*env*/, als_buffer_type &/*buffer*/, als_plans_type * /*plans*/) { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual void als_env_tensor(size_type /*node_index*/, const als_hnode &/*trial_node*/, als_slice_type /*env*/, const als_buffer_type &/*buffer*/, als_plans_type * /*plans*/, linalg::matrix<T, backend> &/*result*/) const { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual size_type als_ket_hrank(size_type /*node_index*/) const { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const = 0;

        ttnExpressionTermBase &operator*=(T coeff)
        {
            m_coeff *= coeff;
            return *this;
        }

        ttnExpressionTermBase &operator/=(T coeff)
        {
            m_coeff /= coeff;
            return *this;
        }

        const T &coeff() const { return m_coeff; }

    protected:
        T m_coeff;
    };

    namespace ttn_algebra_detail
    {
        template <typename T, typename backend>
        inline const std::vector<typename linalg::traits<backend>::size_type> &mode_dimensions_of(const ttn<T, backend> &ref){return ref.mode_dimensions();}

        template <typename T, typename backend, bool CONST>
        inline const std::vector<typename linalg::traits<backend>::size_type> &mode_dimensions_of(const multiset_ttn_slice<T, backend, CONST> &ref){return ref.obj().mode_dimensions();}

    }

    // The generic expression term for handling ttn objects.  
    template <typename ttn_type>
    class ttnExpressionTerm : public ttnExpressionTermBase<typename ttn_traits<ttn_type>::value_type, typename ttn_traits<ttn_type>::backend_type>
    {
    public:
        using T = typename ttn_traits<ttn_type>::value_type;
        using backend = typename ttn_traits<ttn_type>::backend_type;
        using base_type = ttnExpressionTermBase<T, backend>;
        using size_type = typename base_type::size_type;
        using ttn_ref = typename ttn_traits<ttn_type>::const_ref;

        ttnExpressionTerm(const ttn_type &A, const T &coeff = T(1.0)) : base_type(coeff), m_ttn_ref(A) {}

        size_type size() const override { return m_ttn_ref.size(); }

        bool valid_topology(const ttn<T, backend> &o) const override { return has_same_structure(o, m_ttn_ref); }

        bool valid_topology_and_dimensions(const ttn<T, backend> &o) const override
        {
            return has_same_structure(o, m_ttn_ref) && o.mode_dimensions() == ttn_algebra_detail::mode_dimensions_of(m_ttn_ref);
        }
        bool valid_topology_and_dimensions(const multiset_ttn_slice<T, backend, false> &o) const override
        {
            return has_same_structure(o, m_ttn_ref) && ttn_algebra_detail::mode_dimensions_of(o) == ttn_algebra_detail::mode_dimensions_of(m_ttn_ref);
        }

        void setup_output_network_topology(ttn<T, backend> &o) const override
        {
            if (!this->valid_topology(o))
            {
                o.construct_structure(m_ttn_ref);
                o.copy_mode_structure(m_ttn_ref);
            }
        }
        size_type als_ket_hrank(size_type node_index) const override { return m_ttn_ref[node_index].dataview(0).hrank(); }
        const ttn_node_data<T, backend> *operand_node(size_type node_index) const override { return &m_ttn_ref[node_index].dataview(0); }

        bool acts_on(const ttn<T, backend> &r) const override
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value){return &m_ttn_ref == &r;}
            else{(void)r; return false;}
        }

        bool acts_on_ttn_canonical_at(size_type node_index) const override
        {
            return m_ttn_ref.has_orthogonality_centre() && m_ttn_ref.orthogonality_centre() == node_index;
        }

        bool operand_centre(size_type &centre) const override
        {
            if (!m_ttn_ref.has_orthogonality_centre()){return false;}
            centre = m_ttn_ref.orthogonality_centre();
            return true;
        }

        bool residency_policy(std::optional<size_type> &threshold, size_type &return_threshold) const override
        {
            threshold = m_ttn_ref.explicit_gpu_threshold();
            return_threshold = m_ttn_ref.gpu_return_threshold();
            return true;
        }

        void apply_residency_policy() const override { m_ttn_ref.apply_residency_policy(); }

        // the node tensors of the state, which terms evaluated concurrently may share
        void prepare_shared_reads() const override
        {
            for (size_type ni = 0; ni < m_ttn_ref.size(); ++ni)
            {
                for (auto side : {linalg::compute_side::host, linalg::compute_side::device}){CALL_AND_RETHROW(prepare_input(m_ttn_ref[ni].dataview(0), side));}
            }
        }

        void copy_node(size_type node_index, ttn<T, backend> &r) const override { copy_node_into(node_index, r); }
        void copy_node(size_type node_index, multiset_ttn_slice<T, backend, false> &r) const override { copy_node_into(node_index, r); }

        using als_hnode = typename base_type::als_hnode;
        using als_slice_type = typename base_type::als_slice_type;
        using als_buffer_type = typename base_type::als_buffer_type;
        using als_plans_type = typename base_type::als_plans_type;

        // The ALS environment updates and environment tensor of the operator als_operator gives at the node, the trial's nodes the bras.
        void als_update_env_up(size_type node_index, const als_hnode &trial_node, als_slice_type env, als_buffer_type &buffer, als_plans_type *plans) override
        {
            const auto H = als_operator(node_index);
            CALL_AND_HANDLE((sop_environment_core<T, backend>::spf(H, H.cinf, trial_node.dataview(0), m_ttn_ref[node_index].dataview(0), env, buffer, plans)), "Failed to evaluate an ALS single particle operator update.");
        }

        void als_update_env_down(size_type node_index, const als_hnode &trial_parent_node, als_slice_type env, als_buffer_type &buffer, als_plans_type *plans) override
        {
            const auto H = als_operator(node_index);
            CALL_AND_HANDLE((sop_environment_core<T, backend>::mf(H.cinf, H.cinf_p, trial_parent_node.dataview(0), m_ttn_ref[node_index].parent().dataview(0), env, buffer, plans)), "Failed to evaluate an ALS mean field operator update.");
        }

        void als_env_tensor(size_type node_index, const als_hnode &trial_node, als_slice_type env, const als_buffer_type &buffer, als_plans_type *plans, linalg::matrix<T, backend> &result) const override
        {
            const auto H = als_operator(node_index);
            const ttn_node_data<T, backend> &A = m_ttn_ref[node_index].dataview(0), &B = trial_node.dataview(0);
            linalg::matrix<T, backend> contrib(result.shape(0), result.shape(1));
            contrib.fill_zeros();
            CALL_AND_HANDLE((sop_environment_core<T, backend>::action(buffer, plans, H.cinf, H, A, env, contrib, {}, &B)), "Failed to evaluate the ALS environment tensor.");
            result += this->m_coeff * contrib;
        }

    protected:
        // The operator of the ALS statements at a node: its node data and its parent's, its site operators and energy shift.
        struct als_op
        {
            using container_type = typename sop_operator<T, backend>::container_type;
            const sttn_node_data<T, backend> &cinf, &cinf_p;
            const container_type &ops;
            T shift;
            const container_type &mode_operators() const { return ops; }
            T Eshift() const { return shift; }
        };
        // this term's (here the identity: no terms and a unit shift, so that the updates give the overlaps alone)
        virtual als_op als_operator(size_type /*node_index*/) const
        {
            static const sttn_node_data<T, backend> id;
            static const typename als_op::container_type none;
            return {id, id, none, T(1.0)};
        }

        ttn_ref m_ttn_ref;

    private:
        template <typename result_type>
        void copy_node_into(size_type node_index, result_type &r) const
        {
            const auto &a = m_ttn_ref[node_index].dataview(0);
            auto &rv = r[node_index].dataview(0);
            rv.resize(a.hrank(), a.dims());
            rv.as_matrix() = a.as_matrix();
        }
    };

    // A class for storing the  action of an sop_operator on a ttn 
    template <typename ttn_type>
    class sop_ttn_contraction : public ttnExpressionTerm<ttn_type>
    {
    public:
        using base_type = ttnExpressionTerm<ttn_type>;
        using T = typename base_type::T;
        using backend = typename base_type::backend;
        using size_type = typename base_type::size_type;
        using ttn_ref = typename base_type::ttn_ref;

        using op_type = sop_operator<T, backend>;

    protected:
        using base_type::m_ttn_ref;

    public:
        // the operator's energy shift is applied when its magnitude exceeds cutoff
        sop_ttn_contraction(const op_type &op, const ttn_type &A, T coeff = T(1.0), typename linalg::get_real_type<T>::type cutoff = 1e-12) : base_type(A, coeff), m_operator(op), m_includes_constant(std::abs(op.Eshift()) > cutoff)
        {
            const auto &cinf = op.contraction_info();
            ASSERT(has_same_structure(cinf, A), "Cannot perform sop ttn contraction.  The input sop and ttn do not have the same tensor network topologies.");
        }

        void set_active_mask(std::vector<bool> mask) { m_active = std::move(mask); }

        // the state's node tensors, and the site operators and dense sections that copies of an operator share
        void prepare_shared_reads() const override
        {
            CALL_AND_RETHROW(base_type::prepare_shared_reads());
            const auto &cinf = m_operator.contraction_info();
            for (auto side : {linalg::compute_side::host, linalg::compute_side::device})
            {
                CALL_AND_RETHROW(prepare_input(m_operator.mode_operators(), side));
                for (size_type ni = 0; ni < cinf.size(); ++ni){if (cinf[ni]().dense_width() != 0){CALL_AND_RETHROW(prepare_input(cinf[ni]().dense_tensor(), side));}}
            }
        }

        bool is_node_active(size_type node_index) const override{return m_active.empty() || m_active[node_index];}

        // HA[ind] = sum_i c_i O_i A over the terms of the leaf, then r = HA with the legs of each term transposed.
        void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> &HA, linalg::matrix<T, backend> &r, const matrix_element_buffer<T, backend> &buf) override
        {
            using namespace linalg::opexpr;
            const auto &op = m_operator.contraction_info()[node_index]();
            const auto &a = m_ttn_ref[node_index].dataview(0);
            const size_type d = a.as_matrix().shape(0), h = a.as_matrix().shape(1);
            ASSERT(op.dense_width() == 0, "Failed to evaluate sop ttn contraction at a leaf node.  Leaf nodes carrying a dense section are not supported.");

            bool identity_added = false;
            const size_type w = op_width(op, identity_added);
            std::vector<linalg::reinterpreted_tensor<T, 2, backend>> terms;
            terms.reserve(w);
            for (size_type ind = 0; ind < w; ++ind)
            {
                terms.emplace_back(linalg::subview(HA.storage(), ind * d * h, d * h), true, d, h);
                if (ind >= op.nterms() || op[ind].is_identity_spf()){CALL_AND_HANDLE(terms[ind] = a.as_matrix(), "Failed to copy the leaf tensor for an identity term.");}
            }
            m_plans.resize(m_ttn_ref.size());
            const auto S = sop<T, backend>(op, nullptr, a, a, update_pairs(op, {}, buf.flat.pairs), m_operator.mode_operators(), {}, &terms);
            auto [i, k, t, n] = S.index();
            [[maybe_unused]] auto [c, hs, M, W] = S.families();
            [[maybe_unused]] auto [B, A] = S.blocks();
            CALL_AND_HANDLE(into(S.terms())(i, k)[t] = sum(n[t], c[n] * kron(hs[n]) * A[k]) | with(buf, plans_at(&m_plans, node_index)), "Failed to apply the site operators of a leaf.");

            auto bv = r.reinterpret_shape(w, h, d);
            CALL_AND_HANDLE(bv = linalg::transpose(HA.reinterpret_shape(w, d, h), {0, 2, 1}), "Failed to transpose the terms of a leaf.");
        }

        using factor_list = typename ttnExpressionTermBase<T, backend>::factor_list;

        // The action of the dense section of the operator node on the node tensor a, added to r (dims dest_dims).  Legs 0..n-1 are the
        // children and leg n the parent bond.  Along leg i the terms of an expression lie side by side on the merged axis D_i, this
        // operator's block starting at offset[i] and holding the core index r_i slowest and the ket index k_i fastest.  A leg with a
        // factor, F_i[b_i, D_i] for a child and F_n[D_n, b_n] for the parent bond, is contracted with it and has the dest axis b_i; a leg
        // without one (null, or beyond the end of factors) keeps the merged axis D_i.  The stacks S_i[r_i, b_i, k_i] of the factors are
        // zipped with a and the core W, the legs whose factors shrink them most first, and the result scattered into its block of r.
        void add_dense_branch(size_type node_index, const std::vector<size_type> &offset, const std::vector<size_type> &dest_dims, const factor_list &factors,
                              linalg::reinterpreted_tensor<T, 2, backend> &dest, linalg::indexed::dense_workspace<T, backend> &ws) const override
        {
            const auto &cinf = m_operator.contraction_info()[node_index];
            const auto &op = cinf();
            if (op.dense_width() == 0){return;}
            const auto &a = m_ttn_ref[node_index].dataview(0);
            const size_type n = a.nmodes();
            ASSERT(op.dense_child_dims().size() == n, "Failed to apply a dense section.  Its child dimensions do not match the node's number of children.");
            ws.r.assign(op.dense_child_dims().begin(), op.dense_child_dims().end());
            ws.r.push_back(op.dense_width());
            ws.k.assign(a.dims().begin(), a.dims().end());
            ws.k.push_back(a.hrank());
            ws.b.resize(n + 1);
            if (ws.stacks.size() < n + 1){ws.stacks.resize(n + 1);}

            std::vector<size_type> closed;
            for (size_type i = 0; i <= n; ++i)
            {
                const size_type r = ws.r[i], k = ws.k[i];
                ws.b[i] = r * k;
                if (i >= factors.size() || factors[i] == nullptr){continue;}
                const auto &F = *factors[i];
                const size_type b = F.shape(i < n ? 0 : 1);
                ASSERT(offset[i] + r * k <= F.shape(i < n ? 1 : 0), "Failed to apply a dense section.  A factor does not cover the operator's block of its axis.");
                CALL_AND_HANDLE(ws.stacks[i].resize(r, b * k), "Failed to resize a dense core operator stack.");
                if (i < n)
                {
                    // the columns [b, (r k)] of the block, then S[r, b, k]
                    CALL_AND_HANDLE(ws.y.resize(b, r * k), "Failed to resize the dense core scratch buffer.");
                    linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(b, r * k, F.read() + offset[i], F.shape(1), ws.y.write(), r * k); });
                    CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(ws.y.storage(), {b, r, k}, {1, 0, 2}, ws.stacks[i].storage()), "Failed to gather a carried factor as an operator stack.");
                }
                else
                {
                    // the rows [(r k), b] of the block are contiguous
                    CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(linalg::subview_from(F.storage(), offset[n] * b), {r, k, b}, {0, 2, 1}, ws.stacks[n].storage()), "Failed to gather the parent factor as an operator stack.");
                }
                ws.b[i] = b;
                closed.push_back(i);
            }
            std::stable_sort(closed.begin(), closed.end(), [&ws](size_type i, size_type j){return ws.b[i] * ws.r[j] * ws.k[j] < ws.b[j] * ws.r[i] * ws.k[i];});
            CALL_AND_HANDLE((linalg::indexed::dense_core<T, backend>::zip(a.as_matrix().storage(), op.dense_tensor(), closed, ws)), "Failed to contract the dense core with the node tensor.");

            // X[r_o.. | k_o.. | b_c..] (o the open legs, c the closed ones) -> Z[l_0..l_n], and the position of the operator's block in dest
            const size_type nopen = n + 1 - closed.size();
            std::vector<size_type> xdims(nopen + n + 1), perm, stride(n + 1, 1);
            for (size_type i = n; i-- > 0;){stride[i] = stride[i + 1] * dest_dims[i + 1];}
            size_type start = 0;
            for (size_type i = 0, io = 0; i <= n; ++i)
            {
                const auto c = std::find(closed.begin(), closed.end(), i);
                if (c == closed.end())
                {
                    ASSERT(offset[i] + ws.b[i] <= dest_dims[i], "Failed to apply a dense section.  The operator's block lies outside its axis.");
                    xdims[io] = ws.r[i];
                    xdims[nopen + io] = ws.k[i];
                    perm.push_back(io);
                    perm.push_back(nopen + io++);
                    start += offset[i] * stride[i];
                }
                else
                {
                    ASSERT(ws.b[i] == dest_dims[i], "Failed to apply a dense section.  A factor does not match its axis.");
                    const size_type ic = 2 * nopen + static_cast<size_type>(c - closed.begin());
                    xdims[ic] = ws.b[i];
                    perm.push_back(ic);
                }
            }
            CALL_AND_HANDLE(ws.y.resize(1, ws.x.size()), "Failed to resize the dense core scratch buffer.");
            CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(ws.x.storage(), xdims, perm, ws.y.storage()), "Failed to order the axes of a dense section's action.");
            const T coeff = cinf.is_root() ? this->m_coeff : T(1.0);
            CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.scatter_accumulate_block(typename linalg::device_type<T, backend>::type(coeff), start, ws.y.read(), ws.y.size() / ws.b[n], ws.b[n], dest.read_write(), ws.b, stride); }),
                            "Failed to accumulate the action of a dense section.");
        }

        bool has_dense_branch(size_type node_index) const override { return m_operator.contraction_info()[node_index]().dense_width() != 0; }
        bool has_sparse_branch(size_type node_index) const override
        {
            const auto &op = m_operator.contraction_info()[node_index]();
            return m_includes_constant || op.dense_width() == 0 || op.nterms() != op.dense_width();
        }

        void result_size(size_type node_index, std::vector<size_type> &size) const override
        {
            const auto &cinf = m_operator.contraction_info();
            const auto &a = m_ttn_ref[node_index].dataview(0);
            const auto &op = cinf[node_index];
            bool is_root = m_ttn_ref[node_index].is_root();

            size.resize(a.nmodes() + 1);
            bool root_identity_added = false;
            size_type ophrank = op_width(op(), root_identity_added);
            if (is_root){ophrank = 1;}

            if (m_ttn_ref[node_index].is_leaf())
            {
                size[0] = a.dim(0);
                size[a.nmodes()] = ophrank * a.hrank();
            }
            else
            {
                for (size_type cind = 0; cind < a.nmodes(); ++cind)
                {
                    // determine the bond dimension pointing downwards to the child node
                    bool child_identity_added = false;
                    const size_type opmode_dim = op_width(op[cind](), child_identity_added);
                    // work out the bond dimensions pointing to each of the children nodes
                    size[cind] = a.dim(cind) * (opmode_dim);
                }

                size[a.nmodes()] = a.hrank() * ophrank;
            }
        }

        bool is_contraction() const override { return true; }

        // the coefficient of each product of child operators in each sparse term, the dense section left out
        bool branch_blocks(size_type node_index, std::vector<typename ttnExpressionTermBase<T, backend>::branch_block> &blocks) const override
        {
            const auto &cinf = m_operator.contraction_info()[node_index];
            const auto &op = cinf();
            const bool is_root = cinf.is_root();
            const size_type N = cinf.size();
            std::vector<size_type> idind(N + 1), opind;
            for (size_type c = 0; c < N; ++c)
            {
                idind[c] = cinf[c]().nterms();
                for (size_type ind = cinf[c]().nterms(); ind-- > 0;){if (cinf[c]().is_identity_spf_at(ind)){idind[c] = ind;}}
            }
            blocks.clear();
            auto put = [&](size_type o, T coeff)
            {
                opind.back() = o;
                blocks.push_back({opind, coeff});
            };
            for (size_type ind = op.dense_width(); ind < op.nterms(); ++ind)
            {
                const T rcoeff = is_root ? this->m_coeff * op[ind].coeff() : T(1);
                const size_type o = is_root ? 0 : ind;
                opind = idind;
                if (op[ind].is_identity_spf()){put(o, rcoeff); continue;}
                for (size_type ri = 0; ri < op[ind].nspf_terms(); ++ri)
                {
                    opind = idind;
                    for (const auto &sp : op[ind].spf_indexing()[ri]){opind[sp[0]] = sp[1];}
                    put(o, rcoeff * op[ind].spf_coeff(ri));
                }
            }
            // the constant shift: the implicit identity of a node without one of its own, and the shift itself at the root
            opind = idind;
            if (m_includes_constant && !is_root && !node_has_identity(op)){put(op.nterms(), T(1));}
            if (m_includes_constant && is_root){put(0, this->m_coeff * m_operator.Eshift());}
            return true;
        }

        bool operator_core(size_type node_index, ttn_node_data<T, backend> &core) const override
        {
            const auto &cinf = m_operator.contraction_info()[node_index];
            const auto &op = cinf();
            const auto &a = m_ttn_ref[node_index].dataview(0);
            if (m_ttn_ref[node_index].is_leaf())
            {
                if (op.dense_width() != 0){return false;}
                const size_type d = a.dim(0);
                bool identity_added = false;
                const size_type w = op_width(op, identity_added);
                // each operator applied to the identity scaled by 1/sqrt(d), so that the identity has unit Hilbert-Schmidt norm
                linalg::matrix<T, linalg::blas_backend> Ih(d, d);
                Ih.fill_zeros();
                for (size_type i = 0; i < d; ++i){Ih(i, i) = T(1.0 / std::sqrt(static_cast<double>(d)));}
                linalg::matrix<T, backend> I(Ih);
                linalg::matrix<T, backend> L(d, d), temp(d, d);
                linalg::vector<T, backend> opscratch;
                linalg::matrix<T, backend> rows(w, d * d);
                rows.fill_zeros();
                for (size_type ind = 0; ind < w; ++ind)
                {
                    L.fill_zeros();
                    if (ind >= op.nterms() || op[ind].is_identity_spf()){L += I;}
                    else
                    {
                        for (size_type i = 0; i < op[ind].nspf_terms(); ++i)
                        {
                            auto &indices = op[ind].spf_indexing()[i][0];
                            CALL_AND_HANDLE(m_operator[indices[0]][indices[1]].apply(I, temp, opscratch), "Failed to apply a leaf operator to the identity.");
                            L += op[ind].spf_coeff(i) * temp;
                        }
                    }
                    linalg::dispatch<backend>([&](auto ops){ ops.copy(L.read(), d * d, rows.read_write() + ind * d * d); });
                }
                core.resize(w, std::vector<size_type>{d * d});
                CALL_AND_HANDLE(core.as_matrix() = linalg::trans(rows), "Failed to store a leaf operator core.");
                return true;
            }

            // a branch: the coefficient of each product of child operators in each sparse term, and the dense section in its corner
            const bool is_root = cinf.is_root();
            std::vector<size_type> size;
            result_size(node_index, size);
            const size_type N = a.nmodes();
            std::vector<size_type> dims(N), stride(N + 1, 1);
            size_type total = 1;
            for (size_type c = 0; c < N; ++c)
            {
                dims[c] = size[c] / a.dim(c);
                total *= dims[c];
            }
            const size_type w = size[N] / a.hrank();
            for (size_type c = N; c-- > 0;){stride[c] = stride[c + 1] * (c + 1 < N ? dims[c + 1] : w);}
            linalg::matrix<T, linalg::blas_backend> host(total, w);
            host.fill_zeros();
            std::vector<typename ttnExpressionTermBase<T, backend>::branch_block> blocks;
            branch_blocks(node_index, blocks);
            for (const auto &b : blocks)
            {
                size_type flat = 0;
                for (size_type c = 0; c < N; ++c){flat = flat * dims[c] + b.o[c];}
                host(flat, b.o[N]) += b.coeff;
            }

            core.resize(w, dims);
            CALL_AND_HANDLE((core.as_matrix() = linalg::matrix<T, backend>(host)), "Failed to store a branch operator core.");
            if (op.dense_width() != 0)
            {
                const auto &W = op.dense_tensor();
                std::vector<size_type> wdims(op.dense_child_dims());
                wdims.push_back(op.dense_width());
                CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ auto &&dest = core.as_matrix(); ops.scatter_accumulate_block(typename linalg::device_type<T, backend>::type(is_root ? this->m_coeff : T(1)), size_type(0), W.read(), W.shape(0), W.shape(1), dest.read_write(), wdims, stride); }),
                                "Failed to place the dense section in a branch operator core.");
            }
            return true;
        }

        std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const override{return std::make_unique<sop_ttn_contraction<ttn_type>>(*this);}

        size_type als_nterms(size_type node_index) const override{return m_operator.contraction_info()[node_index]().nterms();}

        typename base_type::als_op als_operator(size_type node_index) const override
        {
            const auto &c = m_operator.contraction_info()[node_index];
            return {c(), c.is_root() ? c() : c.parent()(), m_operator.mode_operators(), T(m_operator.Eshift())};
        }

    protected:
        // Whether a term of the operator node op is the identity.
        template <typename ntype>
        static bool node_has_identity(const ntype &op)
        {
            for (size_type ind = 0; ind < op.nterms(); ++ind){if (op.is_identity_spf_at(ind)){return true;}}
            return false;
        }

        // The width this node's operator core contributes.
        template <typename ntype>
        size_type op_width(const ntype &op, bool &identity_added) const
        {
            identity_added = false;
            size_type w = op.nterms();
            if (m_includes_constant)
            {
                identity_added = node_has_identity(op);
                w += identity_added ? 0 : 1;
            }
            return w;
        }

    protected:
        const op_type &m_operator;
        bool m_includes_constant;
        std::vector<bool> m_active;
        // the plans of the leaf statements, by node (a copy starts unplanned)
        plan_storage<T, backend, plan_kind::leaf> m_plans;
    };

    // The owner of the diagonal operator a ttn_hadamard_op contracts with, a base initialised before the sop_ttn_contraction that refers to it.
    template <typename T, typename backend>
    struct hadamard_operator_owner
    {
        std::shared_ptr<const sop_operator<T, backend>> m_diagonal;
    };

    // The elementwise product of two ttns on the same topology, C(s) = coeff u(s) v(s).
    template <typename ttn_type>
    class ttn_hadamard_op : private hadamard_operator_owner<typename ttn_traits<ttn_type>::value_type, typename ttn_traits<ttn_type>::backend_type>,
                            public sop_ttn_contraction<ttn_type>
    {
    public:
        using T = typename ttn_traits<ttn_type>::value_type;
        using backend = typename ttn_traits<ttn_type>::backend_type;
        using owner_type = hadamard_operator_owner<T, backend>;
        using base_type = sop_ttn_contraction<ttn_type>;
        using op_type = sop_operator<T, backend>;
        using size_type = typename base_type::size_type;
        static_assert(std::is_same<ttn_type, ttn<T, backend>>::value, "ttn_hadamard_op is only available for plain ttns.");

        ttn_hadamard_op(const ttn_type &u, const ttn_type &v, T coeff = T(1.0))
            : owner_type{diagonal_of(u, v)}, base_type(*owner_type::m_diagonal, operand_of(u, v), coeff)
        {
            ASSERT(u.mode_dimensions() == v.mode_dimensions(), "Cannot form the Hadamard product.  The two ttns do not have the same physical dimensions.");
        }

        std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const override{return std::make_unique<ttn_hadamard_op<ttn_type>>(*this);}

        // the operand the product is applied to, and the one made the diagonal operator
        static const ttn_type &operand_of(const ttn_type &u, const ttn_type &v){return operator_is_u(u, v) ? v : u;}

    protected:
        static bool operator_is_u(const ttn_type &u, const ttn_type &v){return u.maximum_bond_dimension() <= v.maximum_bond_dimension();}

        static std::shared_ptr<const op_type> diagonal_of(const ttn_type &u, const ttn_type &v)
        {
            ASSERT(has_same_structure(u, v), "Cannot form the Hadamard product.  The two ttns do not have the same topology.");
            ttn_to_sop_options<T> opt;
            opt.dense = true;
            const ttn_type &w = operator_is_u(u, v) ? u : v;
            std::shared_ptr<const op_type> op;
            CALL_AND_HANDLE((op = std::make_shared<const op_type>(ttn_to_sop<T, backend, backend>(w, opt))), "Failed to build the diagonal operator of a Hadamard product.");
            return op;
        }
    };

    template <typename ttn_type>
    class ttn_scal_op : public ttnExpressionTerm<ttn_type>
    {
    public:
        using base_type = ttnExpressionTerm<ttn_type>;
        using T = typename base_type::T;
        using backend = typename base_type::backend;
        using size_type = typename base_type::size_type;
        using ttn_ref = typename base_type::ttn_ref;

    protected:
        using base_type::m_ttn_ref;

    public:
        ttn_scal_op(const ttn_type &A, T coeff = T(1.0)) : base_type(A, coeff) {}

        void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> & /*HA*/, linalg::matrix<T, backend> &r, const matrix_element_buffer<T, backend> & /*buf*/) override
        {
            const auto &a = m_ttn_ref[node_index]().as_matrix();
            T c = m_ttn_ref[node_index].is_root() ? this->m_coeff : T(1.0);
            r = c * linalg::trans(a);
        }

        // the whole node tensor is one block at the start of every axis, scaled only at the root
        bool branch_blocks(size_type node_index, std::vector<typename ttnExpressionTermBase<T, backend>::branch_block> &blocks) const override
        {
            const auto &node = m_ttn_ref[node_index];
            blocks.assign(1, {std::vector<size_type>(node().nmodes() + 1, 0), node.is_root() ? this->m_coeff : T(1.0)});
            return true;
        }

        void result_size(size_type node_index, std::vector<size_type> &size) const override
        {
            const auto &a = m_ttn_ref[node_index]();
            size.resize(a.nmodes() + 1);
            for (size_t i = 0; i < a.nmodes(); ++i){size[i] = a.dim(i);}
            size[a.nmodes()] = a.hrank();
        }

        bool is_contraction() const override { return false; }

        std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const override{return std::make_unique<ttn_scal_op<ttn_type>>(*this);}

        void evaluate_scalar_operation(ttn<T, backend> &o) const override
        {
            o = m_ttn_ref;
            o *= this->m_coeff;
        }
        void evaluate_scalar_operation(multiset_ttn_slice<T, backend, false> &o) const override
        {
            ttn<T, backend> scaled = m_ttn_ref;
            scaled *= this->m_coeff;
            CALL_AND_HANDLE(o = scaled, "Failed to set TTN slice.  Slice is not compatible with expression shape.");
        }

        size_type als_nterms(size_type /*node_index*/) const override { return 0; }

    };

    namespace helper
    {
        // The output of a ttn or ms_ttn expression built with the first term's structure, the others checked against it
        template <typename ttn_type>
        struct prepare_output_structure
        {
            template <typename term_list>
            static inline void setup(ttn_type &o, const term_list &terms, bool preserve_caller_value = false)
            {
                if (preserve_caller_value)
                {
                    for (auto &&term : terms){ASSERT(term->valid_topology_and_dimensions(o), "Cannot fit the expression to the provided trial for eval_mode::als (als_guess is eval_mode::none, so the trial's own topology, set count and physical dimensions must already match every term).");}
                    return;
                }
                for (auto &&term : terms)
                {
                    if (&term == &terms.front()){term->setup_output_network_topology(o);}
                    else{ASSERT(term->valid_topology(o), "The terms do not all generate an output with the same topology.");}
                }
            }
        };

        template <typename T, typename backend>
        struct prepare_output_structure<multiset_ttn_slice<T, backend, false>>
        {
            template <typename term_list>
            static inline void setup(multiset_ttn_slice<T, backend, false> &o, const term_list &terms, bool /*preserve_caller_value*/ = false)
            {
                for (auto &&term : terms){ASSERT(term->valid_topology_and_dimensions(o), "The terms do not all have the same topology and physical dimensions as the input ttn slice.");}
            }
        };

        // r takes the residency policy of the first term that has one, unless keep_explicit is set and r has an explicit threshold of its own
        template <typename ttn_type, typename term_list>
        void copy_residency_policy(ttn_type &r, const term_list &terms, bool keep_explicit = false)
        {
            if (keep_explicit && r.explicit_gpu_threshold()){return;}
            std::optional<typename ttn_type::size_type> threshold;
            typename ttn_type::size_type return_threshold = 0;
            for (auto &&term : terms)
            {
                if (term->residency_policy(threshold, return_threshold))
                {
                    r.residency_policy(threshold, return_threshold);
                    return;
                }
            }
        }
    }

    // The neighbours of node id of a tree: its parent, then its children.
    template <typename state_type>
    std::vector<std::size_t> tree_neighbours(const state_type &A, std::size_t id)
    {
        std::vector<std::size_t> nb;
        if (!A[id].is_root()){nb.push_back(A[id].parent().id());}
        for (std::size_t c = 0; c < A[id].size(); ++c){nb.push_back(A[id][c].id());}
        return nb;
    }

    // The path a zipup contracts in a single pass, from one end to the other.
    template <typename Nb, typename Leaf>
    std::vector<std::size_t> zipup_chain(std::size_t n, const std::vector<bool> &region, Nb &&neighbours, Leaf &&leaf)
    {
        auto in = [&](std::size_t id){return region.empty() || region[id];};
        std::vector<bool> spine(n, false);
        std::size_t count = 0;
        for (std::size_t id = 0; id < n; ++id){if (in(id) && !leaf(id)){spine[id] = true; ++count;}}
        if (count == 0)
        {
            // a region of leaves alone is a single leaf
            for (std::size_t id = 0; id < n; ++id){if (in(id)){spine[id] = true; ++count;}}
            if (count != 1){return {};}
        }
        std::size_t end = n;
        for (std::size_t id = 0; id < n; ++id)
        {
            if (!spine[id]){continue;}
            std::size_t degree = 0;
            for (std::size_t nb : neighbours(id)){if (spine[nb]){++degree;}}
            if (degree > 2){return {};}
            if (degree <= 1 && end == n){end = id;}
        }
        if (end == n){return {};}
        std::vector<std::size_t> path(1, end);
        std::size_t prev = n;
        while (true)
        {
            std::size_t next = n;
            for (std::size_t nb : neighbours(path.back())){if (spine[nb] && nb != prev){next = nb;}}
            if (next == n){break;}
            prev = path.back();
            path.push_back(next);
        }
        if (path.size() != count){return {};}
        return path;
    }

    // A breadth-first traversal from `from` over the graph whose adjacency neighbours(id) lists.
    template <typename Nb, typename Visit>
    std::vector<std::size_t> bfs_from(std::size_t from, Nb &&neighbours, Visit &&visit)
    {
        std::vector<std::size_t> order(1, from);
        for (std::size_t i = 0; i < order.size(); ++i)
        {
            for (auto nb : neighbours(order[i])){if (visit(nb, order[i])){order.push_back(nb);}}
        }
        return order;
    }

    // The node a zipup over the flagged region starts from.
    template <typename state_type>
    std::size_t zipup_start(const state_type &A, const std::vector<bool> &region)
    {
        auto in = [&](std::size_t id){return region.empty() || region[id];};
        auto neighbours = [&](std::size_t id){return tree_neighbours(A, id);};
        const std::size_t from = A.has_orthogonality_centre() ? A.orthogonality_centre() : 0;
        // the nodes in order of their distance from the centre
        std::vector<std::size_t> dist(A.size(), A.size());
        dist[from] = 0;
        const auto order = bfs_from(from, neighbours, [&](std::size_t nb, std::size_t cur)
        {
            if (dist[nb] == A.size()){dist[nb] = dist[cur] + 1; return true;}
            return false;
        });
        const auto path = zipup_chain(A.size(), region, neighbours, [&](std::size_t id){return bool(A[id].is_leaf());});
        if (!path.empty()){return dist[path.front()] <= dist[path.back()] ? path.front() : path.back();}
        for (std::size_t id : order){if (in(id)){return id;}}
        return from;
    }

    // enum for evaluation modes
    enum class eval_mode
    {
        als,
        zipup,
        exact,
        cbc,
        none
    };

    // Every setting that controls how a ttnExpression evaluates.
    template <typename T>
    struct expression_options
    {
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = std::size_t;

        // what the zipup and cbc truncations aim for: the tolerance, the bond cap and whether tol is relative
        struct truncation_targets
        {
            real_type tol = real_type(0);
            size_type nbond = 0;
            bool relative = false;
        };
        // how the zipup and cbc compress
        struct compression_settings
        {
            // the zipup as a canonical tree zipup from the operands' centre, or as the plain leaf-to-root sweep
            bool tree_zipup = true;
            // whether the zipup weights its truncations by the operator's bond weights as well as the operand's
            bool operator_weights = true;
            // follow a zipup with a canonical truncation sweep of the result, as ITensor's zipup does
            bool truncation_sweep = true;
            // the cap the blind leaf-to-root passes apply, as a factor of nbond, 0 leaving them uncapped
            real_type inter_bond_factor = real_type(0);
        };
        struct als_settings
        {
            size_type nsweeps = 1;
            eval_mode guess = eval_mode::none;
        };

        eval_mode eval = eval_mode::exact;
        // combining N simultaneous terms via block-diagonal
        bool full_contraction = false;
        size_type nthreads = 1;
        // the criterion, narrowest bond and factorisation of the zipup and cbc truncations
        orthogonality::decomposition_settings<real_type> decomp;
        truncation_targets trunc;
        compression_settings compress;
        als_settings als;
    };

    // The lazy sum ttnExpression and msttnExpression share: the terms, their common size (size_of) and the evaluation settings.
    template <typename T, typename backend, typename term_base, typename derived, typename size_of>
    class lazy_expression
    {
    public:
        using term_type = std::unique_ptr<term_base>;
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        lazy_expression() : m_size(0)
        {
            // this expression's backend resolves the randomised max_fraction's default once, here
            m_opts.decomp.rsvd = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>::resolved(m_opts.decomp.rsvd);
        }
        lazy_expression(const lazy_expression &other) : m_size(other.m_size), m_opts(other.m_opts){for (auto &&term : other.m_terms){m_terms.push_back(term->clone());}}
        lazy_expression(lazy_expression &&other) = default;

        lazy_expression &operator=(const lazy_expression &other)
        {
            if (this != &other)
            {
                m_terms.clear();
                m_size = other.m_size;
                m_opts = other.m_opts;
                for (auto &&term : other.m_terms){m_terms.push_back(term->clone());}
            }
            return *this;
        }
        lazy_expression &operator=(lazy_expression &&other) = default;

        template <typename TermType>
        typename std::enable_if<std::is_base_of<term_base, TermType>::value, derived &>::type operator+=(const TermType &term)
        {
            if (m_size == 0){m_size = size_of::get(term);}
            else{ASSERT(size_of::get(term) == m_size, "Cannot add term to the expression.  The expression and term do not have the same size.");}
            m_terms.push_back(std::make_unique<TermType>(term));
            return self();
        }

        template <typename TermType>
        typename std::enable_if<std::is_base_of<term_base, TermType>::value, derived &>::type operator-=(const TermType &term)
        {
            *this += term;
            m_terms.back()->operator*=(T(-1.0));
            return self();
        }

        // merge another expression's terms into this one
        derived &operator+=(const derived &other)
        {
            const lazy_expression &o = other;
            if (m_size == 0){m_size = o.m_size;}
            else{ASSERT(o.m_size == 0 || o.m_size == m_size, "Cannot add an expression to an expression.  The two expressions do not have the same size.");}
            for (auto &&term : o.m_terms){m_terms.push_back(term->clone());}
            return self();
        }

        derived &operator-=(const derived &other)
        {
            const size_type n = static_cast<const lazy_expression &>(other).m_terms.size();
            *this += other;
            auto it = m_terms.end();
            for (size_type i = 0; i < n; ++i){(*--it)->operator*=(T(-1.0));}
            return self();
        }

        derived &operator*=(T coeff)
        {
            for (auto &&term : m_terms){term->operator*=(coeff);}
            return self();
        }

        derived &operator/=(T coeff)
        {
            for (auto &&term : m_terms){term->operator/=(coeff);}
            return self();
        }

        const eval_mode &mode() const { return m_opts.eval; }
        eval_mode &mode() { return m_opts.eval; }
        const size_type &nsweeps() const { return m_opts.als.nsweeps; }
        size_type &nsweeps() { return m_opts.als.nsweeps; }
        const eval_mode &als_guess() const { return m_opts.als.guess; }
        eval_mode &als_guess() { return m_opts.als.guess; }
        const real_type &tol() const { return m_opts.trunc.tol; }
        real_type &tol() { return m_opts.trunc.tol; }
        const size_type &nbond() const { return m_opts.trunc.nbond; }
        size_type &nbond() { return m_opts.trunc.nbond; }
        const bool &relative_truncation() const { return m_opts.trunc.relative; }
        bool &relative_truncation() { return m_opts.trunc.relative; }
        const bool &full_contraction() const { return m_opts.full_contraction; }
        bool &full_contraction() { return m_opts.full_contraction; }
        const size_type &nthreads() const { return m_opts.nthreads; }
        size_type &nthreads() { return m_opts.nthreads; }

        //! Every evaluation setting as one struct
        expression_options<T> &options() { return m_opts; }
        const expression_options<T> &options() const { return m_opts; }

    protected:
        derived &self() { return static_cast<derived &>(*this); }

        std::list<term_type> m_terms;
        size_type m_size;
        expression_options<T> m_opts;
    };

    namespace ttn_algebra_detail
    {
        // the size of a ttnExpression's term: its number of nodes
        struct node_count{template <typename term> static auto get(const term &t){return t.size();}};
    }

    template <typename T, typename backend>
    class ttnExpression : public lazy_expression<T, backend, ttnExpressionTermBase<T, backend>, ttnExpression<T, backend>, ttn_algebra_detail::node_count>
    {
    public:
        using base_type = lazy_expression<T, backend, ttnExpressionTermBase<T, backend>, ttnExpression<T, backend>, ttn_algebra_detail::node_count>;
        using term_type = typename base_type::term_type;
        using size_type = typename base_type::size_type;
        using real_type = typename base_type::real_type;

    protected:
        // Per-worker scratch for the passes of the zipup / CBC.
        struct worker_scratch
        {
            // The node scratch below serves every node of the tree in turn.
            worker_scratch()
            {
                capacity_policy p;
                p.allocate_full = false;
                for (ttn_node_data<T, backend> *n : {&z_merged, &z_fold_a, &z_par, &d_node, &o_a, &o_c}){n->set_policy(p);}
                buf.reallocate(0, 1);
            }

            linalg::matrix<T, backend> temp1;
            // the context, terms and operand scratch of every statement the worker runs, and the leaf scratch HA[0] and temp[0]
            matrix_element_buffer<T, backend> buf;

            // the decomposition engine used in the passes 
            orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value> decomp;

            // CBC pass-B node-local factors 
            linalg::matrix<T, backend> b_U;
            linalg::matrix<T, backend> b_tm;
            // CBC pass-B: the leave-one-out tensor matricised along the target child, and the projected factor
            linalg::matrix<T, backend> b_C;
            linalg::matrix<T, backend> b_X;

            // CBC pass-C node-local factors
            linalg::matrix<T, backend> c_Smat;
            linalg::matrix<T, backend> c_Q;
            linalg::matrix<T, backend> c_V;

            // zipup node-local tensors, kept between nodes and between evaluations
            ttn_node_data<T, backend> z_merged;
            ttn_node_data<T, backend> z_fold_a;
            linalg::matrix<T, backend> z_U;
            linalg::matrix<T, backend> z_V;
            // the zipup's node contracted with its carried factor from the parent side
            ttn_node_data<T, backend> z_par;
            // the fused branch contraction
            struct fused_scratch
            {
                using op_view = linalg::reinterpreted_tensor<T, 2, backend>;
                std::vector<linalg::matrix<T, backend>> x, g;
                linalg::matrix<T, backend> tmp, R, Y;
                std::vector<op_view> ops;
                linalg::indexed::shared_mode_chains<op_view> K;
                std::vector<size_type> input, chain_offset, chain_size;      // per distinct chain
                std::vector<T> c;                                            // per instance
                std::vector<size_type> source;
                std::vector<size_type> seg_offset, start, seg_term, key;     // per segment
                std::vector<std::vector<size_type>> ext;                     // per term
                std::vector<size_type> strides, structure;
                std::vector<const ttn_node_data<T, backend> *> nodes;        // the exact branch: per term
                // instance (start s, term t, coefficient a, source q) appended to the segments, a new one where the start changes
                void place(size_type s, size_type t, T a, size_type q)
                {
                    if (c.empty() || s != start.back()){seg_offset.push_back(c.size()); start.push_back(s); seg_term.push_back(t); key.push_back(key.size());}
                    c.push_back(a);
                    source.push_back(q);
                }
                void clear_segments(){c.clear(); source.clear(); seg_offset.clear(); start.clear(); seg_term.clear(); key.clear();}
            } f;
            // the zipup's node matricised along the bond it is truncated across, and that matrix with the bond weights applied
            linalg::matrix<T, backend> w_Y;
            linalg::matrix<T, backend> w_Yt;
            // a term's block of the bond, its weight transposed and their product, as the weights are applied block by block
            linalg::matrix<T, backend> w_B;
            linalg::matrix<T, backend> w_RT;
            linalg::matrix<T, backend> w_P;
            // the weighted operand node the distribution of the bond weights decomposes, and its factors
            ttn_node_data<T, backend> d_node;
            linalg::matrix<T, backend> d_Q;
            // the operator cores the operator's bond weights are built from, with factors applied along their bonds
            ttn_node_data<T, backend> o_a;
            ttn_node_data<T, backend> o_c;
            // the exact (qr) decompositions of the zipup, kept apart from decomp so that they never count as truncations
            orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value> qr_decomp;

            // the contraction of the operators' dense sections
            linalg::indexed::dense_workspace<T, backend> dense;

            // singular-value scratch
            typename orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>::dmat_type S;

            // Tag the worker's buffers as scratch so that we don't have host device transefrs
            void mark_buffers_scratch() const
            {
                temp1.set_scratch();
                b_U.set_scratch();
                b_tm.set_scratch();
                b_C.set_scratch();
                b_X.set_scratch();
                c_Smat.set_scratch();
                for (const auto *m : {&f.tmp, &f.R, &f.Y}){m->set_scratch();}
                for (const auto &m : f.x){m.set_scratch();}
                for (const auto &m : f.g){m.set_scratch();}
                c_Q.set_scratch();
                c_V.set_scratch();
                S.set_scratch();
                for (const auto *m : {&dense.x, &dense.y, &dense.work, &dense.first, &dense.core, &dense.block}){m->set_scratch();}
                for (const auto &s : dense.stacks){s.set_scratch();}
                w_Y.set_scratch();
                w_Yt.set_scratch();
                w_B.set_scratch();
                w_RT.set_scratch();
                w_P.set_scratch();
                d_Q.set_scratch();
            }
        };

        using base_type::m_terms;
        using base_type::m_size;
        using base_type::m_opts;

        // the expression's scratch buffers (a single worker is used today)
        worker_scratch m_ws;
        // the recorded programs of each node's exact branch statement and of the runs of its fused merge, owned by the single worker
        node_storage<linalg::indexed::plan<T, backend>> m_exact_plans;
        indexed_plan_storage<T, backend> m_fused_plans;

        // zipup-only working state: whether the R factor has been moved to the parent
        std::vector<linalg::matrix<T, backend>> m_carried;
        std::vector<char> m_has_carried;

        std::vector<linalg::matrix<T, backend>> m_downward;
        std::vector<linalg::matrix<T, backend>> m_cbc_remainder;

        // the cap those passes apply to this evaluation, set by set_pass_bond_cap
        size_type m_pass_nbond = 0;
        bool m_canonical_root = false;
        // set while a merge takes no truncated factor
        bool m_raw_sparse = false;
        struct raw_scope
        {
            bool &flag;
            raw_scope(bool &f, bool value) : flag(f){flag = value;}
            ~raw_scope(){flag = false;}
        };
        // the node the evaluation treats as the root of the subtree it acts on, the nodes outside that subtree left as they are
        size_type m_subroot = 0;
        // the node the zipup holds the orthogonality centre at as it starts, and the node the centre is at when it ends
        size_type m_tour_start = 0;
        size_type m_tour_end = 0;
        // whether the last zipup was a single pass along a chain, from m_tour_start to m_tour_end
        bool m_chain_zipup = false;
        // the zipup's bond weights: for each term and each node
        std::vector<std::vector<linalg::matrix<T, backend>>> m_weights;
        // the neighbour of each node the zipup visits on its path towards the centre (the centre itself for the centre)
        std::vector<size_type> m_toward;
        // whether m_downward holds a factor carried down into a node across its parent bond
        std::vector<char> m_has_down;
        // whether each term's operand is canonical about the zipup's centre
        std::vector<char> m_term_canonical;
        // the bond weights of each term's operator, as though it were canonicalised
        std::vector<std::vector<linalg::matrix<T, backend>>> m_op_in;
        std::vector<std::vector<linalg::matrix<T, backend>>> m_op_out;
        // the parent of each node and the node's index among its parent's children
        std::vector<size_type> m_parent;
        std::vector<size_type> m_slot;
        // whether the evaluation in progress writes into the operand of its single term, leaving the nodes it does not act on in place
        bool m_in_place = false;
        // the capacity of each node before an in-place evaluation, which the state's orthogonality engine was sized for
        std::vector<size_type> m_capacity_hrank;
        std::vector<size_type> m_capacity_dimen;
        std::vector<std::vector<size_type>> m_capacity_dims;

    public:
        using base_type::operator+=;
        using base_type::operator-=;

        ttnExpression() = default;
        ttnExpression(const ttnExpression &other) : base_type(other), m_subroot(other.m_subroot) {}
        ttnExpression(ttnExpression &&other) = default;

        ttnExpression &operator=(const ttnExpression &other)
        {
            if (this != &other)
            {
                base_type::operator=(other);
                m_subroot = other.m_subroot;
            }
            return *this;
        }
        ttnExpression &operator=(ttnExpression &&other) = default;

        ttnExpression &operator+=(const ttn<T, backend> &A){return *this += ttn_scal_op<ttn<T, backend>>(A);}
        ttnExpression &operator-=(const ttn<T, backend> &A){return *this -= ttn_scal_op<ttn<T, backend>>(A);}

        template <typename ttn_type>
        void evaluate(ttn_type &r)
        {
            // if the terms list is empty then we just clear the result tensor
            if (m_terms.size() == 0)
            {
                r.clear();
                CALL_AND_HANDLE(r.refresh_true_dims_and_unfreeze(), "Failed to refresh the true dimensions and unfreeze the nodes of the result ttn after evaluating a ttnExpression into it.");
                return;
            }
            CALL_AND_HANDLE(helper::prepare_output_structure<ttn_type>::setup(r, m_terms, m_opts.eval == eval_mode::als && m_opts.als.guess == eval_mode::none), "Failed to evaluate ttn expression.");
            // a single term that is not a contraction, evaluated in exact mode, is just a scalar operation, which is trivial
            auto &&front = m_terms.front();
            if (m_terms.size() == 1 && !front->is_contraction() && m_opts.eval == eval_mode::exact){CALL_AND_HANDLE(front->evaluate_scalar_operation(r), "Failed to evaluate ttnExpression into ttn object.");}
            else{evaluate_expression(r);}
            CALL_AND_HANDLE(r.refresh_true_dims_and_unfreeze(), "Failed to refresh the true dimensions and unfreeze the nodes of the result ttn after evaluating a ttnExpression into it.");
        }

        const orthogonality::truncation_mode &truncation_mode() const { return m_opts.decomp.trunc_mode; }
        orthogonality::truncation_mode &truncation_mode() { return m_opts.decomp.trunc_mode; }
        //! The narrowest bond this evaluation's truncations may leave
        const size_type &minimum_truncated_bond() const { return m_opts.decomp.min_bond; }
        size_type &minimum_truncated_bond() { return m_opts.decomp.min_bond; }
        const bool &truncation_sweep() const { return m_opts.compress.truncation_sweep; }
        bool &truncation_sweep() { return m_opts.compress.truncation_sweep; }
        //! Whether the last evaluation was a zipup that left its result canonical about a node
        bool recorded_centre(size_type &centre) const
        {
            centre = m_tour_end;
            return m_opts.eval == eval_mode::zipup && m_canonical_root;
        }
        //! The node treated as the root of the subtree the evaluation acts on
        const size_type &subtree_root() const { return m_subroot; }
        size_type &subtree_root() { return m_subroot; }
        //! Whether the zipup weights its truncations by the operator's bond weights
        const bool &operator_weights() const { return m_opts.compress.operator_weights; }
        bool &operator_weights() { return m_opts.compress.operator_weights; }
        //! Whether the zipup runs as a canonical tree zipup from the operands' centre, or as the plain leaf-to-root sweep
        const bool &tree_zipup() const { return m_opts.compress.tree_zipup; }
        bool &tree_zipup() { return m_opts.compress.tree_zipup; }
        //! The cap the blind leaf-to-root passes apply, as a factor of nbond, 0 leaving them uncapped
        const real_type &intermediate_bond_factor() const { return m_opts.compress.inter_bond_factor; }
        real_type &intermediate_bond_factor() { return m_opts.compress.inter_bond_factor; }
        const orthogonality::decomposition_mode &decomposition_mode() const { return m_opts.decomp.dmode; }
        orthogonality::decomposition_mode &decomposition_mode() { return m_opts.decomp.dmode; }
        const size_type &randomised_min_dimension() const { return m_opts.decomp.rsvd.min_dimension; }
        size_type &randomised_min_dimension() { return m_opts.decomp.rsvd.min_dimension; }
        const real_type &randomised_max_fraction() const { return m_opts.decomp.rsvd.max_fraction; }
        real_type &randomised_max_fraction() { return m_opts.decomp.rsvd.max_fraction; }
        const size_type &randomised_oversampling() const { return m_opts.decomp.rsvd.oversampling; }
        size_type &randomised_oversampling() { return m_opts.decomp.rsvd.oversampling; }
        const size_type &randomised_power_iterations() const { return m_opts.decomp.rsvd.power_iterations; }
        size_type &randomised_power_iterations() { return m_opts.decomp.rsvd.power_iterations; }
        //! The factor within which a randomised truncation at the bond cap must be of the best truncation there to be accepted
        const real_type &randomised_cap_factor() const { return m_opts.decomp.rsvd.cap_factor; }
        real_type &randomised_cap_factor() { return m_opts.decomp.rsvd.cap_factor; }

        // Remove every term
        void clear_terms()
        {
            m_terms.clear();
            m_size = 0;
        }

        bool is_time_dependent() const { return false; }

        size_type als_nterms() const { return static_cast<size_type>(m_terms.size()); }

        template <typename F>
        void als_for_each_term(F &&f) const{for (auto &&term : m_terms){f(*term);}}

    protected:
        using side_scope = linalg::side_scope<backend>;

        // the side a node's work runs on
        template <typename ttn_type>
        linalg::compute_side node_work_side(const ttn_type &r, size_type ni, size_type count) const
        {
            return r.side_for_count(count, r.stored_node_side(ni)).value_or(linalg::compute_side::device);
        }

        static size_type element_count(size_type hrank, const std::vector<size_type> &dims)
        {
            size_type n = hrank;
            for (auto d : dims){n *= d;}
            return n;
        }

        void apply_residency_policies() const{for (auto &&term : m_terms){term->apply_residency_policy();}}

        // An exact factorisation A = U V, via the given decomposition engine.
        template <typename Atype>
        size_type exact_factorise(orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value> &engine,
                                   const Atype &A, linalg::matrix<T, backend> &U, linalg::matrix<T, backend> &V,
                                   orthogonality::truncation_mode mode)
        {
            CALL_AND_RETHROW(return engine(A, U, V, m_ws.S, real_type(0), size_type(0), false, mode, false, true, orthogonality::decomposition_mode::qr_first, orthogonality::spectrum::norm_only));
        }

        // returns this leaf's merged hrank and fills resdimen with the physical dimension.
        size_type get_leaf_dimens(size_type ni, std::vector<size_type> &resdimen) const
        {
            size_type res_hrank = 0;
            std::vector<size_type> termSize;
            resdimen.clear();

            for (auto &&term : m_terms)
            {
                term->result_size(ni, termSize);
                if (resdimen.size() == 0)
                {
                    resdimen.resize(termSize.size() - 1);
                    resdimen[0] = termSize[0];
                    res_hrank = termSize[termSize.size() - 1];
                }
                else
                {
                    ASSERT(termSize[0] == resdimen[0], "Failed to evaluate ttn expression.  Terms have incompatible leaf physical dimensions.");
                    res_hrank += termSize[termSize.size() - 1];
                }
            }
            return res_hrank;
        }

        // returns this branch's merged hrank and fills resdimen / resshape
        size_type get_branch_dimens(size_type ni, bool is_root, std::vector<size_type> &resdimen, std::vector<size_type> &resshape) const
        {
            size_type res_hrank = 0;
            std::vector<size_type> termSize;
            resdimen.clear();

            for (auto &&term : m_terms)
            {
                term->result_size(ni, termSize);
                if (resdimen.size() == 0)
                {
                    resshape = termSize;
                    resdimen.assign(termSize.begin(), termSize.end() - 1);
                    res_hrank = termSize.back();
                }
                else
                {
                    for (size_type i = 0; i < resdimen.size(); ++i)
                    {
                        resshape[i] += termSize[i];
                        resdimen[i] += termSize[i];
                    }
                    if (!is_root)
                    {
                        resshape.back() += termSize.back();
                        res_hrank += termSize.back();
                    }
                }
            }
            return res_hrank;
        }

        template <typename res_type>
        void evaluate_expression_exact_leaf(size_type ni, res_type &res)
        {
            size_type skip = 0;
            std::vector<size_type> termSize;

            for (auto &&term : m_terms)
            {
                term->result_size(ni, termSize);
                size_type nelem = termSize[0] * termSize[1];

                auto &b = m_ws.buf;
                b.resize(1, nelem);

                // evaluate the expression into temp[0], then copy it into its place in temp1
                CALL_AND_HANDLE(term->evaluate_leaf_node(ni, b.HA[0], b.temp[0], b), "Failed to evaluate tensor network expression at leaf node.");
                linalg::dispatch<backend>([&](auto ops){ ops.copy(b.temp[0].read(), b.temp[0].size(), m_ws.temp1.read_write() + skip); });
                skip += nelem;
            }
            res = linalg::trans(m_ws.temp1);
        }

        template <typename ttn_type>
        void evaluate_exact_leaf(ttn_type &r, size_type ni)
        {
            side_scope _side(node_work_side(r, ni, merged_element_count(ni, true, false)));
            build_raw_merge_leaf(ni, r[ni].dataview(0));
            r.stamp_node(ni);
        }

        // f(term, offset) for each term, offset the start of the term's block on each axis of the merged tensor of branch node ni
        template <typename F>
        void for_each_term_block(size_type ni, bool is_root, F &&f)
        {
            std::vector<size_type> termSize;
            std::vector<size_type> offset;

            for (auto &&term : m_terms)
            {
                term->result_size(ni, termSize);
                if (offset.empty()){offset.assign(termSize.size(), 0);}

                f(*term, offset);

                size_type last = termSize.size() - 1;
                for (size_type d = 0; d < last; ++d){offset[d] += termSize[d];}
                if (!is_root){offset[last] += termSize[last];}
            }
        }

        // The blocks (start, extents of the term, strides) of the tensor *dest that the segments of a fused or exact branch statement write.
        template <typename X>
        struct blocks_of
        {
            X *dest;
            const typename worker_scratch::fused_scratch &f;
            linalg::indexed::strided_block<X> operator[](std::size_t g) const { return {dest, f.start[g], &f.ext[f.seg_term[g]], &f.strides}; }
        };
        // The structure s of a statement as the key of its plan.
        struct binding_of
        {
            const std::vector<size_type> &s;
            void binding(std::vector<std::size_t> &key) const { key.insert(key.end(), s.begin(), s.end()); }
            void structure(std::vector<std::size_t> &out) const { out.insert(out.end(), s.begin(), s.end()); }
        };

        // The merged tensor r (dims shape) of branch node ni: the sparse blocks of every term, r[block] += c A, as one strided block
        // statement whose plan is kept per node, then (dense) the dense sections.
        void evaluate_expression_exact_branch(linalg::reinterpreted_tensor<T, 2, backend> &r, const std::vector<size_type> &shape, size_type ni, bool is_root, bool dense = true)
        {
            using namespace linalg::indexed;
            struct placed { size_type start, term; T coeff; };
            auto &f = m_ws.f;
            const size_type N = shape.size() - 1;
            f.strides.assign(N + 1, 1);
            for (size_type c = N; c-- > 0;){f.strides[c] = f.strides[c + 1] * shape[c + 1];}
            f.nodes.clear();
            f.ext.resize(m_terms.size());
            std::vector<typename ttnExpressionTermBase<T, backend>::branch_block> blocks;
            std::vector<placed> inst;
            for_each_term_block(ni, is_root, [&](ttnExpressionTermBase<T, backend> &term, const std::vector<size_type> &offset)
            {
                const auto *a = term.operand_node(ni);
                ASSERT(a != nullptr && term.branch_blocks(ni, blocks), "Failed to evaluate a branch node.  A term does not list its blocks.");
                auto &e = f.ext[f.nodes.size()];
                e.assign(a->dims().begin(), a->dims().end());
                e.push_back(a->hrank());
                for (const auto &b : blocks)
                {
                    size_type start = 0;
                    for (size_type c = 0; c <= N; ++c){start += (offset[c] + b.o[c] * e[c]) * f.strides[c];}
                    inst.push_back({start, f.nodes.size(), b.coeff});
                }
                f.nodes.push_back(a);
            });
            std::stable_sort(inst.begin(), inst.end(), [](const placed &x, const placed &y){return x.start < y.start;});
            f.clear_segments();
            for (const placed &x : inst){f.place(x.start, x.term, x.coeff, x.term);}
            f.seg_offset.push_back(inst.size());
            r.fill_zeros();
            if (!inst.empty())
            {
                f.structure.assign(f.strides.begin(), f.strides.end());
                for (const auto *v : {&f.seg_offset, &f.start, &f.seg_term, &f.source}){f.structure.push_back(std::size_t(-1)); f.structure.insert(f.structure.end(), v->begin(), v->end());}
                for (size_type t = 0; t < f.nodes.size(); ++t){f.structure.push_back(std::size_t(-1)); f.structure.insert(f.structure.end(), f.ext[t].begin(), f.ext[t].end());}
                struct sources
                {
                    using value_type = linalg::matrix<T, backend>;
                    const typename worker_scratch::fused_scratch &f;
                    linalg::reinterpreted_tensor<const T, 2, backend> operator[](std::size_t i) const { const auto &m = f.nodes[f.source[i]]->as_matrix(); return {m.storage(), true, m.size(), std::size_t(1)}; }
                } S{f};
                const blocks_of<linalg::reinterpreted_tensor<T, 2, backend>> Y{&r, f};
                const index_set i{f.c.size()};
                const segments seg{i, f.seg_offset, f.key};
                const auto c = coefficients(i, f.c);
                m_exact_plans.resize(m_size);
                m_ws.buf.action_context.set_nthreads(1);
                CALL_AND_HANDLE(linalg::indexed::evaluate(m_ws.buf.action_context, m_exact_plans.at(ni, 0)->bind(binding_of{f.structure}), into(Y)[seg] += sum(i, c[i] * family(i, S)[i])), "Failed to place the sparse blocks of a branch node.");
            }
            if (!dense){return;}
            for_each_term_block(ni, is_root, [&](ttnExpressionTermBase<T, backend> &term, const std::vector<size_type> &offset)
            {
                CALL_AND_HANDLE(term.add_dense_branch(ni, offset, shape, {}, r, m_ws.dense), "Failed to contract the dense section of an operator into a node.");
            });
        }

        template <typename ttn_type>
        void evaluate_exact_branch(ttn_type &r, size_type ni)
        {
            std::vector<size_type> resdimen;
            std::vector<size_type> resshape;
            auto &rv = r[ni].dataview(0);
            bool is_root = r[ni].is_root();

            size_type res_hrank = get_branch_dimens(ni, is_root, resdimen, resshape);

            side_scope _side(node_work_side(r, ni, element_count(res_hrank, resdimen)));
            rv.resize(res_hrank, resdimen);

            evaluate_expression_exact_branch(rv.as_matrix(), resshape, ni, is_root);
            r.stamp_node(ni);
        }

        // a plain ttn result takes the residency policy of the terms
        template <typename ttn_type>
        void copy_residency_policy(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value){helper::copy_residency_policy(r, m_terms);}
            else{(void)r;}
        }

        template <typename ttn_type>
        void evaluate_expression_exact(ttn_type &r)
        {
            copy_residency_policy(r);
            apply_residency_policies();
            ensure_active_closure(r);

            for (size_t nii = 0; nii < m_size; ++nii)
            {
                size_type ni = static_cast<size_type>(nii);
                if (!node_active(ni)){copy_inactive_node(r, ni); continue;}
                if (r[ni].is_leaf()){evaluate_exact_leaf(r, ni);}
                else{evaluate_exact_branch(r, ni);}
            }
        }

        // The sparse part of branch node ni fused with the factors carried into it, written to out.
        bool fused_sparse_merge(size_type ni, bool is_root, const std::vector<const linalg::matrix<T, backend> *> &factors, ttn_node_data<T, backend> &out)
        {
            using namespace linalg::indexed;
            using branch_block = typename ttnExpressionTermBase<T, backend>::branch_block;
            using op_view = typename worker_scratch::fused_scratch::op_view;

            const size_type N = factors.size() - 1;
            const linalg::matrix<T, backend> *parent = factors[N];
            std::vector<size_type> fa;      // the axes with a factor, in the order they are contracted
            if (parent != nullptr){fa.push_back(N);}
            for (size_type c = 0; c < N; ++c){if (factors[c] != nullptr){fa.push_back(c);}}
            if (fa.empty()){return false;}

            // each term's blocks and the offsets of its axes in the merged tensor, as in for_each_term_block
            const size_type nterms = m_terms.size();
            std::vector<std::vector<branch_block>> blocks(nterms);
            std::vector<std::vector<size_type>> offsets(nterms), sizes(nterms);
            size_type ti = 0;
            for (auto &&term : m_terms){if (term->operand_node(ni) == nullptr || !term->branch_blocks(ni, blocks[ti++])){return false;}}
            ti = 0;
            for_each_term_block(ni, is_root, [&](ttnExpressionTermBase<T, backend> &term, const std::vector<size_type> &offset){offsets[ti] = offset; term.result_size(ni, sizes[ti++]);});

            // the result with its parent axis first, (Pout, r_0, ..., r_{N-1}), and the strides of its axes
            std::vector<size_type> r, shape, stride(N + 1, 1);
            const size_type P = get_branch_dimens(ni, is_root, r, shape);
            for (size_type c = 0; c < N; ++c){if (factors[c] != nullptr){r[c] = factors[c]->shape(0);}}
            for (size_type c = N; c-- > 0;){stride[c] = stride[c + 1] * r[c];}
            ASSERT(parent == nullptr || parent->shape(0) == P, "Failed to fuse the branch contraction.  The parent factor does not match the merged tensor's parent axis.");
            const size_type Pout = (parent != nullptr ? parent->shape(1) : P);

            auto &f = m_ws.f;
            f.x.resize(nterms);
            f.ext.resize(nterms);
            f.strides = stride;
            if (f.g.size() < nterms * fa.size()){f.g.resize(nterms * fa.size());}
            f.ops.clear();

            // per term: the operand with its rank axis first
            std::vector<size_type> op_first(nterms * fa.size() + 1, 0);
            std::vector<const ttn_node_data<T, backend> *> nodes;
            for (auto &&term : m_terms){nodes.push_back(term->operand_node(ni));}
            for (ti = 0; ti < nterms; ++ti)
            {
                const auto &a = *nodes[ti];
                const auto &off = offsets[ti];
                const size_type AN = a.hrank();
                f.x[ti].resize(AN, a.dimen());
                m_ws.mark_buffers_scratch();
                CALL_AND_HANDLE(f.x[ti] = linalg::trans(a.as_matrix()), "Failed to transpose the node tensor for the fused branch contraction.");
                auto &e = f.ext[ti];
                e.resize(N + 1);
                e[0] = (parent != nullptr ? Pout : AN);
                for (size_type c = 0; c < N; ++c){e[c + 1] = (factors[c] != nullptr ? r[c] : a.dim(c));}
                for (size_type j = 0; j < fa.size(); ++j)
                {
                    const size_type k = fa[j], Ak = (k == N ? AN : a.dim(k)), rk = (k == N ? Pout : r[k]), w = sizes[ti][k] / Ak;
                    const auto &F = *factors[k];
                    ASSERT(off[k] + w * Ak <= F.shape(k == N ? 0 : 1), "Failed to fuse the branch contraction.  A term's blocks lie outside a carried factor.");
                    auto &G = f.g[ti * fa.size() + j];
                    G.resize(w * rk, Ak);
                    m_ws.mark_buffers_scratch();
                    if (k == N)
                    {
                        // the rows [w, AN] of the parent factor, each block transposed: (w, Pout, AN)
                        CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(linalg::subview_from(F.storage(), off[N] * Pout), {w, AN, Pout}, {0, 2, 1}, G.storage()), "Failed to gather the blocks of the parent factor.");
                    }
                    else
                    {
                        // the columns [rk, (w Ak)] of a child's factor, as (w, rk, Ak)
                        f.tmp.resize(rk, w * Ak);
                        m_ws.mark_buffers_scratch();
                        linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(rk, w * Ak, F.read() + off[k], F.shape(1), f.tmp.write(), w * Ak); });
                        CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(f.tmp.storage(), {rk, w, Ak}, {1, 0, 2}, G.storage()), "Failed to gather the blocks of a child's factor.");
                    }
                    op_first[ti * fa.size() + j + 1] = op_first[ti * fa.size() + j] + w;
                }
            }
            f.ops.reserve(op_first.back());
            for (size_type t = 0; t < nterms; ++t)
            {
                const auto &a = *nodes[t];
                for (size_type j = 0; j < fa.size(); ++j)
                {
                    const size_type k = fa[j], Ak = (k == N ? a.hrank() : a.dim(k)), rk = (k == N ? Pout : r[k]);
                    auto &G = f.g[t * fa.size() + j];
                    for (size_type o = 0; o < op_first[t * fa.size() + j + 1] - op_first[t * fa.size() + j]; ++o){f.ops.push_back(op_view(linalg::subview(G.storage(), o * rk * Ak, rk * Ak), true, rk, Ak));}
                }
            }

            // the distinct chains of each term, in the order of their indices on the factor axes, and the chain of each block
            struct chain_of { size_type term; const branch_block *b; size_type shared, size; };
            struct placed { size_type start, term, chain; T coeff; };
            std::vector<chain_of> chains;
            std::vector<placed> inst;
            for (size_type t = 0; t < nterms; ++t)
            {
                auto &bl = blocks[t];
                const auto &off = offsets[t];
                const auto &a = *nodes[t];
                const auto &e = f.ext[t];
                std::stable_sort(bl.begin(), bl.end(), [&fa](const branch_block &x, const branch_block &y)
                {
                    for (size_type c : fa){if (x.o[c] != y.o[c]){return x.o[c] < y.o[c];}}
                    return false;
                });
                size_type esize = 1;
                for (size_type c = 0; c <= N; ++c){esize *= e[c];}
                const branch_block *prev = nullptr;
                for (const branch_block &b : bl)
                {
                    size_type shared = 0;
                    while (prev != nullptr && shared < fa.size() && prev->o[fa[shared]] == b.o[fa[shared]]){++shared;}
                    if (prev == nullptr || shared < fa.size()){chains.push_back({t, &b, shared, esize});}
                    size_type start = 0;
                    for (size_type c = 0; c <= N; ++c)
                    {
                        if (factors[c] == nullptr){start += (off[c] + b.o[c] * (c == N ? a.hrank() : a.dim(c))) * stride[c == N ? 0 : c + 1];}
                    }
                    inst.push_back({start, t, chains.size() - 1, b.coeff});
                    prev = &b;
                }
            }

            // the chains in runs whose results take no more than the merged result
            f.Y.resize(Pout, stride[0]);
            m_ws.mark_buffers_scratch();
            CALL_AND_HANDLE(f.Y.fill_zeros(), "Failed to clear the fused branch contraction.");
            std::vector<size_type> run_of(chains.size()), run_first{0};
            for (size_type q = 0, used = 0; q < chains.size(); ++q)
            {
                if (used != 0 && used + chains[q].size > f.Y.size()){run_first.push_back(q); used = 0;}
                used += chains[q].size;
                run_of[q] = run_first.size() - 1;
            }
            run_first.push_back(chains.size());
            std::stable_sort(inst.begin(), inst.end(), [&run_of](const placed &x, const placed &y){return run_of[x.chain] != run_of[y.chain] ? run_of[x.chain] < run_of[y.chain] : x.start < y.start;});
            m_fused_plans.resize(m_size);
            auto &plans = *m_fused_plans.at(ni, 0);
            if (plans.size() < run_first.size() - 1){plans.resize(run_first.size() - 1);}

            struct inputs
            {
                using value_type = linalg::matrix<T, backend>;
                const worker_scratch &w;
                linalg::reinterpreted_tensor<const T, 2, backend> operator[](std::size_t q) const { const auto &x = w.f.x[w.f.input[q]]; return x.reinterpret_shape(x.size(), 1); }
            } X{m_ws};
            struct results
            {
                worker_scratch &w;
                linalg::reinterpreted_tensor<T, 2, backend> operator[](std::size_t q) const { return {linalg::subview(w.f.R.storage(), w.f.chain_offset[q], w.f.chain_size[q]), true, w.f.chain_size[q], std::size_t(1)}; }
            } Rq{m_ws};
            struct sources
            {
                using value_type = linalg::matrix<T, backend>;
                const worker_scratch &w;
                linalg::reinterpreted_tensor<const T, 2, backend> operator[](std::size_t i) const
                {
                    const std::size_t q = w.f.source[i];
                    return {linalg::subview(w.f.R.storage(), w.f.chain_offset[q], w.f.chain_size[q]), true, w.f.chain_size[q], std::size_t(1)};
                }
            } S{m_ws};
            const blocks_of<linalg::matrix<T, backend>> Yg{&m_ws.f.Y, m_ws.f};
            m_ws.buf.action_context.set_nthreads(1);

            for (size_type run = 0, i0 = 0; run + 1 < run_first.size(); ++run)
            {
                const size_type q0 = run_first[run], q1 = run_first[run + 1];
                f.K.clear();
                f.input.clear(); f.chain_offset.clear(); f.chain_size.clear();
                size_type rsize = 0;
                for (size_type q = q0; q < q1; ++q)
                {
                    // one step per factor axis, axis k of extent Ak between pre and post becoming rk
                    const chain_of &ch = chains[q];
                    const auto &a = *nodes[ch.term];
                    const auto &e = f.ext[ch.term];
                    for (size_type j = 0; j < fa.size(); ++j)
                    {
                        const size_type k = fa[j], Ak = (k == N ? a.hrank() : a.dim(k)), rk = (k == N ? Pout : r[k]);
                        size_type pre = (k == N ? 1 : e[0]), post = (k == N ? a.dimen() : 1);
                        for (size_type c = 0; c < k && k != N; ++c){pre *= e[c + 1];}
                        for (size_type c = k + 1; c < N; ++c){post *= a.dim(c);}
                        f.K.add(f.ops[op_first[ch.term * fa.size() + j] + ch.b->o[k]], pre, Ak, rk, post);
                    }
                    if (q == q0){f.K.mode_chains<op_view>::close();}
                    else{f.K.close(ch.term == chains[q - 1].term ? ch.shared : 0);}
                    f.input.push_back(ch.term);
                    f.chain_offset.push_back(rsize);
                    f.chain_size.push_back(ch.size);
                    rsize += ch.size;
                }
                f.clear_segments();
                for (; i0 < inst.size() && inst[i0].chain < q1; ++i0)
                {
                    const placed &x = inst[i0];
                    f.place(x.start, x.term, x.coeff, x.chain - q0);
                    ASSERT(f.ext[x.term] == f.ext[f.seg_term.back()], "Failed to fuse the branch contraction.  Blocks of different shapes share a placement.");
                }
                f.seg_offset.push_back(f.c.size());
                f.R.resize(1, rsize);
                m_ws.mark_buffers_scratch();

                // the plan of the run, selected by everything its statements are made of but the data and coefficients
                f.structure.clear();
                f.K.structure(f.structure);
                f.structure.push_back(std::size_t(-1));
                for (const auto *v : {&f.chain_size, &f.seg_offset, &f.start, &f.seg_term, &f.source, &f.strides}){f.structure.insert(f.structure.end(), v->begin(), v->end()); f.structure.push_back(std::size_t(-1));}
                for (const auto &e : f.ext){f.structure.insert(f.structure.end(), e.begin(), e.end());}
                const index_set q{f.input.size()}, i{f.c.size()};
                const segments seg{i, f.seg_offset, f.key};
                const auto c = coefficients(i, f.c);
                CALL_AND_HANDLE(linalg::indexed::evaluate(m_ws.buf.action_context, plans[run].bind(binding_of{f.structure}), into(Rq)[q] = mode_chain(family(q, X)[q], f.K), into(Yg)[seg] += sum(i, c[i] * family(i, S)[i])),
                                "Failed to evaluate the fused branch contraction.");
            }

            out.resize(Pout, r);
            CALL_AND_HANDLE(out.as_matrix() = linalg::trans(f.Y), "Failed to store the fused branch contraction.");
            return true;
        }

        // Branch node ni contracted with the operator of every term and with the factors carried into it.
        const ttn_node_data<T, backend> &merge_branch(size_type ni, bool is_root, const std::vector<const linalg::matrix<T, backend> *> &factors, bool *have_raw = nullptr)
        {
            const size_type N = factors.size() - 1;
            const linalg::matrix<T, backend> *F = factors[N];
            bool dense = false, sparse = false, fused = false;
            for (auto &&term : m_terms)
            {
                dense = dense || term->has_dense_branch(ni);
                sparse = sparse || term->has_sparse_branch(ni);
            }
            const bool raw = m_raw_sparse && merged_element_count(ni, false, is_root) * sizeof(T) <= linalg::indexed::dense_core_block_bytes();
            if (sparse && !raw){CALL_AND_HANDLE(fused = fused_sparse_merge(ni, is_root, factors, m_ws.z_par), "Failed to evaluate the fused branch contraction.");}
            if (fused && !dense){return m_ws.z_par;}

            std::vector<size_type> dims, shape;
            const size_type hrank = get_branch_dimens(ni, is_root, dims, shape);
            const ttn_node_data<T, backend> *Y = nullptr;
            if (sparse && !fused)
            {
                if (have_raw == nullptr || !*have_raw)
                {
                    m_ws.z_merged.resize(hrank, dims);
                    CALL_AND_HANDLE(evaluate_expression_exact_branch(m_ws.z_merged.as_matrix(), shape, ni, is_root, false), "Failed to build the raw merged branch tensor.");
                    if (have_raw != nullptr){*have_raw = true;}
                }
                Y = &ttn_algebra_detail::apply_child_factors_into(m_ws.z_merged, factors, m_ws.z_fold_a, m_ws.buf.action_context);
                if (!dense && F == nullptr){return *Y;}
            }

            for (size_type c = 0; c < N; ++c){if (factors[c] != nullptr){dims[c] = factors[c]->shape(0);}}
            shape = dims;
            shape.push_back(F != nullptr ? F->shape(1) : hrank);
            if (!fused)
            {
                m_ws.z_par.resize(shape[N], dims);
                if (Y == nullptr){m_ws.z_par.as_matrix().fill_zeros();}
                else if (F != nullptr){CALL_AND_HANDLE(m_ws.z_par.as_matrix() = Y->as_matrix() * (*F), "Failed to contract the remainder carried from the parent into a node.");}
                else{CALL_AND_HANDLE(m_ws.z_par.as_matrix() = Y->as_matrix(), "Failed to copy the merged tensor of a node.");}
            }
            for_each_term_block(ni, is_root, [&](ttnExpressionTermBase<T, backend> &term, const std::vector<size_type> &offset)
            {
                CALL_AND_HANDLE(term.add_dense_branch(ni, offset, shape, factors, m_ws.z_par.as_matrix(), m_ws.dense), "Failed to contract the dense section of an operator into a node.");
            });
            m_ws.mark_buffers_scratch();
            return m_ws.z_par;
        }

        // Pairwise combination of terms in the expression, reducing the number of terms by a factor of 2 each time.
        template <typename ttn_type>
        void evaluate_expression_pairwise_reduce(ttn_type &r, eval_mode reduce_mode)
        {
            std::vector<term_type> current;
            for (auto &&term : m_terms){current.push_back(term->clone());}

            std::deque<ttn<T, backend>> temporaries;
            // a sub-expression with every setting of this one, evaluated in reduce_mode over every term at once
            auto configure = [&](ttnExpression<T, backend> &e)
            {
                e.m_size = m_size;
                e.m_opts = m_opts;
                e.m_opts.eval = reduce_mode;
                e.m_opts.full_contraction = true;
            };

            while (current.size() > 2)
            {
                size_type npairs = current.size() / 2;
                bool odd_leftover = (current.size() % 2) != 0;

                size_type base = temporaries.size();
                for (size_type i = 0; i < npairs; ++i){temporaries.emplace_back();}

                std::vector<ttnExpression<T, backend>> pair_exprs(npairs);
                for (size_type i = 0; i < npairs; ++i)
                {
                    configure(pair_exprs[i]);
                    pair_exprs[i].m_terms.push_back(std::move(current[2 * i]));
                    pair_exprs[i].m_terms.push_back(std::move(current[2 * i + 1]));
                }

                if (may_race<backend>(std::min(npairs, m_opts.nthreads)))
                {
                    // the placement crossovers are calibrated when first read, which must not happen in the concurrent bodies
                    linalg::placement_costs();
                    for (const auto &e : pair_exprs){for (const auto &term : e.m_terms){CALL_AND_RETHROW(term->prepare_shared_reads());}}
                }
                CALL_AND_HANDLE(
                    dispatch_work_items<backend>(npairs, m_opts.nthreads, 0, [&](size_type i, size_type){pair_exprs[i].evaluate(temporaries[base + i]);}),
                    "Failed to evaluate a pairwise sub-expression.");

                std::vector<term_type> next(npairs + (odd_leftover ? 1 : 0));
                for (size_type i = 0; i < npairs; ++i){next[i] = std::make_unique<ttn_scal_op<ttn<T, backend>>>(temporaries[base + i], T(1.0));}
                if (odd_leftover){next.back() = std::move(current.back());}
                current = std::move(next);
            }

            ttnExpression<T, backend> final_expr;
            configure(final_expr);
            for (auto &&term : current){final_expr.m_terms.push_back(std::move(term));}
            CALL_AND_HANDLE(final_expr.evaluate(r), "Failed to evaluate the fully pairwise-reduced expression.");
        }

        template <typename ttn_type>
        void evaluate_expression_zipup(ttn_type &r)
        {
            if (!m_opts.full_contraction && m_terms.size() > 2)
            {
                CALL_AND_HANDLE(evaluate_expression_pairwise_reduce(r, eval_mode::zipup), "Failed to evaluate ttn expression via pairwise term reduction.");
                return;
            }

            copy_residency_policy(r);
            apply_residency_policies();
            zipup_sweep(r, m_opts.compress.tree_zipup);
        }

        // The leaf-to-root zipup pass, the first pass of the cbc, storing each node's result only when store is set
        template <typename ttn_type>
        void zipup_sweep(ttn_type &r, bool use_tree_zipup, bool store = true)
        {
            ensure_active_closure(r);
            if (m_carried.size() != m_size){m_carried.resize(m_size);}
            m_has_carried.assign(m_size, 0);
            m_ws.decomp.set_settings(m_opts.decomp);

            if (use_tree_zipup)
            {
                CALL_AND_HANDLE(tree_zipup(r), "Failed to evaluate the zipup.");
                CALL_AND_HANDLE(narrow_wide_bonds(r), "Failed to narrow the bonds the zipup left wider than their nodes.");
                return;
            }
            // the plain sweep: every active node, leaves first
            m_has_down.assign(m_size, 0);
            m_canonical_root = true;
            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                if (!node_active(ni)){copy_inactive_node(r, ni); m_canonical_root = false; continue;}
                const bool is_top = r[ni].is_root() || ni == m_subroot;
                CALL_AND_HANDLE(zipup_step(r, ni, is_top ? ni : m_parent[ni], true, bond_weighting::none, true, store), "Failed to contract a node of the leaf-to-root zipup.");
            }
        }

        std::vector<bool> m_active_closure;

        template <typename ttn_type>
        void ensure_active_closure(const ttn_type &r)
        {
            m_active_closure.assign(m_size, true);
            m_parent.assign(m_size, 0);
            m_slot.assign(m_size, 0);
            for (size_type ni = 0; ni < m_size; ++ni)
            {
                if (r[ni].is_leaf()){continue;}
                for (size_type c = 0; c < r[ni].size(); ++c){m_parent[r[ni][c].id()] = ni; m_slot[r[ni][c].id()] = c;}
            }
            if (m_terms.size() != 1){return;}
            auto &&term = m_terms.front();
            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                bool needs = term->is_node_active(ni);
                if (!needs && !r[ni].is_leaf())
                {
                    size_type nmodes_ni = r[ni].size();
                    for (size_type c = 0; c < nmodes_ni && !needs; ++c){if (m_active_closure[r[ni][c].id()]){needs = true;}}
                }
                m_active_closure[ni] = needs;
            }
            if (m_subroot == 0){return;}
            // the nodes outside the subtree rooted at m_subroot are left as they are
            std::vector<bool> inside(m_size, false);
            std::vector<size_type> stack(1, m_subroot);
            while (!stack.empty())
            {
                size_type ni = stack.back();
                stack.pop_back();
                inside[ni] = true;
                if (!r[ni].is_leaf()){for (size_type c = 0; c < r[ni].size(); ++c){stack.push_back(r[ni][c].id());}}
            }
            for (size_type ni = 0; ni < m_size; ++ni){m_active_closure[ni] = m_active_closure[ni] && inside[ni];}
        }

        bool node_active(size_type ni) const { return m_active_closure[ni]; }

        template <typename ttn_type>
        void copy_inactive_node(ttn_type &r, size_type ni)
        {
            // an evaluation into the term's own operand leaves the node where it is
            if (m_in_place){return;}
            std::vector<size_type> sz;
            m_terms.front()->result_size(ni, sz);
            size_type hrank = sz.back();
            std::vector<size_type> dims(sz.begin(), sz.end() - 1);
            side_scope _side(node_work_side(r, ni, element_count(hrank, dims)));
            m_terms.front()->copy_node(ni, r);
            r.stamp_node(ni);
        }

        size_type merged_element_count(size_type ni, bool is_leaf, bool is_root) const
        {
            std::vector<size_type> resdimen;
            std::vector<size_type> resshape;
            size_type res_hrank = is_leaf ? get_leaf_dimens(ni, resdimen) : get_branch_dimens(ni, is_root, resdimen, resshape);
            return element_count(res_hrank, resdimen);
        }

        void build_raw_merge_leaf(size_type ni, ttn_node_data<T, backend> &merged)
        {
            std::vector<size_type> resdimen;
            size_type res_hrank = get_leaf_dimens(ni, resdimen);
            m_ws.temp1.resize(res_hrank, resdimen[0]);
            m_ws.mark_buffers_scratch();

            merged.resize(res_hrank, resdimen);
            CALL_AND_HANDLE(evaluate_expression_exact_leaf(ni, merged.as_matrix()), "Failed to build the raw merged leaf tensor.");
        }

        // CBC second pass for a single (non-leaf) node
        template <typename ttn_type>
        void cbc_pass_b_node(ttn_type &r, size_type ni)
        {
            bool is_root = r[ni].is_root();

            side_scope _side(node_work_side(r, ni, merged_element_count(ni, false, is_root)));

            // the raw merged tensor is built once, for the first leave-one-out tensor the fused contraction does not serve
            bool have_merged = false;

            size_type nmodes_ni = r[ni].size();
            for (size_type k = 0; k < nmodes_ni; ++k)
            {
                // An inactive child's whole subtree is untouched
                if (!node_active(r[ni][k].id())){continue;}

                // every child except k contributes its own factor from the first phase, and the parent its downward factor
                std::vector<const linalg::matrix<T, backend> *> factors(nmodes_ni + 1, nullptr);
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    if (c == k){continue;}
                    size_type child_id = r[ni][c].id();
                    if (m_has_carried[child_id]){factors[c] = &m_carried[child_id];}
                }
                if (!is_root && ni != m_subroot){factors[nmodes_ni] = &m_downward[ni];}
                const ttn_node_data<T, backend> *curp = nullptr;
                {
                    raw_scope _raw(m_raw_sparse, factors[nmodes_ni] == nullptr);
                    CALL_AND_HANDLE(curp = &merge_branch(ni, is_root, factors, &have_merged), "Failed to evaluate the leave-one-out contraction in CBC pass B.");
                }
                const ttn_node_data<T, backend> &cur = *curp;

                size_type child_id = r[ni][k].id();
                if (!m_has_carried[child_id])
                {
                    CALL_AND_HANDLE(
                        (orthogonality::root_to_leaf_decomposition_engine<T, backend>::evaluate(m_ws.decomp, cur, m_ws.b_U, m_downward[child_id], m_ws.S, m_ws.b_tm, k, m_opts.trunc.tol, m_opts.trunc.nbond, m_opts.trunc.relative, m_opts.decomp.trunc_mode, false, true, m_opts.decomp.dmode)),
                        "Failed to decompose the merged tensor toward a child node in CBC pass B.");
                }
                else
                {
                    // Axis k of cur is still the raw basis of child k's subtree.
                    std::vector<const linalg::matrix<T, backend> *> own(nmodes_ni, nullptr);
                    own[k] = &m_carried[child_id];
                    const ttn_node_data<T, backend> *curw = nullptr;
                    CALL_AND_HANDLE(curw = &ttn_algebra_detail::apply_child_factors_into(cur, own, m_ws.d_node, m_ws.buf.action_context), "Failed to fold the child's own factor into the merged tensor in CBC pass B.");
                    CALL_AND_HANDLE(
                        (orthogonality::root_to_leaf_decomposition_engine<T, backend>::evaluate(m_ws.decomp, *curw, m_ws.b_U, m_ws.b_X, m_ws.S, m_ws.b_tm, k, m_opts.trunc.tol, m_opts.trunc.nbond, m_opts.trunc.relative, m_opts.decomp.trunc_mode, false, true, m_opts.decomp.dmode)),
                        "Failed to decompose the whitened merged tensor toward a child node in CBC pass B.");

                    const size_type D = cur.dim(k);
                    const size_type d1 = (cur.hrank() * cur.dimen()) / D;
                    CALL_AND_HANDLE(matricise_along(cur, k, m_ws.b_C), "Failed to matricise the merged tensor in CBC pass B.");
                    m_ws.mark_buffers_scratch();
                    auto &Cmat = m_ws.b_C;
                    ASSERT(m_ws.b_tm.shape(0) == d1, "Failed to evaluate CBC pass B.  The kept vectors do not match the matricised tensor.");
                    m_ws.b_X.resize(m_ws.b_tm.shape(1), D);
                    m_ws.mark_buffers_scratch();
                    CALL_AND_HANDLE(m_ws.b_X = linalg::adjoint(m_ws.b_tm) * Cmat, "Failed to project the merged tensor onto the kept vectors in CBC pass B.");
                    m_downward[child_id].resize(D, m_ws.b_X.shape(0));
                    CALL_AND_HANDLE(m_downward[child_id] = linalg::trans(m_ws.b_X), "Failed to store the downward factor in CBC pass B.");
                }
                m_ws.mark_buffers_scratch();
            }
        }

        // CBC second pass
        template <typename ttn_type>
        void evaluate_expression_cbc_pass_b(ttn_type &r)
        {
            m_downward.clear();
            m_downward.resize(m_size);

            for (size_t ii = 0; ii < m_size; ++ii)
            {
                size_type ni = static_cast<size_type>(ii);
                if (r[ni].is_leaf())
                {
                    continue;
                }
                if (!node_active(ni)){continue;}
                cbc_pass_b_node(r, ni);
            }
        }

        // CBC pass three for a single node.  
        template <typename ttn_type>
        void cbc_pass_c_node(ttn_type &r, size_type ni)
        {
            bool is_root = r[ni].is_root();
            bool is_leaf = r[ni].is_leaf();
            auto &rv = r[ni].dataview(0);

            side_scope _side(node_work_side(r, ni, merged_element_count(ni, is_leaf, is_root)));

            const ttn_node_data<T, backend> *Wp = &m_ws.z_merged;
            if (is_leaf){CALL_AND_HANDLE(build_raw_merge_leaf(ni, m_ws.z_merged), "Failed to build the raw merged tensor for CBC pass C.");}
            else
            {
                // every child's remainder from this pass is contracted in, the parent axis staying raw
                size_type nmodes_ni = r[ni].size();
                std::vector<const linalg::matrix<T, backend> *> factors(nmodes_ni + 1, nullptr);
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    size_type child_id = r[ni][c].id();
                    if (m_cbc_remainder[child_id].size() > 0){factors[c] = &m_cbc_remainder[child_id];}
                }
                CALL_AND_HANDLE(Wp = &merge_branch(ni, is_root, factors), "Failed to evaluate the branch contraction in CBC pass C.");
            }
            const ttn_node_data<T, backend> &W = *Wp;
            std::vector<size_type> resdimen(W.dims());

            if (is_root || ni == m_subroot)
            {
                rv.resize(W.hrank(), resdimen);
                CALL_AND_HANDLE(rv.as_matrix() = W.as_matrix(), "Failed to store the root tensor in CBC pass C.");
                r.stamp_node(ni);
                return;
            }

            const auto &Lp = m_downward[ni];
            ASSERT(Lp.shape(0) == W.hrank(), "Failed to evaluate CBC pass C.  The downward factor's row count does not match the merged tensor's parent axis size.");
            m_ws.c_Smat.resize(W.dimen(), Lp.shape(1));
            CALL_AND_HANDLE(m_ws.c_Smat = W.as_matrix() * Lp, "Failed to contract the downward factor into the merged tensor in CBC pass C.");

            const size_type minmn = (m_ws.c_Smat.shape(0) < m_ws.c_Smat.shape(1) ? m_ws.c_Smat.shape(0) : m_ws.c_Smat.shape(1));
            m_ws.c_Q.resize(m_ws.c_Smat.shape(0), minmn);
            m_ws.c_V.resize(minmn, m_ws.c_Smat.shape(1));
            m_ws.mark_buffers_scratch();
            size_type chi;

            CALL_AND_HANDLE(chi = exact_factorise(m_ws.decomp, m_ws.c_Smat, m_ws.c_Q, m_ws.c_V, orthogonality::truncation_mode::singular_values_truncation), "Failed to isometrise the node tensor in CBC pass C.");
            m_ws.mark_buffers_scratch();

            rv.resize(chi, resdimen);
            CALL_AND_HANDLE(rv.as_matrix() = m_ws.c_Q, "Failed to store the isometric node tensor in CBC pass C.");

            m_cbc_remainder[ni].resize(chi, W.hrank());
            CALL_AND_HANDLE(m_cbc_remainder[ni] = linalg::adjoint(m_ws.c_Q) * W.as_matrix(), "Failed to evaluate the projected subsystem tensor in CBC pass C.");
            r.stamp_node(ni);
        }

        // CBC Pass 3 leaves to root
        template <typename ttn_type>
        void evaluate_expression_cbc_pass_c(ttn_type &r)
        {
            m_cbc_remainder.clear();
            m_cbc_remainder.resize(m_size);

            m_canonical_root = true;
            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                if (!node_active(ni)){copy_inactive_node(r, ni); m_canonical_root = false; continue;}
                cbc_pass_c_node(r, ni);
            }
        }

        // Cholesky-Based Compression (Milbradt, Sun, Mendl, Gray & Chan, arXiv:2601.19650, Sec. III.B)
        template <typename ttn_type>
        void evaluate_expression_cbc(ttn_type &r)
        {
            if (!m_opts.full_contraction && m_terms.size() > 2)
            {
                CALL_AND_HANDLE(evaluate_expression_pairwise_reduce(r, eval_mode::cbc), "Failed to evaluate ttn expression via pairwise term reduction.");
                return;
            }

            copy_residency_policy(r);
            apply_residency_policies();

            // pass C writes every node pass A acts on, so pass A keeps only its carried factors
            {
                raw_scope _raw(m_raw_sparse, true);
                CALL_AND_HANDLE(zipup_sweep(r, false, false), "Failed to evaluate CBC pass A.");
            }
            CALL_AND_HANDLE(evaluate_expression_cbc_pass_b(r), "Failed to evaluate CBC pass B.");
            CALL_AND_HANDLE(evaluate_expression_cbc_pass_c(r), "Failed to evaluate CBC pass C.");
        }

        // ALS does not work for multiset ttn slices
        template <typename ttn_type>
        void evaluate_expression_als(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                if (m_opts.als.guess == eval_mode::zipup || m_opts.als.guess == eval_mode::cbc)
                {
                    m_canonical_root = false;
                    if (m_opts.als.guess == eval_mode::zipup)
                    {
                        // the same code the zipup evaluation mode itself uses
                        evaluate_expression_zipup(r);
                        settle_in_place(r);
                        declare_canonical_root(r);
                        apply_truncation_sweep(r, true);
                    }
                    else
                    {
                        evaluate_expression_cbc(r);
                        settle_in_place(r);
                        declare_canonical_root(r);
                        apply_truncation_sweep(r);
                    }
                }
                copy_residency_policy(r);

                als<T, backend> sweep(r, *this);
                for (size_type i = 0; i < m_opts.als.nsweeps; ++i){CALL_AND_HANDLE(sweep(r, *this), "Failed to perform ALS sweep.");}
            }
            else
            {
                RAISE_EXCEPTION("ALS evaluation mode is only supported when evaluating into a plain ttn object (not a multiset ttn slice).");
            }
        }

        template <typename ttn_type>
        void evaluate_expression(ttn_type &r)
        {
            if (m_subroot >= m_size || (m_subroot != 0 && m_terms.size() != 1)){RAISE_EXCEPTION("Failed to evaluate ttn expression.  A subtree root needs a single term and a node of the tree.");}
            m_in_place = evaluates_in_place(r);
            if (m_in_place && m_opts.eval != eval_mode::zipup && m_opts.eval != eval_mode::cbc){RAISE_EXCEPTION("Failed to evaluate ttn expression.  Only the zipup and cbc can evaluate into the ttn they act on.");}
            m_capacity_hrank.clear();
            m_capacity_dimen.clear();
            m_capacity_dims.clear();
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                if (m_in_place)
                {
                    // Mutable node access would discard the operand's centre before the tour selects its start.
                    const auto &input = r;
                    for (size_type ni = 0; ni < m_size; ++ni)
                    {
                        const auto &a = input[ni].dataview(0);
                        m_capacity_hrank.push_back(a.max_hrank());
                        m_capacity_dimen.push_back(a.max_dimen());
                        m_capacity_dims.push_back(a.max_dims());
                    }
                }
            }
            CALL_AND_RETHROW(evaluate_expression_mode(r));
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                if (m_in_place && !m_canonical_root){r.reset_orthogonality_centre();}
            }
            m_in_place = false;
        }

        // Whether the result is the operand of the expression's single term, which the zipup and cbc update in place.
        template <typename ttn_type>
        bool evaluates_in_place(const ttn_type &r) const
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value){return m_terms.size() == 1 && m_terms.front()->acts_on(r);}
            else{(void)r; return false;}
        }

        // The state's orthogonality engine is sized for the capacity of its nodes.
        template <typename ttn_type>
        void settle_in_place(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                if (!m_in_place){return;}
                bool grown = false;
                const auto &output = r;
                for (size_type ni = 0; ni < m_size && !grown; ++ni)
                {
                    const auto &a = output[ni].dataview(0);
                    grown = a.max_hrank() > m_capacity_hrank[ni] || a.max_dimen() > m_capacity_dimen[ni] || a.max_dims() != m_capacity_dims[ni];
                }
                if (grown){r.reset_orthogonality();}
            }
            else{(void)r;}
        }

        template <typename ttn_type>
        void evaluate_expression_mode(ttn_type &r)
        {
            m_tour_start = m_subroot;
            m_tour_end = m_subroot;
            m_chain_zipup = false;
                        set_pass_bond_cap<ttn_type>();
            switch (m_opts.eval)
            {
            case eval_mode::exact:
                evaluate_expression_exact(r);
                break;
            case eval_mode::zipup:
                m_canonical_root = false;
                evaluate_expression_zipup(r);
                settle_in_place(r);
                declare_canonical_root(r);
                apply_truncation_sweep(r, true);
                break;
            case eval_mode::als:
                evaluate_expression_als(r);
                break;
            case eval_mode::cbc:
                m_canonical_root = false;
                evaluate_expression_cbc(r);
                settle_in_place(r);
                declare_canonical_root(r);
                apply_truncation_sweep(r);
                break;
            default:
                RAISE_EXCEPTION("Invalid evaluation type for ttnExpression.");
            }
        }

        template <typename ttn_type>
        void apply_truncation_sweep(ttn_type &r, bool honour_sweep_option = false)
        {
            if constexpr (ttn_algebra_detail::can_declare_centre<ttn_type>::value)
            {
                // a bond wider than nbond can only have been left by a blind pass, so it is cut here instead
                bool enforce = (m_opts.trunc.nbond != 0 && r.maximum_bond_dimension() > m_opts.trunc.nbond);
                bool sweep = honour_sweep_option && m_opts.compress.truncation_sweep && (m_opts.trunc.tol > 0 || m_opts.trunc.nbond > 0);
                if (!enforce && !sweep){return;}
                // the evaluation has resized the result, so the engine's buffers are rebuilt against it
                if (enforce){r.reset_orthogonality();}
                auto &engine = r.orthogonality_engine();

                // RAII guard: restores the engine's settings and the host svd flag
                struct engine_settings_guard
                {
                    std::remove_reference_t<decltype(engine)> &eng;
                    orthogonality::decomposition_settings<real_type> prev;
                    bool prev_host_svd;
                    ~engine_settings_guard()
                    {
                        linalg::host_svd_costs().enabled = prev_host_svd;
                        eng.set_settings(prev);
                    }
                } guard{engine, engine.settings(), linalg::host_svd_costs().enabled};

                // the sweep follows the expression's truncation criterion and decomposition mode, keeping the engine's randomised
                // settings, and only cuts, against the true singular values alone
                orthogonality::decomposition_settings<real_type> sweep_settings = m_opts.decomp;
                sweep_settings.rsvd = guard.prev.rsvd;
                sweep_settings.min_bond = 1;
                engine.set_settings(sweep_settings);
                if (m_opts.decomp.dmode == orthogonality::decomposition_mode::gram){linalg::host_svd_costs().enabled = true;}
                // a chain zipup leaves the centre at the far end of its chain
                bool one_pass = false;
                if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
                {
                    one_pass = sweep && !enforce && m_chain_zipup && m_tour_end != m_tour_start && r.has_orthogonality_centre() && r.orthogonality_centre() == m_tour_end;
                }
                if (one_pass)
                {
                    CALL_AND_HANDLE(r.set_orthogonality_centre(m_tour_start, m_opts.trunc.tol, m_opts.trunc.nbond), "Failed to truncate the zipup's chain on the way back to its start.");
                    m_tour_end = m_tour_start;
                }
                else
                {
                    const bool had_centre = r.has_orthogonality_centre();
                    const size_type centre = had_centre ? r.orthogonality_centre() : size_type(0);
                    CALL_AND_HANDLE(r.truncate(m_opts.trunc.tol, m_opts.trunc.nbond, enforce), "Failed to apply the truncation sweep after the zipup.");
                    // truncate leaves the centre at the root; the evaluation leaves it where it put it
                    if (had_centre && r.has_orthogonality_centre() && r.orthogonality_centre() != centre)
                    {
                        CALL_AND_HANDLE(r.set_orthogonality_centre(centre), "Failed to return the orthogonality centre after the truncation sweep.");
                    }
                }
            }
        }

        // The zipup.  The terms keep the orthogonality centre C their operands share.
        template <typename ttn_type>
        void tree_zipup(ttn_type &r)
        {
            size_type C = m_subroot;
            bool shared = true;
            size_type centre = 0;
            for (auto &&term : m_terms)
            {
                size_type c = 0;
                shared = shared && term->operand_centre(c) && (&term == &m_terms.front() || c == centre);
                centre = c;
            }
            if (shared && centre < m_size && node_active(centre)){C = centre;}
            m_tour_start = C;
            m_tour_end = C;
            m_chain_zipup = false;

            // the result has its centre where the zipup leaves it unless a node it does not touch is left as it was in an operand that is not canonical about C
            bool all_active = true;
            for (size_type ni = 0; ni < m_size; ++ni){all_active = all_active && node_active(ni);}
            // read before any node of an in-place result is touched, as a mutable access discards the result's centre
            m_term_canonical.clear();
            for (auto &&term : m_terms){m_term_canonical.push_back(term->acts_on_ttn_canonical_at(C) ? 1 : 0);}
            m_canonical_root = all_active || (m_terms.size() == 1 && m_term_canonical.front());
            const ttn_type &cr = r;

            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                if (!node_active(ni)){copy_inactive_node(r, ni);}
            }
            if (!node_active(C)){return;}

            auto neighbours = [&](std::size_t id){return tree_neighbours(cr, id);};

            // the nodes the zipup visits in order of their distance from C, and the neighbour of each on its path towards C
            m_toward.assign(m_size, m_size);
            m_toward[C] = C;
            const auto order = bfs_from(static_cast<std::size_t>(C), neighbours, [&](std::size_t nb, std::size_t cur)
            {
                if (node_active(static_cast<size_type>(nb)) && m_toward[nb] == m_size){m_toward[nb] = static_cast<size_type>(cur); return true;}
                return false;
            });

            if (m_carried.size() != m_size){m_carried.resize(m_size);}
            if (m_downward.size() != m_size){m_downward.resize(m_size);}
            m_has_carried.assign(m_size, 0);
            m_has_down.assign(m_size, 0);

            std::vector<bool> region(m_size);
            for (size_type ni = 0; ni < m_size; ++ni){region[ni] = node_active(ni);}
            auto leaf = [&](std::size_t id){return bool(cr[id].is_leaf());};
            // a multiset result records one centre for all of its rows
            std::vector<std::size_t> path;
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value){path = zipup_chain(m_size, region, neighbours, leaf);}
            if (!path.empty() && (path.front() == C || path.back() == C))
            {
                if (path.front() != C){std::reverse(path.begin(), path.end());}
                CALL_AND_HANDLE(build_operator_weights(cr, order, false), "Failed to build the operator's bond weights for the zipup.");
                std::vector<char> on_path(m_size, 0);
                for (std::size_t p : path){on_path[p] = 1;}
                for (size_type i = 0; i < path.size(); ++i)
                {
                    const size_type ni = path[i];
                    // the leaves hanging off the chain factorise onto their bonds exactly
                    if (!cr[ni].is_leaf())
                    {
                        for (size_type c = 0; c < cr[ni].size(); ++c)
                        {
                            const size_type id = cr[ni][c].id();
                            if (node_active(id) && !on_path[id]){CALL_AND_HANDLE(zipup_step(r, id, ni, false, bond_weighting::none), "Failed to contract a leaf hanging off the zipup's chain.");}
                        }
                    }
                    const size_type next = (i + 1 < path.size()) ? size_type(path[i + 1]) : ni;
                    CALL_AND_HANDLE(zipup_step(r, ni, next, true, bond_weighting::beyond), "Failed to contract a node of the zipup's chain.");
                }
                m_tour_end = path.back();
                m_chain_zipup = true;
                return;
            }

            CALL_AND_HANDLE(distribute_bond_weights(cr, order), "Failed to distribute the bond weights of the zipup.");
            CALL_AND_HANDLE(build_operator_weights(cr, order, true), "Failed to build the operator's bond weights for the zipup.");
            for (size_type i = order.size(); i-- > 1;)
            {
                CALL_AND_HANDLE(zipup_step(r, order[i], m_toward[order[i]], true, bond_weighting::centre_side), "Failed to contract a node of the zipup.");
            }
            CALL_AND_HANDLE(zipup_step(r, C, C, false, bond_weighting::none), "Failed to contract the centre of the zipup.");
        }

        // A decomposition is economy sized, its bond no wider than the side of the node it was taken on.
        template <typename ttn_type>
        void narrow_wide_bonds(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                for (size_type E = m_size; E-- > 1;)
                {
                    const auto &e = static_cast<const ttn_type &>(r)[E].dataview(0);
                    if (e.hrank() <= e.dimen()){continue;}
                    CALL_AND_HANDLE(narrow_parent_bond(r, E), "Failed to narrow the parent bond of a node.");
                }
            }
            else{(void)r;}
        }

        template <typename ttn_type>
        void narrow_parent_bond(ttn_type &r, size_type E)
        {
            const auto &e = static_cast<const ttn_type &>(r)[E].dataview(0);
            const size_type rows = e.dimen();
            const size_type cols = e.hrank();
            const size_type P = m_parent[E];
            side_scope _side(node_work_side(r, E, rows * cols));
            // E^T = U R, so E = R^T U^T with Q = U^T
            m_ws.w_Y.resize(cols, rows);
            m_ws.z_U.resize(cols, rows);
            m_ws.z_V.resize(rows, rows);
            m_ws.mark_buffers_scratch();
            CALL_AND_HANDLE(m_ws.w_Y = linalg::trans(e.as_matrix()), "Failed to transpose a node.");
            CALL_AND_HANDLE(exact_factorise(m_ws.qr_decomp, m_ws.w_Y, m_ws.z_U, m_ws.z_V, m_opts.decomp.trunc_mode), "Failed to factorise the parent bond of a node.");
            const size_type k = m_ws.z_U.shape(1);
            const std::vector<size_type> edims = e.dims();
            m_ws.w_RT.resize(k, cols);
            m_ws.mark_buffers_scratch();
            m_ws.w_RT = linalg::trans(m_ws.z_U);

            // the parent, with Q contracted into the slot of E
            {
                const auto &p = static_cast<const ttn_type &>(r)[P].dataview(0);
                std::vector<const linalg::matrix<T, backend> *> factors(p.nmodes(), nullptr);
                factors[m_slot[E]] = &m_ws.w_RT;
                const ttn_node_data<T, backend> &pn = ttn_algebra_detail::apply_child_factors_into(p, factors, m_ws.d_node, m_ws.buf.action_context);
                const std::vector<size_type> pdims = pn.dims();
                const size_type phrank = pn.hrank();
                auto &pv = r[P].dataview(0);
                pv.resize(phrank, pdims);
                CALL_AND_HANDLE(pv.as_matrix() = pn.as_matrix(), "Failed to store the parent of a narrowed node.");
                r.stamp_node(P);
            }
            auto &ev = r[E].dataview(0);
            ev.resize(k, edims);
            CALL_AND_HANDLE(ev.as_matrix() = linalg::trans(m_ws.z_V), "Failed to store a narrowed node.");
            r.stamp_node(E);
        }

        // The index of the axis of node ni that points to its neighbour nb.
        template <typename ttn_type>
        size_type axis_towards(const ttn_type &r, size_type ni, size_type nb) const
        {
            if (!r[ni].is_root() && m_parent[ni] == nb){return r[ni].is_leaf() ? size_type(1) : size_type(r[ni].size());}
            return m_slot[nb];
        }

        // The matricisation of Y along axis (the rank axis when axis is Y.nmodes()), that axis indexing the columns.
        static void matricise_along(const ttn_node_data<T, backend> &Y, size_type axis, linalg::matrix<T, backend> &out)
        {
            const size_type total = Y.hrank() * Y.dimen();
            if (axis == Y.nmodes())
            {
                out.resize(Y.dimen(), Y.hrank());
                out = Y.as_matrix();
                return;
            }
            size_type id1 = 1;
            for (size_type i = 0; i <= axis; ++i){id1 *= Y.dim(i);}
            const size_type id2 = total / id1;
            out.resize(id2, id1);
            {
                auto src = Y.as_matrix().reinterpret_shape(id1, id2);
                auto dst = out.reinterpret_shape(id2, id1);
                dst = linalg::trans(src);
            }
            out.resize(total / Y.dim(axis), Y.dim(axis));
        }

        // Store U, a matricisation along axis as matricise_along gives it, into rv as a node with dimensions dims.
        static void store_matricised(linalg::matrix<T, backend> &U, std::vector<size_type> dims, size_type hrank, size_type axis, ttn_node_data<T, backend> &rv)
        {
            const size_type k = U.shape(1);
            if (axis == dims.size())
            {
                rv.resize(k, dims);
                rv.as_matrix() = U;
                return;
            }
            dims[axis] = k;
            size_type id1 = 1;
            for (size_type i = 0; i <= axis; ++i){id1 *= dims[i];}
            size_type total = hrank;
            for (auto d : dims){total *= d;}
            const size_type id2 = total / id1;
            rv.resize(hrank, dims);
            auto src = U.reinterpret_shape(id2, id1);
            auto dst = rv.as_matrix().reinterpret_shape(id1, id2);
            dst = linalg::trans(src);
        }

        // The neighbours of x further from the zipup's centre than x itself.
        template <typename ttn_type>
        std::vector<size_type> away_from_centre(const ttn_type &r, size_type x) const
        {
            std::vector<size_type> away;
            if (!r[x].is_root() && node_active(m_parent[x]) && m_toward[m_parent[x]] == x){away.push_back(m_parent[x]);}
            if (!r[x].is_leaf())
            {
                for (size_type c = 0; c < r[x].size(); ++c)
                {
                    const size_type id = r[x][c].id();
                    if (node_active(id) && m_toward[id] == x){away.push_back(id);}
                }
            }
            return away;
        }

        // The weights of each term's operand distributed away from the centre order[0].
        template <typename ttn_type>
        void distribute_bond_weights(const ttn_type &r, const std::vector<size_type> &order)
        {
            m_weights.assign(m_terms.size(), std::vector<linalg::matrix<T, backend>>());
            const size_type C = order[0];
            size_type ti = 0;
            for (auto &&term : m_terms)
            {
                auto &W = m_weights[ti++];
                if (!m_term_canonical[ti - 1] || term->operand_node(C) == nullptr){continue;}
                W.resize(m_size);
                for (size_type x : order)
                {
                    std::vector<size_type> away = away_from_centre(r, x);
                    if (away.empty()){continue;}

                    // the operand node with the weights of the bond towards the centre applied to it
                    const ttn_node_data<T, backend> &X = *term->operand_node(x);
                    const ttn_node_data<T, backend> *Xw = &X;
                    side_scope _side(node_work_side(r, x, X.hrank() * X.dimen()));
                    if (x != C)
                    {
                        const auto &R = W[x];
                        const size_type axis = axis_towards(r, x, m_toward[x]);
                        if (axis == X.nmodes())
                        {
                            m_ws.d_node.resize(R.shape(0), X.dims());
                            CALL_AND_HANDLE(apply_rank_factor(X.as_matrix(), R, m_ws.d_node.as_matrix()), "Failed to weight an operand node along its parent bond.");
                            Xw = &m_ws.d_node;
                        }
                        else
                        {
                            std::vector<const linalg::matrix<T, backend> *> factors(X.nmodes(), nullptr);
                            factors[axis] = &R;
                            Xw = &ttn_algebra_detail::apply_child_factors_into(X, factors, m_ws.d_node, m_ws.buf.action_context);
                        }
                    }
                    for (size_type a : away){CALL_AND_HANDLE(qr_along(*Xw, axis_towards(r, x, a), W[a]), "Failed to factorise the bond weights of an operand.");}
                }
            }
        }

        // The R factor of the qr decomposition of node's matricisation along axis.
        void qr_along(const ttn_node_data<T, backend> &node, size_type axis, linalg::matrix<T, backend> &R)
        {
            CALL_AND_HANDLE(matricise_along(node, axis, m_ws.w_Y), "Failed to matricise a node along a bond.");
            const size_type rows = m_ws.w_Y.shape(0);
            const size_type cols = m_ws.w_Y.shape(1);
            const size_type width = std::min(rows, cols);
            m_ws.d_Q.resize(rows, width);
            R.resize(width, cols);
            m_ws.mark_buffers_scratch();
            CALL_AND_HANDLE(exact_factorise(m_ws.qr_decomp, m_ws.w_Y, m_ws.d_Q, R, m_opts.decomp.trunc_mode), "Failed to factorise a node along a bond.");
        }

        // out = X R^T, the factor R applied along the rank axis of X, with out already sized.
        template <typename Xtype, typename out_type>
        void apply_rank_factor(const Xtype &X, const linalg::matrix<T, backend> &R, out_type &&out)
        {
            m_ws.w_RT.resize(R.shape(1), R.shape(0));
            m_ws.mark_buffers_scratch();
            m_ws.w_RT = linalg::trans(R);
            out = X * m_ws.w_RT;
        }

        // The weights of every term applied to the columns of Y, node ni's matricisation along axis, into out.
        template <typename ttn_type>
        bool apply_bond_weights(const ttn_type &r, size_type ni, size_type axis, const linalg::matrix<T, backend> &Y, linalg::matrix<T, backend> &out,
                                const std::vector<const linalg::matrix<T, backend> *> &state, const std::vector<const linalg::matrix<T, backend> *> &op)
        {
            bool any = false;
            for (size_type t = 0; t < m_terms.size(); ++t){any = any || state[t] != nullptr || op[t] != nullptr;}
            if (!any){return false;}

            const bool rank_axis = (axis == (r[ni].is_leaf() ? size_type(1) : size_type(r[ni].size())));
            const size_type rows = Y.shape(0);
            const size_type L = Y.shape(1);
            std::vector<size_type> sz;
            std::vector<size_type> block;
            size_type width = 0;
            size_type t = 0;
            for (auto &&term : m_terms)
            {
                term->result_size(ni, sz);
                const size_type s = rank_axis ? sz.back() : sz[axis];
                block.push_back(s);
                size_type w = 0, chi = 0;
                if (op[t] != nullptr){w = op[t]->shape(1); ASSERT(s % w == 0, "Failed to weight the zipup's bond.  A term's operator weights do not match its block of the bond."); chi = s / w;}
                if (state[t] != nullptr){chi = state[t]->shape(1); ASSERT(s % chi == 0 && (w == 0 || w * chi == s), "Failed to weight the zipup's bond.  A term's weights do not match its block of the bond."); w = s / chi;}
                if (w == 0){width += s;}
                else{width += (op[t] != nullptr ? op[t]->shape(0) : w) * (state[t] != nullptr ? state[t]->shape(0) : chi);}
                ++t;
            }
            size_type total = 0;
            for (auto s : block){total += s;}
            ASSERT(total == L, "Failed to weight the zipup's bond.  The terms' blocks do not cover the bond.");

            out.resize(rows, width);
            m_ws.mark_buffers_scratch();
            // the blocks below each write only part of out's rows
            if (block.size() > 1){out.fill_zeros();}
            size_type off = 0;
            size_type offo = 0;
            for (t = 0; t < block.size(); ++t)
            {
                const size_type s = block[t];
                if (state[t] == nullptr && op[t] == nullptr)
                {
                    linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(rows, s, Y.read() + off, L, out.read_write() + offo, width); });
                    offo += s;
                    off += s;
                    continue;
                }
                const size_type w = (op[t] != nullptr) ? op[t]->shape(1) : s / state[t]->shape(1);
                const size_type chi = s / w;
                m_ws.w_B.resize(rows * w, chi);
                m_ws.mark_buffers_scratch();
                linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(rows, s, Y.read() + off, L, m_ws.w_B.write(), s); });
                // the operand's weights on the fastest index
                const linalg::matrix<T, backend> *P = &m_ws.w_B;
                size_type m = chi;
                if (state[t] != nullptr)
                {
                    m = state[t]->shape(0);
                    m_ws.w_P.resize(rows * w, m);
                    CALL_AND_HANDLE(apply_rank_factor(m_ws.w_B, *state[t], m_ws.w_P), "Failed to apply a term's operand weights to the zipup's bond.");
                    P = &m_ws.w_P;
                }
                // and the operator's on the slower one
                size_type wo = w;
                if (op[t] != nullptr)
                {
                    wo = op[t]->shape(0);
                    m_ws.d_Q.resize(rows * wo, m);
                    m_ws.mark_buffers_scratch();
                    auto s3 = P->reinterpret_shape(rows, w, m);
                    auto d3 = m_ws.d_Q.reinterpret_shape(rows, wo, m);
                    CALL_AND_HANDLE(d3 = linalg::contract_mode(*op[t], s3), "Failed to apply a term's operator weights to the zipup's bond.");
                    P = &m_ws.d_Q;
                }
                linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(rows, wo * m, P->read(), wo * m, out.read_write() + offo, width); });
                offo += wo * m;
                off += s;
            }
            return true;
        }

        // Node x's operator core with the factors of every bond but skip applied.
        template <typename ttn_type>
        const ttn_node_data<T, backend> &weighted_operator_core(const ttn_type &r, size_type x, const ttn_node_data<T, backend> &core, const std::vector<linalg::matrix<T, backend>> &Rin,
                                                                const linalg::matrix<T, backend> *out_weight, size_type skip)
        {
            const size_type N = core.nmodes();
            std::vector<const linalg::matrix<T, backend> *> factors(N, nullptr);
            const linalg::matrix<T, backend> *rank_factor = nullptr;
            auto place = [&](size_type nb, const linalg::matrix<T, backend> *R)
            {
                const size_type axis = axis_towards(r, x, nb);
                if (axis == N){rank_factor = R;}
                else{factors[axis] = R;}
            };
            if (out_weight != nullptr){place(m_toward[x], out_weight);}
            auto visit = [&](size_type nb){if (nb != skip && node_active(nb) && m_toward[nb] == x && Rin[nb].size() != 0){place(nb, &Rin[nb]);}};
            if (!r[x].is_root()){visit(m_parent[x]);}
            if (!r[x].is_leaf()){for (size_type c = 0; c < r[x].size(); ++c){visit(r[x][c].id());}}
            const ttn_node_data<T, backend> *cur = &ttn_algebra_detail::apply_child_factors_into(core, factors, m_ws.o_a, m_ws.buf.action_context);
            if (rank_factor == nullptr){return *cur;}
            m_ws.o_c.resize(rank_factor->shape(0), cur->dims());
            CALL_AND_HANDLE(apply_rank_factor(cur->as_matrix(), *rank_factor, m_ws.o_c.as_matrix()), "Failed to weight an operator core along its parent bond.");
            return m_ws.o_c;
        }

        // The bond weights of each term's operator, as though it were canonicalised about the centre order[0].
        template <typename ttn_type>
        void build_operator_weights(const ttn_type &r, const std::vector<size_type> &order, bool outward)
        {
            m_op_in.assign(m_terms.size(), std::vector<linalg::matrix<T, backend>>());
            m_op_out.assign(m_terms.size(), std::vector<linalg::matrix<T, backend>>());
            if (!m_opts.compress.operator_weights){return;}
            size_type ti = 0;
            for (auto &&term : m_terms)
            {
                auto &Rin = m_op_in[ti];
                auto &Rout = m_op_out[ti];
                ++ti;
                // each node's operator work runs where the node's own contraction does
                auto scope_of = [&](size_type x){return node_work_side(r, x, merged_element_count(x, r[x].is_leaf(), r[x].is_root()));};
                std::vector<ttn_node_data<T, backend>> cores(m_size);
                bool ok = true;
                for (size_type x : order)
                {
                    side_scope _side(scope_of(x));
                    ok = ok && term->operator_core(x, cores[x]);
                }
                if (!ok){continue;}
                Rin.resize(m_size);
                for (size_type i = order.size(); i-- > 1;)
                {
                    const size_type a = order[i];
                    side_scope _side(scope_of(a));
                    const auto &node = weighted_operator_core(r, a, cores[a], Rin, nullptr, m_size);
                    qr_along(node, axis_towards(r, a, m_toward[a]), Rin[a]);
                }
                if (!outward){continue;}
                Rout.resize(m_size);
                for (size_type x : order)
                {
                    std::vector<size_type> away = away_from_centre(r, x);
                    side_scope _side(scope_of(x));
                    for (size_type a : away)
                    {
                        const auto &node = weighted_operator_core(r, x, cores[x], Rin, x == order[0] ? nullptr : &Rout[x], a);
                        qr_along(node, axis_towards(r, x, a), Rout[a]);
                    }
                }
            }
        }

        // Node ni contracted with the operator and with every remainder carried into it so far.
        template <typename ttn_type>
        const ttn_node_data<T, backend> &zipup_contract(const ttn_type &r, size_type ni)
        {
            const bool is_root = r[ni].is_root();
            const bool is_leaf = r[ni].is_leaf();
            const linalg::matrix<T, backend> *F = m_has_down[ni] ? &m_downward[ni] : nullptr;
            if (!is_leaf)
            {
                std::vector<const linalg::matrix<T, backend> *> factors(r[ni].size() + 1, nullptr);
                for (size_type c = 0; c < r[ni].size(); ++c)
                {
                    const size_type id = r[ni][c].id();
                    if (m_has_carried[id]){factors[c] = &m_carried[id];}
                }
                factors.back() = F;
                CALL_AND_RETHROW(return merge_branch(ni, is_root, factors));
            }
            CALL_AND_HANDLE(build_raw_merge_leaf(ni, m_ws.z_merged), "Failed to contract the operator into a leaf.");
            if (F == nullptr){return m_ws.z_merged;}
            m_ws.z_par.resize(F->shape(1), m_ws.z_merged.dims());
            CALL_AND_HANDLE(m_ws.z_par.as_matrix() = m_ws.z_merged.as_matrix() * (*F), "Failed to contract the remainder carried from the parent into a leaf.");
            return m_ws.z_par;
        }

        // How a zipup step weights the bond it truncates.
        enum class bond_weighting{none, beyond, centre_side};

        // One node of the zipup
        template <typename ttn_type>
        void zipup_step(ttn_type &r, size_type ni, size_type toward, bool truncate, bond_weighting weighting, bool plain_pass = false, bool store = true)
        {
            const bool is_leaf = r[ni].is_leaf();
            const bool is_root = r[ni].is_root();
            side_scope _side(node_work_side(r, ni, merged_element_count(ni, is_leaf, is_root)));
            const ttn_node_data<T, backend> &Y = zipup_contract(r, ni);
            auto &rv = r[ni].dataview(0);
            if (toward == ni)
            {
                if (!store){return;}
                rv.resize(Y.hrank(), Y.dims());
                rv.as_matrix() = Y.as_matrix();
                r.stamp_node(ni);
                return;
            }

            const size_type axis = axis_towards(r, ni, toward);
            const bool up = (axis == Y.nmodes());
            // across the parent bond the node's own matricisation is the one factorised
            const bool matricised = !up || weighting != bond_weighting::none;
            bool weights = false;
            if (matricised){CALL_AND_HANDLE(matricise_along(Y, axis, m_ws.w_Y), "Failed to matricise a node of the zipup.");}
            if (weighting != bond_weighting::none)
            {
                std::vector<const linalg::matrix<T, backend> *> state(m_terms.size(), nullptr), op(m_terms.size(), nullptr);
                for (size_type t = 0; t < m_terms.size(); ++t)
                {
                    if (weighting == bond_weighting::centre_side)
                    {
                        if (t < m_weights.size() && !m_weights[t].empty() && m_weights[t][ni].size() != 0){state[t] = &m_weights[t][ni];}
                        if (t < m_op_out.size() && !m_op_out[t].empty() && m_op_out[t][ni].size() != 0){op[t] = &m_op_out[t][ni];}
                    }
                    else if (t < m_op_in.size() && !m_op_in[t].empty() && m_op_in[t][toward].size() != 0){op[t] = &m_op_in[t][toward];}
                }
                CALL_AND_HANDLE(weights = apply_bond_weights(r, ni, axis, m_ws.w_Y, m_ws.w_Yt, state, op), "Failed to weight a bond of the zipup.");
            }

            auto factorise = [&](const auto &A)
            {
                const size_type rows = A.shape(0);
                const size_type cols = A.shape(1);
                const size_type minmn = std::min(rows, cols);
                m_ws.z_U.resize(rows, minmn);
                m_ws.z_V.resize(minmn, cols);
                m_ws.mark_buffers_scratch();
                if (truncate)
                {
                    // the floor can only pad a bond up to the width it has, except in a plain pass
                    if (!plain_pass){m_ws.decomp.settings().min_bond = std::min(m_opts.decomp.min_bond, minmn);}
                    CALL_AND_HANDLE(m_ws.decomp(A, m_ws.z_U, m_ws.z_V, m_ws.S, m_opts.trunc.tol, plain_pass ? m_pass_nbond : m_opts.trunc.nbond, m_opts.trunc.relative, m_opts.decomp.trunc_mode, false, true, m_opts.decomp.dmode), "Failed to truncate a bond of the zipup.");
                    m_ws.decomp.settings().min_bond = m_opts.decomp.min_bond;
                }
                else
                {
                    CALL_AND_HANDLE(exact_factorise(m_ws.qr_decomp, A, m_ws.z_U, m_ws.z_V, m_opts.decomp.trunc_mode), "Failed to factorise a bond of the zipup.");
                }
                m_ws.mark_buffers_scratch();
            };
            if (weights){factorise(m_ws.w_Yt);}
            else if (matricised){factorise(m_ws.w_Y);}
            else{factorise(Y.as_matrix());}

            // the remainder, mapping the node's side of the bond onto the kept basis
            linalg::matrix<T, backend> &M = weights ? m_ws.w_P : m_ws.z_V;
            if (weights)
            {
                M.resize(m_ws.z_U.shape(1), m_ws.w_Y.shape(1));
                m_ws.mark_buffers_scratch();
                CALL_AND_HANDLE(M = linalg::adjoint(m_ws.z_U) * m_ws.w_Y, "Failed to project a node of the zipup onto its kept basis.");
            }
            if (store)
            {
                CALL_AND_HANDLE(store_matricised(m_ws.z_U, Y.dims(), Y.hrank(), axis, rv), "Failed to store a node of the zipup.");
                r.stamp_node(ni);
            }
            if (up)
            {
                // the engine's V is handed over rather than copied, the scratch taking the old buffer back
                if (!weights){std::swap(m_carried[ni], m_ws.z_V);}
                else
                {
                    m_carried[ni].resize(M.shape(0), M.shape(1));
                    m_carried[ni] = M;
                }
                m_has_carried[ni] = 1;
            }
            else
            {
                m_downward[toward].resize(M.shape(1), M.shape(0));
                m_downward[toward] = linalg::trans(M);
                m_has_down[toward] = 1;
            }
        }

        // The blind leaf-to-root passes decompose isometric nodes.
        template <typename ttn_type>
        void set_pass_bond_cap()
        {
            // an ms_ttn slice cannot hold an orthogonality centre, so there nbond stays with the pass
            if (m_opts.trunc.nbond == 0 || !ttn_algebra_detail::can_declare_centre<ttn_type>::value){m_pass_nbond = m_opts.trunc.nbond; return;}
            if (m_opts.compress.inter_bond_factor <= real_type(0)){m_pass_nbond = 0; return;}
            size_type cap = static_cast<size_type>(std::ceil(m_opts.compress.inter_bond_factor * static_cast<real_type>(m_opts.trunc.nbond)));
            m_pass_nbond = (cap < m_opts.trunc.nbond ? m_opts.trunc.nbond : cap);
        }

        template <typename ttn_type>
        void declare_canonical_root(ttn_type &r)
        {
            if constexpr (ttn_algebra_detail::can_declare_centre<ttn_type>::value)
            {
                if (m_canonical_root){r.force_set_orthogonality_centre(m_tour_end);}
            }
        }

    };

    template <typename T, typename backend>
    ttn<T, backend> &ttn<T, backend>::operator=(const ttnExpression<T, backend> &expr)
    {
        ttnExpression<T, backend> tmp(expr);
        CALL_AND_RETHROW(tmp.evaluate(*this));
        return *this;
    }

}

// One lazy-expression arithmetic overload: the result takes lhs, then rhs through ASSIGN.
#define PYTTN_LAZY_EXPR_BINARY_OP(EXPR, OP, ASSIGN, LHS, RHS) \
    template <typename T, typename backend> EXPR<T, backend> operator OP(const LHS<T, backend> &lhs, const RHS<T, backend> &rhs){EXPR<T, backend> result; result += lhs; result ASSIGN rhs; return result;}

// Stamps out the same explicit lazy-expression arithmetic overloads for an expression and its state.
#define PYTTN_LAZY_EXPR_ARITH_OPS(EXPR, STATE)               \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, +, +=, EXPR, EXPR)       \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, +, +=, EXPR, STATE)      \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, +, +=, STATE, EXPR)      \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, +, +=, STATE, STATE)     \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, -, -=, EXPR, EXPR)       \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, -, -=, EXPR, STATE)      \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, -, -=, STATE, EXPR)      \
    PYTTN_LAZY_EXPR_BINARY_OP(EXPR, -, -=, STATE, STATE)

namespace ttns
{
    PYTTN_LAZY_EXPR_ARITH_OPS(ttnExpression, ttn)
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_HPP_

