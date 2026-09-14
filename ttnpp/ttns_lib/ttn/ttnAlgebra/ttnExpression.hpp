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
#include <type_traits>
#include <algorithm>

#include <linalg/linalg.hpp>
#include <common/exception_handling.hpp>
#include <common/work_dispatcher.hpp>

#include "../ttn.hpp"
#include "../ttnTraits.hpp"
#include "../ttn_node_utils.hpp"
#include "../multiset_ttn_slice.hpp"
#include "../sop_ttn_contraction.hpp"
#include "../orthogonality/decomposition_engine.hpp"
#include "../orthogonality/root_to_leaf_decomposition.hpp"
#include "../../operators/sop_operator.hpp"
#include "../../observables/matrix_element.hpp"
#include "../../core/als_env_node.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include "../../core/single_particle_operator.hpp"
#include "../../core/mean_field_operator.hpp"
#include "../../core/kronecker_product_operator_helper.hpp"
#include "../../sweeping_algorithm/environment/sop_environment_traits.hpp"
#include "../../sweeping_algorithm/als.hpp"

namespace ttns
{

    namespace ttn_algebra_detail
    {
        // Dispatch helper for linalg::backend_algebra<backend>::set_tensor_block<T,D> 
        template <typename backend, typename U, std::size_t D>
        inline void set_tensor_block_d(const U *src, const std::vector<typename backend::size_type> &src_dims,
                                        U *dest, const std::vector<typename backend::size_type> &dest_dims,
                                        const std::vector<typename backend::size_type> &skip)
        {
            using size_type = typename backend::size_type;
            std::array<size_type, D> sd, dd, sk;
            for (std::size_t i = 0; i < D; ++i)
            {
                sd[i] = src_dims[i];
                dd[i] = dest_dims[i];
                sk[i] = skip[i];
            }
            linalg::backend_algebra<backend>::template set_tensor_block<U, D>(src, sd, dest, dd, sk);
        }

        template <typename backend, typename U>
        inline void set_tensor_block_dispatch(std::size_t D, const U *src, const std::vector<typename backend::size_type> &src_dims,
                                               U *dest, const std::vector<typename backend::size_type> &dest_dims,
                                               const std::vector<typename backend::size_type> &skip)
        {
            switch (D)
            {
            case 1:
                set_tensor_block_d<backend, U, 1>(src, src_dims, dest, dest_dims, skip);
                break;
            case 2:
                set_tensor_block_d<backend, U, 2>(src, src_dims, dest, dest_dims, skip);
                break;
            case 3:
                set_tensor_block_d<backend, U, 3>(src, src_dims, dest, dest_dims, skip);
                break;
            case 4:
                set_tensor_block_d<backend, U, 4>(src, src_dims, dest, dest_dims, skip);
                break;
            case 5:
                set_tensor_block_d<backend, U, 5>(src, src_dims, dest, dest_dims, skip);
                break;
            case 6:
                set_tensor_block_d<backend, U, 6>(src, src_dims, dest, dest_dims, skip);
                break;
            case 7:
                set_tensor_block_d<backend, U, 7>(src, src_dims, dest, dest_dims, skip);
                break;
            case 8:
                set_tensor_block_d<backend, U, 8>(src, src_dims, dest, dest_dims, skip);
                break;
            default:
                linalg::backend_algebra<backend>::set_tensor_block(src, src_dims.data(), dest, dest_dims.data(), skip.data(), D);
            }
        }
    } // namespace ttn_algebra_detail

    template <typename T, typename backend>
    class ttnExpressionTermBase
    {
    public:
        using size_type = typename backend::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        ttnExpressionTermBase(const T &coeff) : m_coeff(coeff) {}
        virtual ~ttnExpressionTermBase() = default;

        virtual void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> &temp, linalg::matrix<T, backend> &_HA, linalg::matrix<T, backend> &r) = 0;
        virtual void evaluate_branch_node(size_type node_index, const std::vector<size_type> &offset, const std::vector<size_type> &dest_dims, linalg::reinterpreted_tensor<T, 2, backend> &r) = 0;
        virtual void result_size(size_type node_index, std::vector<size_type> &size) const = 0;
        virtual size_type size() const = 0;

        virtual bool valid_topology(const ttn<T, backend> &o) const = 0;
        virtual bool valid_topology(const multiset_ttn_slice<T, backend, false> &o) const = 0;
        virtual bool valid_topology(const multiset_ttn_slice<T, backend, true> &o) const = 0;

        virtual bool valid_topology_and_dimensions(const ttn<T, backend> &o) const = 0;
        virtual bool valid_topology_and_dimensions(const multiset_ttn_slice<T, backend, false> &o) const = 0;

        // The heterogeneous residency placement policy of this term's operand tree, if it has
        // one.  Used to place the result tree the same way as its first operand.
        virtual bool operand_residency_policy(size_type &, size_type &) const { return false; }
        // Place every node of this term's operand tree from its size before the operand is read.
        virtual void apply_operand_residency_policy() const {}

        virtual void evaluate_scalar_operation(ttn<T, backend> &) const { RAISE_EXCEPTION("Term is not a scalar operation."); }
        virtual void evaluate_scalar_operation(multiset_ttn_slice<T, backend, false> &) const { RAISE_EXCEPTION("Term is not a scalar operation."); }

        virtual bool is_leaf_node(size_type ni) const = 0;
        virtual bool is_contraction() const = 0;

        virtual void setup_output_network_topology(ttn<T, backend> &o) const = 0;

        using als_slice_type = als_env_slice<T, backend>;
        using als_buffer_type = matrix_element_buffer<T, backend>;
        using als_hnode = typename ttn<T, backend>::node_type;

        virtual size_type als_nterms(size_type /*node_index*/) const { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual void als_update_env_up(size_type /*node_index*/, const als_hnode &/*trial_node*/, als_slice_type /*env*/, als_buffer_type &/*buffer*/) { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual void als_update_env_down(size_type /*node_index*/, const als_hnode &/*trial_parent_node*/, als_slice_type /*env*/, als_buffer_type &/*buffer*/) { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
        virtual void als_env_tensor(size_type /*node_index*/, const als_hnode &/*trial_node*/, als_slice_type /*env*/, const als_buffer_type &/*buffer*/, linalg::matrix<T, backend> &/*result*/) const { RAISE_EXCEPTION("Term does not support ALS environment construction."); }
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
        inline const std::vector<typename linalg::traits<backend>::size_type> &mode_dimensions_of(const ttn<T, backend> &ref)
        {
            return ref.mode_dimensions();
        }

        template <typename T, typename backend, bool CONST>
        inline const std::vector<typename linalg::traits<backend>::size_type> &mode_dimensions_of(const multiset_ttn_slice<T, backend, CONST> &ref)
        {
            return ref.obj().mode_dimensions();
        }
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
        bool valid_topology(const multiset_ttn_slice<T, backend, false> &o) const override { return has_same_structure(o, m_ttn_ref); }
        bool valid_topology(const multiset_ttn_slice<T, backend, true> &o) const override { return has_same_structure(o, m_ttn_ref); }

        bool valid_topology_and_dimensions(const ttn<T, backend> &o) const override
        {
            return has_same_structure(o, m_ttn_ref) && o.mode_dimensions() == ttn_algebra_detail::mode_dimensions_of(m_ttn_ref);
        }
        bool valid_topology_and_dimensions(const multiset_ttn_slice<T, backend, false> &o) const override
        {
            return has_same_structure(o, m_ttn_ref) && ttn_algebra_detail::mode_dimensions_of(o) == ttn_algebra_detail::mode_dimensions_of(m_ttn_ref);
        }

        bool is_leaf_node(size_type node_index) const override
        {
            return m_ttn_ref[node_index].is_leaf();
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

        bool operand_residency_policy(size_type &threshold, size_type &return_threshold) const override
        {
            threshold = m_ttn_ref.gpu_threshold();
            return_threshold = m_ttn_ref.gpu_return_threshold();
            return true;
        }

        void apply_operand_residency_policy() const override { m_ttn_ref.apply_residency_policy(); }

    protected:
        ttn_ref m_ttn_ref;
    };

    // A class for storing the (lazy) action of an sop_operator on a ttn - one term in a ttnExpression.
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

        using als_hnode = typename ttnExpressionTermBase<T, backend>::als_hnode;
        using als_slice_type = typename ttnExpressionTermBase<T, backend>::als_slice_type;
        using als_buffer_type = typename ttnExpressionTermBase<T, backend>::als_buffer_type;

    protected:
        using base_type::m_ttn_ref;

    public:
        sop_ttn_contraction(const op_type &op, const ttn_type &A, T coeff = T(1.0)) : base_type(A, coeff), m_operator(op), m_includes_constant(std::abs(op.Eshift()) > 1e-12)
        {
            const auto &cinf = op.contraction_info();
            ASSERT(has_same_structure(cinf, A), "Cannot perform sop ttn contraction.  The input sop and ttn do not have the same tensor network topologies.");
        }

        void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> &temp, linalg::matrix<T, backend> &_HA, linalg::matrix<T, backend> &r) override
        {
            const auto &cinf = m_operator.contraction_info();
            const auto &a = m_ttn_ref[node_index].dataview(0);
            const auto &op = cinf[node_index]();

            // allocate the HA matrix so that it is large enough to store contraction results
            temp.resize(a.as_matrix().shape());

            ASSERT(op.dense_width() == 0, "Failed to evaluate sop ttn contraction at a leaf node.  Leaf nodes carrying a dense section are not supported.");

            bool identity_added = false;
            size_type ophrank = op.nterms();
            if (m_includes_constant)
            {
                identity_added = node_has_identity(op);
                ophrank += identity_added ? 0 : 1;
            }

            _HA.fill_zeros();
            auto HA = _HA.reinterpret_shape(ophrank, a.as_matrix().shape(0), a.as_matrix().shape(1));

            // compute the action of each of the primitive operators on each term.
            for (size_type ind = 0; ind < op.nterms(); ++ind)
            {
                // if the mode is the identity operator then we just add on the matrix value of our tensor
                if (op[ind].is_identity_spf())
                {
                    HA[ind] += a.as_matrix();
                }
                else
                {
                    // otherwise we iterate over all of the terms in this term apply the action of the operator
                    // onto the site tensor and add that to the result
                    for (size_type i = 0; i < op[ind].nspf_terms(); ++i)
                    {
                        auto &indices = op[ind].spf_indexing()[i][0];
                        CALL_AND_HANDLE(m_operator[indices[0]][indices[1]].apply(a.as_matrix(), temp), "Failed to apply leaf operator.");
                        HA[ind] += op[ind].spf_coeff(i) * temp;
                    }
                }
            }
            // handle the nonzero energy shift term
            if (m_includes_constant && !identity_added)
            {
                HA[op.nterms()] = a.as_matrix();
            }

            // Map the result into the appropriately sized tensor
            auto bv = r.reinterpret_shape(ophrank, a.as_matrix().shape(1), a.as_matrix().shape(0));
            bv = linalg::transpose(HA, {0, 2, 1});
        }

        void evaluate_branch_node(size_type node_index, const std::vector<size_type> &offset, const std::vector<size_type> &dest_dims, linalg::reinterpreted_tensor<T, 2, backend> &r) override
        {
            const auto &cinf_full = m_operator.contraction_info();
            const auto &cinf = cinf_full[node_index];
            const auto &a = m_ttn_ref[node_index].dataview(0);

            // scatter-accumulate this term's own contribution directly into its designated sub-block of the output tensor            
            CALL_AND_HANDLE(
                (sop_ttn_contraction_engine<T, backend>::sop_ttn_contraction_branch(cinf, a, r, m_includes_constant, m_operator.Eshift(), this->m_coeff, dest_dims, offset)),
                "Failed to evaluate sop ttn contraction at branch node.");
        }

        void result_size(size_type node_index, std::vector<size_type> &size) const override
        {
            const auto &cinf = m_operator.contraction_info();
            const auto &a = m_ttn_ref[node_index].dataview(0);
            const auto &op = cinf[node_index];
            bool is_root = m_ttn_ref[node_index].is_root();

            size.resize(a.nmodes() + 1);
            size_type ophrank = op().nterms();
            if (m_includes_constant)
            {
                ophrank += node_has_identity(op()) ? 0 : 1;
            }
            if (is_root)
            {
                ophrank = 1;
            }

            if (m_ttn_ref[node_index].is_leaf())
            {
                size[0] = a.dim(0);
                size[a.nmodes()] = ophrank * a.hrank();
            }
            else
            {
                for (size_type cind = 0; cind < a.nmodes(); ++cind)
                {
                    // determine the bond dimension pointing downwards to the child node and optionally add on the identity term if it isn't present
                    // and the sop includes a constant contribution
                    size_type opmode_dim = op[cind]().nterms();
                    if (m_includes_constant)
                    {
                        opmode_dim += node_has_identity(op[cind]()) ? 0 : 1;
                    }
                    // work out the bond dimensions pointing to each of the children nodes
                    size[cind] = a.dim(cind) * (opmode_dim);
                }

                size[a.nmodes()] = a.hrank() * ophrank;
            }
        }

        bool is_contraction() const override { return true; }

        std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const override
        {
            return std::make_unique<sop_ttn_contraction<ttn_type>>(*this);
        }

        size_type als_nterms(size_type node_index) const override
        {
            return m_operator.contraction_info()[node_index]().nterms();
        }

        void als_update_env_up(size_type node_index, const als_hnode &trial_node, als_slice_type env, als_buffer_type &buffer) override
        {
            using spo_core = single_particle_operator_engine<T, backend>;
            const auto &cinf = m_operator.contraction_info();
            CALL_AND_HANDLE(
                (spo_core::evaluate(m_operator, cinf[node_index], trial_node, m_ttn_ref[node_index], env, buffer)),
                "Failed to evaluate ALS single particle operator environment update (sop_ttn_contraction term).");
        }

        void als_update_env_down(size_type node_index, const als_hnode &trial_parent_node, als_slice_type env, als_buffer_type &buffer) override
        {
            using mfo_core = mean_field_operator_engine<T, backend>;
            const auto &cinf = m_operator.contraction_info();
            const auto &cinf_node = cinf[node_index];
            const auto &cinf_p = cinf_node.parent();
            size_type mode = env.child_id();
            const auto &B = trial_parent_node.dataview(0);
            const auto &A = m_ttn_ref[node_index].parent().dataview(0);
            CALL_AND_HANDLE(
                (mfo_core::_evaluate_term(cinf_node(), cinf_p(), mode, B, A, buffer, env)),
                "Failed to evaluate ALS mean field operator environment update (sop_ttn_contraction term).");
        }

        void als_env_tensor(size_type node_index, const als_hnode &trial_node, als_slice_type env, const als_buffer_type &buffer, linalg::matrix<T, backend> &result) const override
        {
            const auto &cinf_full = m_operator.contraction_info();
            const auto &cinf = cinf_full[node_index]();
            const auto &A = m_ttn_ref[node_index].dataview(0);
            T Eshift = m_includes_constant ? m_operator.Eshift() : T(0.0);

            linalg::matrix<T, backend> contrib(result.shape(0), result.shape(1));
            // site_action_leaf_helper::evaluate and
            // site_action_branch_helper::evaluate both assign contrib from
            // the first result-buffer slot rather than accumulating into a
            // pre-zeroed buffer, so contrib need not be zeroed here.
            if (trial_node.is_leaf())
            {
                CALL_AND_HANDLE(
                    (site_action_leaf_helper::evaluate(A.as_matrix(), env(), cinf, m_operator.mode_operators(), Eshift, buffer, contrib, false)),
                    "Failed to evaluate ALS environment tensor at leaf node (sop_ttn_contraction term).");
            }
            else
            {
                const auto &B = trial_node.dataview(0);
                CALL_AND_HANDLE(
                    (site_action_branch_helper::evaluate(A, B, env, cinf, Eshift, buffer, contrib)),
                    "Failed to evaluate ALS environment tensor at branch node (sop_ttn_contraction term).");
            }
            result += this->m_coeff * contrib;
        }

    protected:
        template <typename ntype>
        static inline bool node_has_identity(const ntype &op)
        {
            bool has_identity = false;

            for (size_t ind = 0; ind < op.nterms(); ++ind)
            {
                if (op.is_identity_spf_at(ind))
                {
                    has_identity = true;
                }
            }
            return has_identity;
        }

    protected:
        const op_type &m_operator;
        bool m_includes_constant;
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

        using als_hnode = typename ttnExpressionTermBase<T, backend>::als_hnode;
        using als_slice_type = typename ttnExpressionTermBase<T, backend>::als_slice_type;
        using als_buffer_type = typename ttnExpressionTermBase<T, backend>::als_buffer_type;

    protected:
        using base_type::m_ttn_ref;

    public:
        ttn_scal_op(const ttn_type &A, T coeff = T(1.0)) : base_type(A, coeff) {}

        void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> & /*temp*/, linalg::matrix<T, backend> & /*_HA*/, linalg::matrix<T, backend> &r) override
        {
            const auto &a = m_ttn_ref[node_index]().as_matrix();
            T c = m_ttn_ref[node_index].is_root() ? this->m_coeff : T(1.0);
            r = c * linalg::trans(a);
        }

        void evaluate_branch_node(size_type node_index, const std::vector<size_type> &offset, const std::vector<size_type> &dest_dims, linalg::reinterpreted_tensor<T, 2, backend> &r) override
        {
            const auto &a = m_ttn_ref[node_index].dataview(0);

            std::vector<size_type> src_size;
            this->result_size(node_index, src_size);
            T c = m_ttn_ref[node_index].is_root() ? this->m_coeff : T(1.0);
            linalg::matrix<T, backend> scaled = c * a.as_matrix();
            ttn_algebra_detail::set_tensor_block_dispatch<backend>(src_size.size(), scaled.buffer(), src_size, r.buffer(), dest_dims, offset);
        }

        void result_size(size_type node_index, std::vector<size_type> &size) const override
        {
            const auto &a = m_ttn_ref[node_index]();
            size.resize(a.nmodes() + 1);
            for (size_t i = 0; i < a.nmodes(); ++i)
            {
                size[i] = a.dim(i);
            }
            size[a.nmodes()] = a.hrank();
        }

        bool is_contraction() const override { return false; }

        std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const override
        {
            return std::make_unique<ttn_scal_op<ttn_type>>(*this);
        }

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

        void als_update_env_up(size_type node_index, const als_hnode &trial_node, als_slice_type env, als_buffer_type &buffer) override
        {
            const auto &B = trial_node.dataview(0);
            const auto &A = m_ttn_ref[node_index].dataview(0);
            if (trial_node.is_leaf())
            {
                CALL_AND_HANDLE(env().spf_id() = linalg::adjoint(B.as_matrix()) * A.as_matrix(), "Failed to evaluate ALS identity spf at leaf node (ttn_scal_op term).");
            }
            else
            {
                using kpo = kronecker_product_operator_mel<T, backend>;
                size_type bufsize0 = std::max(A.size(0), B.size(0));
                size_type bufsize1 = std::max(A.size(1), B.size(1));
                buffer.HA[0].resize(bufsize0, bufsize1);
                buffer.temp[0].resize(bufsize0, bufsize1);
                CALL_AND_HANDLE(kpo::kpo_id(env, A, buffer.temp[0], buffer.HA[0]), "Failed to apply kronecker product operator (ALS identity spf, ttn_scal_op term).");
                CALL_AND_HANDLE(env().spf_id() = linalg::adjoint(B.as_matrix()) * buffer.HA[0], "Failed to evaluate ALS identity spf at branch node (ttn_scal_op term).");
            }
        }

        void als_update_env_down(size_type node_index, const als_hnode &trial_parent_node, als_slice_type env, als_buffer_type &buffer) override
        {
            using mfo_core = mean_field_operator_engine<T, backend>;
            static const sttn_node_data<T, backend> trivial_cinf;
            size_type mode = env.child_id();
            const auto &B = trial_parent_node.dataview(0);
            const auto &A = m_ttn_ref[node_index].parent().dataview(0);
            CALL_AND_HANDLE(
                (mfo_core::_evaluate_term(trivial_cinf, trivial_cinf, mode, B, A, buffer, env)),
                "Failed to evaluate ALS identity mf at node (ttn_scal_op term).");
        }

        void als_env_tensor(size_type node_index, const als_hnode &trial_node, als_slice_type env, const als_buffer_type &/*buffer*/, linalg::matrix<T, backend> &result) const override
        {
            const auto &A = m_ttn_ref[node_index].dataview(0);
            if (trial_node.is_leaf())
            {
                result += this->m_coeff * (A.as_matrix() * linalg::trans(env().mf_id()));
            }
            else
            {
                using kpo = kronecker_product_operator_mel<T, backend>;
                linalg::matrix<T, backend> temp(A.size(0), A.size(1)), HA(A.size(0), A.size(1));
                CALL_AND_HANDLE(kpo::kpo_id(env, A, temp, HA), "Failed to apply kronecker product operator (ALS environment tensor, ttn_scal_op term).");
                result += this->m_coeff * (HA * linalg::trans(env().mf_id()));
            }
        }
    };

    namespace helper
    {
        template <typename ttn_type>
        struct prepare_output_structure;

        template <typename T, typename backend>
        struct prepare_output_structure<ttn<T, backend>>
        {
            using term_type = std::unique_ptr<ttnExpressionTermBase<T, backend>>;
            using size_type = typename ttnExpressionTermBase<T, backend>::size_type;

            static inline void setup(ttn<T, backend> &o, const std::list<term_type> &terms, bool preserve_caller_value = false)
            {
                if (preserve_caller_value)
                {
                    for (auto &&term : terms)
                    {
                        ASSERT(term->valid_topology_and_dimensions(o), "Cannot fit ttnExpression to the provided ttn trial for eval_mode::als (als_guess is eval_mode::none, so the trial's own topology and physical dimensions must already match every term).");
                    }
                    return;
                }
                size_type index = 0;
                for (auto &&term : terms)
                {
                    if (index == 0)
                    {
                        term->setup_output_network_topology(o);
                    }
                    else
                    {
                        ASSERT(term->valid_topology(o), "The terms do not all generate a ttn with the same topology.");
                    }
                    ++index;
                }
            }
        };

        template <typename T, typename backend>
        struct prepare_output_structure<multiset_ttn_slice<T, backend, false>>
        {
            using term_type = std::unique_ptr<ttnExpressionTermBase<T, backend>>;
            using size_type = typename ttnExpressionTermBase<T, backend>::size_type;

            // a multiset_ttn_slice is a view into an already-allocated ms_ttn - unlike the plain-ttn
            // specialisation above, there is no "construct_structure from the first term" step
            // available 
            static inline void setup(multiset_ttn_slice<T, backend, false> &o, const std::list<term_type> &terms, bool /*preserve_caller_value*/ = false)
            {
                for (auto &&term : terms)
                {
                    ASSERT(term->valid_topology_and_dimensions(o), "The terms do not all have the same topology and physical dimensions as the input ttn slice.");
                }
            }
        };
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

    template <typename T, typename backend>
    class ttnExpression
    {
    public:
        using term_type = std::unique_ptr<ttnExpressionTermBase<T, backend>>;
        using size_type = typename ttnExpressionTermBase<T, backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

    protected:
        // Per-worker scratch for the passes of the zipup / CBC evaluators.  A
        // level-synchronous wavefront scheduler (the follow-up increment) may run
        // the per-node routines of passes A/B/C on several workers concurrently;
        // each concurrent worker must own an independent decomposition engine and
        // its own set of temporaries so the node evaluations do not race on shared
        // scratch.  This mirrors matrix_element_buffer, which pre-allocates one
        // replicated set of working matrices per worker (nbuffers) and indexes
        // them by a worker id.  The default is a single worker, so this holds
        // exactly one engine and single-worker evaluation costs what it did
        // before the replication was introduced.
        struct worker_scratch
        {
            // leaf-merge staging buffer (formerly m_temp1) and the per-term leaf
            // working buffers (formerly m_t1/m_t2/m_t3).
            linalg::matrix<T, backend> temp1;
            linalg::matrix<T, backend> t1;
            linalg::matrix<T, backend> t2;
            linalg::matrix<T, backend> t3;

            // the decomposition engine used by every SVD / isometrisation in the
            // passes (formerly the single m_decomp member).  Not reentrant, hence
            // one per worker.
            orthogonality::decomposition_engine<T, backend, false> decomp;

            // CBC pass-B node-local factors (formerly hoisted above the pass-B
            // node loop).
            linalg::matrix<T, backend> b_U;
            linalg::matrix<T, backend> b_tm;
            linalg::matrix<T, backend> b_folded;

            // CBC pass-C node-local factors (formerly hoisted above the pass-C
            // node loop).
            linalg::matrix<T, backend> c_Smat;
            linalg::matrix<T, backend> c_Q;
            linalg::matrix<T, backend> c_V;

            // singular-value scratch shared by that worker's pass-B and pass-C
            // decompositions.
            typename orthogonality::decomposition_engine<T, backend, false>::dmat_type S;

            // Tag the worker's buffers as scratch so that a node scoped write never pages the
            // previous node's contents across.  Called at every (re)allocation site; the engine's
            // own workspace is left to the engine, as the sweep leaves it.
            void mark_buffers_scratch() const
            {
                using namespace linalg::residency;
                mark_scratch<backend>(temp1);
                mark_scratch<backend>(t1);
                mark_scratch<backend>(t2);
                mark_scratch<backend>(t3);
                mark_scratch<backend>(b_U);
                mark_scratch<backend>(b_tm);
                mark_scratch<backend>(b_folded);
                mark_scratch<backend>(c_Smat);
                mark_scratch<backend>(c_Q);
                mark_scratch<backend>(c_V);
                mark_scratch<backend>(S);
            }
        };

        std::list<term_type> m_terms;
        // m_temp2 is only ever sized in resize_working() and read nowhere in the
        // passes, so it stays a single (worker-independent) buffer.
        linalg::matrix<T, backend> m_temp2;
        size_type m_size;

        // one scratch set per worker; always sized to at least one, and grown to
        // m_nworkers lazily (see ensure_workers()).  Not copied on assignment: it
        // is pure scratch, rebuilt on demand, matching the historical behaviour
        // where the decomposition engine was left fresh after a copy.
        std::vector<worker_scratch> m_workers;

        // zipup-only working state: whether the R factor has been moved to the parent
        std::vector<linalg::matrix<T, backend>> m_carried;

        // cbc-only working state:
        std::vector<linalg::matrix<T, backend>> m_downward;
        std::vector<linalg::matrix<T, backend>> m_cbc_remainder;

        // variables for managing the evaluation of the ttnExpression.
        eval_mode m_eval;
        size_type m_nsweeps;
        real_type m_tol;
        size_type m_nbond;

        eval_mode m_als_guess;

        // combining N simultaneous terms via block-diagonal
        bool m_full_contraction;
        //threading if not full contraction
        size_type m_nthreads;
        // number of independent workers (decomposition engine + scratch + stream)
        // the per-node pass routines may be dispatched across.  Defaults to 1, in
        // which case every pass runs serially on worker 0 exactly as before.  The
        // wavefront scheduler raises this; it is intentionally kept separate from
        // m_nthreads (which controls the pairwise term-reduction dispatch) so that
        // one does not silently perturb the other.
        size_type m_nworkers;

    public:
        ttnExpression() : m_size(0), m_eval(eval_mode::exact), m_nsweeps(1), m_tol(0), m_nbond(0), m_als_guess(eval_mode::none), m_full_contraction(false), m_nthreads(1), m_nworkers(1) {}

        ttnExpression(const ttnExpression &other)
            : m_size(other.m_size), m_eval(other.m_eval), m_nsweeps(other.m_nsweeps), m_tol(other.m_tol), m_nbond(other.m_nbond), m_als_guess(other.m_als_guess), m_full_contraction(other.m_full_contraction), m_nthreads(other.m_nthreads), m_nworkers(other.m_nworkers)
        {
            // m_workers is deliberately not copied: it is scratch, rebuilt lazily
            // by ensure_workers() on the next evaluation (exactly as the single
            // decomposition engine was previously left default-constructed).
            for (auto &&term : other.m_terms)
            {
                m_terms.push_back(term->clone());
            }
        }

        ttnExpression(ttnExpression &&other) = default;

        ttnExpression &operator=(const ttnExpression &other)
        {
            if (this != &other)
            {
                m_terms.clear();
                m_size = other.m_size;
                m_eval = other.m_eval;
                m_nsweeps = other.m_nsweeps;
                m_tol = other.m_tol;
                m_nbond = other.m_nbond;
                m_als_guess = other.m_als_guess;
                m_full_contraction = other.m_full_contraction;
                m_nthreads = other.m_nthreads;
                m_nworkers = other.m_nworkers;
                // m_workers left as-is / rebuilt lazily; it is pure scratch.
                for (auto &&term : other.m_terms)
                {
                    m_terms.push_back(term->clone());
                }
            }
            return *this;
        }

        ttnExpression &operator=(ttnExpression &&other) = default;

        template <typename TermType>
        typename std::enable_if<std::is_base_of<ttnExpressionTermBase<T, backend>, TermType>::value, ttnExpression &>::type operator+=(const TermType &term)
        {
            if (m_size == 0)
            {
                m_size = term.size();
            }
            else
            {
                ASSERT(term.size() == m_size, "Cannot add term to ttnExpression.  The expression and term do not have the same tn sizes.");
            }

            m_terms.push_back(std::make_unique<TermType>(term));
            return *this;
        }

        template <typename TermType>
        typename std::enable_if<std::is_base_of<ttnExpressionTermBase<T, backend>, TermType>::value, ttnExpression &>::type operator-=(const TermType &term)
        {
            if (m_size == 0)
            {
                m_size = term.size();
            }
            else
            {
                ASSERT(term.size() == m_size, "Cannot add term to ttnExpression.  The expression and term do not have the same tn sizes.");
            }

            term_type _term = std::make_unique<TermType>(term);
            _term->operator*=(T(-1.0));
            m_terms.push_back(std::move(_term));
            return *this;
        }

        ttnExpression &operator+=(const ttn<T, backend> &A)
        {
            return this->operator+=(ttn_scal_op<ttn<T, backend>>(A));
        }

        ttnExpression &operator-=(const ttn<T, backend> &A)
        {
            return this->operator-=(ttn_scal_op<ttn<T, backend>>(A));
        }

        // merge another expression's terms into this one -
        ttnExpression &operator+=(const ttnExpression &other)
        {
            if (m_size == 0)
            {
                m_size = other.m_size;
            }
            else
            {
                ASSERT(other.m_size == 0 || other.m_size == m_size, "Cannot add ttnExpression to ttnExpression.  The two expressions do not have the same tn sizes.");
            }
            for (auto &&term : other.m_terms)
            {
                m_terms.push_back(term->clone());
            }
            return *this;
        }

        ttnExpression &operator-=(const ttnExpression &other)
        {
            if (m_size == 0)
            {
                m_size = other.m_size;
            }
            else
            {
                ASSERT(other.m_size == 0 || other.m_size == m_size, "Cannot subtract ttnExpression from ttnExpression.  The two expressions do not have the same tn sizes.");
            }
            for (auto &&term : other.m_terms)
            {
                term_type _term = term->clone();
                _term->operator*=(T(-1.0));
                m_terms.push_back(std::move(_term));
            }
            return *this;
        }

        ttnExpression &operator*=(T coeff)
        {
            for (auto &&term : m_terms)
            {
                term->operator*=(coeff);
            }
            return *this;
        }

        ttnExpression &operator/=(T coeff)
        {
            for (auto &&term : m_terms)
            {
                term->operator/=(coeff);
            }
            return *this;
        }

        template <typename ttn_type>
        void evaluate(ttn_type &r)
        {
            // if the terms list is empty then we just clear the result tensor
            if (m_terms.size() == 0)
            {
                r.clear();
                return;
            }
            // if the terms list contains a single element then we check whether it is just a scalar operation in which case it is trivial
            else if (m_terms.size() == 1)
            {
                CALL_AND_HANDLE(helper::prepare_output_structure<ttn_type>::setup(r, m_terms, m_eval == eval_mode::als && m_als_guess == eval_mode::none), "Failed to evaluate ttn expression.");
                auto &&term = *(m_terms.begin());
                // scalar operation shortcut if eval_mode is exact
                if (term->is_contraction() || m_eval != eval_mode::exact)
                {
                    evaluate_expression(r);
                }
                else
                {
                    CALL_AND_HANDLE(term->evaluate_scalar_operation(r), "Failed to evaluate ttnExpression into ttn object.");
                }
            }
            else
            {
                CALL_AND_HANDLE(helper::prepare_output_structure<ttn_type>::setup(r, m_terms, m_eval == eval_mode::als && m_als_guess == eval_mode::none), "Failed to evaluate ttn expression.");
                evaluate_expression(r);
            }
        }

        // <this|other>
        T dot(const ttnExpression &other) const
        {
            std::vector<ttn<T, backend>> a_terms;
            std::vector<ttn<T, backend>> b_terms;
            materialise_terms(a_terms);
            other.materialise_terms(b_terms);

            if (a_terms.empty() || b_terms.empty())
            {
                return T(0);
            }

            matrix_element<T, backend> mel(a_terms[0]);
            T total(0);
            for (auto &&a : a_terms)
            {
                for (auto &&b : b_terms)
                {
                    total += mel(a, b);
                }
            }
            return total;
        }

        // ||expr|| = sqrt(<expr|expr>) 
        real_type norm() const
        {
            CALL_AND_RETHROW(return std::sqrt(std::abs(dot(*this))));
        }

        const eval_mode &mode() const { return m_eval; }
        eval_mode &mode() { return m_eval; }

        const size_type &nsweeps() const { return m_nsweeps; }
        size_type &nsweeps() { return m_nsweeps; }

        const real_type &tol() const { return m_tol; }
        real_type &tol() { return m_tol; }

        const size_type &nbond() const { return m_nbond; }
        size_type &nbond() { return m_nbond; }

        eval_mode &als_guess() { return m_als_guess; }
        const eval_mode &als_guess() const { return m_als_guess; }

        bool &full_contraction() { return m_full_contraction; }
        const bool &full_contraction() const { return m_full_contraction; }

        size_type &nthreads() { return m_nthreads; }
        const size_type &nthreads() const { return m_nthreads; }

        // Number of independent workers (decomposition engine + scratch + stream)
        // the per-node pass routines may be dispatched across.  Defaults to 1
        // (serial, byte-identical to before).  Kept distinct from nthreads(),
        // which drives the pairwise term-reduction dispatch.
        size_type &nworkers() { return m_nworkers; }
        const size_type &nworkers() const { return m_nworkers; }

        // expressions are generically time independent for ALS
        bool is_time_dependent() const { return false; }

        // number of terms in this expression
        size_type als_nterms() const { return static_cast<size_type>(m_terms.size()); }

        template <typename F>
        void als_for_each_term(F &&f) const
        {
            for (auto &&term : m_terms)
            {
                f(*term);
            }
        }

    protected:
        // Ensure at least max(1, m_nworkers) worker scratch sets exist.  Only ever
        // grows the vector, so worker 0's engine and buffers persist across
        // evaluations (their internal allocations are reused) exactly as the
        // single decomposition engine did before the per-worker replication.
        void ensure_workers()
        {
            size_type need = (m_nworkers < size_type(1) ? size_type(1) : m_nworkers);
            if (m_workers.size() < need)
            {
                m_workers.resize(need);
            }
        }

        worker_scratch &worker(size_type w) { return m_workers[w]; }
        const worker_scratch &worker(size_type w) const { return m_workers[w]; }

        // get each of the terms in the expression
        void materialise_terms(std::vector<ttn<T, backend>> &out) const
        {
            out.clear();
            out.reserve(m_terms.size());
            for (auto &&term : m_terms)
            {
                ttnExpression<T, backend> single;
                single.m_terms.push_back(term->clone());
                single.m_size = term->size();

                ttn<T, backend> t;
                single.evaluate(t);
                out.push_back(std::move(t));
            }
        }

        using side_scope = linalg::residency::current_side_scope<backend>;

        // The side a node's work runs on: the band rule of the result tree applied to the merged
        // (pre truncation) element count, with the node's current placement as the prior.
        template <typename ttn_type>
        linalg::residency::preference node_pref(const ttn_type &r, size_type ni, size_type count) const
        {
            return r.placement_for_count(count, r.node_preference(ni));
        }

        static size_type element_count(size_type hrank, const std::vector<size_type> &dims)
        {
            size_type n = hrank;
            for (auto d : dims){n *= d;}
            return n;
        }

        // Apply every operand tree's own placement policy before its nodes are read.
        void apply_operand_residency_policies() const
        {
            for (auto &&term : m_terms){term->apply_operand_residency_policy();}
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

        // returns this branch's merged hrank and fills resdimen / resshape with the merged child
        // dimensions and the full merged shape (the parent axis is not merged at the root).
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
                    // if is_root: leave resshape's last entry and res_hrank exactly as the first term set them
                }
            }
            return res_hrank;
        }

        // ``res`` is templated because it is now handed a ttn node's persistent rank 2 view
        // (from as_matrix()) as well as a plain matrix.  The only thing done to it here is the
        // shape preserving assignment at the end: the caller has already resized the node to
        // (prod(resdimen), res_hrank), which is exactly trans(temp1)'s shape.
        template <typename res_type>
        void evaluate_expression_exact_leaf(size_type ni, res_type &res, size_type w = 0)
        {
            worker_scratch &ws = worker(w);
            size_type skip = 0;
            std::vector<size_type> termSize;

            for (auto &&term : m_terms)
            {
                term->result_size(ni, termSize);
                size_type nelem = termSize[0] * termSize[1];

                ws.t1.resize(1, nelem);
                ws.t2.resize(1, nelem);
                ws.t3.resize(1, nelem);
                ws.mark_buffers_scratch();

                // evaluate the expression into t1
                CALL_AND_HANDLE(term->evaluate_leaf_node(ni, ws.t3, ws.t2, ws.t1), "Failed to evaluate tensor network expression at leaf node.");

                // now copy t1 into the correct location in the temp array
                linalg::backend_algebra<backend>::copy(ws.t1.buffer(), ws.t1.size(), ws.temp1.buffer() + skip);
                skip += nelem;
            }
            res = linalg::trans(ws.temp1);
        }

        template <typename ttn_type>
        void evaluate_exact_leaf(ttn_type &r, size_type ni)
        {
            std::vector<size_type> resdimen;
            size_type res_hrank = get_leaf_dimens(ni, resdimen);
            auto &rv = r[ni].dataview(0);

            // exact: the merged tensor is the final one, so one placement decision serves both
            side_scope _side(node_pref(r, ni, element_count(res_hrank, resdimen)));
            rv.reallocate(res_hrank, resdimen);
            rv.resize(res_hrank, resdimen);
            worker(0).temp1.resize(res_hrank, rv.dimen());
            worker(0).mark_buffers_scratch();

            evaluate_expression_exact_leaf(ni, rv.as_matrix(), 0);
            r.stamp_node(ni);
        }

        void evaluate_expression_exact_branch(linalg::reinterpreted_tensor<T, 2, backend> &r, const std::vector<size_type> &dest_dims, size_type ni, bool is_root)
        {
            r.fill_zeros();

            std::vector<size_type> termSize;
            std::vector<size_type> offset;

            for (auto &&term : m_terms)
            {
                term->result_size(ni, termSize);
                if (offset.empty())
                {
                    offset.assign(termSize.size(), 0);
                }

                term->evaluate_branch_node(ni, offset, dest_dims, r);

                size_type last = termSize.size() - 1;
                for (size_type d = 0; d < last; ++d)
                {
                    offset[d] += termSize[d];
                }
                if (!is_root)
                {
                    offset[last] += termSize[last];
                }
            }
        }

        template <typename ttn_type>
        void evaluate_exact_branch(ttn_type &r, size_type ni)
        {
            std::vector<size_type> resdimen;
            std::vector<size_type> resshape;
            auto &rv = r[ni].dataview(0);
            bool is_root = r[ni].is_root();

            size_type res_hrank = get_branch_dimens(ni, is_root, resdimen, resshape);

            side_scope _side(node_pref(r, ni, element_count(res_hrank, resdimen)));
            rv.reallocate(res_hrank, resdimen);
            rv.resize(res_hrank, resdimen);
            // evaluate_expression_exact_branch writes into its destination through the virtual
            // ttnExpressionTermBase::evaluate_branch_node interface (and, behind that, through
            // sop_ttn_contraction_branch).  Both are typed on the node's own rank 2 view, which
            // is what as_matrix() hands back; neither resizes it - the reallocate/resize pair
            // immediately above has already put the node at its final shape - and both reach the
            // destination only through fill_zeros()/buffer().
            evaluate_expression_exact_branch(rv.as_matrix(), resshape, ni, is_root);
            r.stamp_node(ni);
        }

        // Place the result tree the same way as the first operand tree that carries a placement
        // policy.  A multiset slice is a view of a ms_ttn that already owns the policy, so it is
        // left alone.
        template <typename ttn_type>
        void copy_operand_residency_policy(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                size_type threshold = 0;
                size_type return_threshold = 0;
                for (auto &&term : m_terms)
                {
                    if (term->operand_residency_policy(threshold, return_threshold))
                    {
                        r.gpu_threshold(threshold);
                        r.gpu_return_threshold(return_threshold);
                        return;
                    }
                }
            }
            else{(void)r;}
        }

        template <typename ttn_type>
        void evaluate_expression_exact(ttn_type &r)
        {
            copy_operand_residency_policy(r);
            apply_operand_residency_policies();

            // start off by resizing the working array so that it can store the maximum sized result
            resize_working();

            for (size_t ni = 0; ni < m_size; ++ni)
            {
                if (r[ni].is_leaf())
                {
                    evaluate_exact_leaf(r, ni);
                }
                else
                {
                    evaluate_exact_branch(r, ni);
                }
            }
        }

        void finalize_zipup_node(ttn_node_data<T, backend> &rv, ttn_node_data<T, backend> &merged, bool is_root, size_type ni, size_type w = 0)
        {
            std::vector<size_type> resdimen(merged.dims());
            if (is_root)
            {
                rv.reallocate(merged.hrank(), resdimen);
                rv.resize(merged.hrank(), resdimen);
                rv.as_matrix() = merged.as_matrix();
            }
            else
            {
                const auto &A = merged.as_matrix();
                linalg::matrix<T, backend> U, V;
                // The raw merged tensor's parent axis carries the operator bond as well as the
                // state bond, so A is routinely far wider than it is tall.  Only min(m, n)
                // singular triplets can be non-zero, so the decomposition is taken economy
                // sized: allocating V and the engine's scratch at n x n instead costs a factor
                // n/m more memory for no extra information.
                const size_type minmn = (A.shape(0) < A.shape(1) ? A.shape(0) : A.shape(1));
                U.resize(A.shape(0), minmn);
                V.resize(minmn, A.shape(1));
                worker_scratch &ws = worker(w);
                size_type chi = ws.decomp(A, U, V, ws.S, m_tol, m_nbond, false, orthogonality::truncation_mode::singular_values_truncation, false, true);
                ws.mark_buffers_scratch();

                rv.reallocate(chi, resdimen);
                rv.resize(chi, resdimen);
                rv.as_matrix() = U;
                m_carried[ni] = V;
            }
        }

        // Pairwise combination of terms in the expression, reducing the number of terms by a factor of 2 each time.
        template <typename ttn_type>
        void evaluate_expression_pairwise_reduce(ttn_type &r, eval_mode reduce_mode)
        {
            std::vector<term_type> current;
            for (auto &&term : m_terms)
            {
                current.push_back(term->clone());
            }

            std::deque<ttn<T, backend>> temporaries;

            while (current.size() > 2)
            {
                size_type npairs = current.size() / 2;
                bool odd_leftover = (current.size() % 2) != 0;

                size_type base = temporaries.size();
                for (size_type i = 0; i < npairs; ++i)
                {
                    temporaries.emplace_back();
                }

                std::vector<ttnExpression<T, backend>> pair_exprs(npairs);
                for (size_type i = 0; i < npairs; ++i)
                {
                    pair_exprs[i].m_size = m_size;
                    pair_exprs[i].m_eval = reduce_mode;
                    pair_exprs[i].m_nbond = m_nbond;
                    pair_exprs[i].m_tol = m_tol;
                    pair_exprs[i].m_full_contraction = true; // defensive - size()==2 already forces this
                    pair_exprs[i].m_terms.push_back(std::move(current[2 * i]));
                    pair_exprs[i].m_terms.push_back(std::move(current[2 * i + 1]));
                }

                CALL_AND_HANDLE(
                    dispatch_work_items<backend>(npairs, nthreads(), 0, [&](size_type i, size_type)
                    {
                        pair_exprs[i].evaluate(temporaries[base + i]);
                    }),
                    "Failed to evaluate a pairwise sub-expression.");

                std::vector<term_type> next(npairs + (odd_leftover ? 1 : 0));
                for (size_type i = 0; i < npairs; ++i)
                {
                    next[i] = std::make_unique<ttn_scal_op<ttn<T, backend>>>(temporaries[base + i], T(1.0));
                }
                if (odd_leftover)
                {
                    next.back() = std::move(current.back());
                }
                current = std::move(next);
            }

            ttnExpression<T, backend> final_expr;
            final_expr.m_size = m_size;
            final_expr.m_eval = reduce_mode;
            final_expr.m_nbond = m_nbond;
            final_expr.m_tol = m_tol;
            final_expr.m_full_contraction = true;
            for (auto &&term : current)
            {
                final_expr.m_terms.push_back(std::move(term));
            }
            CALL_AND_HANDLE(final_expr.evaluate(r), "Failed to evaluate the fully pairwise-reduced expression.");
        }

        // Zipup / CBC pass A for a single node.  Reads m_carried[child] (written
        // by the node's children, which have larger ids and so are processed
        // first in the reverse-id loop) and writes r[ni] and m_carried[ni]; it
        // touches no other node's slots.  All scratch is taken from worker w, so
        // distinct nodes evaluated on distinct workers cannot race.  This is the
        // unit a wavefront scheduler dispatches; the serial driver below calls it
        // with worker 0.
        template <typename ttn_type>
        void zipup_node(ttn_type &r, size_type ni, size_type w = 0)
        {
            bool is_root = r[ni].is_root();
            bool is_leaf = r[ni].is_leaf();
            auto &rv = r[ni].dataview(0);

            // the whole node - merge, child factors, decomposition and the stores into r[ni] and
            // m_carried[ni] - runs on the side the merged size calls for
            side_scope _side(node_pref(r, ni, merged_element_count(ni, is_leaf, is_root)));

            ttn_node_data<T, backend> merged;
            CALL_AND_HANDLE(build_raw_merge_node(ni, is_leaf, is_root, merged, w), "Failed to build the raw merged tensor for zipup.");

            if (is_leaf)
            {
                // a leaf has no children, so there is nothing to contract child factors into
                finalize_zipup_node(rv, merged, is_root, ni, w);
            }
            else
            {
                size_type nmodes_ni = merged.nmodes();
                std::vector<const linalg::matrix<T, backend> *> child_factors(nmodes_ni, nullptr);
                bool any_factor = false;
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    size_type child_id = r[ni][c].id();
                    if (m_carried[child_id].size() > 0)
                    {
                        child_factors[c] = &m_carried[child_id];
                        any_factor = true;
                    }
                }

                if (any_factor)
                {
                    ttn_node_data<T, backend> contracted = ttn_algebra_detail::apply_child_factors(merged, child_factors);
                    finalize_zipup_node(rv, contracted, is_root, ni, w);
                }
                else
                {
                    finalize_zipup_node(rv, merged, is_root, ni, w);
                }
            }
            r.stamp_node(ni);
        }

        template <typename ttn_type>
        void evaluate_expression_zipup(ttn_type &r)
        {
            if (!m_full_contraction && m_terms.size() > 2)
            {
                CALL_AND_HANDLE(evaluate_expression_pairwise_reduce(r, eval_mode::zipup), "Failed to evaluate ttn expression via pairwise term reduction.");
                return;
            }

            copy_operand_residency_policy(r);
            apply_operand_residency_policies();
            zipup_sweep(r);
        }

        // The zipup pass proper (CBC pass A), on operand trees that are already placed.
        template <typename ttn_type>
        void zipup_sweep(ttn_type &r)
        {
            resize_working();
            m_carried.clear();
            m_carried.resize(m_size);

            // Serial (single-worker) driver.  A wavefront scheduler would replace
            // this loop with a level-synchronous dispatch of zipup_node across
            // workers; the bottom-up (reverse-id) order is the only ordering the
            // per-node routine relies on.
            for (size_t ii = m_size; ii-- > 0;)
            {
                zipup_node(r, static_cast<size_type>(ii), 0);
            }
        }

        // The element count of the raw merged tensor of a node, before any truncation.
        size_type merged_element_count(size_type ni, bool is_leaf, bool is_root) const
        {
            std::vector<size_type> resdimen;
            std::vector<size_type> resshape;
            size_type res_hrank = is_leaf ? get_leaf_dimens(ni, resdimen) : get_branch_dimens(ni, is_root, resdimen, resshape);
            return element_count(res_hrank, resdimen);
        }

        void build_raw_merge_node(size_type ni, bool is_leaf, bool is_root, ttn_node_data<T, backend> &merged, size_type w = 0)
        {
            std::vector<size_type> resdimen;
            if (is_leaf)
            {
                size_type res_hrank = get_leaf_dimens(ni, resdimen);
                worker(w).temp1.resize(res_hrank, resdimen[0]);
                worker(w).mark_buffers_scratch();

                merged.reallocate(res_hrank, resdimen);
                merged.resize(res_hrank, resdimen);
                CALL_AND_HANDLE(evaluate_expression_exact_leaf(ni, merged.as_matrix(), w), "Failed to build the raw merged leaf tensor.");
            }
            else
            {
                std::vector<size_type> resshape;
                size_type res_hrank = get_branch_dimens(ni, is_root, resdimen, resshape);

                merged.reallocate(res_hrank, resdimen);
                merged.resize(res_hrank, resdimen);
                // see evaluate_exact_branch: the destination is the node's own rank 2 view.
                CALL_AND_HANDLE(evaluate_expression_exact_branch(merged.as_matrix(), resshape, ni, is_root), "Failed to build the raw merged branch tensor.");
            }
        }

        // CBC pass B for a single (non-leaf) node.  Reads m_carried[*] (read-only)
        // and m_downward[ni]; writes m_downward[child] for each child mode of ni.
        // Since the writes target the children's disjoint downward slots and all
        // scratch is taken from worker w, distinct parents on distinct workers do
        // not race.  The per-child-mode loop is itself an independent axis of
        // concurrency (each k writes a different child slot) that a scheduler may
        // later exploit; for now it runs serially on the one worker.
        template <typename ttn_type>
        void cbc_pass_b_node(ttn_type &r, size_type ni, size_type w = 0)
        {
            worker_scratch &ws = worker(w);
            bool is_root = r[ni].is_root();

            side_scope _side(node_pref(r, ni, merged_element_count(ni, false, is_root)));

            ttn_node_data<T, backend> merged;
            CALL_AND_HANDLE(build_raw_merge_node(ni, false, is_root, merged, w), "Failed to build the raw merged tensor for CBC pass B.");

            size_type nmodes_ni = merged.nmodes();
            for (size_type k = 0; k < nmodes_ni; ++k)
            {
                // every child *except* k contributes its own Pass-A factor
                std::vector<const linalg::matrix<T, backend> *> child_factors(nmodes_ni, nullptr);
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    if (c == k)
                    {
                        continue;
                    }
                    size_type child_id = r[ni][c].id();
                    if (m_carried[child_id].size() > 0)
                    {
                        child_factors[c] = &m_carried[child_id];
                    }
                }

                ttn_node_data<T, backend> cur;
                CALL_AND_HANDLE(cur = ttn_algebra_detail::apply_child_factors(merged, child_factors), "Failed to fold sibling factors into the merged tensor in CBC pass B.");

                if (!is_root)
                {
                    const auto &Lp = m_downward[ni];
                    ASSERT(Lp.shape(0) == cur.hrank(), "Failed to evaluate CBC pass B.  The downward factor's row count does not match the merged tensor's parent axis size.");

                    ws.b_folded.resize(cur.dimen(), Lp.shape(1));
                    ws.mark_buffers_scratch();
                    CALL_AND_HANDLE(ws.b_folded = cur.as_matrix() * Lp, "Failed to contract the parent's downward factor into the merged tensor in CBC pass B.");

                    std::vector<size_type> curdims(cur.dims());
                    ttn_node_data<T, backend> next;
                    next.reallocate(Lp.shape(1), curdims);
                    next.resize(Lp.shape(1), curdims);
                    CALL_AND_HANDLE(next.as_matrix() = ws.b_folded, "Failed to store the parent-contracted tensor in CBC pass B.");
                    cur = std::move(next);
                }

                size_type child_id = r[ni][k].id();
                CALL_AND_HANDLE(
                    (orthogonality::root_to_leaf_decomposition_engine<T, backend>::evaluate(ws.decomp, cur, ws.b_U, m_downward[child_id], ws.S, ws.b_tm, k, m_tol, m_nbond, false, orthogonality::truncation_mode::singular_values_truncation, false, true)),
                    "Failed to decompose the merged tensor toward a child node in CBC pass B.");
                ws.mark_buffers_scratch();
            }
        }

        // CBC second pass
        template <typename ttn_type>
        void evaluate_expression_cbc_pass_b(ttn_type &r)
        {
            m_downward.clear();
            m_downward.resize(m_size);

            // Serial (single-worker) top-down driver.  A wavefront scheduler would
            // replace this ascending-id loop with a level-synchronous dispatch of
            // cbc_pass_b_node across workers.
            for (size_t ii = 0; ii < m_size; ++ii)
            {
                size_type ni = static_cast<size_type>(ii);
                if (r[ni].is_leaf())
                {
                    continue;
                }
                cbc_pass_b_node(r, ni, 0);
            }
        }

        // CBC pass C for a single node.  Reads m_cbc_remainder[child] (written by
        // ni's children, which have larger ids and so are already done in the
        // reverse-id loop) and m_downward[ni] (read-only); writes r[ni] and
        // m_cbc_remainder[ni].  Touches no other node's slots and uses only
        // worker w's scratch, so distinct nodes on distinct workers do not race.
        template <typename ttn_type>
        void cbc_pass_c_node(ttn_type &r, size_type ni, size_type w = 0)
        {
            worker_scratch &ws = worker(w);
            bool is_root = r[ni].is_root();
            bool is_leaf = r[ni].is_leaf();
            auto &rv = r[ni].dataview(0);

            side_scope _side(node_pref(r, ni, merged_element_count(ni, is_leaf, is_root)));

            ttn_node_data<T, backend> merged;
            CALL_AND_HANDLE(build_raw_merge_node(ni, is_leaf, is_root, merged, w), "Failed to build the raw merged tensor for CBC pass C.");

            ttn_node_data<T, backend> contracted;
            const ttn_node_data<T, backend> *Wp = &merged;
            if (!is_leaf)
            {
                size_type nmodes_ni = merged.nmodes();
                std::vector<const linalg::matrix<T, backend> *> child_factors(nmodes_ni, nullptr);
                bool any_factor = false;
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    size_type child_id = r[ni][c].id();
                    if (m_cbc_remainder[child_id].size() > 0)
                    {
                        child_factors[c] = &m_cbc_remainder[child_id];
                        any_factor = true;
                    }
                }
                if (any_factor)
                {
                    CALL_AND_HANDLE(contracted = ttn_algebra_detail::apply_child_factors(merged, child_factors), "Failed to fold child factors into the merged tensor in CBC pass C.");
                    Wp = &contracted;
                }
            }
            const ttn_node_data<T, backend> &W = *Wp;
            std::vector<size_type> resdimen(W.dims());

            if (is_root)
            {

                rv.reallocate(W.hrank(), resdimen);
                rv.resize(W.hrank(), resdimen);
                CALL_AND_HANDLE(rv.as_matrix() = W.as_matrix(), "Failed to store the root tensor in CBC pass C.");
                r.stamp_node(ni);
                return;
            }

            // Eq. 12: take the parent-facing axis from raw down to its already-fixed chi.
            const auto &Lp = m_downward[ni];
            ASSERT(Lp.shape(0) == W.hrank(), "Failed to evaluate CBC pass C.  The downward factor's row count does not match the merged tensor's parent axis size.");
            ws.c_Smat.resize(W.dimen(), Lp.shape(1));
            CALL_AND_HANDLE(ws.c_Smat = W.as_matrix() * Lp, "Failed to contract the downward factor into the merged tensor in CBC pass C.");

            const size_type minmn = (ws.c_Smat.shape(0) < ws.c_Smat.shape(1) ? ws.c_Smat.shape(0) : ws.c_Smat.shape(1));
            ws.c_Q.resize(ws.c_Smat.shape(0), minmn);
            ws.c_V.resize(minmn, ws.c_Smat.shape(1));
            ws.mark_buffers_scratch();
            size_type chi;
            CALL_AND_HANDLE(chi = ws.decomp(ws.c_Smat, ws.c_Q, ws.c_V, ws.S, real_type(0), size_type(0), false, orthogonality::truncation_mode::singular_values_truncation, false, true), "Failed to isometrise the node tensor in CBC pass C.");
            ws.mark_buffers_scratch();

            rv.reallocate(chi, resdimen);
            rv.resize(chi, resdimen);
            CALL_AND_HANDLE(rv.as_matrix() = ws.c_Q, "Failed to store the isometric node tensor in CBC pass C.");

            // Eq. 14: the factor handed to ni's own parent, in the (new, old) orientation
            // apply_child_factors demands.
            m_cbc_remainder[ni].resize(chi, W.hrank());
            CALL_AND_HANDLE(m_cbc_remainder[ni] = linalg::adjoint(ws.c_Q) * W.as_matrix(), "Failed to evaluate the projected subsystem tensor in CBC pass C.");
            r.stamp_node(ni);
        }

        // CBC Pass 3 leaves to root
        template <typename ttn_type>
        void evaluate_expression_cbc_pass_c(ttn_type &r)
        {
            m_cbc_remainder.clear();
            m_cbc_remainder.resize(m_size);

            // Serial (single-worker) bottom-up driver.  A wavefront scheduler would
            // replace this reverse-id loop with a level-synchronous dispatch of
            // cbc_pass_c_node across workers.
            for (size_t ii = m_size; ii-- > 0;)
            {
                cbc_pass_c_node(r, static_cast<size_type>(ii), 0);
            }
        }

        // Cholesky-Based Compression (Milbradt, Sun, Mendl, Gray & Chan, arXiv:2601.19650, Sec. III.B)
        template <typename ttn_type>
        void evaluate_expression_cbc(ttn_type &r)
        {
            if (!m_full_contraction && m_terms.size() > 2)
            {
                CALL_AND_HANDLE(evaluate_expression_pairwise_reduce(r, eval_mode::cbc), "Failed to evaluate ttn expression via pairwise term reduction.");
                return;
            }

            copy_operand_residency_policy(r);
            apply_operand_residency_policies();

            CALL_AND_HANDLE(zipup_sweep(r), "Failed to evaluate CBC pass A.");
            CALL_AND_HANDLE(evaluate_expression_cbc_pass_b(r), "Failed to evaluate CBC pass B.");
            CALL_AND_HANDLE(evaluate_expression_cbc_pass_c(r), "Failed to evaluate CBC pass C.");
        }

        // ALS does not work for multiset ttn slices
        template <typename ttn_type>
        void evaluate_expression_als(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                if (m_als_guess == eval_mode::zipup)
                {
                    evaluate_expression_zipup(r);
                }
                else if (m_als_guess == eval_mode::cbc)
                {
                    evaluate_expression_cbc(r);
                }
                copy_operand_residency_policy(r);

                als<T, backend> sweep(r, *this);
                for (size_type i = 0; i < m_nsweeps; ++i)
                {
                    CALL_AND_HANDLE(sweep(r, *this), "Failed to perform ALS sweep.");
                }
            }
            else
            {
                RAISE_EXCEPTION("ALS evaluation mode is only supported when evaluating into a plain ttn object (not a multiset ttn slice).");
            }
        }

        template <typename ttn_type>
        void evaluate_expression(ttn_type &r)
        {
            // Make sure at least worker 0 (and, when requested, the full set of
            // workers) exists before any per-node routine indexes into it.
            ensure_workers();
            switch (m_eval)
            {
            case eval_mode::exact:
                evaluate_expression_exact(r);
                break;
            case eval_mode::zipup:
                evaluate_expression_zipup(r);
                break;
            case eval_mode::als:
                evaluate_expression_als(r);
                break;
            case eval_mode::cbc:
                evaluate_expression_cbc(r);
                break;
            default:
                RAISE_EXCEPTION("Invalid evaluation type for ttnExpression.");
            }
        }

    protected:
        void resize_working()
        {
            size_type max_dimen = 0;
            size_type max_leaf_term_dimen = 0;
            for (size_t ni = 0; ni < m_size; ++ni)
            {
                std::vector<size_type> resSize;
                std::vector<size_type> termSize;

                for (auto &&term : m_terms)
                {
                    term->result_size(ni, termSize);
                    if (term->is_leaf_node(ni))
                    {
                        ASSERT(termSize.size() == 2, "Invalid size array from leaf node.");
                        size_type td = termSize[0] * termSize[1];
                        if (td > max_leaf_term_dimen)
                        {
                            max_leaf_term_dimen = td;
                        }
                    }
                    if (resSize.size() == 0)
                    {
                        resSize = termSize;
                    }
                    else
                    {
                        ASSERT(resSize.size() == termSize.size(), "Failed to evaluate ttn expression the terms do not all have compatible dimensions");
                        if (term->is_leaf_node(ni))
                        {
                            ASSERT(termSize[0] == resSize[0], "Different terms have different physical Hilbert space dimensions.");
                            resSize[1] += termSize[1];
                        }
                        else
                        {
                            for (size_type i = 0; i < termSize.size(); ++i)
                            {
                                resSize[i] += termSize[i];
                            }
                        }
                    }
                }
                size_type dimen = 1;
                for (size_type i = 0; i < resSize.size(); ++i)
                {
                    dimen *= resSize[i];
                }
                if (dimen > max_dimen)
                {
                    max_dimen = dimen;
                }
            }

            // Every worker that may be dispatched needs its own staging buffers at
            // the tree-wide maximum sizes; with the default single worker this is
            // exactly the one set of buffers resized before.
            ensure_workers();
            CALL_AND_HANDLE(m_temp2.resize(1, max_dimen), "Failed to resize working array.");
            for (auto &ws : m_workers)
            {
                CALL_AND_HANDLE(ws.temp1.resize(1, max_dimen), "Failed to resize working array.");
                CALL_AND_HANDLE(ws.t1.resize(1, max_leaf_term_dimen), "Failed to resize working array.");
                CALL_AND_HANDLE(ws.t2.resize(1, max_leaf_term_dimen), "Failed to resize working array.");
                CALL_AND_HANDLE(ws.t3.resize(1, max_leaf_term_dimen), "Failed to resize working array.");
                ws.mark_buffers_scratch();
            }
            linalg::residency::mark_scratch<backend>(m_temp2);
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

namespace ttns
{

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator+(const ttns::ttnExpression<T, backend> &lhs, const ttns::ttnExpression<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result += rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator+(const ttns::ttnExpression<T, backend> &lhs, const ttns::ttn<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result += rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator+(const ttns::ttn<T, backend> &lhs, const ttns::ttnExpression<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result += rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator+(const ttns::ttn<T, backend> &lhs, const ttns::ttn<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result += rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator-(const ttns::ttnExpression<T, backend> &lhs, const ttns::ttnExpression<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result -= rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator-(const ttns::ttnExpression<T, backend> &lhs, const ttns::ttn<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result -= rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator-(const ttns::ttn<T, backend> &lhs, const ttns::ttnExpression<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result -= rhs;
    return result;
}

template <typename T, typename backend>
ttns::ttnExpression<T, backend> operator-(const ttns::ttn<T, backend> &lhs, const ttns::ttn<T, backend> &rhs)
{
    ttns::ttnExpression<T, backend> result;
    result += lhs;
    result -= rhs;
    return result;
}

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_HPP_
