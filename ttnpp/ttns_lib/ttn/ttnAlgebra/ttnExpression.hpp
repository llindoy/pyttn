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
            default:
                linalg::backend_algebra<backend>::set_tensor_block(src, src_dims.data(), dest, dest_dims.data(), skip.data(), D);
            }
        }
        // whether a result type records an orthogonality centre of its own (a plain ttn does, a
        // multiset slice does not)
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

        virtual void evaluate_leaf_node(size_type node_index, linalg::matrix<T, backend> &temp, linalg::matrix<T, backend> &_HA, linalg::matrix<T, backend> &r) = 0;
        virtual void evaluate_branch_node(size_type node_index, const std::vector<size_type> &offset, const std::vector<size_type> &dest_dims, linalg::reinterpreted_tensor<T, 2, backend> &r) = 0;

        // One nonzero block of a branch node's result: the node tensor, scaled by coeff, at operator
        // index o[i] on each child axis and o[N] on the parent, where evaluate_branch_node would
        // scatter it.
        struct branch_block
        {
            std::vector<size_type> o;
            T coeff;
        };

        // The blocks of this term's result at a branch node and the node tensor's dimensions (children then
        // rank).  Returns false when the term cannot list them, and the raw scatter is used instead.
        virtual bool branch_blocks(size_type /*node_index*/, std::vector<branch_block> & /*blocks*/, std::vector<size_type> & /*Adims*/) const { return false; }

        // The node tensor at a branch node, transposed so that its rank axis comes first.
        virtual void branch_state_transposed(size_type /*node_index*/, linalg::matrix<T, backend> & /*At*/) const { RAISE_EXCEPTION("This term type does not list its branch blocks."); }
        virtual void result_size(size_type node_index, std::vector<size_type> &size) const = 0;
        virtual size_type size() const = 0;

        virtual bool valid_topology(const ttn<T, backend> &o) const = 0;
        virtual bool valid_topology(const multiset_ttn_slice<T, backend, false> &o) const = 0;
        virtual bool valid_topology(const multiset_ttn_slice<T, backend, true> &o) const = 0;

        virtual bool valid_topology_and_dimensions(const ttn<T, backend> &o) const = 0;
        virtual bool valid_topology_and_dimensions(const multiset_ttn_slice<T, backend, false> &o) const = 0;


        virtual bool residency_policy(size_type &, size_type &) const { return false; }
        virtual void apply_residency_policy() const {}

        virtual bool is_node_active(size_type /*node_index*/) const { return true; }

        virtual size_type hrank(size_type /*node_index*/) const { RAISE_EXCEPTION("This term type does not support the active-node restriction."); }

        virtual void copy_node(size_type /*node_index*/, ttn<T, backend> & /*r*/) const { RAISE_EXCEPTION("This term type does not support the active-node restriction."); }
        virtual void copy_node(size_type /*node_index*/, multiset_ttn_slice<T, backend, false> & /*r*/) const { RAISE_EXCEPTION("This term type does not support the active-node restriction."); }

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

        bool is_leaf_node(size_type node_index) const override{return m_ttn_ref[node_index].is_leaf();}

        void setup_output_network_topology(ttn<T, backend> &o) const override
        {
            if (!this->valid_topology(o))
            {
                o.construct_structure(m_ttn_ref);
                o.copy_mode_structure(m_ttn_ref);
            }
        }
        size_type als_ket_hrank(size_type node_index) const override { return m_ttn_ref[node_index].dataview(0).hrank(); }
        size_type hrank(size_type node_index) const override { return m_ttn_ref[node_index].dataview(0).hrank(); }

        bool residency_policy(size_type &threshold, size_type &return_threshold) const override
        {
            threshold = m_ttn_ref.gpu_threshold();
            return_threshold = m_ttn_ref.gpu_return_threshold();
            return true;
        }

        void apply_residency_policy() const override { m_ttn_ref.apply_residency_policy(); }

        void copy_node(size_type node_index, ttn<T, backend> &r) const override
        {
            const auto &a = m_ttn_ref[node_index].dataview(0);
            auto &rv = r[node_index].dataview(0);
            // resize, never reallocate: a result tree that arrived with spare bond capacity keeps it
            rv.resize(a.hrank(), a.dims());
            rv.as_matrix() = a.as_matrix();
        }
        void copy_node(size_type node_index, multiset_ttn_slice<T, backend, false> &r) const override
        {
            const auto &a = m_ttn_ref[node_index].dataview(0);
            auto &rv = r[node_index].dataview(0);
            // resize, never reallocate: a result tree that arrived with spare bond capacity keeps it
            rv.resize(a.hrank(), a.dims());
            rv.as_matrix() = a.as_matrix();
        }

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

        void set_active_mask(std::vector<bool> mask) { m_active = std::move(mask); }

        bool is_node_active(size_type node_index) const override{return m_active.empty() || m_active[node_index];}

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
                if (op[ind].is_identity_spf()){HA[ind] += a.as_matrix();}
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
            if (m_includes_constant && !identity_added){HA[op.nterms()] = a.as_matrix();}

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
            CALL_AND_HANDLE((sop_ttn_contraction_engine<T, backend>::sop_ttn_contraction_branch(cinf, a, r, m_includes_constant, m_operator.Eshift(), this->m_coeff, dest_dims, offset)),"Failed to evaluate sop ttn contraction at branch node.");
        }

        using branch_block = typename ttnExpressionTermBase<T, backend>::branch_block;

        // The blocks sop_ttn_contraction_branch scatters, listed with the same indices and
        // coefficients, over both sections of the node's operator.
        bool branch_blocks(size_type node_index, std::vector<branch_block> &blocks, std::vector<size_type> &Adims) const override
        {
            const auto &cinf = m_operator.contraction_info()[node_index];
            const auto &op = cinf();
            const auto &a = m_ttn_ref[node_index].dataview(0);

            const size_type N = cinf.size();
            Adims.resize(N + 1);
            for (size_type i = 0; i < N; ++i){Adims[i] = a.dim(i);}
            Adims[N] = a.hrank();

            // the identity operator's index along each child bond, or one past the end when the child
            // has the identity appended as an extra channel
            std::vector<size_type> idind(N);
            for (size_type i = 0; i < N; ++i)
            {
                idind[i] = cinf[i]().nterms();
                for (size_type ind = 0; ind < cinf[i]().nterms(); ++ind)
                {
                    if (cinf[i]().is_identity_spf_at(ind)){idind[i] = ind; break;}
                }
            }
            const bool is_root = cinf.is_root();
            const bool identity_added = (m_includes_constant && !is_root) ? node_has_identity(op) : false;

            blocks.clear();
            auto push = [&](const std::vector<size_type> &opind, T c){blocks.push_back(branch_block{opind, c});};
            std::vector<size_type> opind(N + 1);

            // The dense section, occupying indices [0, dense_width) of this node's operator bond and
            // indexed by the child index grid (child 0 slowest), exactly as add_dense_block scatters it.
            const size_type dw = op.dense_width();
            if (dw > 0)
            {
                const auto &nd = op.dense_tensor();
                const auto &dims = op.dense_child_dims();
                if (dims.size() != N){return false;}
                const size_type nrows = nd.shape(0);

                // the coefficients live on the device for a device backend, and the block list is host side
                const T *ndbuf = nullptr;
                linalg::matrix<T, linalg::blas_backend> dhost;
                if constexpr (std::is_same<backend, linalg::blas_backend>::value){ndbuf = nd.buffer();}
                else
                {
                    dhost = linalg::matrix<T, linalg::blas_backend>(nd);
                    ndbuf = dhost.buffer();
                }

                const T drcoeff = is_root ? this->m_coeff : T(1.0);
                blocks.reserve(nrows * dw);
                for (size_type flat = 0; flat < nrows; ++flat)
                {
                    size_type rem = flat;
                    for (size_type i = N; i-- > 0;)
                    {
                        opind[i] = rem % dims[i];
                        rem /= dims[i];
                    }
                    const T *wrow = ndbuf + flat * dw;
                    for (size_type o = 0; o < dw; ++o)
                    {
                        const T c = drcoeff * wrow[o];
                        if (c == T(0)){continue;}
                        opind[N] = o;
                        push(opind, c);
                    }
                }
            }

            for (size_type ind = dw; ind < op.nterms(); ++ind)
            {
                opind[N] = ind;
                T rcoeff = 1;
                if (is_root){rcoeff *= this->m_coeff * op[ind].coeff();}
                if (op[ind].is_identity_spf())
                {
                    std::copy_n(idind.begin(), N, opind.begin());
                    push(opind, rcoeff);
                }
                else
                {
                    for (size_type ri = 0; ri < op[ind].nspf_terms(); ++ri)
                    {
                        std::copy_n(idind.begin(), N, opind.begin());
                        for (const auto &sp : op[ind].spf_indexing()[ri]){opind[sp[0]] = sp[1];}
                        push(opind, rcoeff * op[ind].spf_coeff(ri));
                    }
                }
            }
            if (m_includes_constant && !is_root && !identity_added)
            {
                std::copy_n(idind.begin(), N, opind.begin());
                opind[N] = op.nterms();
                push(opind, T(1));
            }
            if (is_root && m_includes_constant)
            {
                std::copy_n(idind.begin(), N, opind.begin());
                opind[N] = 0;
                push(opind, this->m_coeff * m_operator.Eshift());
            }
            return true;
        }

        void branch_state_transposed(size_type node_index, linalg::matrix<T, backend> &At) const override
        {
            const auto &a = m_ttn_ref[node_index].dataview(0);
            At.resize(a.as_matrix().shape(1), a.as_matrix().shape(0));
            CALL_AND_HANDLE(At = linalg::trans(a.as_matrix()), "Failed to transpose the node tensor.");
        }

        void result_size(size_type node_index, std::vector<size_type> &size) const override
        {
            const auto &cinf = m_operator.contraction_info();
            const auto &a = m_ttn_ref[node_index].dataview(0);
            const auto &op = cinf[node_index];
            bool is_root = m_ttn_ref[node_index].is_root();

            size.resize(a.nmodes() + 1);
            size_type ophrank = op().nterms();
            if (m_includes_constant){ophrank += node_has_identity(op()) ? 0 : 1;}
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
                    size_type opmode_dim = op[cind]().nterms();
                    if (m_includes_constant){opmode_dim += node_has_identity(op[cind]()) ? 0 : 1;}
                    // work out the bond dimensions pointing to each of the children nodes
                    size[cind] = a.dim(cind) * (opmode_dim);
                }

                size[a.nmodes()] = a.hrank() * ophrank;
            }
        }

        bool is_contraction() const override { return true; }

        std::unique_ptr<ttnExpressionTermBase<T, backend>> clone() const override{return std::make_unique<sop_ttn_contraction<ttn_type>>(*this);}

        size_type als_nterms(size_type node_index) const override{return m_operator.contraction_info()[node_index]().nterms();}

        void als_update_env_up(size_type node_index, const als_hnode &trial_node, als_slice_type env, als_buffer_type &buffer) override
        {
            using spo_core = single_particle_operator_engine<T, backend>;
            const auto &cinf = m_operator.contraction_info();
            CALL_AND_HANDLE((spo_core::evaluate(m_operator, cinf[node_index], trial_node, m_ttn_ref[node_index], env, buffer)),"Failed to evaluate ALS single particle operator environment update (sop_ttn_contraction term).");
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
            CALL_AND_HANDLE((mfo_core::_evaluate_term(cinf_node(), cinf_p(), mode, B, A, buffer, env)),"Failed to evaluate ALS mean field operator environment update (sop_ttn_contraction term).");
        }

        void als_env_tensor(size_type node_index, const als_hnode &trial_node, als_slice_type env, const als_buffer_type &buffer, linalg::matrix<T, backend> &result) const override
        {
            const auto &cinf_full = m_operator.contraction_info();
            const auto &cinf = cinf_full[node_index]();
            const auto &A = m_ttn_ref[node_index].dataview(0);
            T Eshift = m_includes_constant ? m_operator.Eshift() : T(0.0);

            linalg::matrix<T, backend> contrib(result.shape(0), result.shape(1));

            if (trial_node.is_leaf())
            {
                CALL_AND_HANDLE((site_action_leaf_helper::evaluate(A.as_matrix(), env(), cinf, m_operator.mode_operators(), Eshift, buffer, contrib, false)),"Failed to evaluate ALS environment tensor at leaf node (sop_ttn_contraction term).");
            }
            else
            {
                const auto &B = trial_node.dataview(0);
                CALL_AND_HANDLE((site_action_branch_helper::evaluate(A, B, env, cinf, Eshift, buffer, contrib)),"Failed to evaluate ALS environment tensor at branch node (sop_ttn_contraction term).");
            }
            result += this->m_coeff * contrib;
        }

    protected:
        template <typename ntype>
        static inline bool node_has_identity(const ntype &op)
        {
            bool has_identity = false;
            for (size_t ind = 0; ind < op.nterms(); ++ind){if (op.is_identity_spf_at(ind)){has_identity = true;}}
            return has_identity;
        }

    protected:
        const op_type &m_operator;
        bool m_includes_constant;
        std::vector<bool> m_active;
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

        using branch_block = typename ttnExpressionTermBase<T, backend>::branch_block;

        // the whole node tensor is one block at the start of every axis, scaled only at the root
        bool branch_blocks(size_type node_index, std::vector<branch_block> &blocks, std::vector<size_type> &Adims) const override
        {
            this->result_size(node_index, Adims);
            T c = m_ttn_ref[node_index].is_root() ? this->m_coeff : T(1.0);
            blocks.assign(1, branch_block{std::vector<size_type>(Adims.size(), 0), c});
            return true;
        }

        void branch_state_transposed(size_type node_index, linalg::matrix<T, backend> &At) const override
        {
            const auto &a = m_ttn_ref[node_index].dataview(0);
            At.resize(a.as_matrix().shape(1), a.as_matrix().shape(0));
            CALL_AND_HANDLE(At = linalg::trans(a.as_matrix()), "Failed to transpose the node tensor.");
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

        void als_update_env_up(size_type node_index, const als_hnode &trial_node, als_slice_type env, als_buffer_type &buffer) override
        {
            const auto &B = trial_node.dataview(0);
            const auto &A = m_ttn_ref[node_index].dataview(0);
            if (trial_node.is_leaf()){CALL_AND_HANDLE(env().spf_id() = linalg::adjoint(B.as_matrix()) * A.as_matrix(), "Failed to evaluate ALS identity spf at leaf node (ttn_scal_op term).");}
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
            CALL_AND_HANDLE((mfo_core::_evaluate_term(trivial_cinf, trivial_cinf, mode, B, A, buffer, env)),"Failed to evaluate ALS identity mf at node (ttn_scal_op term).");
        }

        void als_env_tensor(size_type node_index, const als_hnode &trial_node, als_slice_type env, const als_buffer_type &/*buffer*/, linalg::matrix<T, backend> &result) const override
        {
            const auto &A = m_ttn_ref[node_index].dataview(0);
            if (trial_node.is_leaf()){result += this->m_coeff * (A.as_matrix() * linalg::trans(env().mf_id()));}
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
                    for (auto &&term : terms){ASSERT(term->valid_topology_and_dimensions(o), "Cannot fit ttnExpression to the provided ttn trial for eval_mode::als (als_guess is eval_mode::none, so the trial's own topology and physical dimensions must already match every term).");}
                    return;
                }
                size_type index = 0;
                for (auto &&term : terms)
                {
                    if (index == 0){term->setup_output_network_topology(o);}
                    else{ASSERT(term->valid_topology(o), "The terms do not all generate a ttn with the same topology.");}
                    ++index;
                }
            }
        };

        template <typename T, typename backend>
        struct prepare_output_structure<multiset_ttn_slice<T, backend, false>>
        {
            using term_type = std::unique_ptr<ttnExpressionTermBase<T, backend>>;
            using size_type = typename ttnExpressionTermBase<T, backend>::size_type;
            static inline void setup(multiset_ttn_slice<T, backend, false> &o, const std::list<term_type> &terms, bool /*preserve_caller_value*/ = false)
            {
                for (auto &&term : terms){ASSERT(term->valid_topology_and_dimensions(o), "The terms do not all have the same topology and physical dimensions as the input ttn slice.");}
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
        // Per-worker scratch for the passes of the zipup / CBC.
        struct worker_scratch
        {
            linalg::matrix<T, backend> temp1;
            linalg::matrix<T, backend> t1;
            linalg::matrix<T, backend> t2;
            linalg::matrix<T, backend> t3;

            // the decomposition engine used in the passes 
            orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value> decomp;

            // CBC pass-B node-local factors 
            linalg::matrix<T, backend> b_U;
            linalg::matrix<T, backend> b_tm;
            linalg::matrix<T, backend> b_folded;
            // CBC pass-B: the leave-one-out tensor matricised along the target child, and the projected factor
            linalg::matrix<T, backend> b_C;
            linalg::matrix<T, backend> b_X;

            // CBC pass-C node-local factors
            linalg::matrix<T, backend> c_Smat;
            linalg::matrix<T, backend> c_Q;
            linalg::matrix<T, backend> c_V;

            // zipup node-local tensors, kept between nodes and between evaluations so that the sweep
            // does not allocate once they have grown to the largest node
            ttn_node_data<T, backend> z_merged;
            ttn_node_data<T, backend> z_fold_a;
            ttn_node_data<T, backend> z_fold_b;
            linalg::matrix<T, backend> z_U;
            linalg::matrix<T, backend> z_V;
            std::vector<size_type> z_dims;

            // fused branch contraction: the transposed node tensor, one carried-factor block, the partial
            // contractions after each child axis, and the result with its parent axis first
            linalg::matrix<T, backend> f_At;
            linalg::matrix<T, backend> f_blk;
            std::vector<linalg::matrix<T, backend>> f_L;
            linalg::matrix<T, backend> f_Y;
            // how many branch merges this worker took the fused route for, and how many fell back
            // to the raw merged tensor
            size_type f_fused = 0;
            size_type f_raw = 0;

            // singular-value scratch
            typename orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>::dmat_type S;

            // Tag the worker's buffers as scratch so that we don't have host device transefrs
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
                mark_scratch<backend>(b_C);
                mark_scratch<backend>(b_X);
                mark_scratch<backend>(c_Smat);
                mark_scratch<backend>(c_Q);
                mark_scratch<backend>(c_V);
                mark_scratch<backend>(S);
                mark_scratch<backend>(f_At);
                mark_scratch<backend>(f_blk);
                mark_scratch<backend>(f_Y);
                for (const auto &l : f_L){mark_scratch<backend>(l);}
            }
        };

        std::list<term_type> m_terms;
        size_type m_size;

        // one scratch set per worker
        std::vector<worker_scratch> m_workers;

        // zipup-only working state: whether the R factor has been moved to the parent
        std::vector<linalg::matrix<T, backend>> m_carried;
        // which entries of m_carried hold a factor from the current sweep; the matrices themselves
        // are kept between sweeps so that their storage is reused
        std::vector<char> m_has_carried;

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
        size_type m_nthreads;
        size_type m_nworkers;

        // the criterion the zipup and cbc truncations apply to their singular values
        orthogonality::truncation_mode m_trunc_mode = orthogonality::truncation_mode::singular_values_truncation;
        size_type m_min_bond = 2;
        bool m_rel_truncate = false;
        // follow a zipup with a canonical truncation sweep of the result
        bool m_truncation_sweep = false;
        // how the zipup's truncating decompositions are computed, and the randomised strategy's settings
        orthogonality::decomposition_mode m_dmode = orthogonality::decomposition_mode::qr_first;
        size_type m_rsvd_min_dim = 64;
        // backend dependent default, see decomposition_engine::default_randomised_max_fraction
        real_type m_rsvd_max_fraction = std::is_same<backend, linalg::blas_backend>::value ? real_type(0.35) : real_type(0.65);
        size_type m_rsvd_p = 8;
        size_type m_rsvd_q = 1;
        // contract each child's carried factor into the node tensor block by block, rather than scattering
        // into the full raw tensor first, wherever that is cheaper (zipup and cbc pass C)
        bool m_fused_branch = true;
        // take the fused route at every eligible node, whatever the cost estimate (testing and benchmarking)
        bool m_fused_branch_force = false;
        // set by a zipup or cbc sweep that contracted every node, whose result is then canonical
        // about the root: every other node holds an isometry
        bool m_canonical_root = false;

    public:
        ttnExpression() : m_size(0), m_eval(eval_mode::exact), m_nsweeps(1), m_tol(0), m_nbond(0), m_als_guess(eval_mode::none), m_full_contraction(false), m_nthreads(1), m_nworkers(1) {}

        ttnExpression(const ttnExpression &other)
            : m_size(other.m_size), m_eval(other.m_eval), m_nsweeps(other.m_nsweeps), m_tol(other.m_tol), m_nbond(other.m_nbond), m_als_guess(other.m_als_guess), m_full_contraction(other.m_full_contraction), m_nthreads(other.m_nthreads), m_nworkers(other.m_nworkers), m_trunc_mode(other.m_trunc_mode), m_rel_truncate(other.m_rel_truncate), m_truncation_sweep(other.m_truncation_sweep), m_dmode(other.m_dmode), m_rsvd_min_dim(other.m_rsvd_min_dim), m_rsvd_max_fraction(other.m_rsvd_max_fraction), m_rsvd_p(other.m_rsvd_p), m_rsvd_q(other.m_rsvd_q), m_fused_branch(other.m_fused_branch), m_fused_branch_force(other.m_fused_branch_force)
        {
            for (auto &&term : other.m_terms){m_terms.push_back(term->clone());}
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
                m_trunc_mode = other.m_trunc_mode;
                m_rel_truncate = other.m_rel_truncate;
                m_truncation_sweep = other.m_truncation_sweep;
                m_dmode = other.m_dmode;
                m_fused_branch = other.m_fused_branch;
                m_fused_branch_force = other.m_fused_branch_force;
                m_rsvd_min_dim = other.m_rsvd_min_dim;
                m_rsvd_max_fraction = other.m_rsvd_max_fraction;
                m_rsvd_p = other.m_rsvd_p;
                m_rsvd_q = other.m_rsvd_q;
                for (auto &&term : other.m_terms){m_terms.push_back(term->clone());}
            }
            return *this;
        }

        ttnExpression &operator=(ttnExpression &&other) = default;

        template <typename TermType>
        typename std::enable_if<std::is_base_of<ttnExpressionTermBase<T, backend>, TermType>::value, ttnExpression &>::type operator+=(const TermType &term)
        {
            if (m_size == 0){m_size = term.size();}
            else{ASSERT(term.size() == m_size, "Cannot add term to ttnExpression.  The expression and term do not have the same tn sizes.");}

            m_terms.push_back(std::make_unique<TermType>(term));
            return *this;
        }

        template <typename TermType>
        typename std::enable_if<std::is_base_of<ttnExpressionTermBase<T, backend>, TermType>::value, ttnExpression &>::type operator-=(const TermType &term)
        {
            if (m_size == 0){m_size = term.size();}
            else{ASSERT(term.size() == m_size, "Cannot add term to ttnExpression.  The expression and term do not have the same tn sizes.");}

            term_type _term = std::make_unique<TermType>(term);
            _term->operator*=(T(-1.0));
            m_terms.push_back(std::move(_term));
            return *this;
        }

        ttnExpression &operator+=(const ttn<T, backend> &A){return this->operator+=(ttn_scal_op<ttn<T, backend>>(A));}
        ttnExpression &operator-=(const ttn<T, backend> &A){return this->operator-=(ttn_scal_op<ttn<T, backend>>(A));}

        // merge another expression's terms into this one -
        ttnExpression &operator+=(const ttnExpression &other)
        {
            if (m_size == 0){m_size = other.m_size;}
            else{ASSERT(other.m_size == 0 || other.m_size == m_size, "Cannot add ttnExpression to ttnExpression.  The two expressions do not have the same tn sizes.");}
            for (auto &&term : other.m_terms){m_terms.push_back(term->clone());}
            return *this;
        }

        ttnExpression &operator-=(const ttnExpression &other)
        {
            if (m_size == 0){m_size = other.m_size;}
            else{ASSERT(other.m_size == 0 || other.m_size == m_size, "Cannot subtract ttnExpression from ttnExpression.  The two expressions do not have the same tn sizes.");}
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
            for (auto &&term : m_terms){term->operator*=(coeff);}
            return *this;
        }

        ttnExpression &operator/=(T coeff)
        {
            for (auto &&term : m_terms){term->operator/=(coeff);}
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
                if (term->is_contraction() || m_eval != eval_mode::exact){evaluate_expression(r);}
                else{CALL_AND_HANDLE(term->evaluate_scalar_operation(r), "Failed to evaluate ttnExpression into ttn object.");}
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
                for (auto &&b : b_terms){total += mel(a, b);}
            }
            return total;
        }

        // ||expr|| = sqrt(<expr|expr>) 
        real_type norm() const{CALL_AND_RETHROW(return std::sqrt(std::abs(dot(*this))));}

        const eval_mode &mode() const { return m_eval; }
        eval_mode &mode() { return m_eval; }

        const size_type &nsweeps() const { return m_nsweeps; }
        size_type &nsweeps() { return m_nsweeps; }

        const real_type &tol() const { return m_tol; }
        real_type &tol() { return m_tol; }
        const orthogonality::truncation_mode &truncation_mode() const { return m_trunc_mode; }
        orthogonality::truncation_mode &truncation_mode() { return m_trunc_mode; }
        //! The narrowest bond this evaluation's truncations may leave
        const size_type &minimum_truncated_bond() const { return m_min_bond; }
        size_type &minimum_truncated_bond() { return m_min_bond; }
        const bool &relative_truncation() const { return m_rel_truncate; }
        bool &relative_truncation() { return m_rel_truncate; }
        const bool &truncation_sweep() const { return m_truncation_sweep; }
        bool &truncation_sweep() { return m_truncation_sweep; }
        const orthogonality::decomposition_mode &decomposition_mode() const { return m_dmode; }
        orthogonality::decomposition_mode &decomposition_mode() { return m_dmode; }
        const bool &fused_branch_contraction() const { return m_fused_branch; }
        bool &fused_branch_contraction() { return m_fused_branch; }
        const bool &fused_branch_force() const { return m_fused_branch_force; }
        bool &fused_branch_force() { return m_fused_branch_force; }
        const size_type &randomised_min_dimension() const { return m_rsvd_min_dim; }
        size_type &randomised_min_dimension() { return m_rsvd_min_dim; }
        const real_type &randomised_max_fraction() const { return m_rsvd_max_fraction; }
        real_type &randomised_max_fraction() { return m_rsvd_max_fraction; }
        const size_type &randomised_oversampling() const { return m_rsvd_p; }
        size_type &randomised_oversampling() { return m_rsvd_p; }
        const size_type &randomised_power_iterations() const { return m_rsvd_q; }
        size_type &randomised_power_iterations() { return m_rsvd_q; }

        // Remove every term, keeping the settings and the workers' scratch storage, so that an
        // expression evaluated repeatedly with a changing term reuses both.
        void clear_terms()
        {
            m_terms.clear();
            m_size = 0;
        }

        // The randomised decomposition counts, summed over every worker: accepted, declined back to
        // the exact SVD, rank doublings, and requests that were not eligible.
        std::array<size_type, 4> randomised_statistics() const
        {
            std::array<size_type, 4> r{{0, 0, 0, 0}};
            for (const auto &ws : m_workers)
            {
                const auto &st = ws.decomp.randomised_stats();
                r[0] += st.accepted; r[1] += st.declined; r[2] += st.retries; r[3] += st.skipped;
            }
            return r;
        }
        void reset_randomised_statistics(){for (auto &ws : m_workers){ws.decomp.reset_randomised_stats();}}

        // The branch-merge route counts over this expression's own workers: merges taken by the
        // fused contraction, and merges that fell back to the raw merged tensor.
        std::array<size_type, 2> fused_branch_statistics() const
        {
            std::array<size_type, 2> r{{0, 0}};
            for (const auto &ws : m_workers){r[0] += ws.f_fused; r[1] += ws.f_raw;}
            return r;
        }
        void reset_fused_branch_statistics(){for (auto &ws : m_workers){ws.f_fused = 0; ws.f_raw = 0;}}

        const size_type &nbond() const { return m_nbond; }
        size_type &nbond() { return m_nbond; }

        eval_mode &als_guess() { return m_als_guess; }
        const eval_mode &als_guess() const { return m_als_guess; }

        bool &full_contraction() { return m_full_contraction; }
        const bool &full_contraction() const { return m_full_contraction; }

        size_type &nthreads() { return m_nthreads; }
        const size_type &nthreads() const { return m_nthreads; }

        size_type &nworkers() { return m_nworkers; }
        const size_type &nworkers() const { return m_nworkers; }
        bool is_time_dependent() const { return false; }

        size_type als_nterms() const { return static_cast<size_type>(m_terms.size()); }

        template <typename F>
        void als_for_each_term(F &&f) const{for (auto &&term : m_terms){f(*term);}}

    protected:
        // Ensure at least max(1, m_nworkers) worker scratch space exists
        void ensure_workers()
        {
            size_type need = (m_nworkers < size_type(1) ? size_type(1) : m_nworkers);
            if (m_workers.size() < need){m_workers.resize(need);}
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

        template <typename ttn_type>
        linalg::residency::preference node_pref(const ttn_type &r, size_type ni, size_type count) const{return r.placement_for_count(count, r.node_preference(ni));}

        static size_type element_count(size_type hrank, const std::vector<size_type> &dims)
        {
            size_type n = hrank;
            for (auto d : dims){n *= d;}
            return n;
        }

        void apply_residency_policies() const{for (auto &&term : m_terms){term->apply_residency_policy();}}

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

            side_scope _side(node_pref(r, ni, element_count(res_hrank, resdimen)));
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
                if (offset.empty()){offset.assign(termSize.size(), 0);}

                term->evaluate_branch_node(ni, offset, dest_dims, r);

                size_type last = termSize.size() - 1;
                for (size_type d = 0; d < last; ++d){offset[d] += termSize[d];}
                if (!is_root){offset[last] += termSize[last];}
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
            rv.resize(res_hrank, resdimen);

            evaluate_expression_exact_branch(rv.as_matrix(), resshape, ni, is_root);
            r.stamp_node(ni);
        }

        template <typename ttn_type>
        void copy_residency_policy(ttn_type &r)
        {
            if constexpr (std::is_same<ttn_type, ttn<T, backend>>::value)
            {
                size_type threshold = 0;
                size_type return_threshold = 0;
                for (auto &&term : m_terms)
                {
                    if (term->residency_policy(threshold, return_threshold))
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
            copy_residency_policy(r);
            apply_residency_policies();
            ensure_active_closure(r);
            // start off by resizing the working array so that it can store the maximum sized result
            resize_working();

            for (size_t nii = 0; nii < m_size; ++nii)
            {
                size_type ni = static_cast<size_type>(nii);
                if (!node_active(ni)){copy_inactive_node(r, ni); continue;}
                if (r[ni].is_leaf()){evaluate_exact_leaf(r, ni);}
                else{evaluate_exact_branch(r, ni);}
            }
        }

        void finalize_zipup_node(ttn_node_data<T, backend> &rv, const ttn_node_data<T, backend> &merged, bool is_root, size_type ni, size_type w = 0)
        {
            const std::vector<size_type> &resdimen = merged.dims();
            if (is_root)
            {
                rv.resize(merged.hrank(), resdimen);
                rv.as_matrix() = merged.as_matrix();
            }
            else
            {
                const auto &A = merged.as_matrix();
                worker_scratch &ws = worker(w);
                const size_type minmn = (A.shape(0) < A.shape(1) ? A.shape(0) : A.shape(1));
                ws.z_U.resize(A.shape(0), minmn);
                ws.z_V.resize(minmn, A.shape(1));
                size_type chi = ws.decomp(A, ws.z_U, ws.z_V, ws.S, m_tol, m_nbond, m_rel_truncate, m_trunc_mode, false, true, m_dmode);
                ws.mark_buffers_scratch();

                // storage only grows, so a result tree reused between evaluations stops allocating
                rv.resize(chi, resdimen);
                rv.as_matrix() = ws.z_U;
                // hand the factor over rather than copy it; the scratch takes the old buffer back
                std::swap(m_carried[ni], ws.z_V);
                m_has_carried[ni] = 1;
            }
        }

        // A branch node's merged tensor with every child's carried factor already contracted in,
        // built without ever forming the raw tensor: each block the terms would scatter is contracted
        // with the matching column block of each child's factor first, blocks being sorted by their
        // child indices so a shared partial contraction is formed once.  A child without a factor
        // keeps its raw axis and its blocks are placed at their offsets along it instead, which CBC's
        // second pass relies on.  Returns false, leaving out untouched, when a term cannot list its
        // blocks, no child has a factor, or the raw scatter is estimated to be cheaper.
        bool fused_branch_merge(size_type ni, bool is_root, const std::vector<const linalg::matrix<T, backend> *> &factors, ttn_node_data<T, backend> &out, size_type w = 0)
        {
            bool ok = false;
            CALL_AND_RETHROW(ok = fused_branch_merge_impl(ni, is_root, factors, out, w));
            if (w < m_workers.size())
            {
                if (ok){++m_workers[w].f_fused;}
                else{++m_workers[w].f_raw;}
            }
            return ok;
        }

        bool fused_branch_merge_impl(size_type ni, bool is_root, const std::vector<const linalg::matrix<T, backend> *> &factors, ttn_node_data<T, backend> &out, size_type w)
        {
            using branch_block = typename ttnExpressionTermBase<T, backend>::branch_block;
            using device_value_type = typename linalg::device_type<T, backend>::type;
            using ops = linalg::backend_algebra<backend>;

            if (!m_fused_branch){return false;}
            const size_type N = factors.size();
            if (N == 0){return false;}
            {
                bool any = false;
                for (size_type c = 0; c < N; ++c){any = any || (factors[c] != nullptr);}
                if (!any){return false;}
            }

            struct term_plan
            {
                std::vector<branch_block> blocks;
                std::vector<size_type> Adims;
                std::vector<size_type> off;
                std::vector<size_type> order;
            };
            std::vector<term_plan> plans(m_terms.size());

            // the offsets of each term's axes in the merged tensor, as in evaluate_expression_exact_branch
            std::vector<size_type> termSize;
            std::vector<size_type> offset(N + 1, 0);
            size_type ti = 0;
            size_type P = 0;
            for (auto &&term : m_terms)
            {
                term_plan &p = plans[ti++];
                if (!term->branch_blocks(ni, p.blocks, p.Adims)){return false;}
                if (p.Adims.size() != N + 1){return false;}
                term->result_size(ni, termSize);
                p.off = offset;
                for (size_type d = 0; d < N; ++d){offset[d] += termSize[d];}
                if (!is_root){offset[N] += termSize[N];}
                else{P = termSize[N];}
            }
            if (!is_root){P = offset[N];}

            std::vector<size_type> r(N);
            size_type rows = 1;
            for (size_type c = 0; c < N; ++c)
            {
                if (factors[c] != nullptr)
                {
                    ASSERT(factors[c]->shape(1) == offset[c], "Failed to fuse the branch contraction.  A carried factor does not match the merged tensor's child axis.");
                    r[c] = factors[c]->shape(0);
                }
                else{r[c] = offset[c];}
                rows *= r[c];
            }

            // estimated multiply-adds of the two routes; the raw route scatters every block and then folds
            // each factor into the full tensor, the fused route contracts once per distinct index prefix
            double raw_cost = 0.0, fused_cost = 0.0;
            // the raw route's largest tensor (the merged tensor before any factor is folded in) and the
            // fused route's own (its result with the parent axis first), for the tie-break below
            double raw_peak = 0.0;
            const double fused_peak = double(P) * double(rows);
            {
                double full = double(P);
                for (size_type c = 0; c < N; ++c){full *= double(offset[c]);}
                raw_peak = full;
                for (const auto &p : plans)
                {
                    double asz = 1.0;
                    for (auto x : p.Adims){asz *= double(x);}
                    raw_cost += double(p.blocks.size()) * asz;
                }
                for (size_type c = 0; c < N; ++c)
                {
                    if (factors[c] == nullptr){continue;}
                    raw_cost += double(r[c]) * full;
                    full = full / double(offset[c]) * double(r[c]);
                }
            }
            for (auto &p : plans)
            {
                p.order.resize(p.blocks.size());
                for (size_type i = 0; i < p.order.size(); ++i){p.order[i] = i;}
                std::sort(p.order.begin(), p.order.end(), [&](size_type a, size_type b)
                          { return std::lexicographical_compare(p.blocks[a].o.begin(), p.blocks[a].o.begin() + N, p.blocks[b].o.begin(), p.blocks[b].o.begin() + N); });
                const size_type AN = p.Adims[N];
                for (size_type k = 0; k < N; ++k)
                {
                    size_type distinct = 0;
                    for (size_type i = 0; i < p.order.size(); ++i)
                    {
                        if (i == 0 || !std::equal(p.blocks[p.order[i]].o.begin(), p.blocks[p.order[i]].o.begin() + k + 1, p.blocks[p.order[i - 1]].o.begin())){++distinct;}
                    }
                    // a raw axis is a placement, costing its output size, not a contraction
                    double sz = double(AN) * double(r[k]) * (factors[k] != nullptr ? double(p.Adims[k]) : 1.0);
                    for (size_type j = 0; j < k; ++j){sz *= double(r[j]);}
                    for (size_type j = k + 1; j < N; ++j){sz *= double(p.Adims[j]);}
                    fused_cost += double(distinct) * sz;
                }
                fused_cost += double(p.blocks.size()) * double(AN) * double(rows);
            }
            if (fused_cost > raw_cost && !m_fused_branch_force){return false;}
            // A tie in flops is not a tie in wall time - the fused route pays three full passes over
            // its result that no flop count sees - so a tie goes to the raw route, but only where its
            // merged tensor is no larger than the result the fused route would build anyway.
            if (fused_cost == raw_cost && raw_peak <= fused_peak && !m_fused_branch_force){return false;}

            worker_scratch &ws = worker(w);
            if (ws.f_L.size() < N + 1){ws.f_L.resize(N + 1);}
            // the result with its parent axis first, so every block's contribution is one contiguous run
            ws.f_Y.resize(P, rows);
            ws.f_Y.fill_zeros();
            ws.mark_buffers_scratch();

            ti = 0;
            for (auto &&term : m_terms)
            {
                const term_plan &p = plans[ti++];
                if (p.blocks.empty()){continue;}
                const size_type AN = p.Adims[N];

                // the node tensor with its rank axis first: (AN, A_0, ..., A_{N-1})
                CALL_AND_HANDLE(term->branch_state_transposed(ni, ws.f_At), "Failed to transpose the node tensor for the fused branch contraction.");
                ws.mark_buffers_scratch();

                const branch_block *prev = nullptr;
                for (size_type bi : p.order)
                {
                    const branch_block &b = p.blocks[bi];
                    size_type start = 0;
                    if (prev != nullptr)
                    {
                        while (start < N && prev->o[start] == b.o[start]){++start;}
                    }
                    // contract the child axes from the first one whose index changed
                    for (size_type k = start; k < N; ++k)
                    {
                        const linalg::matrix<T, backend> &src = (k == 0) ? ws.f_At : ws.f_L[k];
                        size_type pre = AN, post = 1;
                        for (size_type j = 0; j < k; ++j){pre *= r[j];}
                        for (size_type j = k + 1; j < N; ++j){post *= p.Adims[j];}
                        const size_type Ak = p.Adims[k];

                        const size_type c0 = p.off[k] + b.o[k] * Ak;
                        ASSERT(c0 + Ak <= offset[k], "Failed to fuse the branch contraction.  A block lies outside the child axis.");
                        linalg::matrix<T, backend> &dst = ws.f_L[k + 1];
                        dst.resize(1, pre * r[k] * post);
                        ws.mark_buffers_scratch();
                        if (factors[k] == nullptr)
                        {
                            // a raw axis: the block's rows go to their offset along it, the rest is zero
                            dst.fill_zeros();
                            ops::copy_matrix_subblock(pre, Ak * post, src.buffer(), Ak * post, dst.buffer() + c0 * post, r[k] * post);
                        }
                        else
                        {
                            const auto &R = *factors[k];
                            ws.f_blk.resize(r[k], Ak);
                            ops::copy_matrix_subblock(r[k], Ak, R.buffer() + c0, R.shape(1), ws.f_blk.buffer(), Ak);
                            ws.mark_buffers_scratch();
                            auto s3 = src.reinterpret_shape(pre, Ak, post);
                            auto d3 = dst.reinterpret_shape(pre, r[k], post);
                            CALL_AND_HANDLE(d3 = linalg::contract_mode(ws.f_blk, s3), "Failed to contract a carried factor block into the node tensor.");
                        }
                    }

                    const size_type col0 = (is_root ? 0 : p.off[N]) + b.o[N] * AN;
                    ASSERT(col0 + AN <= P, "Failed to fuse the branch contraction.  A block lies outside the parent axis.");
                    CALL_AND_HANDLE(ops::axpy(static_cast<typename ops::int_type>(AN * rows), device_value_type(b.coeff), ws.f_L[N].buffer(), 1, ws.f_Y.buffer() + col0 * rows, 1),
                                    "Failed to accumulate a block of the fused branch contraction.");
                    prev = &b;
                }
            }

            out.resize(P, r);
            CALL_AND_HANDLE(out.as_matrix() = linalg::trans(ws.f_Y), "Failed to store the fused branch contraction.");
            return true;
        }

        // Pairwise combination of terms in the expression, reducing the number of terms by a factor of 2 each time.
        template <typename ttn_type>
        void evaluate_expression_pairwise_reduce(ttn_type &r, eval_mode reduce_mode)
        {
            std::vector<term_type> current;
            for (auto &&term : m_terms){current.push_back(term->clone());}

            std::deque<ttn<T, backend>> temporaries;

            while (current.size() > 2)
            {
                size_type npairs = current.size() / 2;
                bool odd_leftover = (current.size() % 2) != 0;

                size_type base = temporaries.size();
                for (size_type i = 0; i < npairs; ++i){temporaries.emplace_back();}

                std::vector<ttnExpression<T, backend>> pair_exprs(npairs);
                for (size_type i = 0; i < npairs; ++i)
                {
                    pair_exprs[i].m_size = m_size;
                    pair_exprs[i].m_eval = reduce_mode;
                    pair_exprs[i].m_nbond = m_nbond;
                    pair_exprs[i].m_tol = m_tol;
                    pair_exprs[i].m_trunc_mode = m_trunc_mode;
                    pair_exprs[i].m_rel_truncate = m_rel_truncate;
                    pair_exprs[i].m_dmode = m_dmode;
                    pair_exprs[i].m_fused_branch = m_fused_branch;
                    pair_exprs[i].m_fused_branch_force = m_fused_branch_force;
                    pair_exprs[i].m_full_contraction = true; 
                    pair_exprs[i].m_terms.push_back(std::move(current[2 * i]));
                    pair_exprs[i].m_terms.push_back(std::move(current[2 * i + 1]));
                }

                CALL_AND_HANDLE(
                    dispatch_work_items<backend>(npairs, nthreads(), 0, [&](size_type i, size_type){pair_exprs[i].evaluate(temporaries[base + i]);}),
                    "Failed to evaluate a pairwise sub-expression.");

                std::vector<term_type> next(npairs + (odd_leftover ? 1 : 0));
                for (size_type i = 0; i < npairs; ++i){next[i] = std::make_unique<ttn_scal_op<ttn<T, backend>>>(temporaries[base + i], T(1.0));}
                if (odd_leftover){next.back() = std::move(current.back());}
                current = std::move(next);
            }

            ttnExpression<T, backend> final_expr;
            final_expr.m_size = m_size;
            final_expr.m_eval = reduce_mode;
            final_expr.m_nbond = m_nbond;
            final_expr.m_tol = m_tol;
            final_expr.m_trunc_mode = m_trunc_mode;
            final_expr.m_rel_truncate = m_rel_truncate;
            final_expr.m_dmode = m_dmode;
            final_expr.m_fused_branch = m_fused_branch;
            final_expr.m_fused_branch_force = m_fused_branch_force;
            final_expr.m_full_contraction = true;
            for (auto &&term : current)
            {
                final_expr.m_terms.push_back(std::move(term));
            }
            CALL_AND_HANDLE(final_expr.evaluate(r), "Failed to evaluate the fully pairwise-reduced expression.");
        }

        // Zipup / first CBC pass for a single node.
        template <typename ttn_type>
        void zipup_node(ttn_type &r, size_type ni, size_type w = 0)
        {
            bool is_root = r[ni].is_root();
            bool is_leaf = r[ni].is_leaf();
            auto &rv = r[ni].dataview(0);

            side_scope _side(node_pref(r, ni, merged_element_count(ni, is_leaf, is_root)));

            worker_scratch &ws = worker(w);
            ttn_node_data<T, backend> &merged = ws.z_merged;
            if (is_leaf)
            {
                CALL_AND_HANDLE(build_raw_merge_node(ni, is_leaf, is_root, merged, w), "Failed to build the raw merged tensor for zipup.");
                finalize_zipup_node(rv, merged, is_root, ni, w);
            }
            else
            {
                size_type nmodes_ni = r[ni].size();
                std::vector<const linalg::matrix<T, backend> *> child_factors(nmodes_ni, nullptr);
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    size_type child_id = r[ni][c].id();
                    if (m_has_carried[child_id]){child_factors[c] = &m_carried[child_id];}
                }
                bool fused = false;
                CALL_AND_HANDLE(fused = fused_branch_merge(ni, is_root, child_factors, ws.z_fold_a, w), "Failed to evaluate the fused branch contraction for zipup.");
                if (fused){finalize_zipup_node(rv, ws.z_fold_a, is_root, ni, w);}
                else
                {
                    CALL_AND_HANDLE(build_raw_merge_node(ni, is_leaf, is_root, merged, w), "Failed to build the raw merged tensor for zipup.");
                    const ttn_node_data<T, backend> &contracted = ttn_algebra_detail::apply_child_factors_into(merged, child_factors, ws.z_fold_a, ws.z_fold_b, ws.z_dims);
                    finalize_zipup_node(rv, contracted, is_root, ni, w);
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

            copy_residency_policy(r);
            apply_residency_policies();
            zipup_sweep(r);
        }

        // The full zipup pass
        template <typename ttn_type>
        void zipup_sweep(ttn_type &r)
        {
            ensure_active_closure(r);
            resize_working();
            if (m_carried.size() != m_size){m_carried.resize(m_size);}
            m_has_carried.assign(m_size, 0);
            for (auto &ws : m_workers)
            {
                ws.decomp.randomised_min_dimension() = m_rsvd_min_dim;
                ws.decomp.randomised_max_fraction() = m_rsvd_max_fraction;
                ws.decomp.randomised_oversampling() = m_rsvd_p;
                ws.decomp.randomised_power_iterations() = m_rsvd_q;
            }

            m_canonical_root = true;
            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                if (!node_active(ni)){copy_inactive_node(r, ni); m_canonical_root = false; continue;}
                zipup_node(r, ni, 0);
            }
        }

        std::vector<bool> m_active_closure;

        template <typename ttn_type>
        void ensure_active_closure(const ttn_type &r)
        {
            m_active_closure.assign(m_size, true);
            if (m_terms.size() != 1){return;}
            auto &&term = m_terms.front();
            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                bool needs = term->is_node_active(ni) || (m_nbond != 0 && term->hrank(ni) > m_nbond);
                if (!needs && !r[ni].is_leaf())
                {
                    size_type nmodes_ni = r[ni].size();
                    for (size_type c = 0; c < nmodes_ni && !needs; ++c){if (m_active_closure[r[ni][c].id()]){needs = true;}}
                }
                m_active_closure[ni] = needs;
            }
        }

        bool node_active(size_type ni) const { return m_active_closure[ni]; }

        template <typename ttn_type>
        void copy_inactive_node(ttn_type &r, size_type ni)
        {
            std::vector<size_type> sz;
            m_terms.front()->result_size(ni, sz);
            size_type hrank = sz.back();
            std::vector<size_type> dims(sz.begin(), sz.end() - 1);
            side_scope _side(node_pref(r, ni, element_count(hrank, dims)));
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

        void build_raw_merge_node(size_type ni, bool is_leaf, bool is_root, ttn_node_data<T, backend> &merged, size_type w = 0)
        {
            std::vector<size_type> resdimen;
            if (is_leaf)
            {
                size_type res_hrank = get_leaf_dimens(ni, resdimen);
                worker(w).temp1.resize(res_hrank, resdimen[0]);
                worker(w).mark_buffers_scratch();

                merged.resize(res_hrank, resdimen);
                CALL_AND_HANDLE(evaluate_expression_exact_leaf(ni, merged.as_matrix(), w), "Failed to build the raw merged leaf tensor.");
            }
            else
            {
                std::vector<size_type> resshape;
                size_type res_hrank = get_branch_dimens(ni, is_root, resdimen, resshape);

                merged.resize(res_hrank, resdimen);
                // see evaluate_exact_branch: the destination is the node's own rank 2 view.
                CALL_AND_HANDLE(evaluate_expression_exact_branch(merged.as_matrix(), resshape, ni, is_root), "Failed to build the raw merged branch tensor.");
            }
        }

        // CBC second pass for a single (non-leaf) node
        template <typename ttn_type>
        void cbc_pass_b_node(ttn_type &r, size_type ni, size_type w = 0)
        {
            worker_scratch &ws = worker(w);
            bool is_root = r[ni].is_root();

            side_scope _side(node_pref(r, ni, merged_element_count(ni, false, is_root)));

            // the raw merged tensor is only built if the fused contraction declines a leave-one-out tensor
            ttn_node_data<T, backend> merged;
            bool have_merged = false;

            size_type nmodes_ni = r[ni].size();
            for (size_type k = 0; k < nmodes_ni; ++k)
            {
                // An inactive child's whole subtree is untouched
                if (!node_active(r[ni][k].id())){continue;}

                // every child *except* k contributes its own factor from the first phase
                std::vector<const linalg::matrix<T, backend> *> child_factors(nmodes_ni, nullptr);
                for (size_type c = 0; c < nmodes_ni; ++c)
                {
                    if (c == k){continue;}
                    size_type child_id = r[ni][c].id();
                    if (m_has_carried[child_id]){child_factors[c] = &m_carried[child_id];}
                }

                // axis k stays raw, the others are contracted with their factors block by block
                ttn_node_data<T, backend> cur;
                bool fused = false;
                CALL_AND_HANDLE(fused = fused_branch_merge(ni, is_root, child_factors, cur, w), "Failed to evaluate the fused leave-one-out contraction in CBC pass B.");
                if (!fused)
                {
                    if (!have_merged)
                    {
                        CALL_AND_HANDLE(build_raw_merge_node(ni, false, is_root, merged, w), "Failed to build the raw merged tensor for CBC pass B.");
                        have_merged = true;
                    }
                    CALL_AND_HANDLE(cur = ttn_algebra_detail::apply_child_factors(merged, child_factors), "Failed to fold sibling factors into the merged tensor in CBC pass B.");
                }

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
                if (!m_has_carried[child_id])
                {
                    CALL_AND_HANDLE(
                        (orthogonality::root_to_leaf_decomposition_engine<T, backend>::evaluate(ws.decomp, cur, ws.b_U, m_downward[child_id], ws.S, ws.b_tm, k, m_tol, m_nbond, m_rel_truncate, m_trunc_mode, false, true, m_dmode)),
                        "Failed to decompose the merged tensor toward a child node in CBC pass B.");
                }
                else
                {
                    // Axis k of cur is still the raw basis of child k's subtree, whose Gram matrix is
                    // L^H L with L that child's carried factor, so the Schmidt values across the bond are
                    // those of cur with L folded into axis k and the downward factor is (U^H C)^T with
                    // C = cur matricised along k.
                    std::vector<const linalg::matrix<T, backend> *> own(nmodes_ni, nullptr);
                    own[k] = &m_carried[child_id];
                    ttn_node_data<T, backend> curw;
                    CALL_AND_HANDLE(curw = ttn_algebra_detail::apply_child_factors(cur, own), "Failed to fold the child's own factor into the merged tensor in CBC pass B.");
                    CALL_AND_HANDLE(
                        (orthogonality::root_to_leaf_decomposition_engine<T, backend>::evaluate(ws.decomp, curw, ws.b_U, ws.b_X, ws.S, ws.b_tm, k, m_tol, m_nbond, m_rel_truncate, m_trunc_mode, false, true, m_dmode)),
                        "Failed to decompose the whitened merged tensor toward a child node in CBC pass B.");

                    // C = cur matricised along k, in the row order root_to_leaf_decomposition_engine uses: axis k
                    // moved to the end by viewing the tensor as (axes 0..k) x (the rest) and transposing
                    size_type id1 = 1;
                    for (size_type i = 0; i <= k; ++i){id1 *= cur.dim(i);}
                    const size_type id2 = (cur.hrank() * cur.dimen()) / id1;
                    const size_type D = cur.dim(k);
                    const size_type d1 = (cur.hrank() * cur.dimen()) / D;
                    ws.b_C.resize(id2, id1);
                    ws.mark_buffers_scratch();
                    {
                        auto atens = cur.as_matrix().reinterpret_shape(id1, id2);
                        CALL_AND_HANDLE(ws.b_C = linalg::trans(atens), "Failed to matricise the merged tensor in CBC pass B.");
                    }
                    auto Cmat = ws.b_C.reinterpret_shape(d1, D);
                    ASSERT(ws.b_tm.shape(0) == d1, "Failed to evaluate CBC pass B.  The kept vectors do not match the matricised tensor.");
                    ws.b_X.resize(ws.b_tm.shape(1), D);
                    ws.mark_buffers_scratch();
                    CALL_AND_HANDLE(ws.b_X = linalg::adjoint(ws.b_tm) * Cmat, "Failed to project the merged tensor onto the kept vectors in CBC pass B.");
                    m_downward[child_id].resize(D, ws.b_X.shape(0));
                    CALL_AND_HANDLE(m_downward[child_id] = linalg::trans(ws.b_X), "Failed to store the downward factor in CBC pass B.");
                }
                ws.mark_buffers_scratch();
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
                cbc_pass_b_node(r, ni, 0);
            }
        }

        // CBC pass three for a single node.  
        template <typename ttn_type>
        void cbc_pass_c_node(ttn_type &r, size_type ni, size_type w = 0)
        {
            worker_scratch &ws = worker(w);
            bool is_root = r[ni].is_root();
            bool is_leaf = r[ni].is_leaf();
            auto &rv = r[ni].dataview(0);

            side_scope _side(node_pref(r, ni, merged_element_count(ni, is_leaf, is_root)));

            ttn_node_data<T, backend> merged;
            ttn_node_data<T, backend> contracted;
            const ttn_node_data<T, backend> *Wp = &merged;
            bool fused = false;
            std::vector<const linalg::matrix<T, backend> *> child_factors;
            bool any_factor = false;
            if (!is_leaf)
            {
                size_type nmodes_ni = r[ni].size();
                child_factors.assign(nmodes_ni, nullptr);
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
                    CALL_AND_HANDLE(fused = fused_branch_merge(ni, is_root, child_factors, contracted, w), "Failed to evaluate the fused branch contraction in CBC pass C.");
                    if (fused){Wp = &contracted;}
                }
            }
            if (!fused)
            {
                CALL_AND_HANDLE(build_raw_merge_node(ni, is_leaf, is_root, merged, w), "Failed to build the raw merged tensor for CBC pass C.");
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
                rv.resize(W.hrank(), resdimen);
                CALL_AND_HANDLE(rv.as_matrix() = W.as_matrix(), "Failed to store the root tensor in CBC pass C.");
                r.stamp_node(ni);
                return;
            }

            const auto &Lp = m_downward[ni];
            ASSERT(Lp.shape(0) == W.hrank(), "Failed to evaluate CBC pass C.  The downward factor's row count does not match the merged tensor's parent axis size.");
            ws.c_Smat.resize(W.dimen(), Lp.shape(1));
            CALL_AND_HANDLE(ws.c_Smat = W.as_matrix() * Lp, "Failed to contract the downward factor into the merged tensor in CBC pass C.");

            const size_type minmn = (ws.c_Smat.shape(0) < ws.c_Smat.shape(1) ? ws.c_Smat.shape(0) : ws.c_Smat.shape(1));
            ws.c_Q.resize(ws.c_Smat.shape(0), minmn);
            ws.c_V.resize(minmn, ws.c_Smat.shape(1));
            ws.mark_buffers_scratch();
            size_type chi;

            CALL_AND_HANDLE(chi = ws.decomp(ws.c_Smat, ws.c_Q, ws.c_V, ws.S, real_type(0), size_type(0), false, orthogonality::truncation_mode::singular_values_truncation, false, true, orthogonality::decomposition_mode::qr_first, true), "Failed to isometrise the node tensor in CBC pass C.");
            ws.mark_buffers_scratch();

            rv.resize(chi, resdimen);
            CALL_AND_HANDLE(rv.as_matrix() = ws.c_Q, "Failed to store the isometric node tensor in CBC pass C.");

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

            m_canonical_root = true;
            for (size_t ii = m_size; ii-- > 0;)
            {
                size_type ni = static_cast<size_type>(ii);
                if (!node_active(ni)){copy_inactive_node(r, ni); m_canonical_root = false; continue;}
                cbc_pass_c_node(r, ni, 0);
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

            copy_residency_policy(r);
            apply_residency_policies();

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
                if (m_als_guess == eval_mode::zipup){evaluate_expression_zipup(r);}
                else if (m_als_guess == eval_mode::cbc){evaluate_expression_cbc(r);}
                copy_residency_policy(r);

                als<T, backend> sweep(r, *this);
                for (size_type i = 0; i < m_nsweeps; ++i){CALL_AND_HANDLE(sweep(r, *this), "Failed to perform ALS sweep.");}
            }
            else
            {
                RAISE_EXCEPTION("ALS evaluation mode is only supported when evaluating into a plain ttn object (not a multiset ttn slice).");
            }
        }

        template <typename ttn_type>
        void evaluate_expression(ttn_type &r)
        {
            ensure_workers();
            switch (m_eval)
            {
            case eval_mode::exact:
                evaluate_expression_exact(r);
                break;
            case eval_mode::zipup:
                m_canonical_root = false;
                evaluate_expression_zipup(r);
                declare_canonical_root(r);
                apply_truncation_sweep(r);
                break;
            case eval_mode::als:
                evaluate_expression_als(r);
                break;
            case eval_mode::cbc:
                m_canonical_root = false;
                evaluate_expression_cbc(r);
                declare_canonical_root(r);
                break;
            default:
                RAISE_EXCEPTION("Invalid evaluation type for ttnExpression.");
            }
        }

        // The zipup's own cut is only as good as the input's gauge, so a sweep over the result, which
        // is canonical about the root, truncates every bond against its true singular values instead.
        template <typename ttn_type>
        void apply_truncation_sweep(ttn_type &r)
        {
            if constexpr (ttn_algebra_detail::can_declare_centre<ttn_type>::value)
            {
                if (!m_truncation_sweep || !(m_tol > 0 || m_nbond > 0)){return;}
                auto &engine = r.orthogonality_engine();
                const auto previous = engine.truncation_mode();
                const size_type previous_min_bond = engine.minimum_truncated_bond();
                engine.truncation_mode() = m_trunc_mode;
                engine.set_minimum_truncated_bond(m_min_bond);
                CALL_AND_HANDLE(r.truncate(m_tol, m_nbond), "Failed to apply the truncation sweep after the zipup.");
                engine.truncation_mode() = previous;
                engine.set_minimum_truncated_bond(previous_min_bond);
            }
        }

        // A zipup or cbc sweep leaves an isometry at every node but the root, so recording that the
        // result is canonical about the root saves the next operation a re-orthogonalisation.
        template <typename ttn_type>
        void declare_canonical_root(ttn_type &r)
        {
            if constexpr (ttn_algebra_detail::can_declare_centre<ttn_type>::value)
            {
                if (m_canonical_root){r.force_set_orthogonality_centre(0);}
            }
        }

    protected:
        void resize_working()
        {
            size_type max_dimen = 0;
            size_type max_leaf_term_dimen = 0;
            for (size_t nii = 0; nii < m_size; ++nii)
            {
                size_type ni = static_cast<size_type>(nii);

                if (!node_active(ni)){continue;}

                std::vector<size_type> resSize;
                std::vector<size_type> termSize;

                for (auto &&term : m_terms)
                {
                    term->result_size(ni, termSize);
                    if (term->is_leaf_node(ni))
                    {
                        ASSERT(termSize.size() == 2, "Invalid size array from leaf node.");
                        size_type td = termSize[0] * termSize[1];
                        if (td > max_leaf_term_dimen){max_leaf_term_dimen = td;}
                    }
                    if (resSize.size() == 0){resSize = termSize;}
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
                            for (size_type i = 0; i < termSize.size(); ++i){resSize[i] += termSize[i];}
                        }
                    }
                }
                // temp1 only stages leaf results, a branch node's going straight into its own tensor,
                // so sizing it for the largest branch would allocate memory nothing uses
                if (!m_terms.empty() && m_terms.front()->is_leaf_node(ni))
                {
                    size_type dimen = 1;
                    for (size_type i = 0; i < resSize.size(); ++i){dimen *= resSize[i];}
                    if (dimen > max_dimen){max_dimen = dimen;}
                }
            }

            // set up staging buffers for the required number of workers
            ensure_workers();
            for (auto &ws : m_workers)
            {
                CALL_AND_HANDLE(ws.temp1.resize(1, max_dimen), "Failed to resize working array.");
                CALL_AND_HANDLE(ws.t1.resize(1, max_leaf_term_dimen), "Failed to resize working array.");
                CALL_AND_HANDLE(ws.t2.resize(1, max_leaf_term_dimen), "Failed to resize working array.");
                CALL_AND_HANDLE(ws.t3.resize(1, max_leaf_term_dimen), "Failed to resize working array.");
                ws.decomp.minimum_truncated_bond() = m_min_bond;
                ws.mark_buffers_scratch();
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
