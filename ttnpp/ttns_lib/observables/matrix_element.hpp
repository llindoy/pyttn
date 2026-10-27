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

#ifndef PYTTN_TTNS_LIB_OBSERVABLES_MATRIX_ELEMENT_HPP_
#define PYTTN_TTNS_LIB_OBSERVABLES_MATRIX_ELEMENT_HPP_

#include <array>
#include "../core/observable_node.hpp"
#include "../core/matrix_element_core.hpp"
#include "../core/matrix_element_buffer.hpp"
#include "../core/matrix_element_buffer.hpp"
#include "../core/sop_environment_core.hpp"

#include "../operators/site_operators/site_operator.hpp"
#include "../operators/product_operator.hpp"
#include "../operators/sop_operator.hpp"
#include "../ttn/ttn_nodes/node_traits/bool_node_traits.hpp"
#include "../ttn/node_policy.hpp"

#include <type_traits>

#include <linalg/backends/compute_scope.hpp>

namespace ttns
{
    namespace helper
    {
        // the whole state behind a matrix element argument: the state itself, or the multiset state a slice views
        template <typename state_type>
        const state_type &get_state(const state_type &a) { return a; }

        template <typename T, typename backend, bool CONST>
        const ms_ttn<T, backend> &get_state(const multiset_ttn_slice<T, backend, CONST> &a) { return a.obj(); }
    }

    // the sum of product operator of a state: its node policy's, and the single set operator for a slice of a multiset state
    template <typename ttn_type, typename = void>
    struct ttn_sop_type {};

    template <typename ttn_type>
    struct ttn_sop_type<ttn_type, std::void_t<typename node_policy<ttn_type>::operator_type>>
    {
        using sop_type = typename node_policy<ttn_type>::operator_type;
    };

    template <typename T, typename backend, bool CONST>
    struct ttn_sop_type<multiset_ttn_slice<T, backend, CONST>>
    {
        using sop_type = sop_operator<T, backend>;
    };

    template <typename T, typename backend = linalg::blas_backend>
    class matrix_element
    {
    protected:
        using matrix_type = linalg::matrix<T, backend>;
        using observable_node = typename tree<observable_node_data<T, backend>>::node_type;
        using boolnode = typename tree<bool>::node_type;

        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;

        using me_core = matrix_element_engine<T, backend>;
        using op_base = typename me_core::op_base;

        using ancestor_index = typename ttn<T, backend>::ancestor_index;

        using side_scope = linalg::side_scope<backend>;

    protected:
        tree<bool> m_is_identity;
        tree<observable_node_data<T, backend>> m_matel; 

        matrix_element_buffer<T, backend> m_buf;
        linalg::matrix<T> m_hmat;

        // The environment of the sum of product operator evaluations
        tree<observable_node_data<T, backend>> m_sop_matel;
        std::vector<plan_storage<T, backend>> m_sop_stores;

        // the plans used for evaluating the contractions
        plan_storage<T, backend> m_core_store;

    public:
        matrix_element() 
        {
#ifdef TRACE_LOG
            logging::trace("default constructed matrix element object.");
#endif
        }
        template <typename state_type>
        matrix_element(const state_type &A, size_type numbuff = 1, bool use_capacity = false) 
        { 
#ifdef TRACE_LOG
            logging::trace("constructing matrix element object with buffer allocated to store temporary arrays need to compute expectation values for a single ttn.");
#endif
            CALL_AND_HANDLE(resize(A, numbuff, use_capacity), "Failed to construct matrix_element object.  Failed to allocate internal buffers.");
        }
        template <typename state_type>
        matrix_element(const state_type &A, const state_type &B, size_type numbuff = 1, bool use_capacity = false) 
        { 
#ifdef TRACE_LOG
            logging::trace("constructing matrix element object with buffer allocated to store temporary arrays need to compute matrix elements values for two ttns.");
#endif
            CALL_AND_HANDLE(resize(A, B, numbuff, use_capacity), "Failed to construct matrix_element object.  Failed to allocate internal buffers."); 
        }

        template <typename state_type>
        matrix_element(const state_type &A, const typename ttn_sop_type<state_type>::sop_type &sop, size_type numbuff = 1, bool use_capacity = false) { CALL_AND_HANDLE(resize(A, sop, numbuff, use_capacity), "Failed to construct matrix_element object.  Failed to allocate internal buffers."); }
        template <typename state_type>
        matrix_element(const state_type &A, const state_type &B, const typename ttn_sop_type<state_type>::sop_type &sop, size_type numbuff = 1, bool use_capacity = false) { CALL_AND_HANDLE(resize(A, B, sop, numbuff, use_capacity), "Failed to construct matrix_element object.  Failed to allocate internal buffers."); }

        matrix_element(const matrix_element &o) = default;
        matrix_element(matrix_element &&o) = default;

        matrix_element &operator=(const matrix_element &o) = default;
        matrix_element &operator=(matrix_element &&o) = default;

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("cleared matrix element object.");
#endif
            try
            {
                m_matel.clear();
                m_is_identity.clear();
                m_buf.clear();
                m_hmat.clear();
                m_sop_matel.clear();
                m_sop_stores.clear();
                m_core_store = plan_storage<T, backend>();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear matrix element object.");
            }
        }

        template <typename state_type>
        void resize(const state_type &A, size_type numbuff = 1, bool use_capacity = false){CALL_AND_RETHROW(resize(A, A, numbuff, use_capacity));}

        template <typename state_type>
        void resize(const state_type &A, const state_type &B, size_type numbuff = 1, bool use_capacity = false)
        {
            try
            {
                ASSERT(has_same_structure(A, B), "The input hierarchical tucker tensors do not have the same topology.");
                CALL_AND_RETHROW(resize_to_fit(A, B, numbuff, use_capacity));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize internal buffers of the matrix_element object.");
            }
        }

        template <typename state_type>
        void resize(const state_type &A, const typename ttn_sop_type<state_type>::sop_type &sop, size_type numbuff = 1, bool use_capacity = false)
        {
            CALL_AND_RETHROW(resize(A, A, sop, numbuff, use_capacity));
        }

        template <typename state_type>
        void resize(const state_type &A, const state_type &B, const typename ttn_sop_type<state_type>::sop_type &sop, size_type numbuff = 1, bool use_capacity = false)
        {
            try
            {
                ASSERT(has_same_structure(A, B), "The input hierarchical tucker tensors do not have the same topology.");
                ASSERT(has_same_structure(A, sop.contraction_info()), "The input state and sop operator do not have the same topology.");

                CALL_AND_RETHROW(resize_to_fit(A, B, sop, numbuff, use_capacity));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize internal buffers of the matrix_element object.");
            }
        }

    protected:
        template <typename state_type>
        static void apply_policies(const state_type &A)
        {
            CALL_AND_HANDLE(A.apply_residency_policy(), "Failed to apply the residency placement policy of the state.");
        }

        template <typename state_type>
        static void apply_policies(const state_type &A, const state_type &B)
        {
            CALL_AND_HANDLE(A.apply_residency_policy(), "Failed to apply the residency placement policy of the bra state.");
            if (&A != &B)
            {
                CALL_AND_HANDLE(B.apply_residency_policy(), "Failed to apply the residency placement policy of the ket state.");
            }
        }

        // Add the path from the orthogonality centre of psi to the root to inds, and flag the children of the nodes on
        // inds as identity contractions unless they are on it themselves.
        template <typename state_type>
        void index_path_to_centre(const state_type &psi, ancestor_index &inds)
        {
            psi.ancestor_indexing(psi.orthogonality_centre(), inds);
            for (const auto &pair : reverse(inds))
            {
                size_type ind = std::get<0>(pair);
                if (!psi[ind].is_leaf())
                {
                    for (auto &c : m_is_identity[ind])
                    {
                        c() = true;
                    }
                }
                m_is_identity[ind]() = false;
            }
        }

        // The product of the site operators ops[i] on the modes modes[i] (none: the identity) between bra and ket, node by node as
        // block statements.  prepare sizes the buffers and, for an expectation value (bra == ket) with use_sparsity and an
        // orthogonality centre, finds the only nodes that are not identities: the paths from the operators' leaves and the centre to
        // the root (returns whether it did); product_set then evaluates set s.
        using site_op = site_operator<T, backend>;
        struct product_terms
        {
            std::vector<const site_op *> ops;
            std::vector<size_type> modes;
            void add(const site_op &op, size_type mode) { ops.push_back(&op); modes.push_back(mode); }
            const site_op *at(size_type leaf) const
            {
                for (size_type i = 0; i < modes.size(); ++i){if (modes[i] == leaf){return ops[i];}}
                return nullptr;
            }
        };

        template <typename state_type>
        bool prepare(const state_type &bra, const state_type &ket, const product_terms &p, bool use_sparsity, ancestor_index &inds)
        {
            for (size_type m : p.modes){ASSERT(m < ket.nmodes(), "The mode that the input operator acts on is out of bounds.");}
            ASSERT(bra.nset() == ket.nset(), "Cannot compute matrix element between tensor networks with different set sizes.");
            CALL_AND_RETHROW(resize_to_fit(bra, ket));
            CALL_AND_RETHROW(apply_policies(bra, ket));
            if (&bra != &ket || !use_sparsity || !bra.has_orthogonality_centre()){return false;}
            if (!p.modes.empty()){CALL_AND_RETHROW(bra.ancestor_indexing_leaf(p.modes, inds));}
            index_path_to_centre(bra, inds);
            return true;
        }

        template <typename state_type>
        T product_set(const state_type &bra, const state_type &ket, const product_terms &p, bool sparse, const ancestor_index &inds, size_type s)
        {
            const bool same = &bra == &ket;
            auto node = [&](size_type ind)
            {
                side_scope _side(bra.pair_side(ind, ket));
                CALL_AND_RETHROW(m_buf.resize(ket[ind](s).shape(0), ket[ind](s).shape(1)));
                const site_op *o = bra[ind].is_leaf() ? p.at(bra[ind].leaf_index()) : nullptr;
                // a contraction of every node contracts a leaf with an operator faster as one product, one along the sparse paths
                // through its planned statement
                CALL_AND_HANDLE(me_core::contract(m_buf, &m_core_store, true, bra[ind](s), ket[ind](s), m_matel[ind], 0, same ? &m_is_identity[ind] : nullptr, o, nullptr, !sparse), "Failed to compute node contraction.");
                if (same){m_is_identity[ind]() = false;}
            };
            if (sparse){for (const auto &pair : inds){node(std::get<0>(pair));}}
            else{for (size_type i = 0; i < bra.size(); ++i){node(bra.size() - (i + 1));}}
            side_scope _root(bra.pair_side(0, ket));
            CALL_AND_HANDLE(return gather_result(m_matel[0]()[0]), "Failed to return result.");
        }

        // the sum over the sets
        template <typename state_type>
        T product(const state_type &bra, const state_type &ket, const product_terms &p, bool use_sparsity = true)
        {
            try
            {
                ancestor_index inds;
                const bool sparse = prepare(bra, ket, p, use_sparsity, inds);
                T retval = T(0.0) * 0.0;
                for (size_type s = 0; s < bra.nset(); ++s){retval += product_set(bra, ket, p, sparse, inds, s);}
                return retval;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing matrix element of a product operator.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute matrix element of a product operator.");
            }
        }

        static product_terms terms_of(const site_op &op, size_type mode) { product_terms p; p.add(op, mode); return p; }
        static product_terms terms_of(const std::vector<site_op> &ops, const std::vector<size_type> &modes)
        {
            ASSERT(ops.size() == modes.size(), "The number of operators and modes must agree.");
            product_terms p;
            for (size_type i = 0; i < ops.size(); ++i){p.add(ops[i], modes[i]);}
            return p;
        }
        static std::vector<size_type> modes_of(const std::vector<site_op> &ops)
        {
            std::vector<size_type> modes(ops.size());
            for (size_type i = 0; i < ops.size(); ++i){modes[i] = ops[i].mode();}
            return modes;
        }

    public:
        // norms, per set norms and overlaps
        template <typename state_type>
        real_type operator()(const state_type &psi) { CALL_AND_RETHROW(return std::real(product(psi, psi, {}, true))); }
        template <typename state_type>
        real_type operator()(const state_type &psi, bool use_sparsity) { CALL_AND_RETHROW(return std::real(product(psi, psi, {}, use_sparsity))); }

        template <typename state_type>
        std::vector<real_type> set_norms(const state_type &psi)
        {
            ASSERT(psi.nset() > 0, "Cannot compute per-set norms for an empty multiset state.");
            ancestor_index inds;
            const bool sparse = prepare(psi, psi, {}, true, inds);
            std::vector<real_type> result(psi.nset(), real_type(0));
            for (size_type s = 0; s < psi.nset(); ++s){result[s] = std::max(real_type(0), std::real(product_set(psi, psi, {}, sparse, inds, s)));}
            return result;
        }

        template <typename state_type>
        T operator()(const state_type &bra, const state_type &ket) { CALL_AND_RETHROW(return product(bra, ket, {})); }

        // expectation values of site operators, lists of them and product operators (the mode: the operator's own, or given)
        template <typename state_type>
        T operator()(site_op &op, const state_type &psi, bool use_sparsity = true) { CALL_AND_RETHROW(return product(psi, psi, terms_of(op, op.mode()), use_sparsity)); }
        template <typename state_type>
        T operator()(site_op &op, size_type mode, const state_type &psi, bool use_sparsity = true) { CALL_AND_RETHROW(return product(psi, psi, terms_of(op, mode), use_sparsity)); }
        template <typename state_type, typename op_type>
        typename std::enable_if<std::is_base_of<op_base, op_type>::value, T>::type operator()(op_type &op, size_type mode, const state_type &psi, bool use_sparsity = true)
        {
            CALL_AND_RETHROW(return product(psi, psi, terms_of(site_op(op), mode), use_sparsity));
        }
        template <typename state_type>
        T operator()(std::vector<site_op> &ops, const state_type &psi, bool use_sparsity = true) { CALL_AND_RETHROW(return product(psi, psi, terms_of(ops, modes_of(ops)), use_sparsity)); }
        template <typename state_type>
        T operator()(std::vector<site_op> &ops, const std::vector<size_type> &modes, const state_type &psi, bool use_sparsity = true) { CALL_AND_RETHROW(return product(psi, psi, terms_of(ops, modes), use_sparsity)); }
        template <typename state_type>
        T operator()(product_operator<T, backend> &ops, const state_type &psi, bool use_sparsity = true) { CALL_AND_RETHROW(return ops.coeff() * this->operator()(ops.mode_operators(), psi, use_sparsity)); }

        // their matrix elements between two states
        template <typename state_type>
        T operator()(site_op &op, const state_type &bra, const state_type &ket) { CALL_AND_RETHROW(return product(bra, ket, terms_of(op, op.mode()))); }
        template <typename state_type>
        T operator()(site_op &op, size_type mode, const state_type &bra, const state_type &ket) { CALL_AND_RETHROW(return product(bra, ket, terms_of(op, mode))); }
        template <typename state_type, typename op_type>
        typename std::enable_if<std::is_base_of<op_base, op_type>::value, T>::type operator()(op_type &op, size_type mode, const state_type &bra, const state_type &ket)
        {
            CALL_AND_RETHROW(return product(bra, ket, terms_of(site_op(op), mode)));
        }
        template <typename state_type>
        T operator()(std::vector<site_op> &ops, const state_type &bra, const state_type &ket) { CALL_AND_RETHROW(return product(bra, ket, terms_of(ops, modes_of(ops)))); }
        template <typename state_type>
        T operator()(std::vector<site_op> &ops, const std::vector<size_type> &modes, const state_type &bra, const state_type &ket) { CALL_AND_RETHROW(return product(bra, ket, terms_of(ops, modes))); }
        template <typename state_type>
        T operator()(product_operator<T, backend> &ops, const state_type &bra, const state_type &ket) { CALL_AND_RETHROW(return ops.coeff() * this->operator()(ops.mode_operators(), bra, ket)); }

    protected:
        // <psi_s|psi_s>
        template <typename state_type>
        T set_norm(const state_type &psi, size_type s)
        {
            ancestor_index inds;
            const bool sparse = prepare(psi, psi, {}, true, inds);
            return std::real(product_set(psi, psi, {}, sparse, inds, s));
        }

        inline T accum_root(const sttn_node_data<T, backend> &hr, T Eshift = T(0), bool use_identity = false){return accum_root(m_matel, hr, Eshift, use_identity);}

        inline T accum_root(const tree<observable_node_data<T, backend>> &matel, const sttn_node_data<T, backend> &hr, T Eshift = T(0), bool use_identity = false)
        {
            T retval = T(0.0) * 0.0;

            if (use_identity)
            {
                retval = Eshift;
            }
            else if (!use_identity)
            {
                CALL_AND_HANDLE(retval = Eshift * gather_result(matel[0]().id()), "Failed to return result.");
            }
            for (size_t j = 0; j < hr.nterms(); ++j)
            {
                CALL_AND_HANDLE(retval += hr.coeff_at(j) * gather_result(matel[0]()[j]), "Failed to return result.");
            }
            return retval;
        }

        inline T accum_root(const tree<observable_node_data<T, backend>> &matel, const sttn_node_data<T, backend> &hr, size_t i, size_t c, T Eshift = T(0), bool use_identity = false)
        {
            ASSERT(i == 0 && c == 0, "Index out of bounds.");
            return accum_root(matel, hr, Eshift, use_identity);
        }

        inline T accum_root(const tree<observable_node_data<T, backend>> &matel, const multiset_sttn_node_data<T, backend> &hr, size_t i, size_t c, T Eshift = T(0), bool use_identity = false)
        {
            return accum_root(matel, hr[i][c], Eshift, use_identity);
        }

    public:
        template <typename state_type>
        inline T operator()(typename ttn_sop_type<state_type>::sop_type &sop, const state_type &psi)
        {
            try
            {
                ASSERT(has_same_structure(psi, sop.contraction_info()), "The input hiearchical tucker tensors do not both have the same topology as the matrix_element object.");
                ASSERT(psi.nset() == sop.nset(), "Cannot compute matrix element between tensor networks with different set sizes.");
                auto &matel = m_sop_matel;
                CALL_AND_RETHROW(resize_to_fit(psi, psi, sop, matel));
                CALL_AND_RETHROW(apply_policies(psi));

                T retval = T(0.0) * 0.0;

                size_type block = 0;
                for (size_type set_index = 0; set_index < psi.nset(); ++set_index)
                {
                    for (size_t nr = 0; nr < sop.nrow(set_index); ++nr, ++block)
                    {
                        T Eshift = sop.Eshift_val(set_index, nr);
                        size_t col = sop.column_index(set_index, nr);

                        bool compute_identity = !(psi.is_orthogonalised_at_root()) || (set_index != col);
                        if (col == set_index && sop.is_scalar(set_index, nr) && std::abs(Eshift) > 1e-14)
                        {
                            CALL_AND_HANDLE(retval += Eshift * set_norm(psi, set_index), "Failed to compute norm of diagonal term.");
                        }
                        else
                        {
                            T Eweight = Eshift;
                            if (!compute_identity && psi.nset() > 1 && std::abs(Eshift) > 1e-14)
                            {
                                CALL_AND_HANDLE(Eweight = Eshift * set_norm(psi, set_index), "Failed to compute norm of diagonal term.");
                            }

                            if (m_sop_stores.size() <= block){m_sop_stores.resize(block + 1);}
                            m_sop_stores[block].resize(psi.size());
                            for (size_t i = 0; i < psi.size(); ++i)
                            {
                                size_t ind = psi.size() - (i + 1);
                                side_scope _side(psi.node_side(ind));
                                const auto &h = sop.contraction_info()[ind];
                                CALL_AND_RETHROW(m_buf.resize(psi[ind](set_index).shape(0), psi[ind](set_index).shape(1)));

                                CALL_AND_HANDLE((sop_environment_core<T, backend>::spf(sop, h(), psi[ind], psi[ind], matel[ind], m_buf, &m_sop_stores[block], {compute_identity, true, 1, nullptr, {{set_index, nr}}})), "Failed to compute expectation value.");
                            }
                            const auto &hr = sop.contraction_info().root()();
                            side_scope _root(psi.node_side(0));
                            CALL_AND_HANDLE(retval += accum_root(matel, hr, set_index, nr, Eweight, !compute_identity), "Failed to return result.");
                        }
                    }
                }
                return retval;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing inner product of two hierarchical tucker tensors.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute inner product of two hierarchical tucker tensors.");
            }
        }

        // TODO: optimise the evaluation of multiset sops where there are no non-trivial terms in the index
        template <typename state_type>
        inline T operator()(typename ttn_sop_type<state_type>::sop_type &sop, const state_type &bra, const state_type &ket)
        {
            if (&bra == &ket)
            {
                CALL_AND_RETHROW(return this->operator()(sop, ket););
            }
            try
            {
                ASSERT(has_same_structure(bra, sop.contraction_info()) && has_same_structure(ket, bra), "The input hiearchical tucker tensors do not both have the same topology as the matrix_element object.");
                ASSERT(ket.nset() == sop.nset() && bra.nset() == ket.nset(), "Cannot compute matrix element between tensor networks with different set sizes.");
                auto &matel = m_sop_matel;
                CALL_AND_RETHROW(resize_to_fit(bra, ket, sop, matel));
                CALL_AND_RETHROW(apply_policies(bra, ket));

                bool compute_identity = true;
                T retval = T(0.0) * 0.0;

                size_type block = 0;
                for (size_type set_index = 0; set_index < ket.nset(); ++set_index)
                {
                    for (size_t nr = 0; nr < sop.nrow(set_index); ++nr, ++block)
                    {
                        if (m_sop_stores.size() <= block){m_sop_stores.resize(block + 1);}
                        m_sop_stores[block].resize(bra.size());
                        for (size_t i = 0; i < bra.size(); ++i)
                        {
                            size_t ind = bra.size() - (i + 1);

                            side_scope _side(bra.pair_side(ind, ket));
                            const auto &h = sop.contraction_info()[ind];
                            CALL_AND_RETHROW(m_buf.resize(ket[ind](set_index).shape(0), ket[ind](set_index).shape(1)));
                            CALL_AND_HANDLE((sop_environment_core<T, backend>::spf(sop, h(), bra[ind], ket[ind], matel[ind], m_buf, &m_sop_stores[block], {compute_identity, true, 1, nullptr, {{set_index, nr}}})), "Failed to compute expectation value.");
                        }

                        const auto &hr = sop.contraction_info().root()();
                        T Eshift = sop.Eshift_val(set_index, nr);
                        side_scope _root(bra.pair_side(0, ket));
                        CALL_AND_HANDLE(retval += accum_root(matel, hr, set_index, nr, Eshift, !compute_identity), "Failed to return result.");
                    }
                }
                return retval;
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing inner product of two hierarchical tucker tensors.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute inner product of two hierarchical tucker tensors.");
            }
        }

    protected:
#ifdef PYTTN_BUILD_CUDA
        T gather_result(const linalg::matrix<T, linalg::cuda_backend> &o)
        {
            CALL_AND_HANDLE(m_hmat = o, "Failed to copy device result back to host.");
            CALL_AND_HANDLE(return m_hmat(0, 0), "Failed to return result.");
        }
#endif

        T gather_result(const linalg::matrix<T, linalg::blas_backend> &o)
        {
            CALL_AND_HANDLE(return o(0, 0), "Failed to return result.");
        }

    protected:
    protected:
        inline size_t get_nterms(const sttn_node_data<T, backend> &hr, size_t i, size_t c)
        {
            ASSERT(i == 0 && c == 0, "Index out of bounds.");
            return hr.nterms();
        }

        inline size_t get_nterms(const multiset_sttn_node_data<T, backend> &hr, size_t i, size_t c)
        {
            return hr[i][c].nterms();
        }

        template <typename state_type>
        void resize_to_fit(const state_type &A, const state_type &B, const typename ttn_sop_type<state_type>::sop_type &sop, size_type numbuff = 1, bool use_capacity = false)
        {
            CALL_AND_RETHROW(resize_to_fit(A, B, sop, m_matel, numbuff, use_capacity));
        }

        template <typename state_type>
        void resize_to_fit(const state_type &A, const state_type &B, const typename ttn_sop_type<state_type>::sop_type &sop, tree<observable_node_data<T, backend>> &matel, size_type numbuff = 1, bool use_capacity = false)
        {
            try
            {
                ASSERT(has_same_structure(A, B), "The input hierarchical tucker tensors do not have the same topology.");
                ASSERT(has_same_structure(A, sop.contraction_info()), "The input state and sop operator do not have the same topology.");

                CALL_AND_RETHROW(apply_policies(A, B));

                use_capacity = use_capacity && helper::get_state(A).allocate_full() && helper::get_state(B).allocate_full();

                if (!has_same_structure(A, matel))
                {
                    matel.clear();
                    m_is_identity.clear();
                    CALL_AND_HANDLE(matel.construct_topology(helper::get_state(B)), "Failed to construct the topology of the matrix element buffer tree.");
                    CALL_AND_HANDLE(m_is_identity.construct_topology(helper::get_state(B)), "Failed to construct the topology of the is_identity matrix tree.");
                }

                size_t maxcapacity = 0;
                for (size_t ind = 0; ind < A.size(); ++ind)
                {
                    const auto &h = sop.contraction_info()[ind];
                    m_is_identity[ind]() = false;

                    matel[ind]().has_identity() = (&A != &B) && A.is_orthogonalised_at_root() && B.is_orthogonalised_at_root();

                    size_t nterms = 0;

                    for (size_t iset = 0; iset < sop.nset(); ++iset)
                    {
                        for (size_t j = 0; j < sop.nrow(iset); ++j)
                        {
                            size_t nt = get_nterms(h(), iset, j);
                            if (nt == 0)
                            {
                                nt = 1;
                            }
                            if (nt > nterms)
                            {
                                nterms = nt;
                            }

                            size_t jset = sop.column_index(iset, j);
                            if (iset != jset)
                            {
                                matel[ind]().has_identity() = true;
                            }
                        }
                    }
                    if (nterms > matel[ind]().size())
                    {
                        if (matel[ind]().size() == 0)
                        {
                            CALL_AND_HANDLE(matel[ind]().resize(nterms), "Failed to resize matrix element container.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(matel[ind]().expand_buffer(nterms), "Failed to resize matrix element container.");
                        }
                    }
                    size_t capacity = B[ind].maxhrank(use_capacity) * A[ind].maxhrank(use_capacity);
                    if (capacity > matel[ind]().matrix_capacity())
                    {
                        CALL_AND_HANDLE(matel[ind]().reallocate_matrices(capacity), "Failed to reallocate mel tensors.")
                    }
                    matel[ind]().store_identity();

                    capacity = matrix_element_buffer<T, backend>::get_capacity(A[ind], B[ind], use_capacity);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }

                m_core_store.resize(A.size());

                if (numbuff > m_buf.buf || maxcapacity > m_buf.cap)
                {
                    m_buf.reallocate(maxcapacity, numbuff);
                    m_buf.resize(1, maxcapacity);
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize internal buffers of the matrix_element object.");
            }
        }

        template <typename state_type>
        void resize_to_fit(const state_type &A, const state_type &B, size_type numbuff = 1, bool use_capacity = false)
        {
            try
            {
                ASSERT(has_same_structure(A, B), "The input hierarchical tucker tensors do not have the same topology.");

                CALL_AND_RETHROW(apply_policies(A, B));

                use_capacity = use_capacity && helper::get_state(A).allocate_full() && helper::get_state(B).allocate_full();

                if (!has_same_structure(A, m_matel))
                {
                    m_matel.clear();
                    m_is_identity.clear();
                    CALL_AND_HANDLE(m_matel.construct_topology(helper::get_state(B)), "Failed to construct the topology of the matrix element buffer tree.");
                    CALL_AND_HANDLE(m_is_identity.construct_topology(helper::get_state(B)), "Failed to construct the topology of the is_identity matrix tree.");
                }

                size_t maxcapacity = 0;

                for (size_t ind = 0; ind < A.size(); ++ind)
                {
                    m_is_identity[ind]() = false;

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

                    size_t ncap = A[ind].maxhrank(use_capacity) * B[ind].maxhrank(use_capacity);
                    if (m_matel[ind]().matrix_capacity() < ncap)
                    {
                        CALL_AND_HANDLE(m_matel[ind]().reallocate_matrices(ncap), "Failed to reallocate mel tensors.")
                    }

                    auto melsize = m_matel[ind]().matrix_size();
                    if (melsize[0] < A[ind].maxhrank() || melsize[1] < B[ind].maxhrank())
                    {
                        CALL_AND_HANDLE(m_matel[ind]().resize_matrices(A[ind].maxhrank(), B[ind].maxhrank()), "Failed to reallocate mel tensors.");
                    }

                    m_matel[ind]().store_identity();
                    size_t capacity = matrix_element_buffer<T, backend>::get_capacity(A[ind], B[ind], use_capacity);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }

                m_core_store.resize(A.size());

                if (numbuff > m_buf.buf || maxcapacity > m_buf.cap)
                {
                    m_buf.reallocate(maxcapacity, numbuff);
                    m_buf.resize(1, maxcapacity);
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to resize internal buffers of the matrix_element object.");
            }
        }
    };

    template <typename T, typename backend>
    std::vector<typename linalg::get_real_type<T>::type> multiset_set_weights(const ms_ttn<T, backend> &state)
    {
        ASSERT(state.has_orthogonality_centre(), "Set weights require a current orthogonality centre.");
        matrix_element<T, backend> mel(state);
        return mel.set_norms(state);
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OBSERVABLES_MATRIX_ELEMENT_HPP_//
