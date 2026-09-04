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

#ifndef PYTTN_TTNS_LIB_CORE_SINGLE_PARTICLE_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_CORE_SINGLE_PARTICLE_OPERATOR_HPP_

#include <algorithm>
#include <type_traits>
#include <linalg/linalg.hpp>
#include "../ttn/ttn.hpp"
#include "../ttn/ms_ttn.hpp"
#include "../operators/sop_operator.hpp"
#include "../operators/multiset_sop_operator.hpp"
#include "matrix_element_buffer.hpp"
#include "observable_node.hpp"
#include "multiset_sop_env_node.hpp"
#include "kronecker_product_operator_helper.hpp"
#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include <common/work_dispatcher.hpp>

namespace ttns
{
    template <typename T, typename backend>
    class single_particle_operator_engine
    {
        using kpo = kronecker_product_operator_mel<T, backend>;
        using hnode = ttn_node<T, backend>;
        using hdata = ttn_node_data<T, backend>;

        using ms_slice_node = multiset_ttn_node_slice<T, backend, true>;

        using soptype = sop_operator<T, backend>;
        using cinfnode = typename soptype::node_type;

        using ms_hnode = ms_ttn_node<T, backend>;
        using ms_hdata = multiset_node_data<T, backend>;

        using ms_soptype = multiset_sop_operator<T, backend>;
        using ms_cinfnode = typename ms_soptype::node_type;

        using op_container = typename soptype::container_type;

        using mat = linalg::matrix<T, backend>;
        using buffer_type = matrix_element_buffer<T, backend>;
        using cinftype = sttn_node_data<T, backend>;

        using size_type = typename linalg::traits<backend>::size_type;

    public:
        template <typename spfnode, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Atype &&A, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t /*set_var_nthreads*/ = 1, size_t dense_chunk = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif            
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf_single_set(h, cinf, std::forward<Atype>(A), std::forward<Atype>(A), buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch_single_set(cinf, std::forward<Atype>(A), std::forward<Atype>(A), buffer, hspf, compute_identity, update_all, opsum_nthreads, 0, dense_chunk));
            }
        }

        template <typename spfnode, typename Btype, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Btype &&B, Atype &&A, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads=1, size_t /*set_var_nthreads*/=1, size_t dense_chunk = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf_single_set(h, cinf, std::forward<Btype>(B), std::forward<Atype>(A), buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch_single_set(cinf, std::forward<Btype>(B), std::forward<Atype>(A), buffer, hspf, compute_identity, update_all, opsum_nthreads, 0, dense_chunk));
            }
        }

        template <typename spfnode, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Atype &&A, size_t /* i */, size_t /* c */, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads=1, size_t /*set_var_nthreads*/=1)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, std::forward<Atype>(A), std::forward<Atype>(A), hspf, buffer, compute_identity, update_all, opsum_nthreads));
        }

        template <typename spfnode, typename Btype, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Btype &&B, Atype &&A, size_t /* i */, size_t /* c */, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads=1, size_t /*set_var_nthreads*/=1)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, std::forward<Btype>(B), std::forward<Atype>(A), hspf, buffer, compute_identity, update_all, opsum_nthreads));
        }

    public:
        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &A, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf(h, cinf, A, A, buffer, hspf, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch(cinf, A, A, buffer, hspf, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
            }
        }

        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf(h, cinf, B, A, buffer, hspf, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch(cinf, B, A, buffer, hspf, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
            }
        }

        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &A, size_t i, size_t c, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf(h, cinf, A, A, i, c, buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch(cinf, A, A, i, c, buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
        }

        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, size_t i, size_t c, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf(h, cinf, B, A, i, c, buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch(cinf, B, A, i, c, buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
        }

    protected:
        template <typename spftype>
        static inline void _evaluate_leaf_setup(const cinftype & /*cinf*/, const hdata &B, const hdata &A, spftype &hspf, bool compute_identity = false, bool update_all = true)
        {
            try
            {
                CALL_AND_HANDLE(hspf.resize_matrices(B.size(1), A.size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");

                // if the A matrix and B matrix are not the same then we simply go through and compute the identity matrix
                if ((&A != &B || compute_identity) && update_all)
                {
                    CALL_AND_HANDLE(hspf.spf_id() = adjoint(B.as_matrix()) * A.as_matrix(), "Failed to compute the id matrix term.");
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a leaf node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a leaf node.");
            }
        }

        // A single term of a leaf spf evaluation.
        template <typename spftype>
        static inline void _evaluate_leaf_item(const op_container &h, const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spftype &hspf, size_type ind, bool update_all, size_type ti)
        {
            try
            {
                const auto &a = A.as_matrix();
                const auto &b = B.as_matrix();

                CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "Failed to resize hamiltonian action object.");
                // update all terms if we aren't worrying about time dependence otherwise only deal with time dependence
                if (update_all || cinf[ind].is_time_dependent())
                {
                    if (!cinf[ind].is_identity_spf())
                    {
                        hspf.spf(ind).fill_zeros();
                        for (size_type i = 0; i < cinf[ind].nspf_terms(); ++i)
                        {
                            auto &indices = cinf[ind].spf_indexing()[i][0];
                            CALL_AND_HANDLE(h[indices[0]][indices[1]].apply(a, buffer.HA[ti]), "Failed to apply leaf operator.");
                            CALL_AND_HANDLE(hspf.spf(ind) += cinf[ind].spf_coeff(i) * adjoint(b) * buffer.HA[ti], "Failed to apply matrix product to obtain result.");
                        }
                    }
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a leaf node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a leaf node.");
            }
        }

        template <typename spftype>
        static inline void evaluate_leaf(const op_container &h, const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spftype &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a leaf site tensor and surrounding environment tensors.");
#endif
            CALL_AND_RETHROW(_evaluate_leaf_setup(cinf, B, A, hspf, compute_identity, update_all));

            dispatch_work_items<backend>(cinf.nterms(), opsum_nthreads, tid, [&](size_type ind, size_type ti)
            {
                CALL_AND_HANDLE(_evaluate_leaf_item(h, cinf, B, A, buffer, hspf, ind, update_all, ti), "Failed to evaluate a single particle operator term.");
            });
        }

        template <typename spfnode>
        static inline void evaluate_leaf_single_set(const soptype &h, const cinfnode &cinf, const hnode &B, const hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators(), cinf(), B(), A(), buffer, hspf(), compute_identity, update_all, opsum_nthreads, tid));
        }

        template <typename spfnode>
        static inline void evaluate_leaf_single_set(const soptype &h, const cinfnode &cinf, ms_slice_node &&B, ms_slice_node &&A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators(), cinf(), B(), A(), buffer, hspf(), compute_identity, update_all, opsum_nthreads, tid));
        }

        template <typename spfnode>
        static inline void evaluate_leaf_single_set(const soptype &h, const cinfnode &cinf, ms_slice_node &&B, const hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators(), cinf(), B(), A(), buffer, hspf(), compute_identity, update_all, opsum_nthreads, tid));
        }

        template <typename spfnode>
        static inline void evaluate_leaf_single_set(const soptype &h, const cinfnode &cinf, const hnode &B, ms_slice_node &&A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators(), cinf(), B(), A(), buffer, hspf(), compute_identity, update_all, opsum_nthreads, tid));
        }

        template <typename spfnode>
        static inline void evaluate_leaf(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, size_t i, size_t c, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            // now we need to iterate over each of the set indices and perform the correct contractions storing them in the correct locations
            size_t j = cinf()[i][c].col();
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators()[i][c], cinf()[i][c], B(i), A(j), buffer, hspf(), compute_identity, update_all, opsum_nthreads, tid));
        }

        // Multiset leaf spf evaluation.
        template <typename spfnode>
        static inline void evaluate_leaf(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
            const size_type nworkers = static_cast<size_type>(ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads));

            auto &groups = buffer.flat_groups;
            auto &items = buffer.flat_items;
            groups.clear();
            items.clear();

            for (size_t row = 0; row < cinf().size(); ++row)
            {
                for (size_t ci = 0; ci < cinf()[row].size(); ++ci)
                {
                    size_t col = cinf()[row][ci].col();
                    // skip frozen-frozen blocks
                    if (selection != nullptr && !selection->output_active(col) && !selection->output_active(row))
                    {
                        continue;
                    }
                    groups.push_back({{row, ci}});
                }
            }

            const size_type ngroups = groups.size();
            if (ngroups == 0)
            {
                return;
            }

            for (size_type g = 0; g < ngroups; ++g)
            {
                const auto &ci_inf = cinf()[groups[g][0]][groups[g][1]];
                for (size_type ind = 0; ind < ci_inf.nterms(); ++ind)
                {
                    items.push_back({{static_cast<size_t>(g), static_cast<size_t>(ind)}});
                }
            }

            dispatch_work_items<backend>(ngroups, nworkers, 0, [&](size_type g, size_type /*ti*/)
            {
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = cinf()[row][ci].col();
                CALL_AND_HANDLE(_evaluate_leaf_setup(cinf()[row][ci], B(row), A(col), hspf()[row][ci], compute_identity, update_all),
                                "Failed to set up the single particle operator evaluation for a multiset block.");
            });

            const size_type chunk = items.empty() ? size_type(1) : std::max<size_type>(size_type(1), size_type(items.size()) / ngroups);
            dispatch_work_items<backend>(size_type(items.size()), nworkers, 0, chunk, [&](size_type k, size_type ti)
            {
                const size_type g = items[k][0];
                const size_type ind = items[k][1];
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = cinf()[row][ci].col();
                CALL_AND_HANDLE(_evaluate_leaf_item(h.mode_operators()[row][ci], cinf()[row][ci], B(row), A(col), buffer, hspf()[row][ci], ind, update_all, ti),
                                "Failed to evaluate a single particle operator term of a multiset block.");
            });
        }

    public:
        // breaks flattened dense row representation into the sparse index list used by kron prod
        static inline void dense_row_factors(size_type flat, const std::vector<size_t> &dims, std::vector<std::array<size_type, 2>> &spinds)
        {
            size_type nmodes = dims.size();
            spinds.resize(nmodes);
            size_type rem = flat;
            for (size_type ci = nmodes; ci-- > 0;)
            {
                spinds[ci][0] = ci;
                spinds[ci][1] = rem % dims[ci];
                rem /= dims[ci];
            }
        }

    protected:
        template <typename spfnode, typename Btype, typename applyf>
        static inline void _evaluate_branch_dense(const cinftype &cinf, const Btype &B, buffer_type &buffer, spfnode &hspf, size_type nr, size_type nc, size_type ti, size_type dense_chunk, applyf &&apply)
        {
            const auto &nd = cinf.dense_tensor();
            const auto &dims = cinf.dense_child_dims();
            const size_type dw = cinf.dense_width();
            const size_type nrows = nd.shape(0);
            const size_type msize = nr * nc;

            for (size_type ind = 0; ind < dw; ++ind)
            {
                hspf().spf(ind).fill_zeros();
            }

            const size_type chunk = (dense_chunk == 0 || dense_chunk > nrows) ? nrows : dense_chunk;

            auto &cb = buffer.dense_coeff[ti];
            auto &ab = buffer.dense_accum[ti];
            CALL_AND_HANDLE(cb.resize(chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(ab.resize(dw, msize), "Failed to resize the dense section scratch buffer.");

            std::vector<std::array<size_type, 2>> spinds;
            const auto &b = B.as_matrix();

            for (size_type f0 = 0; f0 < nrows; f0 += chunk)
            {
                const size_type nb = std::min(chunk, nrows - f0);
                for (size_type j = 0; j < nb; ++j)
                {
                    dense_row_factors(f0 + j, dims, spinds);
                    CALL_AND_HANDLE(apply(spinds), "Failed to apply kronecker product operator for a dense section entry.");
                    linalg::reinterpreted_tensor<T, 2, backend> cv(msize, true, cb.buffer() + j * msize, nr, nc);
                    CALL_AND_HANDLE(cv = adjoint(b) * buffer.HA[ti], "Failed to reduce a dense section entry to its matrix element.");
                }

                linalg::reinterpreted_tensor<T, 2, backend> cblk(nb * msize, true, cb.buffer(), nb, msize);
                CALL_AND_HANDLE(buffer.dense_weight[ti].resize(nb, dw), "Failed to resize the dense section coefficient block.");
                {
                    linalg::reinterpreted_tensor<const T, 2, backend> ndv(nb * dw, true, nd.buffer() + f0 * dw, nb, dw);
                    CALL_AND_HANDLE(buffer.dense_weight[ti] = ndv, "Failed to copy the dense section coefficient block.");
                }
                CALL_AND_HANDLE(ab = trans(buffer.dense_weight[ti]) * cblk, "Failed to combine the dense section entries.");

                for (size_type ind = 0; ind < dw; ++ind)
                {
                    linalg::reinterpreted_tensor<T, 2, backend> sv(msize, true, ab.buffer() + ind * msize, nr, nc);
                    CALL_AND_HANDLE(hspf().spf(ind) += sv, "Failed to accumulate the dense section contribution.");
                }
            }
        }

        template <typename spfnode>
        static inline void _evaluate_branch_setup(const cinftype &cinf, const hdata &A, buffer_type &buffer, spfnode &hspf, bool update_all, size_type ti, size_t dense_chunk)
        {
            try
            {
                CALL_AND_HANDLE(hspf().resize_matrices(A.size(1), A.size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");

                const size_type dw = cinf.dense_width();
                if (dw > 0 && update_all)
                {
                    CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "Failed to resize hamiltonian action object.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "Failed to resize hamiltonian action object.");
                    CALL_AND_HANDLE(_evaluate_branch_dense(cinf, A, buffer, hspf, A.size(1), A.size(1), ti, dense_chunk,
                                                           [&](const std::vector<std::array<size_type, 2>> &sp)
                                                           {
                                                               kpo::kron_prod([&hspf](size_t nu, size_t cri)
                                                                              { return hspf[nu]().spf(cri); },
                                                                              sp, A, buffer.temp[ti], buffer.HA[ti]);
                                                           }),
                                    "Failed to evaluate the dense section of the single particle operator.");
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a branch node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a branch node.");
            }
        }

        // A single sparse term of a bra == ket branch spf evaluation.
        template <typename spfnode>
        static inline void _evaluate_branch_item(const cinftype &cinf, const hdata &A, buffer_type &buffer, spfnode &hspf, size_type ind, bool update_all, size_type ti)
        {
            try
            {
                const auto &a = A.as_matrix();
                CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "Failed to resize hamiltonian action object.");
                CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "Failed to resize hamiltonian action object.");
                if (update_all || cinf[ind].is_time_dependent())
                {
                    if (!cinf[ind].is_identity_spf())
                    {
                        hspf().spf(ind).fill_zeros();
                        for (size_type i = 0; i < cinf[ind].nspf_terms(); ++i)
                        {
                            CALL_AND_HANDLE(kron_prod(hspf, cinf, ind, i, A, buffer.temp[ti], buffer.HA[ti]), "Failed to apply kronecker product operator.");
                            CALL_AND_HANDLE(hspf().spf(ind) += cinf[ind].spf_coeff(i) * adjoint(a) * buffer.HA[ti], "Failed to apply matrix product to obtain result.");
                        }
                    }
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a branch node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a branch node.");
            }
        }

        template <typename spfnode>
        static inline void _evaluate_branch(const cinftype &cinf, const hdata &A, buffer_type &buffer, spfnode &hspf, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a branch site tensor and surrounding environment tensors.");
#endif
            const size_type dw = cinf.dense_width();
            CALL_AND_RETHROW(_evaluate_branch_setup(cinf, A, buffer, hspf, update_all, static_cast<size_type>(tid * opsum_nthreads), dense_chunk));

            dispatch_work_items<backend>(cinf.nterms() - dw, opsum_nthreads, tid, [&](size_type sind, size_type ti)
            {
                CALL_AND_HANDLE(_evaluate_branch_item(cinf, A, buffer, hspf, sind + dw, update_all, ti), "Failed to evaluate a single particle operator term.");
            });
        }

        // Bra != ket counterparts of the two functions above
        template <typename spfnode>
        static inline void _evaluate_branch_setup(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, bool update_all, size_type ti, size_t dense_chunk)
        {
            try
            {
                size_type bufsize0 = std::max(A.size(0), B.size(0));
                size_type bufsize1 = std::max(A.size(1), B.size(1));
                CALL_AND_HANDLE(buffer.HA[ti].resize(bufsize0, bufsize1), "Failed to resize hamiltonian action object.");
                CALL_AND_HANDLE(buffer.temp[ti].resize(bufsize0, bufsize1), "Failed to resize hamiltonian action object.");
                CALL_AND_HANDLE(hspf().resize_matrices(B.size(1), A.size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");

                const auto &b = B.as_matrix();
                if (update_all)
                {
                    CALL_AND_HANDLE(kpo::kpo_id(hspf, A, buffer.temp[ti], buffer.HA[ti]), "Failed to apply kronecker product operator.");
                    CALL_AND_HANDLE(hspf().spf_id() = adjoint(b) * buffer.HA[ti], "Failed to compute the id matrix term.");
                }

                const size_type dw = cinf.dense_width();
                if (dw > 0 && update_all)
                {
                    CALL_AND_HANDLE(_evaluate_branch_dense(cinf, B, buffer, hspf, B.size(1), A.size(1), ti, dense_chunk,
                                                           [&](const std::vector<std::array<size_type, 2>> &sp)
                                                           {
                                                               kpo::kron_prod([&hspf](size_t nu, size_t cri)
                                                                              { return hspf[nu]().spf(cri); },
                                                                              [&hspf](size_t nu)
                                                                              { return hspf[nu]().spf_id(); },
                                                                              sp, B, A, buffer.temp[ti], buffer.HA[ti]);
                                                           }),
                                    "Failed to evaluate the dense section of the single particle operator.");
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a branch node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a branch node.");
            }
        }

        template <typename spfnode>
        static inline void _evaluate_branch_item(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, size_type ind, bool update_all, size_type ti)
        {
            try
            {
                size_type bufsize0 = std::max(A.size(0), B.size(0));
                size_type bufsize1 = std::max(A.size(1), B.size(1));
                const auto &b = B.as_matrix();
                if (update_all || cinf[ind].is_time_dependent())
                {
                    CALL_AND_HANDLE(buffer.HA[ti].resize(bufsize0, bufsize1), "Failed to resize hamiltonian action object.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(bufsize0, bufsize1), "Failed to resize hamiltonian action object.");
                    if (!cinf[ind].is_identity_spf())
                    {
                        hspf().spf(ind).fill_zeros();
                        for (size_type i = 0; i < cinf[ind].nspf_terms(); ++i)
                        {
                            CALL_AND_HANDLE(kron_prod(hspf, cinf, ind, i, B, A, buffer.temp[ti], buffer.HA[ti]), "Failed to apply kronecker product operator.");
                            CALL_AND_HANDLE(hspf().spf(ind) += cinf[ind].spf_coeff(i) * adjoint(b) * buffer.HA[ti], "Failed to apply matrix product to obtain result.");
                        }
                    }
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a branch node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a branch node.");
            }
        }

        template <typename spfnode>
        static inline void _evaluate_branch(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a branch site tensor and surrounding environment tensors.");
#endif
            const size_type dw = cinf.dense_width();
            CALL_AND_RETHROW(_evaluate_branch_setup(cinf, B, A, buffer, hspf, update_all, static_cast<size_type>(tid * opsum_nthreads), dense_chunk));

            dispatch_work_items<backend>(cinf.nterms() - dw, opsum_nthreads, tid, [&](size_type sind, size_type ti2)
            {
                CALL_AND_HANDLE(_evaluate_branch_item(cinf, B, A, buffer, hspf, sind + dw, update_all, ti2), "Failed to evaluate a single particle operator term.");
            });
        }

        template <typename spfnode>
        static inline void evaluate_branch_setup(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, bool compute_identity, bool update_all, size_type ti, size_t dense_chunk = 0)
        {
            if (&A == &B && !compute_identity)
            {
                CALL_AND_RETHROW(_evaluate_branch_setup(cinf, A, buffer, hspf, update_all, ti, dense_chunk));
            }
            else
            {
                CALL_AND_RETHROW(_evaluate_branch_setup(cinf, B, A, buffer, hspf, update_all, ti, dense_chunk));
            }
        }

        template <typename spfnode>
        static inline void evaluate_branch_item(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, size_type ind, bool compute_identity, bool update_all, size_type ti)
        {
            if (&A == &B && !compute_identity)
            {
                CALL_AND_RETHROW(_evaluate_branch_item(cinf, A, buffer, hspf, ind, update_all, ti));
            }
            else
            {
                CALL_AND_RETHROW(_evaluate_branch_item(cinf, B, A, buffer, hspf, ind, update_all, ti));
            }
        }

    public:
        template <typename spfnode>
        static inline void evaluate_branch(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
            if (&A == &B && !compute_identity)
            {
                CALL_AND_RETHROW(_evaluate_branch(cinf, A, buffer, hspf, update_all, opsum_nthreads, tid, dense_chunk));
            }
            else
            {
                CALL_AND_RETHROW(_evaluate_branch(cinf, B, A, buffer, hspf, update_all, opsum_nthreads, tid, dense_chunk));
            }
        }

    protected:
        template <typename spfnode>
        static inline void evaluate_branch_single_set(const cinfnode &cinf, const hnode &B, const hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
            CALL_AND_RETHROW(evaluate_branch(cinf(), B(), A(), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid, dense_chunk));
        }

        template <typename spfnode>
        static inline void evaluate_branch_single_set(const cinfnode &cinf, ms_slice_node &&B, ms_slice_node &&A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
            CALL_AND_RETHROW(evaluate_branch(cinf(), B(), A(), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid, dense_chunk));
        }

        template <typename spfnode>
        static inline void evaluate_branch_single_set(const cinfnode &cinf, ms_slice_node &&B, const hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
            CALL_AND_RETHROW(evaluate_branch(cinf(), B(), A(), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid, dense_chunk));
        }

        template <typename spfnode>
        static inline void evaluate_branch_single_set(const cinfnode &cinf, const hnode &B, ms_slice_node &&A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0, size_t dense_chunk = 0)
        {
            CALL_AND_RETHROW(evaluate_branch(cinf(), B(), A(), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid, dense_chunk));
        }

        template <typename spfnode>
        static inline void evaluate_branch(const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, size_t i, size_t c, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            size_t j = cinf()[i][c].col();
            CALL_AND_RETHROW(evaluate_branch(cinf()[i][c], B(i), A(j), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid));
        }

        // Multiset branch spf evaluation 
        template <typename spfnode>
        static inline void evaluate_branch(const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
            const size_type nworkers = static_cast<size_type>(ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads));

            auto &groups = buffer.flat_groups;
            auto &items = buffer.flat_items;
            groups.clear();
            items.clear();

            for (size_t row = 0; row < cinf().size(); ++row)
            {
                for (size_t ci = 0; ci < cinf()[row].size(); ++ci)
                {
                    size_t col = cinf()[row][ci].col();
                    // skip frozen-frozen blocks
                    if (selection != nullptr && !selection->output_active(col) && !selection->output_active(row))
                    {
                        continue;
                    }
                    groups.push_back({{row, ci}});
                }
            }

            const size_type ngroups = groups.size();
            if (ngroups == 0)
            {
                return;
            }

            for (size_type g = 0; g < ngroups; ++g)
            {
                const auto &ci_inf = cinf()[groups[g][0]][groups[g][1]];
                for (size_type ind = ci_inf.dense_width(); ind < ci_inf.nterms(); ++ind)
                {
                    items.push_back({{static_cast<size_t>(g), static_cast<size_t>(ind)}});
                }
            }

            dispatch_work_items<backend>(ngroups, nworkers, 0, [&](size_type g, size_type ti)
            {
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = cinf()[row][ci].col();
                ms_sop_env_slice<T, backend> hslice(hspf, row, ci);
                CALL_AND_HANDLE(evaluate_branch_setup(cinf()[row][ci], B(row), A(col), buffer, hslice, compute_identity, update_all, ti),
                                "Failed to set up the single particle operator evaluation for a multiset block.");

            });

            const size_type chunk = items.empty() ? size_type(1) : std::max<size_type>(size_type(1), size_type(items.size()) / ngroups);
            dispatch_work_items<backend>(size_type(items.size()), nworkers, 0, chunk, [&](size_type k, size_type ti)
            {
                const size_type g = items[k][0];
                const size_type ind = items[k][1];
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = cinf()[row][ci].col();
                ms_sop_env_slice<T, backend> hslice(hspf, row, ci);
                CALL_AND_HANDLE(evaluate_branch_item(cinf()[row][ci], B(row), A(col), buffer, hslice, ind, compute_identity, update_all, ti),
                                "Failed to evaluate a single particle operator term of a multiset block.");
            });
        }

    public:
        // kronecker product operators for the operator ype
        template <typename spfnode, typename Atype>
        static void kron_prod(const spfnode &op, const cinftype &cinf, size_type ind, size_type ri, const Atype &A, mat &temp, mat &res)
        {
            CALL_AND_RETHROW(kpo::kron_prod([&op](size_t nu, size_t cri)
                                            { return op[nu]().spf(cri); }, cinf[ind].spf_indexing()[ri], A, temp, res));
        }

        // kronecker product operators for the operator type
        template <typename spfnode, typename Btype, typename Atype>
        static void kron_prod(const spfnode &op, const cinftype &cinf, size_type ind, size_type ri, const Btype &B, const Atype &A, mat &temp, mat &res)
        {
            ASSERT(op().has_identity(), "Cannot apply rectangular hamiltonian without having identity matrices bound");
            CALL_AND_RETHROW(kpo::kron_prod([&op](size_t nu, size_t cri)
                                            { return op[nu]().spf(cri); }, [&op](size_t nu)
                                            { return op[nu]().spf_id(); }, cinf[ind].spf_indexing()[ri], B, A, temp, res));
        }

    }; // class single_particle_operator engine
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_SINGLE_PARTICLE_OPERATOR_HPP_//
