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

#ifndef PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_

#include <algorithm>
#include <limits>
#include <type_traits>
#include "sop_env_node.hpp"
#include "kronecker_product_operator_helper.hpp"
#include "matrix_element_buffer.hpp"
#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include <common/work_dispatcher.hpp>

namespace ttns
{

    template <typename T, typename backend>
    class mean_field_operator_engine
    {
        using kpo = kronecker_product_operator_mel<T, backend>;
        using hnode = ttn_node<T, backend>;
        using hdata = ttn_node_data<T, backend>;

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

    protected:
        static inline size_type contraction_buffer_size(const hdata &A, bool use_capacity = false)
        {
            size_type maxdim = 0;
            for (size_type mode = 0; mode < A.nmodes(); ++mode)
            {
                auto _A = A.as_rank_3(mode, use_capacity);
                size_type dim = _A.shape(0) * _A.shape(1) * _A.shape(1);
                if (dim > maxdim)
                {
                    maxdim = dim;
                }
            }
            return maxdim;
        }

    public:
        static inline size_type contraction_buffer_size(const hnode &A, bool use_capacity = false)
        {
            return contraction_buffer_size(A(), use_capacity);
        }

        static inline size_type contraction_buffer_size(const ms_hnode &A, bool use_capacity = false)
        {
            size_type maxdim = 0;
            for (size_t i = 0; i < A.nset(); ++i)
            {
                size_type dim = contraction_buffer_size(A(i), use_capacity);
                if (dim > maxdim)
                {
                    maxdim = dim;
                }
            }
            return maxdim;
        }

    protected:
        static inline size_type total_worker_count(const buffer_type &buffer, size_t opsum_nthreads, size_t set_var_nthreads)
        {
            return static_cast<size_type>(ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads));
        }

    public:
        template <typename opnode>
        static inline void evaluate(const cinfnode &hinf, const hnode &A, buffer_type& buffer, opnode &h, size_t opsum_nthreads=1, size_t set_var_nthreads=1, size_t dense_chunk = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (!h.is_root())
            {
                size_type mode = h.child_id();
                const auto &hinf_p = hinf.parent();
                const size_type nworkers = total_worker_count(buffer, opsum_nthreads, set_var_nthreads);
                CALL_AND_RETHROW(_evaluate_term(hinf(), hinf_p(), mode, A(), buffer, h, nworkers, dense_chunk));
            }
        }

        // Multiset mean field evaluation.
        template <typename opnode>
        static inline void evaluate(const ms_cinfnode &hinf, const ms_hnode &A, buffer_type& buffer, opnode &h, size_t opsum_nthreads=1, size_t set_var_nthreads=1, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (h.is_root())
            {
                return;
            }

            size_type mode = h.child_id();
            const auto &hinf_p = hinf.parent();
            const size_type nworkers = total_worker_count(buffer, opsum_nthreads, set_var_nthreads);

            auto &groups = buffer.flat_groups;
            auto &items = buffer.flat_items;
            groups.clear();
            items.clear();

            for (size_t row = 0; row < hinf().size(); ++row)
            {
                for (size_t ci = 0; ci < hinf()[row].size(); ++ci)
                {
                    size_t col = hinf()[row][ci].col();
                    // Endpoint-OR maintenance: skip only frozen-frozen blocks -
                    // see the static-frozen-gauge comment in
                    // single_particle_operator.hpp.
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
                const auto &cinf = hinf()[groups[g][0]][groups[g][1]];
                const size_type dw = cinf.dense_width();
                for (size_type ind = dw; ind < cinf.nterms(); ++ind)
                {
                    items.push_back({{static_cast<size_t>(g), static_cast<size_t>(ind)}});
                }
            }

            dispatch_work_items<backend>(ngroups, nworkers, 0, [&](size_type g, size_type ti)
            {
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = hinf()[row][ci].col();
                ms_sop_env_slice<T, backend> hslice(h, row, ci);
                CALL_AND_HANDLE(_evaluate_term_setup(hinf()[row][ci], hinf_p()[row][ci], mode, A(row), A(col), buffer, hslice, ti),
                                "Failed to evaluate the mean field operator setup for a multiset block.");
            });

            const size_type chunk = items.empty() ? size_type(1) : std::max<size_type>(size_type(1), size_type(items.size()) / ngroups);
            dispatch_work_items<backend>(size_type(items.size()), nworkers, 0, chunk, [&](size_type k, size_type ti)
            {
                const size_type g = items[k][0];
                const size_type ind = items[k][1];
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = hinf()[row][ci].col();
                ms_sop_env_slice<T, backend> hslice(h, row, ci);
                CALL_AND_HANDLE(_evaluate_term_item(hinf()[row][ci], hinf_p()[row][ci], mode, A(row), A(col), buffer, hslice, ind, ti),
                                "Failed to evaluate a mean field operator term of a multiset block.");
            });

            dispatch_work_items<backend>(ngroups, nworkers, 0, [&](size_type g, size_type ti)
            {
                const size_type row = groups[g][0];
                const size_type ci = groups[g][1];
                const size_type col = hinf()[row][ci].col();
                if (hinf()[row][ci].dense_mf_width() == 0)
                {
                    return;
                }
                ms_sop_env_slice<T, backend> hslice(h, row, ci);
                if (&A(row) == &A(col))
                {
                    CALL_AND_HANDLE(_evaluate_term_dense(hinf()[row][ci], hinf_p()[row][ci], mode, A(row), buffer, hslice, ti, 0),
                                    "Failed to evaluate the dense mean field contribution.");
                }
                else
                {
                    CALL_AND_HANDLE(_evaluate_term_dense(hinf()[row][ci], hinf_p()[row][ci], mode, A(row), A(col), buffer, hslice, ti, 0),
                                    "Failed to evaluate the dense mean field contribution.");
                }
            });
        }

    protected:
        // Evaluation of dense terms contribuations
        template <typename opnode>
        static inline void _evaluate_term_dense(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &A, buffer_type &buffer, opnode &h, size_type ti, size_type dense_chunk)
        {
            const size_type dmw = hinf.dense_mf_width();
            const auto &h_p = h.parent();
            const auto &nd_p = hinf_p.dense_tensor();
            const auto &dims_p = hinf_p.dense_child_dims();
            const size_type dwp = hinf_p.dense_width();

            ASSERT(dwp > 0 && mode < dims_p.size() && dims_p[mode] == dmw,
                   "Failed to evaluate the dense mean field contribution.  The parent's dense block does not match this node's dense mean field width.");

            size_type stride = 1;
            for (size_type nu = mode + 1; nu < dims_p.size(); ++nu)
            {
                stride *= dims_p[nu];
            }
            size_type npre = 1;
            for (size_type nu = 0; nu < mode; ++nu)
            {
                npre *= dims_p[nu];
            }

            auto _A = A.as_rank_3(mode);
            const size_type nr = _A.shape(1);
            const size_type msize = nr * nr;

            const size_type M = stride * dwp;
            const size_type chunk = (dense_chunk == 0 || dense_chunk > M) ? M : dense_chunk;

            CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti] = conj(A.as_matrix()), "Failed to compute conjugate of the A matrix.");

            auto &cb = buffer.dense_coeff[ti];
            auto &ab = buffer.dense_accum[ti];
            auto &wb = buffer.dense_weight[ti];
            CALL_AND_HANDLE(cb.resize(chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(ab.resize(dmw, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(wb.resize(dmw, chunk), "Failed to resize the dense section scratch buffer.");

            std::vector<std::array<size_type, 2>> sib;
            const size_type nmodes_p = dims_p.size();
            std::vector<size_type> pc(nmodes_p, 0);

            for (size_type pre = 0; pre < npre; ++pre)
            {
                for (size_type c0 = 0; c0 < M; c0 += chunk)
                {
                    const size_type nc = std::min(chunk, M - c0);
                    size_type last_post = std::numeric_limits<size_type>::max();

                    for (size_type r = 0; r < nc; ++r)
                    {
                        const size_type post = (c0 + r) / dwp;
                        const size_type q = (c0 + r) % dwp;

                        if (post != last_post)
                        {
                            sib.clear();
                            size_type rem = pre;
                            for (size_type nu = mode; nu-- > 0;)
                            {
                                pc[nu] = rem % dims_p[nu];
                                rem /= dims_p[nu];
                            }
                            rem = post;
                            for (size_type nu = nmodes_p; nu-- > mode + 1;)
                            {
                                pc[nu] = rem % dims_p[nu];
                                rem /= dims_p[nu];
                            }
                            for (size_type nu = 0; nu < nmodes_p; ++nu)
                            {
                                if (nu != mode)
                                {
                                    sib.push_back({{nu, pc[nu]}});
                                }
                            }
                            CALL_AND_HANDLE(kpo::kron_prod([&h](size_t nu, size_t cri)
                                                           { return h.parent()[nu]().spf(cri); },
                                                           sib, A, buffer.temp2[ti], buffer.res[ti]),
                                            "Failed to evaluate action of kronecker product operator.");
                            last_post = post;
                        }

                        CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                        if (!hinf_p.is_identity_mf_at(q))
                        {
                            CALL_AND_HANDLE(buffer.HA[ti] = buffer.res[ti] * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(buffer.HA[ti] = buffer.res[ti], "Failed to apply action of parent mean field operator.");
                        }

                        auto _HA = buffer.HA[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                        auto _temp = buffer.temp[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                        auto contract_val = contract(_temp, 0, 2, _HA, 0, 2);
                        if (contract_val.requires_workspace())
                        {
                            CALL_AND_HANDLE(buffer.dense_work[ti].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                        }
                        linalg::reinterpreted_tensor<T, 2, backend> cv(msize, true, cb.buffer() + r * msize, nr, nr);
                        CALL_AND_HANDLE(cv = contract_val.bind_workspace(buffer.dense_work[ti]), "Failed when evaluating the final contraction.");
                    }

                    // gather this chunk's coefficient block
                    for (size_type ind = 0; ind < dmw; ++ind)
                    {
                        linalg::reinterpreted_tensor<const T, 2, backend> src(nc, true, nd_p.buffer() + (pre * dmw + ind) * M + c0, 1, nc);
                        linalg::reinterpreted_tensor<T, 2, backend> dst(nc, true, wb.buffer() + ind * nc, 1, nc);
                        CALL_AND_HANDLE(dst = src, "Failed to copy the dense section coefficient block.");
                    }

                    linalg::reinterpreted_tensor<T, 2, backend> wv(dmw * chunk, false, wb.buffer(), dmw, nc);
                    linalg::reinterpreted_tensor<T, 2, backend> cblk(nc * msize, true, cb.buffer(), nc, msize);
                    CALL_AND_HANDLE(ab = wv * cblk, "Failed to combine the dense mean field contributions.");

                    for (size_type ind = 0; ind < dmw; ++ind)
                    {
                        linalg::reinterpreted_tensor<T, 2, backend> sv(msize, true, ab.buffer() + ind * msize, nr, nr);
                        CALL_AND_HANDLE(h().mf(ind) += sv, "Failed to accumulate the dense mean field contribution.");
                    }
                }
            }
        }

        // Bra != ket generalisation of _evaluate_term_dense above.  
        template <typename opnode>
        static inline void _evaluate_term_dense(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type &buffer, opnode &h, size_type ti, size_type dense_chunk)
        {
            const size_type dmw = hinf.dense_mf_width();
            const auto &h_p = h.parent();
            const auto &nd_p = hinf_p.dense_tensor();
            const auto &dims_p = hinf_p.dense_child_dims();
            const size_type dwp = hinf_p.dense_width();

            ASSERT(dwp > 0 && mode < dims_p.size() && dims_p[mode] == dmw,
                   "Failed to evaluate the dense mean field contribution.  The parent's dense block does not match this node's dense mean field width.");

            size_type stride = 1;
            for (size_type nu = mode + 1; nu < dims_p.size(); ++nu)
            {
                stride *= dims_p[nu];
            }
            size_type npre = 1;
            for (size_type nu = 0; nu < mode; ++nu)
            {
                npre *= dims_p[nu];
            }

            auto _A = A.as_rank_3(mode);
            auto _B = B.as_rank_3(mode);
            const size_type nrB = _B.shape(1);
            const size_type nrA = _A.shape(1);
            const size_type msize = nrB * nrA;

            const size_type M = stride * dwp;
            const size_type chunk = (dense_chunk == 0 || dense_chunk > M) ? M : dense_chunk;

            // Reserve enough capacity for the largest intermediate
            size_type reserve_total = std::max({A.size(0) * A.size(1), B.size(0) * B.size(1), _B.shape(0) * _A.shape(1) * _B.shape(2),  _B.shape(0) * _B.shape(1) * _B.shape(2)});
            CALL_AND_HANDLE(buffer.HA[ti].resize(1, reserve_total), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti].resize(1, reserve_total), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp2[ti].resize(1, reserve_total), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti].resize(B.size(0), B.size(1)), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti] = conj(B.as_matrix()), "Failed to compute conjugate of the B matrix.");

            auto &cb = buffer.dense_coeff[ti];
            auto &ab = buffer.dense_accum[ti];
            auto &wb = buffer.dense_weight[ti];
            CALL_AND_HANDLE(cb.resize(chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(ab.resize(dmw, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(wb.resize(dmw, chunk), "Failed to resize the dense section scratch buffer.");

            std::vector<std::array<size_type, 2>> sib;
            const size_type nmodes_p = dims_p.size();
            std::vector<size_type> pc(nmodes_p, 0);

            for (size_type pre = 0; pre < npre; ++pre)
            {
                for (size_type c0 = 0; c0 < M; c0 += chunk)
                {
                    const size_type nc = std::min(chunk, M - c0);
                    size_type last_post = std::numeric_limits<size_type>::max();

                    for (size_type r = 0; r < nc; ++r)
                    {
                        const size_type post = (c0 + r) / dwp;
                        const size_type q = (c0 + r) % dwp;

                        if (post != last_post)
                        {
                            sib.clear();
                            size_type rem = pre;
                            for (size_type nu = mode; nu-- > 0;)
                            {
                                pc[nu] = rem % dims_p[nu];
                                rem /= dims_p[nu];
                            }
                            rem = post;
                            for (size_type nu = nmodes_p; nu-- > mode + 1;)
                            {
                                pc[nu] = rem % dims_p[nu];
                                rem /= dims_p[nu];
                            }
                            for (size_type nu = 0; nu < nmodes_p; ++nu)
                            {
                                if (nu != mode)
                                {
                                    sib.push_back({{nu, pc[nu]}});
                                }
                            }
                            CALL_AND_HANDLE(kpo::kron_prod([&h](size_t nu, size_t cri)
                                                           { return h.parent()[nu]().spf(cri); },
                                                           [&h](size_t nu)
                                                           { return h.parent()[nu]().spf_id(); },
                                                           sib, B, A, mode, buffer.temp2[ti], buffer.res[ti]),
                                            "Failed to evaluate action of kronecker product operator.");
                            last_post = post;
                        }

                        if (!hinf_p.is_identity_mf_at(q))
                        {
                            CALL_AND_HANDLE(buffer.HA[ti] = buffer.res[ti] * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(buffer.HA[ti] = buffer.res[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                        }

                        auto _HA = buffer.HA[ti].reinterpret_shape(_B.shape(0), _A.shape(1), _B.shape(2));
                        auto _temp = buffer.temp[ti].reinterpret_shape(_B.shape(0), _B.shape(1), _B.shape(2));
                        auto contract_val = contract(_temp, 0, 2, _HA, 0, 2);
                        if (contract_val.requires_workspace())
                        {
                            CALL_AND_HANDLE(buffer.dense_work[ti].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                        }
                        linalg::reinterpreted_tensor<T, 2, backend> cv(msize, true, cb.buffer() + r * msize, nrB, nrA);
                        CALL_AND_HANDLE(cv = contract_val.bind_workspace(buffer.dense_work[ti]), "Failed when evaluating the final contraction.");
                    }

                    for (size_type ind = 0; ind < dmw; ++ind)
                    {
                        linalg::reinterpreted_tensor<const T, 2, backend> src(nc, true, nd_p.buffer() + (pre * dmw + ind) * M + c0, 1, nc);
                        linalg::reinterpreted_tensor<T, 2, backend> dst(nc, true, wb.buffer() + ind * nc, 1, nc);
                        CALL_AND_HANDLE(dst = src, "Failed to copy the dense section coefficient block.");
                    }

                    linalg::reinterpreted_tensor<T, 2, backend> wv(dmw * chunk, false, wb.buffer(), dmw, nc);
                    linalg::reinterpreted_tensor<T, 2, backend> cblk(nc * msize, true, cb.buffer(), nc, msize);
                    CALL_AND_HANDLE(ab = wv * cblk, "Failed to combine the dense mean field contributions.");

                    for (size_type ind = 0; ind < dmw; ++ind)
                    {
                        linalg::reinterpreted_tensor<T, 2, backend> sv(msize, true, ab.buffer() + ind * msize, nrB, nrA);
                        CALL_AND_HANDLE(h().mf(ind) += sv, "Failed to accumulate the dense mean field contribution.");
                    }
                }
            }
        }


    public:
        template <typename opnode>
        static inline void _evaluate_term_setup(const cinftype &hinf, const cinftype & /*hinf_p*/, size_type /*mode*/, const hdata & /*A*/, buffer_type & /*buffer*/, opnode &h, size_type /*ti*/)
        {
            const size_type dmw = hinf.dense_mf_width();
            for (size_type ind = 0; ind < dmw; ++ind)
            {
                h().mf(ind).fill_zeros();
            }
        }

        // A single sparse term of the mean field operator, bra == ket. 
        template <typename opnode>
        static inline void _evaluate_term_item(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &A, buffer_type &buffer, opnode &h, size_type ind, size_type ti)
        {
            const auto &h_p = h.parent();
            const size_type dmw = hinf.dense_mf_width();

            CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");

            // if the mean field operator is the identity then we don't need to do anything.
            if (!hinf[ind].is_identity_mf())
            {
                if (ind >= dmw)
                {
                    h().mf(ind).fill_zeros();
                }
                for (size_type it = 0; it < hinf[ind].nmf_terms(); ++it)
                {
                    size_type pi = hinf[ind].mf_indexing()[it].parent_index();

                    if (!hinf_p.is_identity_mf_at(pi))
                    {
                        CALL_AND_HANDLE(kron_prod(h, hinf, ind, it, A, buffer.HA[ti], buffer.temp[ti]), "Failed to evaluate action of kronecker product operator.");
                        CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(kron_prod(h, hinf, ind, it, A, buffer.temp[ti], buffer.HA[ti]), "Failed to evaluate action of kronecker product operator.");
                    }

                    CALL_AND_HANDLE(buffer.temp[ti] = conj(A.as_matrix()), "Failed to compute conjugate of the A matrix.");

                    try
                    {
                        auto _A = A.as_rank_3(mode);
                        auto _HA = buffer.HA[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                        auto _temp = buffer.temp[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));

                        auto contract_val = contract(_temp, 0, 2, _HA, 0, 2);
                        if(contract_val.requires_workspace())
                        {
                            CALL_AND_HANDLE(buffer.temp2[ti].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                        }
                        CALL_AND_HANDLE(h().mf(ind) += hinf[ind].mf_coeff(it) * (contract_val.bind_workspace(buffer.temp2[ti])), "Failed when evaluating the final contraction.");
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                }
            }
        }

        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1, size_t dense_chunk = 0)
        {
            try
            {
                const size_type dmw = hinf.dense_mf_width();
                const size_type dw = hinf.dense_width();

                CALL_AND_HANDLE(_evaluate_term_setup(hinf, hinf_p, mode, A, buffer, h, 0), "Failed to set up the mean field operator evaluation.");

                dispatch_work_items<backend>(hinf.nterms() - dw, nworkers, 0, [&](size_type sind, size_type ti)
                {
                    CALL_AND_HANDLE(_evaluate_term_item(hinf, hinf_p, mode, A, buffer, h, sind + dw, ti), "Failed to evaluate a mean field operator term.");
                });

                if (dmw > 0)
                {
                    CALL_AND_HANDLE(_evaluate_term_dense(hinf, hinf_p, mode, A, buffer, h, 0, dense_chunk),
                                    "Failed to evaluate the dense mean field contribution.");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        // Capacity needed by the largest reinterpretation used by the bra != ket
        static inline size_type _bra_ket_reserve(const hdata &B, const hdata &A, size_type mode)
        {
            auto _A0 = A.as_rank_3(mode);
            auto _B0 = B.as_rank_3(mode);
            size_type ha_total = _B0.shape(0) * _A0.shape(1) * _B0.shape(2);
            size_type btot_total = _B0.shape(0) * _B0.shape(1) * _B0.shape(2);
            return std::max({A.size(0) * A.size(1), B.size(0) * B.size(1), ha_total, btot_total});
        }

        template <typename opnode>
        static inline void _evaluate_term_setup(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type &buffer, opnode &h, size_type ti)
        {
            if (&A == &B)
            {
                CALL_AND_RETHROW(return _evaluate_term_setup(hinf, hinf_p, mode, A, buffer, h, ti));
            }

            const size_type dmw = hinf.dense_mf_width();
            try
            {

                const auto &h_p = h.parent();
                for (size_type ind = 0; ind < dmw; ++ind)
                {
                    h().mf(ind).fill_zeros();
                }
                const size_type reserve_total = _bra_ket_reserve(B, A, mode);
                {
                    // resize to maximum possible size - allocations will occur here if needed
                    CALL_AND_HANDLE(buffer.HA[ti].resize(1, reserve_total), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(1, reserve_total), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp2[ti].resize(1, reserve_total), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp2[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");

                    //resize down to actual size here
                    CALL_AND_HANDLE(kpo::kpo_id(h_p, A, mode, buffer.HA[ti], buffer.temp[ti]), "Failed to apply kronecker product operator.");
                    CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(B.size(0), B.size(1)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp[ti] = conj(B.as_matrix()), "Failed to compute conjugate of the A matrix.");
                    CALL_AND_HANDLE(buffer.temp2[ti].resize(B.size(0), B.size(1)), "failed to resize working buffers.");

                    try
                    {
                        auto _A = A.as_rank_3(mode);
                        auto _B = B.as_rank_3(mode);
                        auto _HA = buffer.HA[ti].reinterpret_shape(_B.shape(0), _A.shape(1), _B.shape(2));
                        auto _temp = buffer.temp[ti].reinterpret_shape(_B.shape(0), _B.shape(1), _B.shape(2));

                        auto contract_val = contract(_temp, 0, 2, _HA, 0, 2);
                        if (contract_val.requires_workspace())
                        {
                            CALL_AND_HANDLE(buffer.temp2[ti].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                        }
                        CALL_AND_HANDLE(h().mf_id() = contract_val.bind_workspace(buffer.temp2[ti]), "Failed when evaluating the final contraction.");
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        // A single sparse term of the mean field operator, bra != ket.  
        template <typename opnode>
        static inline void _evaluate_term_item(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type &buffer, opnode &h, size_type ind, size_type ti)
        {
            if (&A == &B)
            {
                CALL_AND_RETHROW(return _evaluate_term_item(hinf, hinf_p, mode, A, buffer, h, ind, ti));
            }
            const auto &h_p = h.parent();
            const size_type dmw = hinf.dense_mf_width();
            const size_type reserve_total = _bra_ket_reserve(B, A, mode);

            // if the mean field operator is the identity then we don't need to do anything.
            if (!hinf[ind].is_identity_mf())
            {
                CALL_AND_HANDLE(buffer.HA[ti].resize(1, reserve_total), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.temp[ti].resize(1, reserve_total), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.temp2[ti].resize(1, reserve_total), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");

                if (ind >= dmw)
                {
                    h().mf(ind).fill_zeros();
                }
                for (size_type it = 0; it < hinf[ind].nmf_terms(); ++it)
                {
                    size_type pi = hinf[ind].mf_indexing()[it].parent_index();

                    if (hinf[ind].mf_indexing()[it].sibling_indices().size() == 0)
                    {
                        CALL_AND_HANDLE(kpo::kpo_id(h_p, A, mode, buffer.HA[ti], buffer.temp[ti]), "Failed to apply kronecker product operator.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(kron_prod(h, hinf, ind, it, B, A, mode, buffer.HA[ti], buffer.temp[ti]), "Failed to evaluate action of kronecker product operator.");
                    }

                    if (!hinf_p.is_identity_mf_at(pi))
                    {
                        CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                    }

                    CALL_AND_HANDLE(buffer.temp[ti].resize(B.size(0), B.size(1)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp[ti] = conj(B.as_matrix()), "Failed to compute conjugate of the A matrix.");

                    try
                    {
                        auto _A = A.as_rank_3(mode);
                        auto _B = B.as_rank_3(mode);

                        auto _HA = buffer.HA[ti].reinterpret_shape(_B.shape(0), _A.shape(1), _B.shape(2));
                        auto _temp = buffer.temp[ti].reinterpret_shape(_B.shape(0), _B.shape(1), _B.shape(2));

                        auto contraction_op = contract(_temp, 0, 2, _HA, 0, 2);
                        buffer.temp2[ti].resize(1, contraction_op.working_size());
                        CALL_AND_HANDLE(h().mf(ind) += hinf[ind].mf_coeff(it) * (contraction_op.bind_workspace(buffer.temp2[ti])), "Failed when evaluating the final contraction.");
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                }
            }
        }

        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1, size_t dense_chunk = 0)
        {
            if (&A == &B)
            {
                CALL_AND_RETHROW(return _evaluate_term(hinf, hinf_p, mode, A, buffer, h, nworkers, dense_chunk));
            }
            try
            {
                const size_type dmw = hinf.dense_mf_width();
                const size_type dw = hinf.dense_width();

                CALL_AND_HANDLE(_evaluate_term_setup(hinf, hinf_p, mode, B, A, buffer, h, 0), "Failed to set up the mean field operator evaluation.");

                dispatch_work_items<backend>(hinf.nterms() - dw, nworkers, 0, [&](size_type sind, size_type ti)
                {
                    CALL_AND_HANDLE(_evaluate_term_item(hinf, hinf_p, mode, B, A, buffer, h, sind + dw, ti), "Failed to evaluate a mean field operator term.");
                });

                if (dmw > 0)
                {
                    CALL_AND_HANDLE(_evaluate_term_dense(hinf, hinf_p, mode, B, A, buffer, h, 0, dense_chunk),
                                    "Failed to evaluate the dense mean field contribution.");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        template <typename opnode>
        static inline void evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type& buffer, opnode &h, size_t opsum_nthreads = 1)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating a single term of in the mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (&A == &B)
            {
                CALL_AND_RETHROW(_evaluate_term(hinf, hinf_p, mode, A, buffer, h, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(_evaluate_term(hinf, hinf_p, mode, B, buffer, h, opsum_nthreads));
            }
        }

    public:
        template <typename opnode>
        static void kron_prod(const opnode &op, const cinftype &cinf, size_type ind, size_type ri, const hdata &A, mat &temp, mat &res)
        {
            CALL_AND_RETHROW(kpo::kron_prod([&op](size_t nu, size_t cri)
                                            { return op.parent()[nu]().spf(cri); }, cinf[ind].mf_indexing()[ri].sibling_indices(), A, temp, res));
        }

        // kronecker product operators for the operator type
        template <typename spfnode>
        static void kron_prod(const spfnode &op, const cinftype &cinf, size_type ind, size_type ri, const hdata &B, const hdata &A, size_type mode, mat &temp, mat &res)
        {
            ASSERT(op().has_identity(), "Cannot apply rectangular hamiltonian without having identity matrices bound");
            ASSERT(cinf[ind].mf_indexing()[ri].sibling_indices().size() != 0, "Cannot apply kron prod if all spf matrices are identity.");
            CALL_AND_RETHROW(
                kpo::kron_prod(
                    [&op](size_t nu, size_t cri)
                    { return op.parent()[nu]().spf(cri); },
                    [&op](size_t nu)
                    { return op.parent()[nu]().spf_id(); },
                    cinf[ind].mf_indexing()[ri].sibling_indices(), B, A, mode, temp, res));
        }

    }; // class mean field operator engine

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_//
