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

#ifndef PYTTN_TTNS_LIB_CORE_DENSE_SECTION_ENGINE_HPP_
#define PYTTN_TTNS_LIB_CORE_DENSE_SECTION_ENGINE_HPP_

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

#include "../operators/sop_operator.hpp"
#include "../operators/term_partition.hpp"
#include "kronecker_product_operator_helper.hpp"
#include "matrix_element_buffer.hpp"

namespace ttns
{

    //evaluate a operators dense section
    template <typename T, typename backend>
    class dense_section_engine
    {
    public:
        using kpo = kronecker_product_operator_mel<T, backend>;
        using size_type = typename linalg::traits<backend>::size_type;
        using mat = linalg::matrix<T, backend>;
        using buffer_type = matrix_element_buffer<T, backend>;
        using dense_type = dense_section<T, backend>;
        using cinftype = sttn_node_data<T, backend>;

        /// Decode a grid row into the {mode, operator index} list kron_prod consumes.
        static inline void row_factors(size_type row, const std::vector<size_t> &child_ranks, std::vector<std::array<size_type, 2>> &row_operators)
        {
            dense_type::row_factors(row, child_ranks, row_operators);
        }

    protected:

        //kronecker product batch size constraint
        static inline size_type clamp_kron_batch(size_type batch, size_type asize)
        {
            const size_type budget = buffer_type::default_term_batch_budget;
            const size_type per_node_cap = (asize == 0) ? std::numeric_limits<size_type>::max() : std::max<size_type>(size_type(1), budget / asize);
            const size_type b = batch < 1 ? size_type(1) : batch;
            return std::min(b, per_node_cap);
        }

        //build pattern group for dense nodes
        static inline void build_grid_pattern_group(size_type nmodes, size_type row0, size_type n, const std::vector<size_t> &child_ranks, pattern_group &group)
        {
            group.modes.resize(nmodes);
            for (size_type k = 0; k < nmodes; ++k){group.modes[k] = k;}
            group.members.resize(n);
            group.term_index.resize(n * nmodes);
            std::vector<std::array<size_type, 2>> row_operators;
            for (size_type j = 0; j < n; ++j)
            {
                row_factors(row0 + j, child_ranks, row_operators);
                group.members[j] = {{row0 + j, j}};
                for (size_type k = 0; k < nmodes; ++k){group.term_index[j * nmodes + k] = row_operators[k][1];}
            }
        }

    public:
        //evaluate single particle functions for bra != ket
        template <typename cinf_type, typename spfnode, typename Btype, typename buffer_t, typename applyf>
        static inline void single_particle(const cinf_type &cinf, const Btype &B, buffer_t &buffer, spfnode &hspf, size_type nr, size_type nc, size_type ti, size_type max_rows_per_chunk, applyf &&apply)
        {
            const auto &coefficients = cinf.dense_tensor();
            const auto &child_ranks = cinf.dense_child_dims();
            const size_type width = cinf.dense_width();
            const size_type nrows = coefficients.shape(0);
            const size_type msize = nr * nc;

            for (size_type ind = 0; ind < width; ++ind){hspf().spf(ind).fill_zeros();}

            const size_type rows_per_chunk = (max_rows_per_chunk == 0 || max_rows_per_chunk > nrows) ? nrows : max_rows_per_chunk;

            auto &term_results = buffer.term_results[ti];
            auto &combined_results = buffer.combined_results[ti];
            CALL_AND_HANDLE(term_results.resize(rows_per_chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(combined_results.resize(width, msize), "Failed to resize the dense section scratch buffer.");

            std::vector<std::array<size_type, 2>> row_operators;
            const auto &b = B.as_matrix();

            for (size_type row0 = 0; row0 < nrows; row0 += rows_per_chunk)
            {
                const size_type rows_in_chunk = std::min(rows_per_chunk, nrows - row0);
                for (size_type j = 0; j < rows_in_chunk; ++j)
                {
                    row_factors(row0 + j, child_ranks, row_operators);
                    CALL_AND_HANDLE(apply(row_operators), "Failed to apply kronecker product operator for a dense section entry.");
                    linalg::reinterpreted_tensor<T, 2, backend> row_result(msize, true, term_results.buffer() + j * msize, nr, nc);
                    CALL_AND_HANDLE(row_result = adjoint(b) * buffer.HA[ti], "Failed to reduce a dense section entry to its matrix element.");
                }

                linalg::reinterpreted_tensor<T, 2, backend> chunk_results(rows_in_chunk * msize, true, term_results.buffer(), rows_in_chunk, msize);
                CALL_AND_HANDLE(buffer.coefficient_block[ti].resize(rows_in_chunk, width), "Failed to resize the dense section coefficient block.");
                {
                    linalg::reinterpreted_tensor<const T, 2, backend> coefficient_view(rows_in_chunk * width, true, coefficients.buffer() + row0 * width, rows_in_chunk, width);
                    CALL_AND_HANDLE(buffer.coefficient_block[ti] = coefficient_view, "Failed to copy the dense section coefficient block.");
                }
                CALL_AND_HANDLE(combined_results = trans(buffer.coefficient_block[ti]) * chunk_results, "Failed to combine the dense section entries.");

                for (size_type ind = 0; ind < width; ++ind)
                {
                    linalg::reinterpreted_tensor<T, 2, backend> combined(msize, true, combined_results.buffer() + ind * msize, nr, nc);
                    CALL_AND_HANDLE(hspf().spf(ind) += combined, "Failed to accumulate the dense section contribution.");
                }
            }
        }

        //evaluate single particle functions for bra = ket
        template <typename cinf_type, typename spfnode, typename hdata_type, typename buffer_t, typename opfunc>
        static inline void single_particle_square(const cinf_type &cinf, const hdata_type &A, buffer_t &buffer, spfnode &hspf, size_type ti, size_type max_rows_per_chunk, opfunc &&op)
        {
            const auto &coefficients = cinf.dense_tensor();
            const auto &child_ranks = cinf.dense_child_dims();
            const size_type width = cinf.dense_width();
            const size_type nrows = coefficients.shape(0);
            const size_type nmodes = child_ranks.size();
            const size_type nr = A.size(1);
            const size_type msize = nr * nr;
            const size_type asize = A.size(0) * A.size(1);

            for (size_type ind = 0; ind < width; ++ind)
            {
                hspf().spf(ind).fill_zeros();
            }

            const size_type rows_per_chunk = (max_rows_per_chunk == 0 || max_rows_per_chunk > nrows) ? nrows : max_rows_per_chunk;
            const size_type kron_batch = clamp_kron_batch(buffer.batch, asize);

            auto &block_results = buffer.block_results[ti];
            auto &combined_results = buffer.combined_results[ti];
            CALL_AND_HANDLE(block_results.resize(rows_per_chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(combined_results.resize(width, msize), "Failed to resize the dense section scratch buffer.");

            const auto &a = A.as_matrix();
            std::vector<std::array<size_type, 2>> row_operators;

            for (size_type row0 = 0; row0 < nrows; row0 += rows_per_chunk)
            {
                const size_type rows_in_chunk = std::min(rows_per_chunk, nrows - row0);

                for (size_type sub0 = 0; sub0 < rows_in_chunk; sub0 += kron_batch)
                {
                    const size_type sub_n = std::min(kron_batch, rows_in_chunk - sub0);
                    if (sub_n < kpo::default_min_batch)
                    {
                        // small sub-batch
                        for (size_type k = 0; k < sub_n; ++k)
                        {
                            const size_type j = sub0 + k;
                            row_factors(row0 + j, child_ranks, row_operators);
                            CALL_AND_HANDLE(kpo::kron_prod(op, row_operators, A, buffer.temp[ti], buffer.HA[ti]), "Failed to apply kronecker product operator for a dense section entry.");
                            linalg::reinterpreted_tensor<T, 2, backend> row_result(msize, true, block_results.buffer() + j * msize, nr, nr);
                            CALL_AND_HANDLE(row_result = adjoint(a) * buffer.HA[ti], "Failed to reduce a dense section entry to its matrix element.");
                        }
                    }
                    else
                    {
                        pattern_group group;
                        build_grid_pattern_group(nmodes, row0 + sub0, sub_n, child_ranks, group);
                        CALL_AND_HANDLE(mean_field_workspace::report(sub_n * asize, buffer.term_results[ti].capacity(), "dense_section_engine.hpp: spf kron batch"), "Failed to report workspace usage.");
                        CALL_AND_HANDLE(kpo::kron_prod_batched(op, group, 0, sub_n, A, buffer.term_results[ti], buffer.term_scratch[ti], buffer.term_stack[ti]),
                                        "Failed to apply the batched kronecker product operator for a dense section sub-batch.");
                        auto &kron_stack = buffer.term_results[ti];
                        for (size_type k = 0; k < sub_n; ++k)
                        {
                            const size_type j = sub0 + k;
                            linalg::reinterpreted_tensor<T, 2, backend> HA_j(asize, true, kron_stack.buffer() + k * asize, A.size(0), A.size(1));
                            linalg::reinterpreted_tensor<T, 2, backend> row_result(msize, true, block_results.buffer() + j * msize, nr, nr);
                            CALL_AND_HANDLE(row_result = adjoint(a) * HA_j, "Failed to reduce a dense section entry to its matrix element.");
                        }
                    }
                }

                // the coefficient gemm and scatter - unchanged shape/order from HEAD
                linalg::reinterpreted_tensor<T, 2, backend> chunk_results(rows_in_chunk * msize, true, block_results.buffer(), rows_in_chunk, msize);
                CALL_AND_HANDLE(buffer.coefficient_block[ti].resize(rows_in_chunk, width), "Failed to resize the dense section coefficient block.");
                {
                    linalg::reinterpreted_tensor<const T, 2, backend> coefficient_view(rows_in_chunk * width, true, coefficients.buffer() + row0 * width, rows_in_chunk, width);
                    CALL_AND_HANDLE(buffer.coefficient_block[ti] = coefficient_view, "Failed to copy the dense section coefficient block.");
                }
                CALL_AND_HANDLE(combined_results = trans(buffer.coefficient_block[ti]) * chunk_results, "Failed to combine the dense section entries.");

                for (size_type ind = 0; ind < width; ++ind)
                {
                    linalg::reinterpreted_tensor<T, 2, backend> combined(msize, true, combined_results.buffer() + ind * msize, nr, nr);
                    CALL_AND_HANDLE(hspf().spf(ind) += combined, "Failed to accumulate the dense section contribution.");
                }
            }
        }

        //dense mfo update bra = ket 
        template <typename cinf_type, typename hdata_type, typename opnode, typename buffer_t>
        static inline void mean_field(const cinf_type &hinf, const cinf_type &hinf_p, size_type mode, const hdata_type &A,
                                      buffer_t &buffer, opnode &h, size_type ti, size_type max_rows_per_chunk)
        {
            const size_type mf_width = hinf.dense_mf_width();
            const auto &h_p = h.parent();
            const auto &parent_coefficients = hinf_p.dense_tensor();
            const auto &parent_child_ranks = hinf_p.dense_child_dims();
            const size_type parent_width = hinf_p.dense_width();

            ASSERT(parent_width > 0 && mode < parent_child_ranks.size() && parent_child_ranks[mode] == mf_width,
                   "Failed to evaluate the dense mean field contribution.  The parent's dense block does not match this node's dense mean field width.");

            size_type npost = 1;
            for (size_type nu = mode + 1; nu < parent_child_ranks.size(); ++nu){npost *= parent_child_ranks[nu];}
            size_type npre = 1;
            for (size_type nu = 0; nu < mode; ++nu){npre *= parent_child_ranks[nu];}

            auto _A = A.as_rank_3(mode);
            const size_type nr = _A.shape(1);
            const size_type msize = nr * nr;
            const size_type asize = A.size(0) * A.size(1);
            const size_type parent_nmodes = parent_child_ranks.size();

            const size_type nterms_per_pre = npost * parent_width;
            const size_type rows_per_chunk = (max_rows_per_chunk == 0 || max_rows_per_chunk > nterms_per_pre) ? nterms_per_pre : max_rows_per_chunk;
            const size_type kron_batch = clamp_kron_batch(buffer.batch, asize);

            const size_type post_group_span = kron_batch * parent_width;

            CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti] = conj(A.as_matrix()), "Failed to compute conjugate of the A matrix.");

            auto &block_results = buffer.block_results[ti];
            auto &combined_results = buffer.combined_results[ti];
            auto &coefficient_block = buffer.coefficient_block[ti];
            CALL_AND_HANDLE(block_results.resize(rows_per_chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(combined_results.resize(mf_width, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(coefficient_block.resize(mf_width, rows_per_chunk), "Failed to resize the dense section scratch buffer.");

            std::vector<std::array<size_type, 2>> sibling_operators;
            std::vector<size_type> parent_digits(parent_nmodes, 0);
            auto parent_spf = [&h](size_t nu, size_t cri) -> decltype(auto)
            { return h.parent()[nu]().spf(cri); };

            // finish one row r
            auto finish_row = [&](size_type r)
            {
                auto _HA = buffer.HA[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                auto _temp = buffer.temp[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                auto contract_val = linalg::tensordot(_temp, _HA, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                {
                    const size_type wsize = contract_val.bound_workspace_size();
                    if (wsize != 0)
                    {
                        mean_field_workspace::report(wsize, buffer.temp2[ti].capacity(), "dense_section_engine.hpp: dense mean field");
                        CALL_AND_HANDLE(buffer.temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                    }
                }
                linalg::reinterpreted_tensor<T, 2, backend> row_result(msize, true, block_results.buffer() + r * msize, nr, nr);
                CALL_AND_HANDLE(row_result = contract_val.bind_workspace(buffer.temp2[ti]), "Failed when evaluating the final contraction.");
            };

            for (size_type pre = 0; pre < npre; ++pre)
            {
                for (size_type row0 = 0; row0 < nterms_per_pre; row0 += rows_per_chunk)
                {
                    const size_type rows_in_chunk = std::min(rows_per_chunk, nterms_per_pre - row0);

                    for (size_type sub0 = 0; sub0 < rows_in_chunk; sub0 += post_group_span)
                    {
                        const size_type sub_n_rows = std::min(post_group_span, rows_in_chunk - sub0);
                        const size_type post_start = (row0 + sub0) / parent_width;
                        const size_type post_end = (row0 + sub0 + sub_n_rows - 1) / parent_width;
                        const size_type posts_in_group = post_end - post_start + 1;

                        if (posts_in_group < kpo::default_min_batch)
                        {
                            //for small groups do contractions seriallly
                            size_type last_post = std::numeric_limits<size_type>::max();
                            for (size_type r = sub0; r < sub0 + sub_n_rows; ++r)
                            {
                                const size_type post = (row0 + r) / parent_width;
                                const size_type q = (row0 + r) % parent_width;

                                if (post != last_post)
                                {
                                    dense_type::sibling_factors(pre, post, mode, parent_child_ranks, parent_digits, sibling_operators);
                                    CALL_AND_HANDLE(kpo::kron_prod(parent_spf, sibling_operators, A, buffer.temp2[ti], buffer.res[ti]),"Failed to evaluate action of kronecker product operator.");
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
                                finish_row(r);
                            }
                        }
                        else
                        {
                            //handle the batched contractions
                            pattern_group group;
                            group.modes.resize(parent_nmodes - 1);
                            {
                                size_type idx = 0;
                                for (size_type nu = 0; nu < parent_nmodes; ++nu)
                                {
                                    if (nu != mode){group.modes[idx++] = nu;}
                                }
                            }
                            group.members.resize(posts_in_group);
                            group.term_index.resize(posts_in_group * group.modes.size());
                            for (size_type m = 0; m < posts_in_group; ++m)
                            {
                                const size_type post = post_start + m;
                                dense_type::sibling_factors(pre, post, mode, parent_child_ranks, parent_digits, sibling_operators);
                                group.members[m] = {{post, m}};
                                for (size_type k = 0; k < group.modes.size(); ++k){group.term_index[m * group.modes.size() + k] = sibling_operators[k][1];}
                            }
                            CALL_AND_HANDLE(mean_field_workspace::report(posts_in_group * asize, buffer.term_results[ti].capacity(), "dense_section_engine.hpp: mean field kron batch"), "Failed to report workspace usage.");
                            CALL_AND_HANDLE(kpo::kron_prod_batched(parent_spf, group, 0, posts_in_group, A, buffer.term_results[ti], buffer.term_scratch[ti], buffer.term_stack[ti]),
                                            "Failed to apply the batched kronecker product operator for a dense mean field sub-batch.");
                            auto &kron_stack = buffer.term_results[ti];

                            for (size_type r = sub0; r < sub0 + sub_n_rows; ++r)
                            {
                                const size_type post = (row0 + r) / parent_width;
                                const size_type q = (row0 + r) % parent_width;
                                const size_type m = post - post_start;
                                linalg::reinterpreted_tensor<T, 2, backend> X_post(asize, true, kron_stack.buffer() + m * asize, A.size(0), A.size(1));
                                CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                                if (!hinf_p.is_identity_mf_at(q))
                                {
                                    CALL_AND_HANDLE(buffer.HA[ti] = X_post * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(buffer.HA[ti] = X_post, "Failed to apply action of parent mean field operator.");
                                }
                                finish_row(r);
                            }
                        }
                    }

                    // gather this chunk's coefficient block - unchanged from HEAD
                    for (size_type ind = 0; ind < mf_width; ++ind)
                    {
                        linalg::reinterpreted_tensor<const T, 2, backend> src(rows_in_chunk, true, parent_coefficients.buffer() + (pre * mf_width + ind) * nterms_per_pre + row0, 1, rows_in_chunk);
                        linalg::reinterpreted_tensor<T, 2, backend> dst(rows_in_chunk, true, coefficient_block.buffer() + ind * rows_in_chunk, 1, rows_in_chunk);
                        CALL_AND_HANDLE(dst = src, "Failed to copy the dense section coefficient block.");
                    }

                    linalg::reinterpreted_tensor<T, 2, backend> coefficient_view(mf_width * rows_per_chunk, false, coefficient_block.buffer(), mf_width, rows_in_chunk);
                    linalg::reinterpreted_tensor<T, 2, backend> chunk_results(rows_in_chunk * msize, true, block_results.buffer(), rows_in_chunk, msize);
                    CALL_AND_HANDLE(combined_results = coefficient_view * chunk_results, "Failed to combine the dense mean field contributions.");

                    for (size_type ind = 0; ind < mf_width; ++ind)
                    {
                        linalg::reinterpreted_tensor<T, 2, backend> combined(msize, true, combined_results.buffer() + ind * msize, nr, nr);
                        CALL_AND_HANDLE(h().mf(ind) += combined, "Failed to accumulate the dense mean field contribution.");
                    }
                }
            }
        }

        //dense mfo update bra != ket 
        template <typename cinf_type, typename hdata_type, typename opnode, typename buffer_t>
        static inline void mean_field_cross(const cinf_type &hinf, const cinf_type &hinf_p, size_type mode, const hdata_type &B, const hdata_type &A,
                                            buffer_t &buffer, opnode &h, size_type ti, size_type max_rows_per_chunk,
                                            size_type reserve_total, size_type workspace_reserve_size)
        {
            const size_type mf_width = hinf.dense_mf_width();
            const auto &h_p = h.parent();
            const auto &parent_coefficients = hinf_p.dense_tensor();
            const auto &parent_child_ranks = hinf_p.dense_child_dims();
            const size_type parent_width = hinf_p.dense_width();

            ASSERT(parent_width > 0 && mode < parent_child_ranks.size() && parent_child_ranks[mode] == mf_width,
                   "Failed to evaluate the dense mean field contribution.  The parent's dense block does not match this node's dense mean field width.");

            size_type npost = 1;
            for (size_type nu = mode + 1; nu < parent_child_ranks.size(); ++nu){npost *= parent_child_ranks[nu];}
            size_type npre = 1;
            for (size_type nu = 0; nu < mode; ++nu){npre *= parent_child_ranks[nu];}

            auto _A = A.as_rank_3(mode);
            auto _B = B.as_rank_3(mode);
            const size_type nrB = _B.shape(1);
            const size_type nrA = _A.shape(1);
            const size_type msize = nrB * nrA;

            const size_type nterms_per_pre = npost * parent_width;
            const size_type rows_per_chunk = (max_rows_per_chunk == 0 || max_rows_per_chunk > nterms_per_pre) ? nterms_per_pre : max_rows_per_chunk;

            // Reserve enough capacity for the largest intermediate
            CALL_AND_HANDLE(buffer.HA[ti].resize(1, reserve_total), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti].resize(1, reserve_total), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp2[ti].resize(1, workspace_reserve_size), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti].resize(B.size(0), B.size(1)), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti] = conj(B.as_matrix()), "Failed to compute conjugate of the B matrix.");

            auto &term_results = buffer.term_results[ti];
            auto &combined_results = buffer.combined_results[ti];
            auto &coefficient_block = buffer.coefficient_block[ti];
            CALL_AND_HANDLE(term_results.resize(rows_per_chunk, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(combined_results.resize(mf_width, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(coefficient_block.resize(mf_width, rows_per_chunk), "Failed to resize the dense section scratch buffer.");

            std::vector<std::array<size_type, 2>> sibling_operators;
            const size_type parent_nmodes = parent_child_ranks.size();
            std::vector<size_type> parent_digits(parent_nmodes, 0);

            for (size_type pre = 0; pre < npre; ++pre)
            {
                for (size_type row0 = 0; row0 < nterms_per_pre; row0 += rows_per_chunk)
                {
                    const size_type rows_in_chunk = std::min(rows_per_chunk, nterms_per_pre - row0);
                    size_type last_post = std::numeric_limits<size_type>::max();

                    for (size_type r = 0; r < rows_in_chunk; ++r)
                    {
                        const size_type post = (row0 + r) / parent_width;
                        const size_type q = (row0 + r) % parent_width;

                        if (post != last_post)
                        {
                            dense_type::sibling_factors(pre, post, mode, parent_child_ranks, parent_digits, sibling_operators);
                            CALL_AND_HANDLE(kpo::kron_prod([&h](size_t nu, size_t cri) -> decltype(auto)
                                                           { return h.parent()[nu]().spf(cri); },
                                                           [&h](size_t nu) -> decltype(auto)
                                                           { return h.parent()[nu]().spf_id(); },
                                                           sibling_operators, B, A, mode, buffer.temp2[ti], buffer.res[ti]),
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
                        auto contract_val = linalg::tensordot(_temp, _HA, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                        {
                            const size_type wsize = contract_val.bound_workspace_size();
                            if (wsize != 0)
                            {
                                mean_field_workspace::report(wsize, buffer.temp2[ti].capacity(), "dense_section_engine.hpp: dense mean field cross");
                                CALL_AND_HANDLE(buffer.temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                            }
                        }
                        linalg::reinterpreted_tensor<T, 2, backend> row_result(msize, true, term_results.buffer() + r * msize, nrB, nrA);
                        CALL_AND_HANDLE(row_result = contract_val.bind_workspace(buffer.temp2[ti]), "Failed when evaluating the final contraction.");
                    }

                    for (size_type ind = 0; ind < mf_width; ++ind)
                    {
                        linalg::reinterpreted_tensor<const T, 2, backend> src(rows_in_chunk, true, parent_coefficients.buffer() + (pre * mf_width + ind) * nterms_per_pre + row0, 1, rows_in_chunk);
                        linalg::reinterpreted_tensor<T, 2, backend> dst(rows_in_chunk, true, coefficient_block.buffer() + ind * rows_in_chunk, 1, rows_in_chunk);
                        CALL_AND_HANDLE(dst = src, "Failed to copy the dense section coefficient block.");
                    }

                    linalg::reinterpreted_tensor<T, 2, backend> coefficient_view(mf_width * rows_per_chunk, false, coefficient_block.buffer(), mf_width, rows_in_chunk);
                    linalg::reinterpreted_tensor<T, 2, backend> chunk_results(rows_in_chunk * msize, true, term_results.buffer(), rows_in_chunk, msize);
                    CALL_AND_HANDLE(combined_results = coefficient_view * chunk_results, "Failed to combine the dense mean field contributions.");

                    for (size_type ind = 0; ind < mf_width; ++ind)
                    {
                        linalg::reinterpreted_tensor<T, 2, backend> combined(msize, true, combined_results.buffer() + ind * msize, nrB, nrA);
                        CALL_AND_HANDLE(h().mf(ind) += combined, "Failed to accumulate the dense mean field contribution.");
                    }
                }
            }
        }

        //evaluation of krylov action (H |v>) of the dense section at a branch node, bra = ket
        template <typename vtype, typename soptype, typename cinf_type, typename buffer_t, typename rtype>
        static inline void krylov_action(const vtype &v, const soptype &h, const cinf_type &cinf, buffer_t &buffer, rtype &res, size_t ti, size_t max_rows_per_chunk)
        {
            const auto &coefficients = cinf.dense_tensor();
            const auto &child_ranks = cinf.dense_child_dims();
            const size_type width = cinf.dense_width();
            const size_type nrows = coefficients.shape(0);
            const size_type nmodes = child_ranks.size();
            // v is a ttn_node_data_view (the Krylov vector), which only exposes
            // shape(), not size(i) - see p/q below, which already read v.shape(1).
            const size_type asize_v = v.shape(0) * v.shape(1);

            const bool mf_identity = cinf.is_identity_mf_at(0);
            const size_type p = mf_identity ? v.shape(1) : h().mf(0).shape(0);
            const size_type q = mf_identity ? v.shape(1) : h().mf(0).shape(1);
            const size_type msize = p * q;

            const size_type rows_per_chunk = (max_rows_per_chunk == 0 || max_rows_per_chunk > nrows) ? nrows : max_rows_per_chunk;
            const size_type kron_batch = clamp_kron_batch(buffer.batch, asize_v);

            // term_results holds the stacked mean field matrices here rather than
            // per row results - it is the term the coefficient gemm consumes.
            auto &mf_stack = buffer.mean_field_stack[ti];
            auto &combined_mf = buffer.combined_results[ti];
            CALL_AND_HANDLE(mf_stack.resize(width, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(combined_mf.resize(rows_per_chunk, msize), "Failed to resize the dense section scratch buffer.");

            if (mf_identity)
            {
                linalg::matrix<T, linalg::blas_backend> id(p, q, T(0.0));
                for (size_type i = 0; i < p; ++i)
                {
                    id(i, i) = T(1.0);
                }
                linalg::matrix<T, backend> idb(id);
                for (size_type ind = 0; ind < width; ++ind)
                {
                    linalg::reinterpreted_tensor<T, 2, backend> mv(msize, true, mf_stack.buffer() + ind * msize, p, q);
                    CALL_AND_HANDLE(mv = idb, "Failed to stack the dense section mean field matrices.");
                }
            }
            else
            {
                for (size_type ind = 0; ind < width; ++ind)
                {
                    linalg::reinterpreted_tensor<T, 2, backend> mv(msize, true, mf_stack.buffer() + ind * msize, p, q);
                    CALL_AND_HANDLE(mv = h().mf(ind), "Failed to stack the dense section mean field matrices.");
                }
            }

            std::vector<std::array<size_type, 2>> row_operators;
            auto &scratch = buffer.HA[ti];
            auto &kron_result = buffer.temp[ti];
            auto op = [&h](size_t nu, size_t cri) -> decltype(auto)
            { return h[nu]().spf(cri); };

            for (size_type row0 = 0; row0 < nrows; row0 += rows_per_chunk)
            {
                const size_type rows_in_chunk = std::min(rows_per_chunk, nrows - row0);
                {
                    linalg::reinterpreted_tensor<const T, 2, backend> coefficient_view(rows_in_chunk * width, true, coefficients.buffer() + row0 * width, rows_in_chunk, width);
                    CALL_AND_HANDLE(buffer.coefficient_block[ti].resize(rows_in_chunk, width), "Failed to resize the dense section coefficient block.");
                    CALL_AND_HANDLE(buffer.coefficient_block[ti] = coefficient_view, "Failed to copy the dense section coefficient block.");
                }
                linalg::reinterpreted_tensor<T, 2, backend> combined_view(rows_in_chunk * msize, false, combined_mf.buffer(), rows_in_chunk, msize);
                CALL_AND_HANDLE(combined_view = buffer.coefficient_block[ti] * mf_stack, "Failed to combine the dense section mean field matrices.");

                for (size_type sub0 = 0; sub0 < rows_in_chunk; sub0 += kron_batch)
                {
                    const size_type sub_n = std::min(kron_batch, rows_in_chunk - sub0);
                    if (sub_n < kpo::default_min_batch)
                    {
                        // small sub-batch: the untouched per row chain
                        for (size_type k = 0; k < sub_n; ++k)
                        {
                            const size_type j = sub0 + k;
                            row_factors(row0 + j, child_ranks, row_operators);
                            CALL_AND_HANDLE(kpo::kron_prod(op, row_operators, v, scratch, kron_result), "Failed to apply kronecker product operator.");
                            linalg::reinterpreted_tensor<T, 2, backend> row_mf(msize, true, combined_mf.buffer() + j * msize, p, q);
                            CALL_AND_HANDLE(res += kron_result * trans(row_mf), "Failed to apply the dense section mean field contribution.");
                        }
                    }
                    else
                    {
                        pattern_group group;
                        build_grid_pattern_group(nmodes, row0 + sub0, sub_n, child_ranks, group);
                        CALL_AND_HANDLE(mean_field_workspace::report(sub_n * asize_v, buffer.term_results[ti].capacity(), "dense_section_engine.hpp: krylov kron batch"), "Failed to report workspace usage.");
                        CALL_AND_HANDLE(kpo::kron_prod_batched(op, group, 0, sub_n, v, buffer.term_results[ti], buffer.term_scratch[ti], buffer.term_stack[ti]),
                                        "Failed to apply the batched kronecker product operator for a dense section sub-batch.");
                        auto &kron_stack = buffer.term_results[ti];
                        for (size_type k = 0; k < sub_n; ++k)
                        {
                            const size_type j = sub0 + k;
                            linalg::reinterpreted_tensor<T, 2, backend> X_j(asize_v, true, kron_stack.buffer() + k * asize_v, v.shape(0), v.shape(1));
                            linalg::reinterpreted_tensor<T, 2, backend> row_mf(msize, true, combined_mf.buffer() + j * msize, p, q);
                            CALL_AND_HANDLE(res += X_j * trans(row_mf), "Failed to apply the dense section mean field contribution.");
                        }
                    }
                }
            }
        }
        //evaluation of krylov action (H |v>) of the dense section at a branch node, bra != ket
        template <typename vtype, typename vbtype, typename soptype, typename cinf_type, typename buffer_t, typename rtype>
        static inline void krylov_action_cross(const vtype &v, const vbtype &vb, const soptype &h, const cinf_type &cinf, buffer_t &buffer, rtype &res, size_t ti, size_t max_rows_per_chunk)
        {
            const auto &coefficients = cinf.dense_tensor();
            const auto &child_ranks = cinf.dense_child_dims();
            const size_type width = cinf.dense_width();
            const size_type nrows = coefficients.shape(0);

            const bool mf_identity = cinf.is_identity_mf_at(0);
            const size_type p = mf_identity ? h().mf_id().shape(0) : h().mf(0).shape(0);
            const size_type q = mf_identity ? h().mf_id().shape(1) : h().mf(0).shape(1);
            const size_type msize = p * q;

            const size_type rows_per_chunk = (max_rows_per_chunk == 0 || max_rows_per_chunk > nrows) ? nrows : max_rows_per_chunk;

            auto &mf_stack = buffer.term_results[ti];
            auto &combined_mf = buffer.combined_results[ti];
            CALL_AND_HANDLE(mf_stack.resize(width, msize), "Failed to resize the dense section scratch buffer.");
            CALL_AND_HANDLE(combined_mf.resize(rows_per_chunk, msize), "Failed to resize the dense section scratch buffer.");

            for (size_type ind = 0; ind < width; ++ind)
            {
                linalg::reinterpreted_tensor<T, 2, backend> mv(msize, true, mf_stack.buffer() + ind * msize, p, q);
                if (mf_identity)
                {
                    CALL_AND_HANDLE(mv = h().mf_id(), "Failed to stack the dense section mean field matrices.");
                }
                else
                {
                    CALL_AND_HANDLE(mv = h().mf(ind), "Failed to stack the dense section mean field matrices.");
                }
            }

            std::vector<std::array<size_type, 2>> row_operators;
            auto &scratch = buffer.HA[ti];
            auto &kron_result = buffer.temp[ti];

            for (size_type row0 = 0; row0 < nrows; row0 += rows_per_chunk)
            {
                const size_type rows_in_chunk = std::min(rows_per_chunk, nrows - row0);
                {
                    linalg::reinterpreted_tensor<const T, 2, backend> coefficient_view(rows_in_chunk * width, true, coefficients.buffer() + row0 * width, rows_in_chunk, width);
                    CALL_AND_HANDLE(buffer.coefficient_block[ti].resize(rows_in_chunk, width), "Failed to resize the dense section coefficient block.");
                    CALL_AND_HANDLE(buffer.coefficient_block[ti] = coefficient_view, "Failed to copy the dense section coefficient block.");
                }
                linalg::reinterpreted_tensor<T, 2, backend> combined_view(rows_in_chunk * msize, false, combined_mf.buffer(), rows_in_chunk, msize);
                CALL_AND_HANDLE(combined_view = buffer.coefficient_block[ti] * mf_stack, "Failed to combine the dense section mean field matrices.");

                for (size_type j = 0; j < rows_in_chunk; ++j)
                {
                    row_factors(row0 + j, child_ranks, row_operators);
                    CALL_AND_HANDLE(kpo::kron_prod([&h](size_t nu, size_t cri) -> decltype(auto)
                                                   { return h[nu]().spf(cri); },
                                                   [&h](size_t nu) -> decltype(auto)
                                                   { return h[nu]().spf_id(); },
                                                   row_operators, vb, v, scratch, kron_result),
                                    "Failed to apply kronecker product operator.");
                    linalg::reinterpreted_tensor<T, 2, backend> row_mf(msize, true, combined_mf.buffer() + j * msize, p, q);
                    CALL_AND_HANDLE(res += kron_result * trans(row_mf), "Failed to apply the dense section mean field contribution.");
                }
            }
        }

        //Evaluation of two site energy variance contribution of dense section.  Applied down tree
        template <typename cinf_type, typename hdata_type, typename envnode, typename restype, typename triadtype, typename indextype>
        static inline void two_site_lower(const cinf_type &hinf, const hdata_type &A, const envnode &h, restype &res, triadtype &HA, triadtype &temp,
                                          triadtype &term_results, triadtype &term_scratch, triadtype &term_stack,
                                          const indextype &hinds, size_type ndense, size_type kron_batch_raw)
        {
            const auto &coefficients = hinf.dense_tensor();
            const auto &child_ranks = hinf.dense_child_dims();
            const size_type nrows = coefficients.shape(0);
            const size_type nmodes = child_ranks.size();
            const size_type asize = A.size(0) * A.size(1);

            coefficients.from_host();

            CALL_AND_HANDLE(HA[0].resize(A.size(0), A.size(1)), "Failed to resize temporary array.");
            CALL_AND_HANDLE(temp[0].resize(A.size(0), A.size(1)), "Failed to resize temporary array.");
            for (size_type r = 0; r < ndense; ++r){CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");}

            if (ndense == 0){return;}

            const size_type kron_batch = clamp_kron_batch(kron_batch_raw, asize);
            std::vector<std::array<size_type, 2>> row_operators;
            auto op = [&h](size_t nu, size_t cri) -> decltype(auto)
            { return h[nu]().spf(cri); };

            // hoisted once - see the class docstring above
            linalg::matrix<T, linalg::blas_backend> coeff_host(kron_batch, ndense);
            mat coeff_block(kron_batch, ndense);
            mat combined(ndense, asize);

            for (size_type row0 = 0; row0 < nrows; row0 += kron_batch)
            {
                const size_type rows_in_chunk = std::min(kron_batch, nrows - row0);

                if (rows_in_chunk < kpo::default_min_batch)
                {
                    // small sub-batch: the untouched per row, host scalar chain
                    for (size_type j = 0; j < rows_in_chunk; ++j)
                    {
                        const size_type row = row0 + j;
                        CALL_AND_HANDLE(row_factors(row, child_ranks, row_operators), "Failed to decode the dense section's child multi-index.");
                        CALL_AND_HANDLE(kpo::kron_prod(op, row_operators, A, temp[0], HA[0]), "Failed to apply kronecker product operator for a dense section entry.");
                        for (size_type r = 0; r < ndense; ++r)
                        {
                            const T weight = coefficients(row, hinds[r]);
                            if (weight != T(0))
                            {
                                CALL_AND_HANDLE(res[r] += weight * HA[0], "Failed to accumulate the dense section contribution.");
                            }
                        }
                    }
                }
                else
                {
                    pattern_group group;
                    build_grid_pattern_group(nmodes, row0, rows_in_chunk, child_ranks, group);
                    CALL_AND_HANDLE(mean_field_workspace::report(rows_in_chunk * asize, term_results[0].capacity(), "dense_section_engine.hpp: two site lower kron batch"), "Failed to report workspace usage.");
                    CALL_AND_HANDLE(kpo::kron_prod_batched(op, group, 0, rows_in_chunk, A, term_results[0], term_scratch[0], term_stack[0]),
                                    "Failed to apply the batched kronecker product operator for a dense section sub-batch.");
                    auto &kron_stack = term_results[0];

                    CALL_AND_HANDLE(coeff_host.resize(rows_in_chunk, ndense), "Failed to resize the two site coefficient gather buffer.");
                    for (size_type j = 0; j < rows_in_chunk; ++j)
                    {
                        for (size_type r = 0; r < ndense; ++r)
                        {
                            coeff_host(j, r) = coefficients(row0 + j, hinds[r]);
                        }
                    }
                    CALL_AND_HANDLE(coeff_block.resize(rows_in_chunk, ndense), "Failed to resize the two site coefficient block.");
                    CALL_AND_HANDLE(coeff_block = coeff_host, "Failed to copy the two site coefficient block.");

                    linalg::reinterpreted_tensor<T, 2, backend> chunk_results(rows_in_chunk * asize, true, kron_stack.buffer(), rows_in_chunk, asize);
                    CALL_AND_HANDLE(combined = trans(coeff_block) * chunk_results, "Failed to combine the dense section entries.");
                    for (size_type r = 0; r < ndense; ++r)
                    {
                        linalg::reinterpreted_tensor<T, 2, backend> combined_r(asize, true, combined.buffer() + r * asize, A.size(0), A.size(1));
                        CALL_AND_HANDLE(res[r] += combined_r, "Failed to accumulate the dense section contribution.");
                    }
                }
            }
        }

        //Evaluation of two site energy variance contribution of dense section.  Applied up tree
        template <typename cinf_type, typename hdata_type, typename envnode, typename restype, typename triadtype, typename indextype>
        static inline void two_site_upper(const cinf_type &hinf, const cinf_type &hinf_p, size_type mode, const hdata_type &A, const envnode &h,
                                          restype &res, triadtype &HA, triadtype &temp,
                                          triadtype &term_results, triadtype &term_scratch, triadtype &term_stack,
                                          const indextype &hinds, size_type ndense, size_type kron_batch_raw)
        {
            const auto &h_p = h.parent();
            const size_type mf_width = hinf.dense_mf_width();
            const auto &parent_coefficients = hinf_p.dense_tensor();
            const auto &parent_child_ranks = hinf_p.dense_child_dims();
            const size_type parent_width = hinf_p.dense_width();
            const size_type parent_nmodes = parent_child_ranks.size();

            ASSERT(parent_width > 0 && mode < parent_nmodes && parent_child_ranks[mode] == mf_width,
                   "Failed to construct the two site energy terms.  The parent's dense block does not match this node's dense mean field width.");


            parent_coefficients.from_host();

            size_type npost = 1;
            for (size_type nu = mode + 1; nu < parent_nmodes; ++nu){npost *= parent_child_ranks[nu];}
            size_type npre = 1;
            for (size_type nu = 0; nu < mode; ++nu){npre *= parent_child_ranks[nu];}

            const size_type asize = A.size(0) * A.size(1);

            CALL_AND_HANDLE(HA[0].resize(A.size(0), A.size(1)), "Failed to resize temporary array.");
            CALL_AND_HANDLE(temp[0].resize(A.size(0), A.size(1)), "Failed to resize temporary array.");
            mat projected(A.size(0), A.size(1));
            for (size_type r = 0; r < ndense; ++r){CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");}

            if (ndense == 0 || npost == 0){return;}

            std::vector<std::array<size_type, 2>> sibling_operators;
            std::vector<size_type> parent_digits(parent_nmodes, 0);
            auto parent_spf = [&h](size_t nu, size_t cri) -> decltype(auto)
            { return h.parent()[nu]().spf(cri); };

            const size_type kron_batch = clamp_kron_batch(kron_batch_raw, asize);

            linalg::matrix<T, linalg::blas_backend> coeff_host(kron_batch, ndense);
            mat coeff_block(kron_batch, ndense);
            mat combined(ndense, asize);
            mat projected_stack(kron_batch, asize);

            for (size_type pre = 0; pre < npre; ++pre)
            {
                for (size_type post0 = 0; post0 < npost; post0 += kron_batch)
                {
                    const size_type posts_in_chunk = std::min(kron_batch, npost - post0);

                    if (posts_in_chunk < kpo::default_min_batch)
                    {
                        for (size_type dp = 0; dp < posts_in_chunk; ++dp)
                        {
                            const size_type post = post0 + dp;
                            dense_type::sibling_factors(pre, post, mode, parent_child_ranks, parent_digits, sibling_operators);

                            CALL_AND_HANDLE(kpo::kron_prod(parent_spf, sibling_operators, A, temp[0], HA[0]),
                                            "Failed to evaluate action of kronecker product operator.");

                            for (size_type q = 0; q < parent_width; ++q)
                            {
                                if (!hinf_p.is_identity_mf_at(q))
                                {
                                    CALL_AND_HANDLE(projected = HA[0] * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(projected = HA[0], "Failed to apply action of parent mean field operator.");
                                }

                                for (size_type r = 0; r < ndense; ++r)
                                {
                                    // parent row = (pre * parent_child_ranks[mode] + ind) * npost + post
                                    const size_type parent_row = (pre * mf_width + hinds[r]) * npost + post;
                                    const T weight = parent_coefficients(parent_row, q);
                                    if (weight != T(0))
                                    {
                                        auto rm = res[r].reinterpret_shape(A.shape(0), A.shape(1));
                                        CALL_AND_HANDLE(rm += weight * projected, "Failed to accumulate the dense mean field contribution.");
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        pattern_group group;
                        group.modes.resize(parent_nmodes - 1);
                        {
                            size_type idx = 0;
                            for (size_type nu = 0; nu < parent_nmodes; ++nu)
                            {
                                if (nu != mode)
                                {
                                    group.modes[idx++] = nu;
                                }
                            }
                        }
                        group.members.resize(posts_in_chunk);
                        group.term_index.resize(posts_in_chunk * group.modes.size());
                        for (size_type dp = 0; dp < posts_in_chunk; ++dp)
                        {
                            dense_type::sibling_factors(pre, post0 + dp, mode, parent_child_ranks, parent_digits, sibling_operators);
                            group.members[dp] = {{post0 + dp, dp}};
                            for (size_type k = 0; k < group.modes.size(); ++k)
                            {
                                group.term_index[dp * group.modes.size() + k] = sibling_operators[k][1];
                            }
                        }
                        CALL_AND_HANDLE(mean_field_workspace::report(posts_in_chunk * asize, term_results[0].capacity(), "dense_section_engine.hpp: two site upper kron batch"), "Failed to report workspace usage.");
                        CALL_AND_HANDLE(kpo::kron_prod_batched(parent_spf, group, 0, posts_in_chunk, A, term_results[0], term_scratch[0], term_stack[0]),
                                        "Failed to apply the batched kronecker product operator for a dense section sub-batch.");
                        auto &kron_stack = term_results[0];

                        CALL_AND_HANDLE(projected_stack.resize(posts_in_chunk, asize), "Failed to resize the two site projected stack.");
                        CALL_AND_HANDLE(coeff_block.resize(posts_in_chunk, ndense), "Failed to resize the two site coefficient block.");

                        for (size_type q = 0; q < parent_width; ++q)
                        {
                            const bool id_q = hinf_p.is_identity_mf_at(q);
                            for (size_type dp = 0; dp < posts_in_chunk; ++dp)
                            {
                                linalg::reinterpreted_tensor<T, 2, backend> X_post(asize, true, kron_stack.buffer() + dp * asize, A.size(0), A.size(1));
                                linalg::reinterpreted_tensor<T, 2, backend> proj_dp(asize, true, projected_stack.buffer() + dp * asize, A.size(0), A.size(1));
                                if (!id_q)
                                {
                                    CALL_AND_HANDLE(proj_dp = X_post * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(proj_dp = X_post, "Failed to apply action of parent mean field operator.");
                                }
                            }

                            CALL_AND_HANDLE(coeff_host.resize(posts_in_chunk, ndense), "Failed to resize the two site coefficient gather buffer.");
                            for (size_type dp = 0; dp < posts_in_chunk; ++dp)
                            {
                                const size_type post = post0 + dp;
                                for (size_type r = 0; r < ndense; ++r)
                                {
                                    const size_type parent_row = (pre * mf_width + hinds[r]) * npost + post;
                                    coeff_host(dp, r) = parent_coefficients(parent_row, q);
                                }
                            }
                            CALL_AND_HANDLE(coeff_block = coeff_host, "Failed to copy the two site coefficient block.");

                            linalg::reinterpreted_tensor<T, 2, backend> chunk_results(posts_in_chunk * asize, true, projected_stack.buffer(), posts_in_chunk, asize);
                            CALL_AND_HANDLE(combined = trans(coeff_block) * chunk_results, "Failed to combine the dense mean field contributions.");
                            for (size_type r = 0; r < ndense; ++r)
                            {
                                linalg::reinterpreted_tensor<T, 2, backend> combined_r(asize, true, combined.buffer() + r * asize, A.size(0), A.size(1));
                                auto rm = res[r].reinterpret_shape(A.shape(0), A.shape(1));
                                CALL_AND_HANDLE(rm += combined_r, "Failed to accumulate the dense mean field contribution.");
                            }
                        }
                    }
                }
            }
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_DENSE_SECTION_ENGINE_HPP_
