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

#ifndef PYTTN_TTNS_LIB_CORE_KRONECKER_PRODUCT_OPERATOR_HELPER_HPP_
#define PYTTN_TTNS_LIB_CORE_KRONECKER_PRODUCT_OPERATOR_HELPER_HPP_

#include <linalg/linalg.hpp>
#include "../ttn/ttn.hpp"
#include "../ttn/ms_ttn.hpp"
#include "../operators/sop_operator.hpp"
#include "../operators/term_partition.hpp"
#include "../operators/multiset_sop_operator.hpp"
#include "observable_node.hpp"
#include "multiset_sop_env_node.hpp"

namespace ttns
{

    template <typename T, typename backend>
    class kronecker_product_operator_mel
    {
    private:
        using hdata = ttn_node_data<T, backend>;
        using ms_hdata = multiset_node_data<T, backend>;

        using mat = linalg::matrix<T, backend>;
        using cinftype = sttn_node_data<T, backend>;

        using ob_type = observable_node_data<T, backend>;
        using observable_node = typename tree<ob_type>::node_type;

        using boolnode = typename tree<bool>::node_type;
        using size_type = typename linalg::traits<backend>::size_type;

    public:
        // kronecker product operators for matrix types
        static void apply(const observable_node &op, size_type r, const hdata &A, mat &temp, mat &res)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the action of a kronecker product of one-body operators on a site tensor.");
#endif
            try
            {
                bool first_call = true;
                bool res_set = true;

                for (size_type nu = 0; nu < op.size(); ++nu)
                {
                    auto _A = A.as_rank_3(nu);
                    auto _res = res.reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                    auto _temp = temp.reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                    if (first_call)
                    {
                        CALL_AND_HANDLE(_res = contract_mode(op[nu]()[r], _A), "Failed to compute kronecker product contraction.");
                        res_set = true;
                        first_call = false;
                    }
                    else if (res_set)
                    {
                        CALL_AND_HANDLE(_temp = contract_mode(op[nu]()[r], _res), "Failed to compute kronecker product contraction.");
                        res_set = false;
                    }
                    else
                    {
                        CALL_AND_HANDLE(_res = contract_mode(op[nu]()[r], _temp), "Failed to compute kronecker product contraction.");
                        res_set = true;
                    }
                }
                if (first_call)
                {
                    res_set = true;
                    res = A.as_matrix();
                }
                if (!res_set)
                {
                    res.swap_buffer(temp);
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("applying kronecker product operator.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

        static void apply(const observable_node &op, size_type r, const boolnode &is_id, const hdata &A, mat &temp, mat &res)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the action of a kronecker product of one-body operators on a site tensor, allowing for identity tensors.");
#endif
            try
            {
                bool first_call = true;
                bool res_set = true;

                for (size_type nu = 0; nu < op.size(); ++nu)
                {
                    if (!is_id[nu]())
                    {
                        auto _A = A.as_rank_3(nu);
                        auto _res = res.reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                        auto _temp = temp.reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                        if (first_call)
                        {
                            CALL_AND_HANDLE(_res = contract_mode(op[nu]()[r], _A), "Failed to compute kronecker product contraction.");
                            res_set = true;
                            first_call = false;
                        }
                        else if (res_set)
                        {
                            CALL_AND_HANDLE(_temp = contract_mode(op[nu]()[r], _res), "Failed to compute kronecker product contraction.");
                            res_set = false;
                        }
                        else
                        {
                            CALL_AND_HANDLE(_res = contract_mode(op[nu]()[r], _temp), "Failed to compute kronecker product contraction.");
                            res_set = true;
                        }
                    }
                }
                if (first_call)
                {
                    res_set = true;
                    res = A.as_matrix();
                }
                if (!res_set)
                {
                    res.swap_buffer(temp);
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("applying kronecker product operator.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

        // kronecker product operators for matrix types -  currently unsure if this works need to check it in the future.
        static void apply_rectangular(const observable_node &op, size_type r, const hdata &A, mat &temp, mat &res)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the action of a kronecker product of one-body operators on a site tensor.  Allowing for the operators to be rectangular matrices.");
#endif
            try
            {
                bool first_call = true;
                bool res_set = true;

                size_type Mshape;
                size_type Rshape;

                for (size_type nu = 0; nu < op.size(); ++nu)
                {
                    size_type m = op[nu]()[r].shape(0);
                    auto _A = A.as_rank_3(nu);
                    if (first_call)
                    {
                        Mshape = _A.shape(0);
                        Rshape = m;

                        CALL_AND_HANDLE(res.resize(1, Mshape * Rshape * _A.shape(2)), "Failed to resize temporary working buffer.");
                        auto _res = res.reinterpret_shape(Mshape, Rshape, _A.shape(2));

                        CALL_AND_HANDLE(_res = contract_mode(op[nu]()[r], _A), "Failed to compute kronecker product contraction.");
                        res_set = true;
                        first_call = false;
                    }
                    else
                    {
                        Mshape *= Rshape;
                        Rshape = m;
                        if (res_set)
                        {
                            CALL_AND_HANDLE(temp.resize(1, Mshape * Rshape * _A.shape(2)), "Failed to resize temporary working buffer.");
                            auto _res = res.reinterpret_shape(Mshape, _A.shape(1), _A.shape(2));
                            auto _temp = temp.reinterpret_shape(Mshape, Rshape, _A.shape(2));

                            CALL_AND_HANDLE(_temp = contract_mode(op[nu]()[r], _res), "Failed to compute kronecker product contraction.");
                            res_set = false;
                        }
                        else
                        {
                            CALL_AND_HANDLE(res.resize(1, Mshape * Rshape * _A.shape(2)), "Failed to resize temporary working buffer.");
                            auto _res = res.reinterpret_shape(Mshape, Rshape, _A.shape(2));
                            auto _temp = temp.reinterpret_shape(Mshape, _A.shape(1), _A.shape(2));

                            CALL_AND_HANDLE(_res = contract_mode(op[nu]()[r], _temp), "Failed to compute kronecker product contraction.");
                            res_set = true;
                        }
                    }
                }
                if (first_call)
                {
                    res_set = true;
                    res = A.as_matrix();
                }
                if (!res_set)
                {
                    res = temp;
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("applying kronecker product operator.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

    public:
        template <typename OP, typename A1, typename R1, typename t1>
        static void kron_prod_internal(const OP &op, A1 &_A, R1 &_res, t1 &_temp, bool &first_call, bool &res_set)
        {
            if (first_call)
            {
                CALL_AND_HANDLE(_res = contract_mode(op, _A), "Failed to compute kronecker product contraction.");
                res_set = true;
                first_call = false;
            }
            else if (res_set)
            {
                CALL_AND_HANDLE(_temp = contract_mode(op, _res), "Failed to compute kronecker product contraction.");
                res_set = false;
            }
            else
            {
                CALL_AND_HANDLE(_res = contract_mode(op, _temp), "Failed to compute kronecker product contraction.");
                res_set = true;
            }
        }

        template <typename A1, typename R1, typename t1>
        static void finalise(const A1 &A, R1 &res, t1 &temp, bool first_call, bool res_set, bool allow_swap = true)
        {
            if (first_call)
            {
                res_set = true;
                res = A;
            }
            if (!res_set)
            {
                if (allow_swap){res.swap_buffer(temp);}
                else{res = temp;}
            }
        }

    public:
        // kronecker product operators for the operator ype
        template <typename spfnode, typename spindtype, typename Atype>
        static void kron_prod(spfnode &&op, const spindtype &spinds, const Atype &A, mat &temp, mat &res)
        {
            try
            {
                temp.resize(A.shape(0), A.shape(1));
                res.resize(A.shape(0), A.shape(1));
                bool first_call = true;
                bool res_set = true;

                for (size_type ni = 0; ni < spinds.size(); ++ni)
                {
                    size_type nu = spinds[ni][0];
                    size_type cri = spinds[ni][1];

                    auto _A = A.as_rank_3(nu);
                    auto _res = res.reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                    auto _temp = temp.reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));

                    kron_prod_internal(op(nu, cri), _A, _res, _temp, first_call, res_set);
                }
                finalise(A.as_matrix(), res, temp, first_call, res_set);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

    public:
        template <typename OP, typename A1, typename R1, typename t1>
        static void kron_prod_rect_internal(const OP &op, A1 &_A, R1 &res, t1 &temp, size_type Mshape, size_type Rshape, bool &first_call, bool &res_set)
        {
            if (first_call)
            {
                CALL_AND_HANDLE(res.resize(Mshape * Rshape, _A.shape(2)), "Failed to resize temporary working buffer.");
                auto _res = res.reinterpret_shape(Mshape, Rshape, _A.shape(2));

                CALL_AND_HANDLE(_res = contract_mode(op, _A), "Failed to compute kronecker product contraction.");
                res_set = true;
                first_call = false;
            }
            else
            {
                if (res_set)
                {
                    CALL_AND_HANDLE(temp.resize(Mshape * Rshape, _A.shape(2)), "Failed to resize temporary working buffer.");
                    auto _res = res.reinterpret_shape(Mshape, _A.shape(1), _A.shape(2));
                    auto _temp = temp.reinterpret_shape(Mshape, Rshape, _A.shape(2));

                    CALL_AND_HANDLE(_temp = contract_mode(op, _res), "Failed to compute kronecker product contraction.");
                    res_set = false;
                }
                else
                {
                    CALL_AND_HANDLE(res.resize(Mshape * Rshape, _A.shape(2)), "Failed to resize temporary working buffer.");
                    auto _res = res.reinterpret_shape(Mshape, Rshape, _A.shape(2));
                    auto _temp = temp.reinterpret_shape(Mshape, _A.shape(1), _A.shape(2));

                    CALL_AND_HANDLE(_res = contract_mode(op, _temp), "Failed to compute kronecker product contraction.");
                    res_set = true;
                }
            }
        }

        template <typename A1, typename R1, typename t1>
        static void kron_prod_rect_skip(A1 &_A, R1 &res, t1 &temp, size_type Mshape, size_type Rshape, bool &first_call, bool &res_set)
        {
            if (first_call)
            {
                CALL_AND_HANDLE(res.resize(Mshape * Rshape, _A.shape(2)), "Failed to resize temporary working buffer.");
                auto _res = res.reinterpret_shape(Mshape, Rshape, _A.shape(2));
                CALL_AND_HANDLE(_res = _A, "Failed to compute kronecker product contraction.");
                res_set = true;
                first_call = false;
            }
            else
            {
                if (res_set)
                {
                    CALL_AND_HANDLE(temp.resize(Mshape * Rshape, _A.shape(2)), "Failed to resize temporary working buffer.");
                    auto _res = res.reinterpret_shape(Mshape, _A.shape(1), _A.shape(2));
                    auto _temp = temp.reinterpret_shape(Mshape, Rshape, _A.shape(2));

                    CALL_AND_HANDLE(_temp = _res, "Failed to compute kronecker product contraction.");
                    res_set = false;
                }
                else
                {
                    CALL_AND_HANDLE(res.resize(Mshape * Rshape, _A.shape(2)), "Failed to resize temporary working buffer.");
                    auto _res = res.reinterpret_shape(Mshape, Rshape, _A.shape(2));
                    auto _temp = temp.reinterpret_shape(Mshape, _A.shape(1), _A.shape(2));

                    CALL_AND_HANDLE(_res = _temp, "Failed to compute kronecker product contraction.");
                    res_set = true;
                }
            }
        }

    public:
        template <typename spfnode, typename Atype>
        static void kpo_id(const spfnode &op, const Atype &A, mat &temp, mat &res)
        {
            try
            {
                ASSERT(op().has_identity(), "Cannot apply rectangular hamiltonian without having identity matrices bound");
                bool first_call = true;
                bool res_set = true;

                size_type Mshape = 0;
                size_type Rshape = 0;

                for (size_type nu = 0; nu < op.size(); ++nu)
                {
                    size_type m = op[nu]().spf_id().shape(0);
                    auto _A = A.as_rank_3(nu);

                    if (first_call)
                    {
                        Mshape = _A.shape(0);
                        Rshape = m;
                    }
                    else
                    {
                        Mshape *= Rshape;
                        Rshape = m;
                    }

                    kron_prod_rect_internal(op[nu]().spf_id(), _A, res, temp, Mshape, Rshape, first_call, res_set);
                }
                finalise(A.as_matrix(), res, temp, first_call, res_set, false);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }
        template <typename spfnode, typename Atype>
        static void kpo_id(const spfnode &op, const Atype &A, size_t nuskip, mat &temp, mat &res)
        {
            try
            {
                ASSERT(op().has_identity(), "Cannot apply rectangular hamiltonian without having identity matrices bound");
                bool first_call = true;
                bool res_set = true;

                size_type Mshape = 0;
                size_type Rshape = 0;

                for (size_type nu = 0; nu < op.size(); ++nu)
                {
                    auto _A = A.as_rank_3(nu);
                    if (nu != nuskip)
                    {
                        size_type m = op[nu]().spf_id().shape(0);

                        if (first_call)
                        {
                            Mshape = _A.shape(0);
                            Rshape = m;
                        }
                        else
                        {
                            Mshape *= Rshape;
                            Rshape = m;
                        }

                        kron_prod_rect_internal(op[nu]().spf_id(), _A, res, temp, Mshape, Rshape, first_call, res_set);
                    }
                    else
                    {
                        if (first_call)
                        {
                            Mshape = _A.shape(0);
                            Rshape = _A.shape(1);
                        }
                        else
                        {
                            Mshape *= Rshape;
                            Rshape = _A.shape(1);
                        }
                        kron_prod_rect_skip(_A, res, temp, Mshape, Rshape, first_call, res_set);
                    }
                }
                finalise(A.as_matrix(), res, temp, first_call, res_set, false);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

        // kronecker product operators for the operator type
        template <typename spfnode, typename spfidnode, typename spindtype, typename Btype, typename Atype>
        static void kron_prod(spfnode &&op, spfidnode &&opid, const spindtype &spinds, const Btype &B, const Atype &A, mat &temp, mat &res)
        {
            try
            {
                bool first_call = true;
                bool res_set = true;

                size_type Mshape = 0;
                size_type Rshape = 0;

                size_t ni = 0;
                for (size_type _nu = 0; _nu < A.nmodes(); ++_nu)
                {
                    bool matches = (ni < spinds.size()) && (spinds[ni][0] == _nu);
                    size_type m = B.dim(_nu);

                    auto _A = A.as_rank_3(_nu);

                    if (first_call)
                    {
                        Mshape = _A.shape(0);
                        Rshape = m;
                    }
                    else
                    {
                        Mshape *= Rshape;
                        Rshape = m;
                    }

                    if (matches)
                    {
                        size_type nu = spinds[ni][0];
                        size_type cri = spinds[ni][1];
                        kron_prod_rect_internal(op(nu, cri), _A, res, temp, Mshape, Rshape, first_call, res_set);
                        if (ni + 1 < spinds.size())
                        {
                            ++ni;
                        }
                    }
                    else
                    {
                        kron_prod_rect_internal(opid(_nu), _A, res, temp, Mshape, Rshape, first_call, res_set);
                    }
                }
                finalise(A.as_matrix(), res, temp, first_call, res_set, false);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

        // kronecker product operators for the operator type
        template <typename spfnode, typename spfidnode, typename spindtype, typename Btype, typename Atype>
        static void kron_prod(spfnode &&op, spfidnode &&opid, const spindtype &spinds, const Btype &B, const Atype &A, size_type nuskip, mat &temp, mat &res)
        {
            try
            {
                bool first_call = true;
                bool res_set = true;

                size_type Mshape = 0;
                size_type Rshape = 0;

                size_t ni = 0;
                for (size_type _nu = 0; _nu < A.nmodes(); ++_nu)
                {
                    bool matches = (ni < spinds.size()) && (spinds[ni][0] == _nu);
                    size_type m = B.dim(_nu);

                    auto _A = A.as_rank_3(_nu);

                    if (_nu != nuskip)
                    {
                        if (first_call)
                        {
                            Mshape = _A.shape(0);
                            Rshape = m;
                        }
                        else
                        {
                            Mshape *= Rshape;
                            Rshape = m;
                        }

                        if (matches)
                        {
                            size_type nu = spinds[ni][0];
                            size_type cri = spinds[ni][1];
                            kron_prod_rect_internal(op(nu, cri), _A, res, temp, Mshape, Rshape, first_call, res_set);
                            if (ni + 1 < spinds.size())
                            {
                                ++ni;
                            }
                        }
                        else
                        {
                            kron_prod_rect_internal(opid(_nu), _A, res, temp, Mshape, Rshape, first_call, res_set);
                        }
                    }
                    else
                    {
                        if (first_call)
                        {
                            Mshape = _A.shape(0);
                            Rshape = _A.shape(1);
                        }
                        else
                        {
                            Mshape *= Rshape;
                            Rshape = _A.shape(1);
                        }
                        kron_prod_rect_skip(_A, res, temp, Mshape, Rshape, first_call, res_set);
                    }
                }
                finalise(A.as_matrix(), res, temp, first_call, res_set, false);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply kronecker product operator.");
            }
        }

    public:
        ///////////////////////////////////////////////////////////////////////////
        //  Batched Kronecker product over a chunk of one pattern group's members  //
        ///////////////////////////////////////////////////////////////////////////
        static constexpr size_type default_min_batch = 4;

        template <typename opfunc, typename Atype>
        static void kron_prod_batched(const opfunc &op, const pattern_group &group, size_type member_begin, size_type member_end,
                                      const Atype &A, mat &term_results, mat &term_scratch, mat &operand_stack,
                                      size_type min_batch = default_min_batch)
        {
            try
            {
                using dvt = typename linalg::traits<mat>::device_value_type;
                using int_type = typename linalg::traits<backend>::int_type;

                const size_type nmodes = group.nmodes();
                ASSERT(nmodes > 0, "Cannot batch the empty contraction pattern.  Identity sub-terms are not grouped - see sparse_section::identity_spf_members().");
                ASSERT(member_end <= group.nmembers() && member_begin <= member_end, "The requested member range is not a range of this pattern group.");

                const size_type nchunk = member_end - member_begin;
                if (nchunk == 0)
                {
                    return;
                }

                // a chunk too small to be worth batching runs the per term chain
                // into the same stacks - see SMALL CHUNKS above
                const bool per_term = (nchunk < (min_batch < 1 ? 1 : min_batch));

                const size_type asize = A.shape(0) * A.shape(1);
                CALL_AND_HANDLE(term_results.resize(nchunk, asize), "Failed to resize the batched kronecker product result stack.");
                CALL_AND_HANDLE(term_scratch.resize(nchunk, asize), "Failed to resize the batched kronecker product scratch stack.");

                // src/dst alternate between the two stacks; the first step reads A
                // itself, which every member shares.
                mat *src = &term_scratch;
                mat *dst = &term_results;

                const dvt zero(0.0);
                const dvt one(1.0);

                for (size_type k = 0; k < nmodes; ++k)
                {
                    const size_type nu = group.modes[k];
                    auto _A = A.as_rank_3(nu);
                    const size_type npre = _A.shape(0);
                    const size_type d = _A.shape(1);
                    const size_type npost = _A.shape(2);

                    const bool first = (k == 0);
                    const dvt *chunk_src = first ? static_cast<const dvt *>(_A.buffer()) : static_cast<const dvt *>(src->buffer());
                    const size_type chunk_stride = first ? 0 : asize;
                    dvt *chunk_dst = dst->buffer();

                    if (per_term)
                    {
                        for (size_type m = member_begin; m < member_end; ++m)
                        {
                            const auto &opm = op(nu, group.operand(m, k));
                            ASSERT(opm.shape(0) == d && opm.shape(1) == d, "The batched kronecker product only supports square (bra == ket) operators.");
                            const size_type slot = m - member_begin;
                            CALL_AND_HANDLE(linalg::backend_algebra<backend>::batched_gemm(
                                                backend::op_n, backend::op_n, npost, d, d, one,
                                                chunk_src + slot * chunk_stride, npost, d * npost,
                                                static_cast<const dvt *>(opm.buffer()), d, 0,
                                                zero, chunk_dst + slot * asize, npost, d * npost, npre),
                                            "Failed to compute a per term kronecker product mode step.");
                        }
                        mat *next_pt = (k == 0) ? &term_scratch : src;
                        src = dst;
                        dst = next_pt;
                        continue;
                    }

                    // does every member of the chunk use the same operator here?
                    const size_type cri0 = group.operand(member_begin, k);
                    bool shared = true;
                    for (size_type m = member_begin + 1; m < member_end && shared; ++m)
                    {
                        shared = (group.operand(m, k) == cri0);
                    }

                    const dvt *src_base = chunk_src;
                    const size_type src_member_stride = chunk_stride;
                    dvt *dst_base = chunk_dst;

                    // the operator operand: either the shared matrix itself, or the
                    // chunk's operators gathered back to back into operand_stack
                    const auto &op0 = op(nu, cri0);
                    ASSERT(op0.shape(0) == d && op0.shape(1) == d, "The batched kronecker product only supports square (bra == ket) operators.");

                    const dvt *op_base = nullptr;
                    size_type op_stride = 0;
                    if (shared)
                    {
                        op_base = static_cast<const dvt *>(op0.buffer());
                        op_stride = 0;
                    }
                    else
                    {
                        CALL_AND_HANDLE(operand_stack.resize(nchunk, d * d), "Failed to resize the batched kronecker product operand stack.");
                        for (size_type m = member_begin; m < member_end; ++m)
                        {
                            const auto &opm = op(nu, group.operand(m, k));
                            ASSERT(opm.shape(0) == d && opm.shape(1) == d, "The batched kronecker product only supports square (bra == ket) operators.");
                            CALL_AND_HANDLE(linalg::backend_algebra<backend>::copy(opm.buffer(), d * d, operand_stack.buffer() + (m - member_begin) * d * d),
                                            "Failed to gather a chunk's operators into the operand stack.");
                        }
                        op_base = static_cast<const dvt *>(operand_stack.buffer());
                        op_stride = d * d;
                    }

                    // the strided routes: a shared operator over a contiguous stack,
                    // or the single term chain exactly as the per term path issues it
                    if (shared && (!first || nchunk == 1))
                    {
                        CALL_AND_HANDLE(linalg::backend_algebra<backend>::batched_gemm(
                                            backend::op_n, backend::op_n, npost, d, d, one,
                                            src_base, npost, d * npost,
                                            op_base, d, 0,
                                            zero, dst_base, npost, d * npost, nchunk * npre),
                                        "Failed to compute a batched kronecker product mode step.");
                    }
                    else
                    {
                        const size_type count = nchunk * npre;
                        auto &ptrs = pointer_arrays();
                        ptrs.a.resize(count);
                        ptrs.b.resize(count);
                        ptrs.c.resize(count);
                        for (size_type m = 0; m < nchunk; ++m)
                        {
                            const dvt *s = src_base + m * src_member_stride;
                            const dvt *o = op_base + m * op_stride;
                            dvt *r = dst_base + m * asize;
                            for (size_type p = 0; p < npre; ++p)
                            {
                                const size_type b = m * npre + p;
                                ptrs.a[b] = s + p * d * npost;
                                ptrs.b[b] = o;
                                ptrs.c[b] = r + p * d * npost;
                            }
                        }

                        linalg::gemm_ptr_batch_extents extents;
                        extents.A = static_cast<const void *>(src_base);
                        extents.A_bytes = (first ? asize : nchunk * asize) * sizeof(dvt);
                        extents.B = static_cast<const void *>(op_base);
                        extents.B_bytes = (shared ? d * d : nchunk * d * d) * sizeof(dvt);
                        extents.C = static_cast<void *>(dst_base);
                        extents.C_bytes = nchunk * asize * sizeof(dvt);

                        // the extra parentheses keep the template argument list's
                        // comma out of the macro's argument list
                        CALL_AND_HANDLE((linalg::gemm_ptr_batch<backend, dvt>(
                                            backend::op_n, backend::op_n,
                                            static_cast<int_type>(npost), static_cast<int_type>(d), static_cast<int_type>(d), one,
                                            ptrs.a.data(), static_cast<int_type>(npost),
                                            ptrs.b.data(), static_cast<int_type>(d),
                                            zero, ptrs.c.data(), static_cast<int_type>(npost), count, extents)),
                                        "Failed to compute a batched kronecker product mode step.");
                    }

                    mat *next = (k == 0) ? &term_scratch : src;
                    src = dst;
                    dst = next;
                }

                // src now points at the stack holding the result; if that is the
                // scratch, swap the whole stacks so the caller always finds it in
                // term_results (the batched form of finalise()'s res.swap_buffer).
                if (src != &term_results)
                {
                    CALL_AND_HANDLE(term_results.swap_buffer(term_scratch), "Failed to swap the batched kronecker product stacks.");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply a batched kronecker product operator.");
            }
        }

    private:
        // Per thread scratch for the pointer arrays of one gemm_ptr_batch call.
        // A member of the enclosing class template, so one set per (T, backend),
        // and thread_local because chunks are dispatched to opsum workers.
        struct pointer_array_scratch
        {
            std::vector<const typename linalg::traits<mat>::device_value_type *> a;
            std::vector<const typename linalg::traits<mat>::device_value_type *> b;
            std::vector<typename linalg::traits<mat>::device_value_type *> c;
        };

        static pointer_array_scratch &pointer_arrays()
        {
            static thread_local pointer_array_scratch s;
            return s;
        }

    }; // struct kronecker_product_operator

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_KRONECKER_PRODUCT_OPERATOR_HELPER_HPP_//
