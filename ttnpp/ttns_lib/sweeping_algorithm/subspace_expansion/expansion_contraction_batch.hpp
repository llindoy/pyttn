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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_EXPANSION_CONTRACTION_BATCH_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_EXPANSION_CONTRACTION_BATCH_HPP_

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <linalg/backends/dispatch.hpp>
#include "../../core/multiset_action_batch.hpp"

namespace ttns
{
    // Whether a backend evaluates the small contractions of the two site variance of the subspace expansion as grouped gemms
    // (expansion_contraction_batch) rather than term by term.
    template <typename backend>
    struct batch_expansion_contractions : std::false_type {};
#ifdef PYTTN_BUILD_CUDA
    template <>
    struct batch_expansion_contractions<linalg::cuda_backend> : std::true_type {};
#endif

    // The contractions of the two site variance terms of the subspace expansion, every term of a stage at once, as one grouped gemm
    // (linalg::grouped_gemm_plan over a batch_launches table).  A contraction of two rank 3 tensors over their outer indices {0, 2},
    // C(j, l) = sum_{i, k} X(i, j, k) Y(i, l, k), is the sum over the slices i of one gemm each (the slices of a row major rank 3
    // tensor are column major d2 x d1 matrices with leading dimension d2), which is one output of the grouped gemm in its accumulate
    // mode.  The stages are
    //   - project_upper: the projection of each upper term onto the orthogonal complement of the ket, R_r -= A x (A^dagger R_r);
    //   - project_lower: the same for each lower term, R_r -= a (a^dagger R_r);
    //   - apply: the action of the two site variance operator on a vector, called once per step of the expansion eigensolver;
    //   - kron_terms: the sparse terms themselves, R_r = sum_i c_ri K_ri(X) M_ri (see there);
    //   - squared_norms: the squared norms of the terms that bound the two site variance.
    // A contraction is batched when each of its slice products is small and its total work m n k (with k summed over the slices) is
    // within the grouped gemm limits (linalg::grouped_gemm_small_limits); larger ones keep their per term path, which tensordot
    // gives to cuTENSOR.  The plan of each stage is kept while its shapes, coefficients and the limits stay the same, which holds over
    // the eigensolver steps of one solve; each call then only refills and restages the pointers.
    template <typename T, typename backend>
    class expansion_contraction_batch
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using launches_type = batch_launches<T, backend>;
        using dvt = typename launches_type::dvt;
        using plan_type = typename launches_type::plan_type;

        expansion_contraction_batch() = default;
        // a copy starts empty: the plans are a cache, and the staging state belongs to its owner
        expansion_contraction_batch(const expansion_contraction_batch &) {}
        expansion_contraction_batch(expansion_contraction_batch &&) {}
        expansion_contraction_batch &operator=(const expansion_contraction_batch &){clear(); return *this;}
        expansion_contraction_batch &operator=(expansion_contraction_batch &&){clear(); return *this;}

        void clear()
        {
            m_upper = stage();
            m_lower = stage();
            m_apply = stage();
            m_kron = stage();
            m_norms = stage();
            m_work.clear();
            m_key.clear();
            m_ckey.clear();
        }

        // Whether a contraction of nslices slice products, each m x n x k, goes to the grouped gemm: every product must be small and
        // the whole contraction (m n k nslices) within the work limit.
        static bool small_contraction(const linalg::grouped_gemm_limits &l, size_type m, size_type n, size_type k, size_type nslices)
        {
            if (m == 0 || n == 0 || k == 0 || nslices == 0){return false;}
            return l.small(m, n, k) && m * n * k <= l.max_work / nslices;
        }

        // R_r -= sum_l HA_r(j, l) A(i, l, k) with HA_r(j, l) = sum_{i, k} R_r(i, j, k) conj(A(i, l, k)), for the upper terms
        // R_r = res[r] (d0, d1r, d2), r < nterms, and the ket A3 (d0, d1, d2).  Two groups: -HA_r^T = -sum_i A_i^H R_i, one output per term
        // summing the d0 slices, then R_i += A_i (-HA_r^T), one batch of d0 gemms per term.  Terms too large for the grouped gemm go to
        // fallback(r), the per term projection.
        template <typename atype, typename rtype, typename Fallback>
        void project_upper(const atype &A3, rtype &res, size_type nterms, Fallback &&fallback)
        {
            try
            {
                const linalg::grouped_gemm_limits lim = linalg::grouped_gemm_small_limits();
                const size_type d0 = A3.shape(0), d1 = A3.shape(1), d2 = A3.shape(2);
                m_key.assign({d0, d1, d2, nterms});
                for (size_type r = 0; r < nterms; ++r){m_key.push_back(res[r].shape(0)); m_key.push_back(res[r].shape(1)); m_key.push_back(res[r].shape(2));}

                stage &s = m_upper;
                if (!s.matches(m_key, nullptr, 0, lim))
                {
                    s.reset(m_key, nullptr, 0, lim);
                    for (size_type r = 0; r < nterms; ++r)
                    {
                        const size_type d1r = res[r].shape(1);
                        if (res[r].shape(0) != d0 || res[r].shape(2) != d2 || !small_contraction(lim, d1, d1r, d2, d0)){continue;}
                        s.terms.push_back(r);
                        s.offsets.push_back(s.work);
                        s.work += d1 * d1r;
                        s.nptr += 1 + 2 * d0 + 3 * d0;
                    }
                }
                CALL_AND_RETHROW(fallback_rest(s, nterms, fallback));
                if (s.terms.empty()){return;}
                CALL_AND_RETHROW(reserve_work(s.work));

                linalg::dispatch<backend>([&](auto)
                {
                    dvt *ha = m_work.write();
                    const dvt *a = static_cast<const dvt *>(A3.read());
                    void **p = m_launches.begin(s.nptr, s.plan);
                    const dvt zero(0.0), minus_one(-1.0);

                    // -HA_r^T (d1 x d1r, column major) = -sum_i A_i^H R_i
                    for (size_type t = 0; t < s.terms.size(); ++t)
                    {
                        const size_type r = s.terms[t], d1r = res[r].shape(1);
                        const dvt *rr = static_cast<const dvt *>(res[r].read());
                        p[m_launches.offset()] = ha + s.offsets[t];
                        m_launches.record_output(d1, d1r, d1, minus_one, zero);
                        for (size_type i = 0; i < d0; ++i)
                        {
                            const size_type j = m_launches.offset();
                            p[j] = const_cast<dvt *>(a + i * d1 * d2);
                            p[j + 1] = const_cast<dvt *>(rr + i * d1r * d2);
                            m_launches.record_product(backend::op_h, backend::op_n, d2, d2, d2);
                        }
                    }
                    m_launches.end_group();

                    // R_i += A_i (-HA_r^T), each slice i
                    for (size_type t = 0; t < s.terms.size(); ++t)
                    {
                        const size_type r = s.terms[t], d1r = res[r].shape(1);
                        dvt *rw = static_cast<dvt *>(res[r].read_write());
                        const size_type j = m_launches.offset();
                        for (size_type e = 0; e < d0; ++e)
                        {
                            p[j + e] = const_cast<dvt *>(a + e * d1 * d2);
                            p[j + d0 + e] = ha + s.offsets[t];
                            p[j + 2 * d0 + e] = rw + e * d1r * d2;
                        }
                        m_launches.record(backend::op_n, backend::op_n, d2, d1r, d1, d2, d1, d2, true, d0);
                    }
                    m_launches.end_group();
                    CALL_AND_RETHROW(issue_all(s));
                });
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to project the upper two site variance terms as a grouped gemm.");
            }
        }

        // R_r -= a (a^dagger R_r) for the lower terms R_r = res[r] (n0 x d1r), r < nterms, and the ket matrix a (n0 x n1).  Two groups:
        // -(a^dagger R_r)^T = -R_r^T conj(a), one output per term, then R_r^T += (-(a^dagger R_r)^T) a^T.  Terms too large for the
        // grouped gemm go to fallback(r).
        template <typename amat, typename rtype, typename Fallback>
        void project_lower(const amat &a, rtype &res, size_type nterms, Fallback &&fallback)
        {
            try
            {
                const linalg::grouped_gemm_limits lim = linalg::grouped_gemm_small_limits();
                const size_type n0 = a.shape(0), n1 = a.shape(1);
                m_key.assign({n0, n1, nterms});
                for (size_type r = 0; r < nterms; ++r){m_key.push_back(res[r].shape(0)); m_key.push_back(res[r].shape(1));}

                stage &s = m_lower;
                if (!s.matches(m_key, nullptr, 0, lim))
                {
                    s.reset(m_key, nullptr, 0, lim);
                    for (size_type r = 0; r < nterms; ++r)
                    {
                        const size_type d1r = res[r].shape(1);
                        if (res[r].shape(0) != n0 || !small_contraction(lim, d1r, n1, n0, 1) || !small_contraction(lim, d1r, n0, n1, 1)){continue;}
                        s.terms.push_back(r);
                        s.offsets.push_back(s.work);
                        s.work += d1r * n1;
                        s.nptr += 6;
                    }
                }
                CALL_AND_RETHROW(fallback_rest(s, nterms, fallback));
                if (s.terms.empty()){return;}
                CALL_AND_RETHROW(reserve_work(s.work));

                linalg::dispatch<backend>([&](auto)
                {
                    dvt *hl = m_work.write();
                    const dvt *pa = static_cast<const dvt *>(a.read());
                    void **p = m_launches.begin(s.nptr, s.plan);
                    const dvt zero(0.0), one(1.0), minus_one(-1.0);

                    // -(a^dagger R_r)^T (d1r x n1, column major) = -R_r^T conj(a): R_r^T is R_r read column major, conj(a) is (a^T)^H
                    for (size_type t = 0; t < s.terms.size(); ++t)
                    {
                        const size_type r = s.terms[t], d1r = res[r].shape(1);
                        p[m_launches.offset()] = hl + s.offsets[t];
                        m_launches.record_output(d1r, n1, d1r, minus_one, zero);
                        const size_type j = m_launches.offset();
                        p[j] = const_cast<dvt *>(static_cast<const dvt *>(res[r].read()));
                        p[j + 1] = const_cast<dvt *>(pa);
                        m_launches.record_product(backend::op_n, backend::op_h, n0, d1r, n1);
                    }
                    m_launches.end_group();

                    // R_r^T += (-(a^dagger R_r)^T) a^T
                    for (size_type t = 0; t < s.terms.size(); ++t)
                    {
                        const size_type r = s.terms[t], d1r = res[r].shape(1);
                        p[m_launches.offset()] = static_cast<dvt *>(res[r].read_write());
                        m_launches.record_output(d1r, n0, d1r, one, one);
                        const size_type j = m_launches.offset();
                        p[j] = hl + s.offsets[t];
                        p[j + 1] = const_cast<dvt *>(pa);
                        m_launches.record_product(backend::op_n, backend::op_n, n1, d1r, n1);
                    }
                    m_launches.end_group();
                    CALL_AND_RETHROW(issue_all(s));
                });
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to project the lower two site variance terms as a grouped gemm.");
            }
        }

        // The action of the two site variance operator of two_site_variations on v as a grouped gemm of four groups, with
        // M = sum_r c_r op1_r x op2_r, op1_r (n1 x d1r) and op2_r (d0, d1r, d2):
        //   mconjm (res = M^dagger M v, the move down):  t2_r = c_r op2_r(v), t1 = sum_r op1_r t2_r, u_r = c_r op1_r^T conj(t1),
        //       res = conj(sum_r op2_r^T(u_r)), with op2_r(v)_j = sum_{i,k} op2_r(i, j, k) v(i, k) and op2_r^T(u)(i, k) = sum_j op2_r(i, j, k) u_j;
        //   otherwise (res = conj(M M^dagger) v, the move up):  t2_r = c_r op1_r^T v, t1 = sum_r op2_r^T(t2_r),
        //       u_r = conj(c_r) conj(op2_r)(t1), res = sum_r conj(op1_r) u_r.
        // These are the products of the term by term evaluation, summed in another order.  Returns false, and leaves res
        // alone, when the terms do not fit the grouped gemm (a contraction over the slices of op2 is too large, or the shapes are not
        // those of the operator): the caller then evaluates the action term by term.
        template <typename vtype, typename O1, typename O2, typename rtype>
        bool apply(const vtype &v, const linalg::vector<T> &hcoeff, const O1 &op1, const O2 &op2, size_type nterms, bool mconjm, rtype &res)
        {
            try
            {
                if (nterms == 0 || op1.size() < nterms || op2.size() < nterms){return false;}
                const linalg::grouped_gemm_limits lim = linalg::grouped_gemm_small_limits();
                const size_type n1 = op1[0].shape(0), d0 = op2[0].shape(0), d2 = op2[0].shape(2);
                const size_type nv = mconjm ? d0 * d2 : n1;
                if (v.size() != nv || res.size() != nv){return false;}

                m_key.assign({size_type(mconjm ? 1 : 0), n1, d0, d2, nterms});
                m_ckey.resize(nterms);
                for (size_type r = 0; r < nterms; ++r)
                {
                    if (op1[r].shape(0) != n1 || op2[r].shape(0) != d0 || op2[r].shape(2) != d2 || op1[r].shape(1) != op2[r].shape(1)){return false;}
                    m_key.push_back(op2[r].shape(1));
                    m_ckey[r] = hcoeff[r];
                }

                stage &s = m_apply;
                if (!s.matches(m_key, m_ckey.data(), nterms, lim))
                {
                    s.reset(m_key, m_ckey.data(), nterms, lim);
                    bool fits = n1 != 0;
                    size_type sum = 0;
                    for (size_type r = 0; r < nterms; ++r)
                    {
                        const size_type d1r = op2[r].shape(1);
                        // the contractions over the slices of op2 (one way and the other): as one cuBLAS gemm per slice they would
                        // cost more launches than the per term tensordot, so the whole action stays term by term unless they fit
                        fits = fits && small_contraction(lim, d1r, 1, d2, d0) && small_contraction(lim, d2, 1, d1r, d0);
                        s.offsets.push_back(sum);
                        sum += d1r;
                    }
                    s.batched = fits;
                    s.split = sum;
                    s.work = 2 * sum + (mconjm ? n1 : d0 * d2);
                    s.nptr = nterms * (1 + 2 * d0) + (1 + 2 * nterms) + 3 * nterms + d0 * (1 + 2 * nterms);
                }
                if (!s.batched){return false;}
                CALL_AND_RETHROW(reserve_work(s.work));

                linalg::dispatch<backend>([&](auto)
                {
                    dvt *work = m_work.write();
                    dvt *t2 = work;
                    dvt *u = work + s.split;
                    dvt *t1 = work + 2 * s.split;
                    const dvt *pv = static_cast<const dvt *>(v.read());
                    dvt *pr = static_cast<dvt *>(res.write());
                    void **p = m_launches.begin(s.nptr, s.plan);
                    const dvt zero(0.0), one(1.0);

                    auto output = [&](dvt *c, size_type m, size_type ldc, const dvt &alpha)
                    {
                        p[m_launches.offset()] = c;
                        m_launches.record_output(m, 1, ldc, alpha, zero);
                    };
                    auto product = [&](const dvt *a, const dvt *b, typename backend::transform_type opA, typename backend::transform_type opB, size_type k, size_type lda, size_type ldb)
                    {
                        const size_type j = m_launches.offset();
                        p[j] = const_cast<dvt *>(a);
                        p[j + 1] = const_cast<dvt *>(b);
                        m_launches.record_product(opA, opB, k, lda, ldb);
                    };
                    auto o1 = [&](size_type r){return static_cast<const dvt *>(op1[r].read());};
                    auto o2 = [&](size_type r, size_type i){return static_cast<const dvt *>(op2[r].read()) + i * op2[r].shape(1) * d2;};

                    if (mconjm)
                    {
                        // t2_r = c_r sum_i S_ri^T v_i, with S_ri the slice i of op2_r (d2 x d1r column major) and v_i the slice i of v
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            const size_type d1r = op2[r].shape(1);
                            output(t2 + s.offsets[r], d1r, d1r, dvt(s.coeffs[r]));
                            for (size_type i = 0; i < d0; ++i){product(o2(r, i), pv + i * d2, backend::op_t, backend::op_n, d2, d2, d2);}
                        }
                        m_launches.end_group();

                        // t1 = sum_r op1_r t2_r  (op1_r read column major is op1_r^T)
                        output(t1, n1, n1, one);
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            const size_type d1r = op2[r].shape(1);
                            product(o1(r), t2 + s.offsets[r], backend::op_t, backend::op_n, d1r, d1r, d1r);
                        }
                        m_launches.end_group();

                        // u_r = c_r op1_r^T conj(t1)  (conj(t1) as the conjugate transpose of the 1 x n1 row t1)
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            const size_type d1r = op2[r].shape(1);
                            output(u + s.offsets[r], d1r, d1r, dvt(s.coeffs[r]));
                            product(o1(r), t1, backend::op_n, backend::op_h, n1, d1r, 1);
                        }
                        m_launches.end_group();

                        // res_i = sum_r S_ri u_r, conjugated below
                        for (size_type i = 0; i < d0; ++i)
                        {
                            output(pr + i * d2, d2, d2, one);
                            for (size_type r = 0; r < nterms; ++r)
                            {
                                const size_type d1r = op2[r].shape(1);
                                product(o2(r, i), u + s.offsets[r], backend::op_n, backend::op_n, d1r, d2, d1r);
                            }
                        }
                        m_launches.end_group();
                    }
                    else
                    {
                        // t2_r = c_r op1_r^T v
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            const size_type d1r = op2[r].shape(1);
                            output(t2 + s.offsets[r], d1r, d1r, dvt(s.coeffs[r]));
                            product(o1(r), pv, backend::op_n, backend::op_n, n1, d1r, n1);
                        }
                        m_launches.end_group();

                        // t1_i = sum_r S_ri t2_r
                        for (size_type i = 0; i < d0; ++i)
                        {
                            output(t1 + i * d2, d2, d2, one);
                            for (size_type r = 0; r < nterms; ++r)
                            {
                                const size_type d1r = op2[r].shape(1);
                                product(o2(r, i), t2 + s.offsets[r], backend::op_n, backend::op_n, d1r, d2, d1r);
                            }
                        }
                        m_launches.end_group();

                        // u_r = conj(c_r) sum_i S_ri^H t1_i
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            const size_type d1r = op2[r].shape(1);
                            output(u + s.offsets[r], d1r, d1r, dvt(linalg::conj(s.coeffs[r])));
                            for (size_type i = 0; i < d0; ++i){product(o2(r, i), t1 + i * d2, backend::op_h, backend::op_n, d2, d2, d2);}
                        }
                        m_launches.end_group();

                        // res = sum_r conj(op1_r) u_r
                        output(pr, n1, n1, one);
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            const size_type d1r = op2[r].shape(1);
                            product(o1(r), u + s.offsets[r], backend::op_h, backend::op_n, d1r, d1r, d1r);
                        }
                        m_launches.end_group();
                    }
                    CALL_AND_RETHROW(issue_all(s));
                });
                if (mconjm){CALL_AND_HANDLE(res = linalg::conj(res), "Failed to conjugate the batched two site variance action.");}
                return true;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply the two site variance operator as a grouped gemm.");
            }
        }

        // The terms R_r = sum_i c_ri K_ri(X) M_ri of the ket X (n0 x n1): K_ri is the product of the steps of sub-term i, each a d x d
        // operator on mode nu of X (as_rank_3(nu)), and M_ri an n1 x m matrix (its transpose when trans, the identity when null).
        // After kron_clear, kron_sub adds a sub-term of term r (those of a term together) and kron_step a step of the last one added;
        // res[r] must already be n0 x m.  One group per step across every sub-term (the first carries c_ri; a sub-term with no step
        // gets an identity one), then one output per term summing K_ri(X) M_ri.  The plan is rebuilt on each call, as the node
        // changes from call to call.  Terms whose scratch would take the batch past the work limit go to fallback(r).
        void kron_clear(){m_subs.clear(); m_steps.clear();}
        void kron_sub(size_type r, const T &c, const mat *M){m_subs.push_back({r, c, M, m_steps.size(), m_steps.size(), npos});}
        void kron_step(size_type nu, const mat &op){m_steps.push_back({nu, &op}); m_subs.back().s1 = m_steps.size();}

        template <typename xtype, typename rtype, typename Fallback>
        void kron_terms(const xtype &X, rtype &res, bool trans, Fallback &&fallback)
        {
            try
            {
                if (m_subs.empty()){return;}
                const linalg::grouped_gemm_limits lim = linalg::grouped_gemm_small_limits();
                const auto &x = X.as_matrix();
                const size_type n0 = x.shape(0), n1 = x.shape(1), asize = n0 * n1;
                // both added before either is referenced, as adding one can move the other
                const size_type i0 = m_ident.index(X.as_rank_3(0).shape(1)), i1 = m_ident.index(n1);
                const mat &id0 = m_ident[i0], &id1 = m_ident[i1];
                auto nsteps = [](const sub &u){return u.s1 == u.s0 ? size_type(1) : u.s1 - u.s0;};
                auto step = [&](const sub &u, size_type k){return u.s1 == u.s0 ? step_ref{0, &id0} : m_steps[u.s0 + k];};
                auto mcols = [&](const sub &u){return u.M == nullptr ? n1 : (trans ? u.M->shape(0) : u.M->shape(1));};

                stage &s = m_kron;
                s.reset({}, nullptr, 0, lim);
                size_type maxsteps = 0;
                for (size_type i = 0, j = 0; i < m_subs.size(); i = j)
                {
                    size_type need = 0;
                    for (j = i; j < m_subs.size() && m_subs[j].r == m_subs[i].r; ++j){need += asize * (nsteps(m_subs[j]) > 1 ? 2 : 1);}
                    if (s.work + need > lim.max_work){CALL_AND_RETHROW(fallback(m_subs[i].r)); continue;}
                    s.nptr += 1;
                    for (size_type k = i; k < j; ++k)
                    {
                        m_subs[k].offset = s.work;
                        s.work += asize * (nsteps(m_subs[k]) > 1 ? 2 : 1);
                        s.nptr += 2;
                        for (size_type e = 0; e < nsteps(m_subs[k]); ++e){s.nptr += 3 * X.as_rank_3(step(m_subs[k], e).nu).shape(0);}
                        maxsteps = std::max(maxsteps, nsteps(m_subs[k]));
                    }
                }
                if (s.work == 0){return;}
                CALL_AND_RETHROW(reserve_work(s.work));

                linalg::dispatch<backend>([&](auto)
                {
                    dvt *work = m_work.write();
                    void **p = m_launches.begin(s.nptr, s.plan);
                    const dvt zero(0.0), one(1.0);
                    auto buffer = [&](const sub &u, size_type k){return work + u.offset + (k % 2) * asize;};

                    // step k of every sub-term, from X or its previous step, alternating between its two scratch buffers
                    for (size_type k = 0; k < maxsteps; ++k)
                    {
                        for (const sub &u : m_subs)
                        {
                            if (u.offset == npos || k >= nsteps(u)){continue;}
                            const step_ref st = step(u, k);
                            const auto x3 = X.as_rank_3(st.nu);
                            const size_type npre = x3.shape(0), d = x3.shape(1), npost = x3.shape(2);
                            ASSERT(st.op->shape(0) == d && st.op->shape(1) == d, "The batched two site energy terms only support square operators.");
                            const dvt *src = k == 0 ? static_cast<const dvt *>(x.read()) : buffer(u, k - 1);
                            dvt *po = const_cast<dvt *>(static_cast<const dvt *>(st.op->read()));
                            const size_type j = m_launches.offset();
                            for (size_type e = 0; e < npre; ++e)
                            {
                                p[j + e] = const_cast<dvt *>(src + e * d * npost);
                                p[j + npre + e] = po;
                                p[j + 2 * npre + e] = buffer(u, k) + e * d * npost;
                            }
                            m_launches.record(backend::op_n, backend::op_n, npost, d, d, npost, d, npost, false, npre, k == 0 ? dvt(u.c) : one);
                        }
                        m_launches.end_group();
                    }

                    // R_r^T = sum_i M_ri^T K_ri(X)^T, column major
                    for (size_type i = 0; i < m_subs.size(); ++i)
                    {
                        const sub &u = m_subs[i];
                        if (u.offset == npos){continue;}
                        const size_type m = mcols(u);
                        if (i == 0 || m_subs[i - 1].r != u.r)
                        {
                            ASSERT(res[u.r].size() == n0 * m, "The batched two site energy term does not have the shape of its result.");
                            p[m_launches.offset()] = static_cast<dvt *>(res[u.r].write());
                            m_launches.record_output(m, n0, m, one, zero);
                        }
                        const bool tm = trans && u.M != nullptr;
                        ASSERT(u.M == nullptr || (tm ? u.M->shape(1) : u.M->shape(0)) == n1, "The batched two site energy term's matrix does not match the ket.");
                        const size_type j = m_launches.offset();
                        p[j] = const_cast<dvt *>(static_cast<const dvt *>((u.M == nullptr ? id1 : *u.M).read()));
                        p[j + 1] = buffer(u, nsteps(u) - 1);
                        m_launches.record_product(tm ? backend::op_t : backend::op_n, backend::op_n, n1, tm ? n1 : m, n1);
                    }
                    m_launches.end_group();
                    CALL_AND_RETHROW(issue_all(s));
                });
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct the two site variance terms as a grouped gemm.");
            }
        }

        // norms[2 r] = |op1_r|^2 and norms[2 r + 1] = |op2_r|^2 for r < nterms, as one group of single column outputs (the plan is
        // rebuilt on each call).  Returns false, and leaves norms alone, when an operator is empty.
        template <typename O1, typename O2>
        bool squared_norms(const O1 &op1, const O2 &op2, size_type nterms, linalg::vector<T, backend> &norms)
        {
            for (size_type r = 0; r < nterms; ++r){if (op1[r].size() == 0 || op2[r].size() == 0){return false;}}
            m_norms.reset({}, nullptr, 0, linalg::grouped_gemm_small_limits());
            m_norms.nptr = 6 * nterms;
            linalg::dispatch<backend>([&](auto)
            {
                dvt *pn = norms.write();
                void **p = m_launches.begin(m_norms.nptr, m_norms.plan);
                for (size_type q = 0; q < 2 * nterms; ++q)
                {
                    const void *a = q % 2 == 0 ? op1[q / 2].read() : op2[q / 2].read();
                    const size_type n = q % 2 == 0 ? op1[q / 2].size() : op2[q / 2].size();
                    p[m_launches.offset()] = pn + q;
                    m_launches.record_output(1, 1, 1, dvt(1.0), dvt(0.0));
                    p[m_launches.offset()] = p[m_launches.offset() + 1] = const_cast<void *>(a);
                    m_launches.record_product(backend::op_h, backend::op_n, n, n, n);
                }
                m_launches.end_group();
                CALL_AND_HANDLE(issue_all(m_norms), "Failed to evaluate the norms of the two site variance terms as a grouped gemm.");
            });
            return true;
        }

    private:
        static constexpr size_type npos = size_type(-1);
        struct sub { size_type r; T c; const mat *M; size_type s0, s1, offset; };  // offset: of its scratch, npos when not batched
        struct step_ref { size_type nu; const mat *op; };

        // The plan of one stage and what it was built for.
        struct stage
        {
            bool valid = false;
            std::vector<size_type> key;
            std::vector<T> coeffs;
            linalg::grouped_gemm_limits limits;
            bool batched = false;            // apply: whether the action is batched
            std::vector<size_type> terms;    // project: the terms the plan computes
            std::vector<size_type> offsets;  // the scratch offset of each of them (apply: of each term)
            size_type split = 0;             // apply: the length of each stack of per term vectors
            size_type nptr = 0, work = 0;
            plan_type plan;

            bool matches(const std::vector<size_type> &k, const T *c, size_type nc, const linalg::grouped_gemm_limits &l) const
            {
                if (!valid || k != key || l != limits || nc != coeffs.size()){return false;}
                for (size_type i = 0; i < nc; ++i){if (!(c[i] == coeffs[i])){return false;}}
                return true;
            }

            void reset(const std::vector<size_type> &k, const T *c, size_type nc, const linalg::grouped_gemm_limits &l)
            {
                valid = true;
                key = k;
                coeffs.assign(c, c + nc);
                limits = l;
                batched = false;
                terms.clear();
                offsets.clear();
                split = 0;
                nptr = 0;
                work = 0;
                plan.clear();
            }
        };

        // the terms [0, nterms) the plan of s does not compute, in order
        template <typename Fallback>
        static void fallback_rest(const stage &s, size_type nterms, Fallback &fallback)
        {
            size_type t = 0;
            for (size_type r = 0; r < nterms; ++r)
            {
                if (t < s.terms.size() && s.terms[t] == r){++t; continue;}
                CALL_AND_RETHROW(fallback(r));
            }
        }

        void reserve_work(size_type n)
        {
            if (m_work.size() < n){CALL_AND_HANDLE(m_work.resize(1, n), "Failed to resize the batched expansion scratch.");}
            m_work.set_scratch();
        }

        void issue_all(const stage &s)
        {
            ASSERT(m_launches.offset() == s.nptr, "The batched expansion pointer table does not match its plan.");
            CALL_AND_RETHROW(m_launches.stage());
            for (size_type g = 0; g < m_launches.ngroups(); ++g){CALL_AND_RETHROW(m_launches.issue(g));}
            CALL_AND_RETHROW(m_launches.finish());
        }

        stage m_upper, m_lower, m_apply, m_kron, m_norms;
        std::vector<sub> m_subs;
        std::vector<step_ref> m_steps;
        batch_identities<T, backend> m_ident;
        mat m_work;
        std::vector<size_type> m_key;
        std::vector<T> m_ckey;
        launches_type m_launches;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_EXPANSION_CONTRACTION_BATCH_HPP_
