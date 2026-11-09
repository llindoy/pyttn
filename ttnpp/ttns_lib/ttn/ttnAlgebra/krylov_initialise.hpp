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

#ifndef PYTTN_TTNS_LIB_TTN_ALGEBRA_KRYLOV_INITIALISE_HPP_
#define PYTTN_TTNS_LIB_TTN_ALGEBRA_KRYLOV_INITIALISE_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "ttnExpression.hpp"
#include "msttnExpression.hpp"
#include "../../operators/sop_operator.hpp"
#include "../../operators/multiset_sop_operator.hpp"
#include "../node_policy.hpp"

namespace ttns
{
    namespace krylov_initialise_detail
    {
        // the node policy of the state, with the expression types krylov_initialise builds
        template <typename ttn_type>
        struct traits;

        template <typename T, typename backend>
        struct traits<ttn<T, backend>> : node_policy<ttn<T, backend>>
        {
            using ttn_type = ttn<T, backend>;
            using expr_type = ttnExpression<T, backend>;

            static void add_apply(expr_type &e, const sop_operator<T, backend> &H, const ttn_type &psi) { e += sop_ttn_contraction<ttn_type>(H, psi); }
            static void add_scaled(expr_type &e, const ttn_type &psi, T c) { e += ttn_scal_op<ttn_type>(psi, c); }
            static void truncate(ttn_type &psi, typename linalg::get_real_type<T>::type tol) { psi.truncate(tol); }
        };

        template <typename T, typename backend>
        struct traits<ms_ttn<T, backend>> : node_policy<ms_ttn<T, backend>>
        {
            using ttn_type = ms_ttn<T, backend>;
            using expr_type = msttnExpression<T, backend>;

            static void add_apply(expr_type &e, const multiset_sop_operator<T, backend> &H, const ttn_type &psi) { e += ms_sop_ttn_contraction_term<T, backend>(H, psi); }
            static void add_scaled(expr_type &e, const ttn_type &psi, T c) { e += ms_ttn_scal_op<T, backend>(psi, c); }

            // truncating a zero-weight set replaces its bases with arbitrary functions, so those sets keep the bases they had
            static void truncate(ttn_type &psi, typename linalg::get_real_type<T>::type tol)
            {
                ttn_type ref(psi);
                CALL_AND_HANDLE(psi.truncate(tol), "Failed to compress the initial state.");
                auto w = psi.set_weights();
                bool restored = false;
                for (std::size_t s = 0; s < ref.nset(); ++s)
                {
                    if (w[s] > 0){continue;}
                    for (const auto &n : ref)
                    {
                        const auto &sd = ref[n.id()].dataview(s);
                        auto &dd = psi[n.id()].dataview(s);
                        linalg::matrix<T, linalg::blas_backend> m(sd.as_matrix());
                        std::vector<std::size_t> dims(sd.dims().begin(), sd.dims().end());
                        CALL_AND_HANDLE(dd.resize(sd.hrank(), dims), "Failed to resize a node tensor.");
                        CALL_AND_HANDLE(dd.as_matrix() = m, "Failed to copy a node tensor.");
                    }
                    restored = true;
                }
                if (restored){CALL_AND_HANDLE(psi.orthogonalise(true), "Failed to orthogonalise the initial state.");}
            }
        };

        template <typename ttn_type>
        void copy_tensors(ttn_type &dst, const ttn_type &src, const std::vector<std::size_t> &caps)
        {
            using tr = traits<ttn_type>;
            using size_type = typename tr::size_type;
            using T = typename tr::value_type;
            for (const auto &n : src)
            {
                size_type ni = n.id();
                for (size_type s = 0; s < tr::nset(src); ++s)
                {
                    const auto &sd = tr::data(src, ni, s);
                    auto &dd = tr::data(dst, ni, s);
                    size_type nm = sd.nmodes();
                    std::vector<size_type> sdims(nm), kdims(nm);
                    for (size_type i = 0; i < nm; ++i)
                    {
                        sdims[i] = sd.dim(i);
                        kdims[i] = n.is_leaf() ? sdims[i] : std::min(sdims[i], static_cast<size_type>(caps[n[i].id()]));
                    }
                    size_type shr = sd.hrank();
                    size_type khr = n.is_root() ? shr : std::min(shr, static_cast<size_type>(caps[ni]));
                    size_type kdimen = 1;
                    for (size_type i = 0; i < nm; ++i)
                    {
                        kdimen *= kdims[i];
                    }

                    linalg::matrix<T, linalg::blas_backend> smat(sd.as_matrix());
                    linalg::matrix<T, linalg::blas_backend> dmat(kdimen, khr);
                    std::vector<size_type> idx(nm, 0);
                    for (size_type r = 0; r < kdimen; ++r)
                    {
                        size_type rem = r;
                        size_type srow = 0;
                        for (size_type i = nm; i-- > 0;)
                        {
                            idx[i] = rem % kdims[i];
                            rem /= kdims[i];
                        }
                        for (size_type i = 0; i < nm; ++i)
                        {
                            srow = srow * sdims[i] + idx[i];
                        }
                        for (size_type h = 0; h < khr; ++h)
                        {
                            dmat(r, h) = smat(srow, h);
                        }
                    }
                    CALL_AND_HANDLE(dd.resize(khr, kdims), "Failed to resize node tensor.");
                    CALL_AND_HANDLE(dd.as_matrix() = dmat, "Failed to copy node tensor.");
                }
            }
        }

        //append the subtree of A below n to the ntree node t
        template <typename ttn_type, typename node_type>
        void append_topology(const ttn_type &A, const node_type &n, typename ntree<std::size_t>::node_type &t, bool capacity)
        {
            using tr = traits<ttn_type>;
            using size_type = typename tr::size_type;
            if (n.is_leaf())
            {
                t.insert(tr::data(A, n.id(), 0).max_dim(0));
                return;
            }
            for (size_type i = 0; i < n.size(); ++i)
            {
                size_type c = 1;
                for (size_type s = 0; capacity && s < tr::nset(A); ++s){c = std::max(c, tr::data(A, n[i].id(), s).max_hrank());}
                std::size_t ci = t.insert(c);
                append_topology(A, n[i], t[ci], capacity);
            }
        }

        //a copy of A with the bond capacities of A.
        template <typename ttn_type>
        ttn_type working_copy(const ttn_type &A)
        {
            using tr = traits<ttn_type>;
            if (A.is_purification() || A.is_ttndo()){return ttn_type(A);}
            ntree<std::size_t> topo, capacity;
            topo.insert(1);
            capacity.insert(tr::data(A, A[0].id(), 0).max_hrank());
            append_topology(A, A[0], topo(), false);
            append_topology(A, A[0], capacity(), true);
            ttn_type B(tr::lazy(A, topo, capacity));
            B.copy_residency_policy(A);
            B.random_engine() = A.random_engine();
            B.random_engine_host() = A.random_engine_host();
            copy_tensors(B, A, std::vector<std::size_t>(A.size(), std::numeric_limits<std::size_t>::max()));
            //the copy also carries the saturation state of A, which truncation and orthogonalisation consult
            for (const auto &n : A)
            {
                for (typename tr::size_type s = 0; s < tr::nset(A); ++s)
                {
                    const auto &sd = tr::data(A, n.id(), s);
                    auto &dd = tr::data(B, n.id(), s);
                    dd.set_true_dim(sd.true_dim());
                    dd.set_complement_true_dim(sd.complement_true_dim());
                    dd.set_frozen(sd.is_frozen());
                }
            }
            B.set_highest_active_node(A.highest_unfrozen_node_id());
            if (A.has_orthogonality_centre()){B.force_set_orthogonality_centre(A.orthogonality_centre());}
            else{B.reset_orthogonality_centre();}
            return B;
        }

        // QR every non-root node of A leaves to root, leaving them isometries and the state in the root
        template <typename T, typename backend, template <typename, typename> class ttn_class>
        void isometrise(ttn_class<T, backend> &A)
        {
            auto &orth = A.orthogonality_engine();
            if (!orth.is_initialised()){orth.init(A);}
            for (std::size_t i = A.size(); i-- > 1;)
            {
                auto &n = A[i];
                linalg::side_scope<backend> _side(n.compute_side());
                CALL_AND_HANDLE(n.decompose_up_and_apply_to_node(orth, 0, 0, false, orthogonality::spectrum::norm_only), "Failed to decompose a node.");
                CALL_AND_HANDLE(n.apply_bond_matrix_to_parent(orth), "Failed to apply a bond matrix to the parent node.");
            }
        }

        // the node matrix A, of rows (x, a, y) with a of dimension d and y of dimension post, as the matrix of rows a and columns (x, y, h)
        template <typename hmat>
        hmat to_front(const hmat &A, std::size_t d, std::size_t post)
        {
            const std::size_t pre = A.shape(0) / (d * post), nc = A.shape(1);
            hmat F(d, pre * post * nc);
            for (std::size_t x = 0; x < pre; ++x)
                for (std::size_t a = 0; a < d; ++a)
                    for (std::size_t y = 0; y < post; ++y)
                        for (std::size_t h = 0; h < nc; ++h){F(a, (x * post + y) * nc + h) = A((x * d + a) * post + y, h);}
            return F;
        }

        // the inverse of to_front, for nc columns
        template <typename hmat>
        hmat from_front(const hmat &F, std::size_t post, std::size_t nc)
        {
            const std::size_t d = F.shape(0), pre = F.shape(1) / (post * nc);
            hmat A(pre * d * post, nc);
            for (std::size_t x = 0; x < pre; ++x)
                for (std::size_t a = 0; a < d; ++a)
                    for (std::size_t y = 0; y < post; ++y)
                        for (std::size_t h = 0; h < nc; ++h){A((x * d + a) * post + y, h) = F(a, (x * post + y) * nc + h);}
            return A;
        }

        // the product of the dimensions of the indices of node data d after index m
        template <typename data_type>
        std::size_t dims_after(const data_type &d, std::size_t m)
        {
            std::size_t post = 1;
            for (std::size_t j = m + 1; j < d.nmodes(); ++j){post *= d.dim(j);}
            return post;
        }

        // a factor L of the density matrix L L^dagger of psi on the bond above every node, in the bond states of the node, for psi isometrised;
        // the factors are formed without squaring, so that they keep the small weights to working precision
        template <typename ttn_type, typename hmat>
        std::vector<std::vector<hmat>> bond_factors(const ttn_type &psi)
        {
            using tr = traits<ttn_type>;
            using size_type = typename tr::size_type;
            using T = typename tr::value_type;
            using real_type = typename linalg::get_real_type<T>::type;
            linalg::singular_value_decomposition<hmat, false> svd;
            std::vector<std::vector<hmat>> L(psi.size(), std::vector<hmat>(tr::nset(psi)));
            for (const auto &n : psi)
            {
                for (size_type s = 0; s < tr::nset(psi); ++s)
                {
                    const auto &d = tr::data(psi, n.id(), s);
                    if (n.is_root())
                    {
                        L[n.id()][s] = hmat(d.hrank(), d.hrank());
                        L[n.id()][s].fill_zeros();
                        for (size_type h = 0; h < d.hrank(); ++h){L[n.id()][s](h, h) = T(1.0);}
                    }
                    if (n.is_leaf()){continue;}
                    hmat A(d.as_matrix()), B, U, Vh;
                    linalg::diagonal_matrix<real_type, linalg::blas_backend> S;
                    B = A * L[n.id()][s];
                    for (size_type m = 0; m < n.size(); ++m)
                    {
                        CALL_AND_HANDLE(svd(to_front(B, d.dim(m), dims_after(d, m)), S, U, Vh, false), "Failed to factorise a bond density.");
                        for (size_type j = 0; j < U.shape(0); ++j)
                            for (size_type k = 0; k < U.shape(1); ++k){U(j, k) *= S(k, k);}
                        L[n[m].id()][s] = U;
                    }
                }
            }
            return L;
        }

        template <typename T>
        T conjugate(T x)
        {
            if constexpr (linalg::is_complex<T>::value){return std::conj(x);}
            else{return x;}
        }

        // append the first nv columns of V to the nq orthonormal columns of Q, in order, each orthogonalised twice against those before it and
        // skipped if that leaves less than half of it, until Q is full; the singular vectors of small weights are not orthogonal to working precision
        template <typename hmat>
        std::size_t append_orthonormal(hmat &Q, std::size_t nq, const hmat &V, std::size_t nv)
        {
            using T = typename hmat::value_type;
            const std::size_t rows = Q.shape(0);
            std::vector<T> v(rows);
            for (std::size_t j = 0; j < nv && nq < Q.shape(1); ++j)
            {
                for (std::size_t r = 0; r < rows; ++r){v[r] = V(r, j);}
                for (std::size_t pass = 0; pass < 2; ++pass)
                {
                    for (std::size_t c = 0; c < nq; ++c)
                    {
                        T x(0.0);
                        for (std::size_t r = 0; r < rows; ++r){x += conjugate(Q(r, c)) * v[r];}
                        for (std::size_t r = 0; r < rows; ++r){v[r] -= x * Q(r, c);}
                    }
                }
                typename linalg::get_real_type<T>::type nrm = 0;
                for (std::size_t r = 0; r < rows; ++r){nrm += std::norm(v[r]);}
                nrm = std::sqrt(nrm);
                if (nrm < 0.5){continue;}
                for (std::size_t r = 0; r < rows; ++r){Q(r, nq) = v[r] / nrm;}
                ++nq;
            }
            return nq;
        }

        // Rewrite every non-root node of the direct sum S = psi0 + 0 phi_1 + 0 phi_2 + ..., leaves to root, in the bond states of psi0, then
        // the directions of the Krylov vectors phi_k, weighted by w_k, outside them in decreasing weight, then the rest of the span of the
        // node, then (fill) states completing them up to the cap, a bond without fill holding just psi0's states and those directions and
        // staying short of a cap the node could exceed; psi0 is compressed to its rank and all are isometrised.
        template <typename ttn_type>
        void order_and_cut(ttn_type &S, const ttn_type &psi0, const std::vector<ttn_type> &phi, const std::vector<typename linalg::get_real_type<typename traits<ttn_type>::value_type>::type> &w, const std::vector<std::size_t> &caps, bool fill, typename linalg::get_real_type<typename traits<ttn_type>::value_type>::type step_tol)
        {
            using tr = traits<ttn_type>;
            using size_type = typename tr::size_type;
            using T = typename tr::value_type;
            using real_type = typename linalg::get_real_type<T>::type;
            using hmat = linalg::matrix<T, linalg::blas_backend>;
            std::vector<std::vector<std::vector<hmat>>> L;
            for (const auto &p : phi){L.push_back(bond_factors<ttn_type, hmat>(p));}
            // every direction is weighted at least by eps, so that those no state occupies follow the others, ordered by how far they leave
            // the earlier states; a direction below step_tol, or carried only by rounding (below 100 eps^2), the weights being relative to the
            // largest, is dropped
            const real_type eps = std::sqrt(std::numeric_limits<real_type>::epsilon());
            const real_type drop = std::max(real_type(100) * eps * eps, step_tol);
            linalg::singular_value_decomposition<hmat, false> svd;
            hmat pad_Q, pad_v, pad_w, pad_p;
            const ttn_type &cS = S;
            for (size_type i = S.size(); i-- > 1;)
            {
                const size_type p = cS[i].parent().id(), m = cS[i].child_id();
                for (size_type s = 0; s < tr::nset(S); ++s)
                {
                    auto &d = tr::data(S, i, s);
                    hmat M(d.as_matrix());
                    const size_type rows = M.shape(0), hr = M.shape(1), r0 = tr::data(psi0, i, s).hrank();

                    // psi0's states, which are orthonormal and all occupied, and the columns of each phi_k weighted by w_k and its bond factor
                    hmat Q0(rows, r0), W(rows, hr - r0), Mp, Wk, U, Vh, X;
                    linalg::diagonal_matrix<real_type, linalg::blas_backend> sv;
                    for (size_type r = 0; r < rows; ++r)
                        for (size_type j = 0; j < r0; ++j){Q0(r, j) = M(r, j);}
                    size_type off = r0;
                    for (size_type k = 0; k < phi.size(); ++k)
                    {
                        const size_type nk = tr::data(phi[k], i, s).hrank();
                        Mp.resize(rows, nk);
                        for (size_type r = 0; r < rows; ++r)
                            for (size_type j = 0; j < nk; ++j){Mp(r, j) = M(r, off + j);}
                        Wk = Mp * L[k][i][s];
                        for (size_type r = 0; r < rows; ++r)
                            for (size_type j = 0; j < nk; ++j){W(r, off - r0 + j) = w[k] * Wk(r, j);}
                        off += nk;
                    }
                    ASSERT(off == hr, "The direct sum does not hold the states of psi0 and then the phi_k.");

                    // all columns at eps, and the weighted columns of the phi_k, outside psi0's states in decreasing weight
                    const size_type nw = W.shape(1);
                    hmat R(rows, hr + nw);
                    for (size_type r = 0; r < rows; ++r)
                    {
                        for (size_type j = 0; j < hr; ++j){R(r, j) = eps * M(r, j);}
                        for (size_type j = 0; j < nw; ++j){R(r, hr + j) = W(r, j);}
                    }
                    X = linalg::adjoint(Q0) * R;
                    W = Q0 * X;
                    for (size_type r = 0; r < rows; ++r)
                        for (size_type j = 0; j < hr + nw; ++j){R(r, j) -= W(r, j);}
                    CALL_AND_HANDLE(svd(R, sv, U, Vh, false), "Failed to order the directions of the Krylov expansion.");
                    // without fill a bond whose cap is below the node's dimension stops one short of it, which leaves the expansion room
                    const size_type cap = (fill || caps[i] >= rows || caps[i] <= r0 + 1) ? caps[i] : caps[i] - 1;
                    size_type k = 0;
                    while (k < sv.size() && sv(k, k) > drop && r0 + k < cap){++k;}

                    // the new bond states, completed up to the cap (fill), and the coefficients of the old ones in them, which the parent absorbs
                    const size_type nr = fill ? std::max(r0 + k, std::min(caps[i], rows)) : r0 + k;
                    hmat Q(rows, nr), C;
                    for (size_type r = 0; r < rows; ++r)
                        for (size_type j = 0; j < r0; ++j){Q(r, j) = Q0(r, j);}
                    const size_type nk = append_orthonormal(Q, r0, U, k);
                    orthogonality::complete_isometry_columns<hmat, T, linalg::blas_backend>(Q, rows, nr, nk, pad_Q, pad_v, pad_w, pad_p);
                    C = linalg::adjoint(Q) * M;
                    std::vector<size_type> dims(d.nmodes());
                    for (size_type j = 0; j < d.nmodes(); ++j){dims[j] = d.dim(j);}
                    CALL_AND_HANDLE(d.resize(nr, dims), "Failed to resize a node tensor.");
                    CALL_AND_HANDLE(d.as_matrix() = Q, "Failed to set a node tensor.");

                    auto &pd = tr::data(S, p, s);
                    hmat A(pd.as_matrix());
                    const size_type post = dims_after(pd, m), phr = A.shape(1);
                    std::vector<size_type> pdims(pd.nmodes());
                    for (size_type j = 0; j < pd.nmodes(); ++j){pdims[j] = pd.dim(j);}
                    pdims[m] = nr;
                    hmat B;
                    B = C * to_front(A, hr, post);
                    CALL_AND_HANDLE(pd.resize(phr, pdims), "Failed to resize a node tensor.");
                    CALL_AND_HANDLE(pd.as_matrix() = from_front(B, post, phr), "Failed to set a node tensor.");
                }
            }
        }

        template <typename ttn_type>
        void finalise(ttn_type &A, const ttn_type &src, const std::vector<std::size_t> &caps)
        {
            copy_tensors(A, src, caps);
            CALL_AND_HANDLE(A.orthogonalise(true), "Failed to orthogonalise the initialised state.");
        }
    } // namespace krylov_initialise_detail

    //initialise unoccupied SPFs of tensor network A using direction propagated using a power series approximation to the short time dynamics under H
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    void krylov_initialise(ttn_class<T, backend> &A, const typename node_policy<ttn_class<T, backend>>::operator_type &H, typename linalg::get_real_type<T>::type dt, std::size_t order = 2, typename linalg::get_real_type<T>::type tol = 1e-14, std::size_t max_chi = 0, typename linalg::get_real_type<T>::type step_tol = 1e-10)
    {
        using ttn_type = ttn_class<T, backend>;
        using tr = krylov_initialise_detail::traits<ttn_type>;
        using expr_type = typename tr::expr_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename tr::size_type;

        std::vector<std::size_t> caps;
        for (const auto &n : A)
        {
            if (n.id() >= caps.size()){caps.resize(n.id() + 1, 0);}
            size_type c = std::numeric_limits<size_type>::max();
            for (size_type s = 0; s < tr::nset(A); ++s){c = std::min(c, tr::data(A, n.id(), s).max_hrank());}
            if (max_chi > 0){c = std::min(c, static_cast<size_type>(max_chi));}
            caps[n.id()] = c;
        }

        bool compressible = true;
        for (const auto &n : A)
        {
            if (!n.is_root() && caps[n.id()] < 2){compressible = false;}
        }

        ttn_type psi0;
        CALL_AND_HANDLE(psi0 = krylov_initialise_detail::working_copy(A), "Failed to copy the initial state.");
        //compress psi0 to its rank, so that every state it keeps is occupied
        psi0.orthogonality_engine().set_minimum_truncated_bond(1);
        if (compressible){CALL_AND_HANDLE(tr::truncate(psi0, tol), "Failed to compress the initial state.");}
        else{CALL_AND_HANDLE(psi0.orthogonalise(true), "Failed to orthogonalise the initial state.");}
        // the bond dimension of the Krylov vectors: the largest cap of a bond with room beyond psi0's states, as their leading states
        // overlap psi0's and the new directions only follow
        size_type nphi = 0;
        for (const auto &n : psi0)
        {
            if (!n.is_root())
            {
                for (size_type s = 0; s < tr::nset(psi0); ++s)
                {
                    size_type r0 = tr::data(psi0, n.id(), s).hrank();
                    if (caps[n.id()] > r0){nphi = std::max(nphi, caps[n.id()]);}
                }
            }
        }
        if (nphi == 0 || order == 0)
        {
            krylov_initialise_detail::finalise(A, psi0, caps);
            return;
        }

        // the normalised Krylov vectors H^k psi0 and the magnitudes of their Taylor coefficients
        std::vector<ttn_type> phis;
        std::vector<real_type> w;
        ttn_type prev(psi0);
        real_type c(1.0);
        for (size_type k = 1; k <= order; ++k)
        {
            ttn_type psik;
            {
                expr_type e;
                tr::add_apply(e, H, prev);
                e.mode() = eval_mode::cbc;
                e.tol() = step_tol;
                e.relative_truncation() = true;
                e.nbond() = nphi;
                CALL_AND_HANDLE(psik = e, "Failed to apply the Hamiltonian to a Krylov vector.");
                CALL_AND_HANDLE(psik.orthogonalise(), "Failed to orthogonalise a Krylov vector.");
            }
            real_type nrm = psik.norm();
            if (!(nrm > real_type(0))){break;}
            psik.normalise();
            c *= dt * nrm / static_cast<real_type>(k);
            prev = psik;
            phis.push_back(psik);
            w.push_back(c);
        }
        if (phis.empty())
        {
            krylov_initialise_detail::finalise(A, psi0, caps);
            return;
        }
        // the weights relative to the largest, so that the round-off threshold of the ordering is relative to it
        const real_type wmax = *std::max_element(w.begin(), w.end());
        for (auto &x : w){x /= wmax;}
        krylov_initialise_detail::isometrise(psi0);
        for (auto &p : phis){krylov_initialise_detail::isometrise(p);}

        ttn_type sum;
        {
            expr_type e;
            tr::add_scaled(e, psi0, T(1.0));
            for (const auto &p : phis){tr::add_scaled(e, p, T(0.0));}
            e.mode() = eval_mode::exact;
            CALL_AND_HANDLE(sum = e, "Failed to form the direct sum of the state and its Krylov vectors.");
        }
        krylov_initialise_detail::order_and_cut(sum, psi0, phis, w, caps, max_chi > 0, step_tol);
        krylov_initialise_detail::finalise(A, sum, caps);
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ALGEBRA_KRYLOV_INITIALISE_HPP_
