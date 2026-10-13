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

#include <limits>
#include <vector>

#include "ttnExpression.hpp"
#include "msttnExpression.hpp"
#include "../../operators/sop_operator.hpp"
#include "../../operators/multiset_sop_operator.hpp"

namespace ttns
{
    namespace krylov_initialise_detail
    {
        template <typename ttn_type>
        struct traits;

        template <typename T, typename backend>
        struct traits<ttn<T, backend>>
        {
            using ttn_type = ttn<T, backend>;
            using value_type = T;
            using op_type = sop_operator<T, backend>;
            using expr_type = ttnExpression<T, backend>;
            using size_type = typename backend::size_type;

            static void add_apply(expr_type &e, const op_type &H, const ttn_type &psi) { e += sop_ttn_contraction<ttn_type>(H, psi); }
            static void add_scaled(expr_type &e, const ttn_type &psi, T c) { e += ttn_scal_op<ttn_type>(psi, c); }
            static size_type nset(const ttn_type &) { return 1; }
            static ttn_type lazy(const ttn_type &, const ntree<std::size_t> &topo, const ntree<std::size_t> &capacity) { return ttn_type(topo, capacity, true, false, false, false); }
            static ttn_node_data<T, backend> &data(ttn_type &A, size_type ni, size_type) { return A[ni](); }
            static const ttn_node_data<T, backend> &data(const ttn_type &A, size_type ni, size_type) { return A[ni](); }
        };

        template <typename T, typename backend>
        struct traits<ms_ttn<T, backend>>
        {
            using ttn_type = ms_ttn<T, backend>;
            using value_type = T;
            using op_type = multiset_sop_operator<T, backend>;
            using expr_type = msttnExpression<T, backend>;
            using size_type = typename backend::size_type;

            static void add_apply(expr_type &e, const op_type &H, const ttn_type &psi) { e += ms_sop_ttn_contraction_term<T, backend>(H, psi); }
            static void add_scaled(expr_type &e, const ttn_type &psi, T c) { e += ms_ttn_scal_op<T, backend>(psi, c); }
            static size_type nset(const ttn_type &A) { return A.nset(); }
            static ttn_type lazy(const ttn_type &A, const ntree<std::size_t> &topo, const ntree<std::size_t> &capacity) { return ttn_type(A.nset(), topo, capacity, true, false, false); }
            static ttn_node_data<T, backend> &data(ttn_type &A, size_type ni, size_type s) { return A[ni].dataview(s); }
            static const ttn_node_data<T, backend> &data(const ttn_type &A, size_type ni, size_type s) { return A[ni].dataview(s); }
        };

        template <typename T>
        typename std::enable_if<linalg::is_complex<T>::value, T>::type propagator_factor() { return T(0.0, -1.0); }

        template <typename T>
        typename std::enable_if<!linalg::is_complex<T>::value, T>::type propagator_factor() { return T(-1.0); }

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

        //append the subtree of A below n to the ntree node t, with bond dimension 1 on every bond or (capacity) the bond capacities of A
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

        //a copy of A with the bond capacities of A, whose nodes only allocate the storage they occupy and grow on demand.  Every
        //intermediate of the initialisation is a copy of this state, so none of them is allocated at the bond capacity of A.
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

        template <typename ttn_type>
        void finalise(ttn_type &A, const ttn_type &src, const std::vector<std::size_t> &caps)
        {
            copy_tensors(A, src, caps);
            CALL_AND_HANDLE(A.orthogonalise(true), "Failed to orthogonalise the initialised state.");
        }
    } // namespace krylov_initialise_detail

    //initialise unoccupied SPFs of tensor network A using direction propagated using a power series approximation
    //to the short time dynamics under H.  This start by compressing each bond in A down to max(2, exact_rank), then evaluating
    //powers of the Hamiltonian on this state and accumulating phi = sum_{k=1}^{order} (-i dt)^k/k! H^k A.
    //Each power and each partial sum is truncated to the relative tolerance step_tol, so that the intermediates stay at the bond
    //dimension the expansion needs.  The final states is then prepared as A + 0*phi with exact summation followed by orthogonalisation without truncation
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    void krylov_initialise(ttn_class<T, backend> &A, const typename krylov_initialise_detail::traits<ttn_class<T, backend>>::op_type &H, typename linalg::get_real_type<T>::type dt, std::size_t order = 2, typename linalg::get_real_type<T>::type tol = 1e-14, std::size_t max_chi = 0, typename linalg::get_real_type<T>::type step_tol = 1e-10)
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
        if (compressible){CALL_AND_HANDLE(psi0.truncate(tol), "Failed to compress the initial state.");}
        else{CALL_AND_HANDLE(psi0.orthogonalise(true), "Failed to orthogonalise the initial state.");}
        size_type nphi = 0;
        for (const auto &n : psi0)
        {
            if (!n.is_root())
            {
                for (size_type s = 0; s < tr::nset(psi0); ++s)
                {
                    size_type r0 = tr::data(psi0, n.id(), s).hrank();
                    if (caps[n.id()] > r0){nphi = std::max(nphi, caps[n.id()] - r0);}
                }
            }
        }
        if (nphi == 0 || order == 0)
        {
            krylov_initialise_detail::finalise(A, psi0, caps);
            return;
        }

        ttn_type phi;
        bool has_phi = false;
        ttn_type prev(psi0);
        T c(1.0);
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
            c *= krylov_initialise_detail::propagator_factor<T>() * dt * nrm / static_cast<real_type>(k);

            ttn_type acc;
            {
                expr_type e;
                if (has_phi){tr::add_scaled(e, phi, T(1.0));}
                tr::add_scaled(e, psik, c);
                e.mode() = eval_mode::cbc;
                e.tol() = step_tol;
                e.relative_truncation() = true;
                e.nbond() = nphi;
                CALL_AND_HANDLE(acc = e, "Failed to accumulate the Krylov expansion term.");
                CALL_AND_HANDLE(acc.orthogonalise(), "Failed to orthogonalise the Krylov expansion term.");
            }
            phi = acc;
            has_phi = true;
            prev = psik;
        }
        if (!has_phi || !(phi.norm() > real_type(0)))
        {
            krylov_initialise_detail::finalise(A, psi0, caps);
            return;
        }
        phi.normalise();

        ttn_type sum;
        {
            expr_type e;
            tr::add_scaled(e, psi0, T(1.0));
            tr::add_scaled(e, phi, T(0.0));
            e.mode() = eval_mode::exact;
            CALL_AND_HANDLE(sum = e, "Failed to form the direct sum of the state and its Krylov expansion.");
        }
        krylov_initialise_detail::finalise(A, sum, caps);
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ALGEBRA_KRYLOV_INITIALISE_HPP_
