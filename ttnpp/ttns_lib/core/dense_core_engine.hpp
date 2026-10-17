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

#ifndef PYTTN_TTNS_LIB_CORE_DENSE_CORE_ENGINE_HPP_
#define PYTTN_TTNS_LIB_CORE_DENSE_CORE_ENGINE_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

namespace ttns
{

    // The largest running tensor, in bytes, a dense core contraction holds before it cuts the core into blocks (see
    // dense_core_engine::zip).
    inline std::size_t &dense_core_block_bytes()
    {
        static std::size_t bytes = std::size_t(256) << 20;
        return bytes;
    }

    // Scratch space of the dense core engine.  One is needed per worker.
    template <typename T, typename backend = linalg::blas_backend>
    struct dense_core_workspace
    {
        using mat = linalg::matrix<T, backend>;
        using size_type = typename linalg::traits<backend>::size_type;

        mat x, y;                       // the running tensor and the result of the next contraction
        mat first, core, block;         // the ket tensor with its first stack absorbed, the core, and a block of their product (see zip)
        mat work;                       // tensordot workspace
        mat id;                         // identity standing in for the implicit identity mean fields
        std::vector<mat> stacks;        // the operator stack S_i[r_i, b_i, k_i] of each leg
        std::vector<size_type> r, k, b; // core, ket and bra dimension of each leg
    };

    // Evaluation of the dense section of a TTNO node.  Every operation is the same tensor network
    //
    //      ket A[k_0..k_n],  bra conj(B)[b_0..b_n],  core W[r_0..r_n],  stacks S_i[r_i, b_i, k_i]
    //
    // with one piece left out.  Legs 0..n-1 are the children, with S_i the spf matrices of child i, and leg n
    // is the parent bond, with S_n the mean field matrices and r_n the width of the dense section.
    //
    //      single particle matrices :  S_n left out          -> [r_n, b_n, k_n]
    //      mean field of child m    :  S_m left out          -> [r_m, b_m, k_m]
    //      Krylov action            :  B left out            -> [b_0..b_n]
    //      two site variations      :  B and one S_i left out -> [r_i, k_i, b_j (j != i)..]
    //      operator application     :  B and any S_i left out -> [(r_i k_i) or b_i..]   (add_dense_section, S_i a carried factor)
    //
    // bra == ket and bra != ket differ only in the stacks being square or rectangular.
    template <typename T, typename backend = linalg::blas_backend>
    class dense_core_engine
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using mat = linalg::matrix<T, backend>;
        using workspace = dense_core_workspace<T, backend>;
        using device_pointer = typename linalg::device_type<T, backend>::type *;

        // the element type of a tensor viewing storage of type S
        template <typename S>
        using view_value_type = std::conditional_t<std::is_const_v<typename S::value_type>, const T, T>;

        // View of the leading elements of storage as a tensor with the given dimensions
        template <typename S, typename... Dims>
        static inline linalg::reinterpreted_tensor<view_value_type<S>, sizeof...(Dims), backend> view(S storage, Dims... d)
        {
            const size_type n = (size_type(1) * ... * size_type(d));
            return linalg::reinterpreted_tensor<view_value_type<S>, sizeof...(Dims), backend>(linalg::subview(storage, 0, n), true, size_type(d)...);
        }

    protected:
        // dst[d...] = expr, or dst[d...] += expr if add, using ws.work as the tensordot workspace
        template <typename expr_type, typename... Dims>
        static inline void eval(mat &dst, workspace &ws, bool add, expr_type &&expr, Dims... d)
        {
            CALL_AND_HANDLE(dst.resize(1, (size_type(1) * ... * size_type(d))), "Failed to resize the dense core scratch buffer.");
            auto res = view(dst.storage(), d...);
            const size_type wsize = expr.bound_workspace_size();
            if (wsize != 0)
            {
                CALL_AND_HANDLE(ws.work.resize(1, wsize), "Failed to resize the dense core tensordot workspace.");
                expr.bind_workspace(ws.work);
            }
            if (add){CALL_AND_HANDLE(res += expr, "Failed to accumulate a dense core contraction.");}
            else{CALL_AND_HANDLE(res = expr, "Failed to evaluate a dense core contraction.");}
        }

        // dst[d[order]...] = src[d...], the axes of src permuted
        template <typename storage_type, size_t D>
        static inline void permute(mat &dst, storage_type src, const std::array<size_type, D> &d, const std::array<int, D> &order)
        {
            std::array<size_type, D> o;
            for (size_t i = 0; i < D; ++i){o[i] = d[order[i]];}
            CALL_AND_HANDLE(dst.resize(1, std::accumulate(d.begin(), d.end(), size_type(1), std::multiplies<size_type>())), "Failed to resize the dense core scratch buffer.");
            auto res = std::apply([&dst](auto... x){return view(dst.storage(), x...);}, o);
            CALL_AND_HANDLE(res = linalg::transpose(std::apply([src](auto... x){return view(src, x...);}, d), order), "Failed to permute the legs of a dense core tensor.");
        }

        // Copy the matrices get(0..n-1) into the contiguous stack[n, b, k].  Returns b.
        template <typename getter>
        static inline size_type gather(mat &stack, size_type n, getter &&get)
        {
            const size_type b = get(0).shape(0);
            const size_type k = get(0).shape(1);
            CALL_AND_HANDLE(stack.resize(n, b * k), "Failed to resize a dense core operator stack.");
            for (size_type i = 0; i < n; ++i)
            {
                auto si = view(linalg::subview_from(stack.storage(), i * b * k), b, k);
                CALL_AND_HANDLE(si = get(i), "Failed to gather a dense core operator stack.");
            }
            return b;
        }

        static inline const mat &identity(workspace &ws, size_type n)
        {
            if (ws.id.shape(0) != n || ws.id.shape(1) != n)
            {
                linalg::matrix<T, linalg::blas_backend> id(n, n, T(0.0));
                for (size_type i = 0; i < n; ++i){id(i, i) = T(1.0);}
                ws.id = mat(id);
            }
            return ws.id;
        }

        // Every leg in order, less leg open (none for open the number of legs).
        static inline std::vector<size_type> all_but(size_type open, size_type nlegs)
        {
            std::vector<size_type> legs;
            for (size_type i = 0; i < nlegs; ++i){if (i != open){legs.push_back(i);}}
            return legs;
        }

    public:
        // The contraction of A, W and the stacks of the legs closed lists, leaving ws.x = X[r_o.. | k_o.. | b_c..], o the legs left
        // open, in leg order, and c the closed ones, in the order given.  With no leg closed X is the outer product of W and A.
        // Otherwise, with 1 and 2 the first two closed legs and r.., k.. the core and ket legs of the others,
        //
        //      F[r_1 | b_1, k.., k_2]       = S_1[r_1, b_1 | k_1] A[k_1 | k.., k_2]
        //      X[r_2, r.. | b_1, k.., k_2]  = W[r_2, r.. | r_1] F[r_1 | b_1, k.., k_2]
        //      Y[r.. | b_1, k.. | b_2]      = sum over r_2 of X[r_2 | r.., b_1, k.. | k_2] S_2[r_2 | b_2 | k_2]
        //
        // with A and W reordered first, so that every product is one of contiguous blocks and nothing as large as X is transposed.
        // Each further stack is absorbed into Y by contracting its core and ket legs at once, which appends its bra leg, and b_1
        // is moved behind the open ket legs at the end.
        //
        // X is the largest tensor of the contraction: the result widened by r_2 k_2 / b_2 and by the same ratio of every leg still
        // to close.  To keep it within dense_core_block_bytes() it is formed n indices of r_2 at a time, each block a contiguous
        // slab of W and of S_2 that is summed into Y, so the blocks cost no copy and no extra work.
        template <typename storage_type>
        static inline void zip(storage_type A, const mat &W, const std::vector<size_type> &closed, workspace &ws)
        {
            using i1 = std::array<int, 1>;
            using i2 = std::array<int, 2>;
            const size_type nlegs = ws.k.size();

            size_type phys = 1;         // size of the ket legs
            for (size_type i = 0; i < nlegs; ++i){phys *= ws.k[i];}
            if (closed.empty())
            {
                CALL_AND_HANDLE(ws.x.resize(W.size(), phys), "Failed to resize the dense core scratch buffer.");
                CALL_AND_HANDLE(ws.x = view(W.storage(), W.size(), size_type(1)) * view(A, size_type(1), phys), "Failed to evaluate the outer product of a dense core and a ket tensor.");
                return;
            }

            // A[k_1 | k.., k_2] and W[r_2, r.. | r_1], from their legs grouped as [before, lo, between, hi, after] with lo, hi the
            // legs 1 and 2 in leg order (a single closed leg has no leg 2, which is then an empty group)
            const size_type c1 = closed[0], c2 = (closed.size() > 1 ? closed[1] : nlegs);
            const size_type lo = std::min(c1, c2), hi = std::max(c1, c2);
            std::array<size_type, 5> kd{{1, 1, 1, 1, 1}}, rd{{1, 1, 1, 1, 1}};
            for (size_type i = 0; i < nlegs; ++i)
            {
                const size_type slot = (i < lo ? 0 : (i == lo ? 1 : (i < hi ? 2 : (i == hi ? 3 : 4))));
                kd[slot] *= ws.k[i];
                rd[slot] *= ws.r[i];
            }
            const int s1 = (c1 < c2 ? 1 : 3), s2 = 4 - s1;
            const size_type r1 = rd[s1], k1 = kd[s1], b1 = ws.b[c1], r2 = rd[s2], k2 = kd[s2], b2 = (c2 < nlegs ? ws.b[c2] : 1);
            const size_type core = W.size() / (r1 * r2), kets = phys / (k1 * k2);     // the core and ket legs of the others
            CALL_AND_RETHROW(permute(ws.x, A, kd, std::array<int, 5>{{s1, 0, 2, 4, s2}}));
            CALL_AND_RETHROW(permute(ws.core, W.storage(), rd, std::array<int, 5>{{s2, 0, 2, 4, s1}}));
            CALL_AND_RETHROW(eval(ws.first, ws, false, linalg::tensordot(view(ws.stacks[c1].storage(), r1, b1, k1), view(ws.x.storage(), k1, kets * k2), i1{{2}}, i1{{0}}), r1, b1, kets * k2));

            // X a block of r_2 at a time, summed into Y.  A single closed leg has no leg 2 and X is the result
            mat &X = (c2 == nlegs ? ws.x : ws.block);
            const size_type mid = core * b1 * kets;
            const size_type n = std::min(r2, std::max(size_type(1), dense_core_block_bytes() / std::max(sizeof(T) * mid * k2, sizeof(T))));
            for (size_type at = 0; at < r2; at += n)
            {
                const size_type m = std::min(n, r2 - at);
                CALL_AND_RETHROW(eval(X, ws, false, linalg::tensordot(view(linalg::subview_from(ws.core.storage(), at * core * r1), m * core, r1), view(ws.first.storage(), r1, b1 * kets * k2), i1{{1}}, i1{{0}}), m * core, b1 * kets * k2));
                if (c2 == nlegs){break;}
                CALL_AND_RETHROW(eval(ws.x, ws, at != 0, linalg::tensordot(view(X.storage(), m, mid, k2), view(linalg::subview_from(ws.stacks[c2].storage(), at * b2 * k2), m, b2, k2), i2{{0, 2}}, i2{{0, 2}}), mid, b2));
            }

            // the running tensor is now X[core legs left | b_1 | ket legs left | bra legs done].  a and s are the sizes of the core
            // and ket legs left ahead of the one being closed
            size_type cl = core, ph = b1 * kets * b2;
            std::vector<bool> left(nlegs, true);
            left[c1] = false;
            for (size_type c = 1; c < closed.size(); ++c)
            {
                const size_type i = closed[c];
                left[i] = false;
                if (c == 1){continue;}
                size_type a = 1, s = b1;
                for (size_type l = 0; l < i; ++l){if (left[l]){a *= ws.r[l]; s *= ws.k[l];}}
                const size_type r = ws.r[i], k = ws.k[i], b = ws.b[i];
                const size_type g = cl / (a * r), rest = ph / (s * k);
                CALL_AND_RETHROW(eval(ws.y, ws, false, linalg::tensordot(view(ws.x.storage(), a, r, g, s, k, rest), view(ws.stacks[i].storage(), r, b, k), i2{{1, 4}}, i2{{0, 2}}), a, g, s, rest, b));
                std::swap(ws.x, ws.y);
                cl /= r;
                ph = s * rest * b;
            }

            // b_1 behind the open ket legs
            size_type ko = 1;
            for (size_type l = 0; l < nlegs; ++l){if (left[l]){ko *= ws.k[l];}}
            if (ko != 1 && b1 != 1)
            {
                CALL_AND_RETHROW(permute(ws.y, ws.x.storage(), std::array<size_type, 4>{{cl, b1, ko, ph / (b1 * ko)}}, std::array<int, 4>{{0, 2, 1, 3}}));
                std::swap(ws.x, ws.y);
            }
        }

    protected:
        // Set up the leg dimensions and gather the spf stacks of every child but open.
        template <typename cinf_type, typename env_type, typename ket_type>
        static inline void gather_children(const cinf_type &cinf, const env_type &h, const ket_type &A, size_type open, workspace &ws)
        {
            const auto &ranks = cinf.dense_child_dims();
            const size_type n = ranks.size();
            ws.r.assign(ranks.begin(), ranks.end());
            ws.r.push_back(cinf.dense_width());
            ws.k.assign(A.dims().begin(), A.dims().end());
            ws.k.push_back(A.hrank());
            ws.b = ws.k;
            if (ws.stacks.size() < n + 1){ws.stacks.resize(n + 1);}
            for (size_type i = 0; i < n; ++i)
            {
                if (i != open){ws.b[i] = gather(ws.stacks[i], ws.r[i], [&h, i](size_type ri) -> const mat & { return h[i]().spf(ri); });}
            }
        }

    public:
        // Contract the ket A with the dense core of cinf and the operator stacks held by the environment node h
        // (h[i]().spf(.) for the children, h().mf(.) for the parent bond), leaving out the stack of leg open (or none
        // if open is the number of legs).  The result X[r_o, k_o, b_i (i != o)..] is left in ws.x.
        template <typename cinf_type, typename env_type, typename ket_type>
        static inline void contract(const cinf_type &cinf, const env_type &h, const ket_type &A, size_type open, bool square, workspace &ws)
        {
            const size_type n = A.nmodes();
            CALL_AND_RETHROW(gather_children(cinf, h, A, open, ws));
            if (open != n)
            {
                ws.b[n] = gather(ws.stacks[n], ws.r[n], [&](size_type w) -> const mat &
                                 { return !cinf.is_identity_mf_at(w) ? h().mf(w) : (square ? identity(ws, ws.k[n]) : h().mf_id()); });
            }
            CALL_AND_HANDLE(zip(A.as_matrix().storage(), cinf.dense_tensor(), all_but(open, n + 1), ws), "Failed to contract the dense core with the ket tensor.");
        }

        // As contract with the parent bond left open, for nodes that only hold spf matrices.
        template <typename cinf_type, typename env_type, typename ket_type>
        static inline void contract_children(const cinf_type &cinf, const env_type &h, const ket_type &A, workspace &ws)
        {
            CALL_AND_RETHROW(gather_children(cinf, h, A, A.nmodes(), ws));
            CALL_AND_HANDLE(zip(A.as_matrix().storage(), cinf.dense_tensor(), all_but(A.nmodes(), A.nmodes() + 1), ws), "Failed to contract the dense core with the ket tensor.");
        }

        // Close the result of contract with the bra B, leaving Z[r_o, k_o, b_o] in ws.y.
        template <typename bra_type>
        static inline void close(const bra_type &B, size_type open, workspace &ws)
        {
            size_type pre = 1, post = 1;
            for (size_type i = 0; i < open; ++i){pre *= B.dim(i);}
            for (size_type i = open + 1; i < B.nmodes(); ++i){post *= B.dim(i);}
            if (open < B.nmodes()){post *= B.hrank();}
            ws.b[open] = (open < B.nmodes() ? B.dim(open) : B.hrank());
            ASSERT(pre * post * ws.r[open] * ws.k[open] == ws.x.size(), "Failed to close the dense core contraction.  The bra tensor is not compatible with the operator stacks.");

            const size_type r = ws.r[open], k = ws.k[open], b = ws.b[open];
            CALL_AND_HANDLE(eval(ws.y, ws, false, linalg::tensordot(view(ws.x.storage(), r, k, pre, post), linalg::conj(view(B.as_matrix().storage(), pre, b, post)), std::array<int, 2>{{2, 3}}, std::array<int, 2>{{0, 2}}), r, k, b),
                            "Failed to contract the dense core with the bra tensor.");
        }

        // The transpose [k_o, b_o] of the matrix element of term ind left by close
        static inline linalg::reinterpreted_tensor<T, 2, backend> element(workspace &ws, size_type open, size_type ind)
        {
            const size_type k = ws.k[open], b = ws.b[open];
            return view(linalg::subview_from(ws.y.storage(), ind * k * b), k, b);
        }

        // The slice [k_o, b_i (i != o)..] of term ind left by contract
        static inline linalg::reinterpreted_tensor<T, 2, backend> slice(workspace &ws, size_type open, size_type ind)
        {
            const size_type k = ws.k[open], rest = ws.x.size() / (ws.r[open] * k);
            return view(linalg::subview_from(ws.x.storage(), ind * k * rest), k, rest);
        }

    public:
        // The single particle matrices hspf().spf(w) of every dense term of the node.
        template <typename cinf_type, typename env_type, typename bra_type, typename ket_type>
        static inline void single_particle(const cinf_type &cinf, const bra_type &B, const ket_type &A, env_type &hspf, workspace &ws)
        {
            const size_type open = A.nmodes();
            CALL_AND_RETHROW(contract_children(cinf, hspf, A, ws));
            CALL_AND_RETHROW(close(B, open, ws));
            for (size_type ind = 0; ind < ws.r[open]; ++ind)
            {
                auto z = element(ws, open, ind);
                CALL_AND_HANDLE(hspf().spf(ind) = linalg::trans(z), "Failed to store a dense single particle matrix.");
            }
        }

        // Accumulates the dense core of the parent (cinf_p) into the mean field matrices h().mf(r) of its child mode.
        template <typename cinf_type, typename env_type, typename bra_type, typename ket_type>
        static inline void mean_field(const cinf_type &cinf_p, size_type mode, const bra_type &B, const ket_type &A, env_type &h, bool square, workspace &ws)
        {
            const auto &h_p = h.parent();
            CALL_AND_RETHROW(contract(cinf_p, h_p, A, mode, square, ws));
            CALL_AND_RETHROW(close(B, mode, ws));
            for (size_type ind = 0; ind < ws.r[mode]; ++ind)
            {
                auto z = element(ws, mode, ind);
                CALL_AND_HANDLE(h().mf(ind) += linalg::trans(z), "Failed to accumulate a dense mean field matrix.");
            }
        }

        // Accumulates the action of the dense section on the ket A into res.
        template <typename cinf_type, typename env_type, typename ket_type, typename res_type>
        static inline void apply(const cinf_type &cinf, const ket_type &A, const env_type &h, bool square, res_type &res, workspace &ws)
        {
            CALL_AND_RETHROW(contract(cinf, h, A, A.nmodes() + 1, square, ws));
            ASSERT(ws.x.size() == res.shape(0) * res.shape(1), "Failed to apply the dense section.  The result does not have the shape of the bra tensor.");
            auto x = view(ws.x.storage(), res.shape(0), res.shape(1));
            CALL_AND_HANDLE(res += x, "Failed to accumulate the action of the dense section.");
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_DENSE_CORE_ENGINE_HPP_
