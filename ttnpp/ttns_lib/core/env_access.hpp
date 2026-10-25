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

#ifndef PYTTN_TTNS_LIB_CORE_ENV_ACCESS_HPP_
#define PYTTN_TTNS_LIB_CORE_ENV_ACCESS_HPP_

#include <array>
#include <type_traits>
#include <cstddef>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>
#include <linalg/algebra/indexed/indexed.hpp>
#include "../operators/site_operators/site_operator.hpp"
#include "../operators/site_operators/matrix_operators.hpp"

namespace ttns
{
    // How the environment updates and the actions reach the blocks of a node: a multiset node has a block per set pair (row, ci),
    // whose ket set is the pair's column; a single set node is the one pair (0, 0) of its one set.  The actions' inputs and outputs
    // are a vector of the sets' views (elem, out) of a multiset node, the node's own matrix of a single set one.
    template <bool multiset>
    struct env_access;

    template <>
    struct env_access<true>
    {
        template <typename C> static const auto &info(const C &c, std::size_t r, std::size_t k){return c[r][k];}
        template <typename C> static std::size_t col(const C &c, std::size_t r, std::size_t k){return c[r][k].col();}
        template <typename N> static decltype(auto) block(N &E, std::size_t r, std::size_t k){return E()(r, k);}
        template <typename N> static decltype(auto) child(N &E, std::size_t j, std::size_t r, std::size_t k){return E[j]()(r, k);}
        template <typename N> static const auto &set(const N &A, std::size_t s){return A(s);}
        template <typename N> static const void *node(const N &A){return static_cast<const void *>(&A());}
        template <typename N> static void shape(const N &A, std::vector<std::size_t> &key){key.push_back(A().layout().generation);}
        template <typename H> static const auto &site_ops(const H &h, std::size_t r, std::size_t k){return h.mode_operators()[r][k];}
        template <typename V> static decltype(auto) elem(const V &v, std::size_t s){return v[s];}
        template <typename R> static decltype(auto) out(R &res, std::size_t r){return res[r];}
        template <typename H> static auto shift(const H &h, std::size_t r, std::size_t k){return h.Eshift(r, k);}
        template <typename H> static decltype(auto) operators(const H &h, std::size_t r, std::size_t k){return h.mode_operators(r, k);}
    };

    template <>
    struct env_access<false>
    {
        template <typename C> static const auto &info(const C &c, std::size_t, std::size_t){return c;}
        template <typename C> static std::size_t col(const C &, std::size_t, std::size_t){return 0;}
        template <typename N> static decltype(auto) block(N &E, std::size_t, std::size_t){return E();}
        template <typename N> static decltype(auto) child(N &E, std::size_t j, std::size_t, std::size_t){return E[j]();}
        template <typename D> static const D &set(const D &A, std::size_t){return A;}
        template <typename D> static const void *node(const D &A){return static_cast<const void *>(&A);}
        template <typename D> static void shape(const D &A, std::vector<std::size_t> &key)
        {
            key.push_back(A.size(1));
            for (std::size_t j = 0; j < A.nmodes(); ++j){key.push_back(A.dim(j));}
        }
        template <typename H> static const H &site_ops(const H &h, std::size_t, std::size_t){return h;}
        template <typename V> static const V &elem(const V &v, std::size_t){return v;}
        template <typename R> static R &out(R &res, std::size_t){return res;}
        template <typename H> static auto shift(const H &h, std::size_t, std::size_t){return h.Eshift();}
        template <typename H> static decltype(auto) operators(const H &h, std::size_t, std::size_t){return h.mode_operators();}
    };

    // x as a matrix: its as_matrix() view (node data), or x itself (a matrix or matrix view)
    template <typename X, typename = void> struct has_as_matrix : std::false_type {};
    template <typename X> struct has_as_matrix<X, std::void_t<decltype(std::declval<X &>().as_matrix())>> : std::true_type {};
    template <typename X>
    decltype(auto) as_matrix_of(X &x)
    {
        if constexpr (has_as_matrix<X>::value){return x.as_matrix();}
        else{return (x);}
    }

    // The largest physical dimension of a leaf whose site operators the grouped gemm applies as dense copies (d^2 memory and flops
    // per term, which only pay off while launches dominate); larger ones are applied term by term.
    inline constexpr std::size_t multiset_leaf_batch_max_dimension = 128;

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_ENV_ACCESS_HPP_
