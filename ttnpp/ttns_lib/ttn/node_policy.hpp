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

#ifndef PYTTN_TTNS_LIB_TTN_NODE_POLICY_HPP_
#define PYTTN_TTNS_LIB_TTN_NODE_POLICY_HPP_

#include <common/force_inline.hpp>
#include "ttn.hpp"
#include "ms_ttn.hpp"

namespace ttns
{
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class no_set_freezing;

    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class set_freezing;

    template <typename T, typename backend>
    class sop_operator;

    template <typename T, typename backend>
    class multiset_sop_operator;

    // What the algorithms need to know about a kind of state, resolved at compile time.
    //   state_kind        the tag the python layer dispatches on: "dense" or "multiset"
    //   has_selection     whether updates can be restricted to a selection of the sets
    //   freezing_type     the set freezing mixin of the sweep
    //   operator_type     the sum of product operator that acts on the state
    //   nset(A)           the number of sets
    //   data(A, ni, s)    set s of node ni as single set node data
    //   lazy(A, t, c)     an empty state with the sets of A on topology t with capacities c
    //   set_nthreads(A,n) the number of threads the decompositions of A split its sets over
    //   solver_view(a)    the tensor of a node as the iterative solvers update it in place: a matrix, or one vector of every set
    template <typename ttn_type>
    struct node_policy;

    template <typename T, typename backend>
    struct node_policy<ttn<T, backend>>
    {
        using ttn_type = ttn<T, backend>;
        using value_type = T;
        using size_type = typename backend::size_type;
        using freezing_type = no_set_freezing<T, backend, ttn>;
        using operator_type = sop_operator<T, backend>;
        static constexpr const char *state_kind = "dense";
        static constexpr bool has_selection = false;

        static PYTTN_FORCE_INLINE size_type nset(const ttn_type &) { return 1; }
        static PYTTN_FORCE_INLINE ttn_node_data<T, backend> &data(ttn_type &A, size_type ni, size_type) { return A[ni](); }
        static PYTTN_FORCE_INLINE const ttn_node_data<T, backend> &data(const ttn_type &A, size_type ni, size_type) { return A[ni](); }
        static ttn_type lazy(const ttn_type &, const ntree<std::size_t> &topo, const ntree<std::size_t> &capacity) { return ttn_type(topo, capacity, true, false, false, false); }
        static PYTTN_FORCE_INLINE void set_nthreads(const ttn_type &, size_type) {}
        static PYTTN_FORCE_INLINE auto &solver_view(ttn_node_data<T, backend> &a) { return a.as_matrix(); }
    };

    template <typename T, typename backend>
    struct node_policy<ms_ttn<T, backend>>
    {
        using ttn_type = ms_ttn<T, backend>;
        using value_type = T;
        using size_type = typename backend::size_type;
        using freezing_type = set_freezing<T, backend, ms_ttn>;
        using operator_type = multiset_sop_operator<T, backend>;
        static constexpr const char *state_kind = "multiset";
        static constexpr bool has_selection = true;

        static PYTTN_FORCE_INLINE size_type nset(const ttn_type &A) { return A.nset(); }
        static PYTTN_FORCE_INLINE ttn_node_data<T, backend> &data(ttn_type &A, size_type ni, size_type s) { return A[ni].dataview(s); }
        static PYTTN_FORCE_INLINE const ttn_node_data<T, backend> &data(const ttn_type &A, size_type ni, size_type s) { return A[ni].dataview(s); }
        static ttn_type lazy(const ttn_type &A, const ntree<std::size_t> &topo, const ntree<std::size_t> &capacity) { return ttn_type(A.nset(), topo, capacity, true, false, false); }
        static PYTTN_FORCE_INLINE void set_nthreads(const ttn_type &A, size_type nthreads) { A.set_nthreads(nthreads); }
        static PYTTN_FORCE_INLINE auto solver_view(multiset_node_data<T, backend> &a) { return a.flat(); }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_NODE_POLICY_HPP_
