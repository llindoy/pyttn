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

#ifndef PYTTN_TTNS_LIB_CORE_SOP_ENVIRONMENT_CORE_HPP_
#define PYTTN_TTNS_LIB_CORE_SOP_ENVIRONMENT_CORE_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include <common/work_dispatcher.hpp>
#include "../ttn/ttn.hpp"
#include "../ttn/ms_ttn.hpp"
#include "../operators/sop_operator.hpp"
#include "../operators/multiset_sop_operator.hpp"
#include "matrix_element_buffer.hpp"
#include "multiset_sop_env_node.hpp"
#include "sop_family.hpp"

namespace ttns
{
    // The environment updates and actions of a sum of product operator over single set and multiset states.
    template <typename T, typename backend>
    struct sop_environment_core
    {
        using buffer_type = matrix_element_buffer<T, backend>;

        // The single particle matrices of a node into its environment node, from the operator h.
        template <typename H, typename C, typename BN, typename N, typename E, typename P>
        static void spf(const H &h, const C &cinf, const BN &Bn, const N &An, E &hspf, const buffer_type &buffer, P *plans, const update_options &opt = {})
        {
            using namespace linalg::opexpr;
            constexpr bool ms = !std::is_same<C, sttn_node_data<T, backend>>::value;
            const auto &pairs = update_pairs(cinf, opt, buffer.flat.pairs);
            dispatch_work_items<backend>(pairs.size(), total_worker_count(buffer.buf, opt.nthreads), std::size_t(0), [&](std::size_t p, std::size_t)
            {
                const std::size_t row = pairs[p][0], ci = pairs[p][1];
                auto &&blk = env_block(hspf, row, ci);
                const std::size_t nb = set_at<ms, false>(Bn, row).size(1), na = set_at<ms, false>(An, pair_col<ms>(cinf, row, ci)).size(1);
                // the mean field matrices of the bond keep the dimension of the parent's side (see mf)
                if constexpr (has_mf<std::decay_t<decltype(blk)>>::value){CALL_AND_HANDLE(blk.spf_data().resize_matrices(nb, na), "Failed to resize the single-particle Hamiltonian operator matrices.");}
                else{CALL_AND_HANDLE(blk.resize_matrices(nb, na), "Failed to resize the single-particle Hamiltonian operator matrices.");}
            });
            const auto S = sop<T, backend>(cinf, hspf, Bn, An, pairs, h, {{!same_object(An, Bn) || opt.compute_identity, !opt.update_all}, opt.nthreads});
            auto [a, b, t, r] = S.index();
            [[maybe_unused]] auto [c, hs, M, W] = S.families();
            auto [B, A] = S.blocks();
            CALL_AND_HANDLE(into(spfs(hspf))(a, b)[t] = sum(r[t], c[r] * dag(B[a]) * kron(hs[r]) * A[b]) + dag(B[a]) * tucker(W, hs) * A[b]
                                                      | with(buffer, plans_at(plans, hspf.id())), "Failed to evaluate the single particle operator update.");
        }

        // The mean field matrices of a child of a node, over the pairs of the update.
        template <typename C, typename BN, typename N, typename E, typename P>
        static void mf(const C &hinf, const C &hinf_p, const BN &Bn, const N &An, E &h, const buffer_type &buffer, P *plans, const update_options &opt = {})
        {
            using namespace linalg::opexpr;
            constexpr bool ms = !std::is_same<C, sttn_node_data<T, backend>>::value;
            if (h.is_root()){return;}
            // the mean field matrices take the dimension of the bond on the side of the node, which a decomposition of the node may have
            // narrowed below that of the child (and its single particle matrices) until the child takes the bond matrix
            const std::size_t mode = h.child_id();
            const auto &pairs = update_pairs(hinf, opt, buffer.flat.pairs);
            for (const auto &p : pairs){CALL_AND_HANDLE(env_block(h, p[0], p[1]).mf_data().resize_matrices(set_at<ms, false>(Bn, p[0]).dim(mode), set_at<ms, false>(An, pair_col<ms>(hinf, p[0], p[1])).dim(mode)), "Failed to resize the mean field operator matrices.");}
            const auto S = sop<T, backend>(hinf, h.parent(), Bn, An, pairs, no_site_ops, {{!same_object(An, Bn)}, opt.nthreads, h.child_id(), &hinf_p});
            auto [a, b, t, r] = S.index();
            auto [c, hs, M, W] = S.families();
            auto [B, A] = S.blocks();
            CALL_AND_HANDLE(into(mfs(h))(a, b)[t] = sum(r[t], c[r] * dag(B[a]) * kron(hs[r], M[r]) * A[b]) + dag(B[a]) * tucker(W, hs, M) * A[b]
                                                  | with(buffer, plans_at(plans, h.id())), "Failed to evaluate a mean field operator update.");
        }

        // res[row] += the action of the operator hprim (bond: on the bond above h) on v at environment node h, over the pairs the selection
        // updates; the trial node of ALS is the bra.
        template <bool bond = false, typename P, typename C, typename H, typename V, typename E, typename R>
        static void action(const buffer_type &buffer, P *plans, const C &cinf, const H &hprim, const V &v, E &h, R &res, const update_options &opt = {}, const V *trial = nullptr)
        {
            using namespace linalg::opexpr;
            auto &pairs = buffer.flat.pairs;
            const multiset_action_selection *sel = opt.selection;
            if constexpr (!std::is_same<C, sttn_node_data<T, backend>>::value){build_block_pairs(cinf, res.size(), [sel](std::size_t row, std::size_t col){return sel == nullptr || sel->all_active() || (sel->output_active(row) && sel->input_active(col));}, pairs);}
            else{pairs.assign(1, {{0, 0}});}
            const auto S = sop<T, backend, bond>(cinf, h, trial != nullptr ? *trial : v, v, pairs, hprim, {{trial != nullptr}, opt.nthreads}, &res);
            auto [a, b, t, r] = S.index();
            auto [c, hs, M, W] = S.families();
            [[maybe_unused]] auto [B, A] = S.blocks();
            CALL_AND_HANDLE(into(rows_of(res))[a] += sum(r[t], c[r] * kron(hs[r], M[r]) * A[b]) + tucker(W, hs, M) * A[b]
                                                   | with(buffer, plans_at(plans, h.id())), "Failed to apply the terms of an action.");
        }
    };

    // The action of a sum of product operator at a node or on the bond above it, on a vector of the node's sets.
    // A multiset action may be restricted to the sets a selection updates, the other sets contributing one constant source vector.
    template <typename T, typename backend, bool bond = false>
    class sop_action
    {
    public:
        using core_type = sop_environment_core<T, backend>;
        using in_view = ttn_node_data_view<T, backend>;
        using out_view = ttn_node_data_mutable_view<T, backend>;

        // nnodes: the nodes of the environment the action is applied at, whose plans it keeps
        explicit sop_action(std::size_t nthreads = 1, std::size_t nnodes = 0) : m_nthreads(nthreads) {m_plans.resize(nnodes);}

        // Bind the node data (or bond matrices) p, of one or more sets, that the vectors hold.
        template <typename P>
        void set_pointer(P *p) const
        {
            ASSERT(p != nullptr, "Cannot bind an action to no node.");
            std::size_t n = 1;
            if constexpr (is_multiset<P>::value){n = p->size();}
            m_legs.assign(n, {});
            m_shapes.assign(n, {});
            m_layout = block_layout();
            m_layout.blocks.resize(n);
            for (std::size_t s = 0, offset = 0; s < n; ++s)
            {
                const auto &x = set_of(*p, s);
                if constexpr (has_dims<std::decay_t<decltype(x)>>::value){m_legs[s].assign(x.dims().begin(), x.dims().end()); m_shapes[s] = {x.dimen(), x.hrank()};}
                else{m_legs[s].assign(1, x.shape(0)); m_shapes[s] = {x.shape(0), x.shape(1)};}
                m_layout.blocks[s] = {s, offset, m_shapes[s][0] * m_shapes[s][1], {m_shapes[s][0], m_shapes[s][1]}, {}};
                offset += m_layout.blocks[s].size;
                m_layout.total_size = offset;
            }
            if constexpr (has_layout<P>::value){m_layout = p->layout();}
            m_in.assign(n, in_view());
            m_out.assign(n, out_view());
            for (std::size_t s = 0; s < n; ++s){m_in[s].bind_metadata(m_shapes[s][0], m_shapes[s][1], m_legs[s]); m_out[s].bind_metadata(m_shapes[s][0], m_shapes[s][1], m_legs[s]);}
            m_selection.bind_all_active(m_layout);
            m_has_source = false;
        }
        void unset_pointer() const { m_selection.clear(); m_in.clear(); m_out.clear(); m_has_source = false; }

        // Restrict a site action to the sets the selection updates.  x is the vector of every set of the node.
        template <typename X, typename E, typename H, typename B>
        void bind_selection(const multiset_action_selection &selection, const X &x, E &h, const H &hprim, B &buffer) const
        {
            restrict(selection, x, [&](){CALL_AND_RETHROW(evaluate(h, hprim, buffer));});
        }
        // Restrict a bond action to the sets the selection updates.
        void bind_selection(const multiset_action_selection &selection) const
        {
            multiset_action_selection updated;
            updated.bind(m_layout, selection.output_active(), selection.output_active());
            restrict(updated, m_source, [](){});
        }

        // res = the action on v, both vectors in the layout bound (and, restricted with a source, the source added)
        template <typename V, typename E, typename H, typename B, typename R>
        void operator()(const V &v, E &h, const H &hprim, B &buffer, R &res) const
        {
            ASSERT(!m_in.empty(), "Cannot apply an action without first binding a node to it.");
            const std::size_t n = m_layout.total_size;
            rebind(v, m_layout, m_in, m_has_source);
            rebind(res, m_layout, m_out, m_has_source);
            CALL_AND_HANDLE(res.fill_zeros(), "Failed to zero the result of an action.");
            CALL_AND_RETHROW(evaluate(h, hprim, buffer));
            if (m_has_source)
            {
                using dv = typename linalg::device_type<T, backend>::type;
                CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.gemv(backend::op_n, n, 1, dv(m_source_scale), m_source.read(), n, v.read() + n, 1, dv(1), res.read_write(), 1); }), "Failed to add the source of a multiset action.");
            }
        }

        // whether the vectors the action is applied to end in the coefficient of a source
        bool has_source() const { return m_has_source; }

        // Set that coefficient in y, which holds the updated sets of x: the norm of the other sets of x.
        template <typename X, typename Y>
        void scale_source(const X &x, Y &y) const
        {
            using real_type = typename linalg::get_real_type<T>::type;
            const std::size_t n = m_layout.total_size;
            const linalg::reinterpreted_tensor<T, 1, backend> updated(linalg::subview(y.storage(), 0, n), true, n);
            linalg::reinterpreted_tensor<T, 1, backend> coefficient(linalg::subview(y.storage(), n, 1), true, 1);
            real_type all, part;
            if constexpr (std::is_same<backend, linalg::blas_backend>::value)
            {
                all = std::real(linalg::dot_product(linalg::conj(x), x));
                part = std::real(linalg::dot_product(linalg::conj(updated), updated));
            }
            else
            {
                using dv = typename linalg::device_type<T, backend>::type;
                const std::size_t nx = x.size();
                if (m_source_norms.size() != 2){CALL_AND_HANDLE(m_source_norms.resize(2), "Failed to resize the norms of the source of a multiset action.");}
                CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops)
                {
                    dv *h = m_source_norms.write();
                    ops.gemv(backend::op_h, nx, 1, dv(1), x.read(), nx, x.read(), 1, dv(0), h, 1);
                    ops.gemv(backend::op_h, n, 1, dv(1), updated.read(), n, updated.read(), 1, dv(0), h + 1, 1);
                }), "Failed to compute the norms of the source of a multiset action.");
                const T *h = reinterpret_cast<const T *>(m_source_norms.storage_buffer().read(linalg::compute_side::host));
                all = std::real(h[0]);
                part = std::real(h[1]);
            }
            real_type rest = std::sqrt(std::max(all - part, std::numeric_limits<real_type>::epsilon() * all));
            if (!(rest > real_type(0))){rest = real_type(1);}
            m_source_scale = T(real_type(1) / rest);
            CALL_AND_HANDLE(coefficient.fill_value(T(rest)), "Failed to set the coefficient of the source of a multiset action.");
        }

    private:
        template <typename P, typename = void> struct has_layout : std::false_type {};
        template <typename P> struct has_layout<P, std::void_t<decltype(std::declval<const P &>().layout())>> : std::true_type {};
        template <typename P> using is_multiset = std::integral_constant<bool, has_layout<P>::value || is_vector<P>::value>;
        template <typename X, typename = void> struct has_dims : std::false_type {};
        template <typename X> struct has_dims<X, std::void_t<decltype(std::declval<const X &>().dims())>> : std::true_type {};

        template <typename P>
        static const auto &set_of(const P &p, std::size_t s) { if constexpr (is_multiset<P>::value){return p[s];} else{(void)s; return p;} }

        // the action on the views of the sets
        template <typename E, typename H, typename B>
        void evaluate(E &h, const H &hprim, B &buffer) const
        {
            const auto &cinf = hprim.contraction_info()[h.id()]();
            CALL_AND_RETHROW(core_type::template action<bond>(buffer, &m_plans, cinf, hprim, m_in, h, m_out, {false, true, m_nthreads, &m_selection}));
        }

        // Point the views at the sets of v (which holds extra elements after them).
        template <typename V, typename Views>
        static void rebind(V &v, const block_layout &layout, Views &views, std::size_t extra = 0)
        {
            ASSERT(v.size() == layout.total_size + extra, "An action's vector does not have the size of its bound layout.");
            for (std::size_t s = 0; s < layout.nblocks(); ++s)
            {
                using buffer_type = typename Views::value_type::buffer_type;
                views[s].rebind(buffer_type(buffer_type(v.storage()), layout[s].offset, layout[s].size));
            }
        }

        // x holds every set, in the layout bound; evaluate() applies the action to the views.
        template <typename X, typename Eval>
        void restrict(const multiset_action_selection &selection, const X &x, Eval &&evaluate) const
        {
            selection.validate(m_layout);
            if (selection.all_active()){return;}
            const block_layout node_layout = m_layout;
            m_layout = active_layout(node_layout, selection);
            auto kept = selection.input_active(), read_only = kept;
            for (std::size_t id = 0; id < kept.size(); ++id)
            {
                kept[id] = selection.input_active(id) && selection.output_active(id);
                read_only[id] = selection.input_active(id) && !selection.output_active(id);
                m_has_source = m_has_source || read_only[id];
            }
            if (m_has_source)
            {
                CALL_AND_HANDLE(m_source.resize(m_layout.total_size), "Failed to resize the source of a multiset action.");
                m_source.set_scratch();
                m_selection.bind(node_layout, read_only, selection.output_active());
                rebind(x, node_layout, m_in);
                rebind(m_source, m_layout, m_out);
                CALL_AND_HANDLE(m_source.fill_zeros(), "Failed to zero the source of a multiset action.");
                CALL_AND_RETHROW(evaluate());
            }
            m_selection.bind(node_layout, kept, selection.output_active());
        }

        std::size_t m_nthreads;
        mutable plan_storage<T, backend, bond ? plan_kind::bond : plan_kind::action> m_plans;   // the plans of the action at each node
        mutable std::vector<std::vector<std::size_t>> m_legs;     // the legs of each set (the views point at them)
        mutable std::vector<std::array<std::size_t, 2>> m_shapes;
        mutable block_layout m_layout;
        mutable multiset_action_selection m_selection;
        mutable std::vector<in_view> m_in;
        mutable std::vector<out_view> m_out;
        mutable linalg::vector<T, backend> m_source;
        mutable T m_source_scale = T(1);
        mutable bool m_has_source = false;
        mutable linalg::vector<T, backend> m_source_norms;      // squared norms for scale_source
    };

    // The environment of a sum of product operator on a state: its blocks, the operator, the set selection and the action.
    template <typename ttn_type>
    struct sop_environment_traits;

    template <typename T, typename backend>
    struct sop_environment_traits<ttn<T, backend>>
    {
        using container_type = tree<sop_env_node_data<T, backend>>;
        using environment_type = sop_operator<T, backend>;
        // a single set state has no selection
        template <typename H>
        static constexpr std::nullptr_t active_selection(const environment_type &, const H &) { return nullptr; }
    };

    template <typename T, typename backend>
    struct sop_environment_traits<ms_ttn<T, backend>>
    {
        using container_type = tree<ms_sop_env_node_data<T, backend>>;
        using environment_type = multiset_sop_operator<T, backend>;
        // that of the step the state is in, unless the operator is time dependent
        template <typename H>
        static const multiset_action_selection *active_selection(const environment_type &op, const H &a) { return !op.is_time_dependent() ? a().active_selection() : nullptr; }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_SOP_ENVIRONMENT_CORE_HPP_
