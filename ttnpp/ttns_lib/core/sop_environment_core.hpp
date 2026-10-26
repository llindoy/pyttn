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
#include "sop_terms.hpp"

namespace ttns
{
    // The environment updates and actions of a sum of product operator: every term of every set pair (a single set node has the one
    // pair (0, 0)) as one program of operator expression terms (see sop_terms).  The nodes are node data or tree nodes, of single set
    // or multiset states.
    template <typename T, typename backend>
    struct sop_environment_core
    {
        using buffer_type = matrix_element_buffer<T, backend>;
        using terms_type = sop_terms<T, backend>;

        // The single particle matrices of A (bra B, which may be A) into its environment node hspf, from its operator node cinf of the
        // operator h (or the site operators h of a leaf): their sizes, then the terms of the pairs of the update (see update_pairs).
        template <typename H, typename C, typename BN, typename N, typename E>
        static void spf(const H &h, const C &cinf, const BN &B, const N &A, E &hspf, const buffer_type &buffer, const update_options &opt = {})
        {
            constexpr bool ms = !std::is_same<C, sttn_node_data<T, backend>>::value;
            constexpr bool ms_env = std::is_same<std::decay_t<decltype(hspf())>, ms_sop_env_node_data<T, backend>>::value;
            using acc = env_access<ms>;
            const auto &pairs = update_pairs(cinf, opt, buffer.flat.pairs);
            const std::size_t nworkers = total_worker_count(buffer.buf, opt.nthreads);
            dispatch_work_items<backend>(pairs.size(), nworkers, std::size_t(0), [&](std::size_t p, std::size_t)
            {
                const std::size_t row = pairs[p][0], ci = pairs[p][1];
                CALL_AND_HANDLE(env_access<ms_env>::block(hspf, row, ci).resize_matrices(acc::set(B, row).size(1), acc::set(A, acc::col(cinf, row, ci)).size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");
            });
            terms_type &s = buffer.terms;
            s.begin(terms_type::statement::spf, std::size_t(-1), {!same(A, B) || opt.compute_identity, !opt.update_all});
            CALL_AND_RETHROW(s.gather(cinf, nullptr, hspf, B, A, pairs, hspf.is_leaf(), terms_type::ops_of(h)));
            CALL_AND_HANDLE(s.evaluate(buffer.action_ctx, buffer.plan_of(hspf, plan_kind::spf, s.variant()), nworkers), "Failed to evaluate the single particle operator update.");
        }

        // The mean field matrices of the child of A (bra B) whose environment node is h, from the operator nodes of the child (hinf) and
        // of A (hinf_p), over the pairs of the update.
        template <typename C, typename BN, typename N, typename E>
        static void mf(const C &hinf, const C &hinf_p, const BN &B, const N &A, E &h, const buffer_type &buffer, const update_options &opt = {})
        {
            if (h.is_root()){return;}
            terms_type &s = buffer.terms;
            s.begin(terms_type::statement::mf, h.child_id(), {!same(A, B)});
            CALL_AND_RETHROW(s.gather(hinf, &hinf_p, h.parent(), B, A, update_pairs(hinf, opt, buffer.flat.pairs), false, terms_type::no_ops()));
            CALL_AND_HANDLE(s.evaluate(buffer.action_ctx, buffer.plan_of(h, plan_kind::mf, s.variant()), total_worker_count(buffer.buf, opt.nthreads)), "Failed to evaluate a mean field operator update.");
        }

        // res[row] += the action (kind: on the site, or on the bond above h) of the operator hprim, whose node is cinf, on v (a set, or
        // the vector of the sets of a multiset node) at environment node h, over the pairs whose output set the selection updates and
        // whose input set it reads.  With a bra b (the trial node of an ALS fit) every pair is an overlap, the outputs of b's shape.
        template <typename C, typename H, typename V, typename E, typename R>
        static void action(const buffer_type &buffer, plan_kind kind, const C &cinf, const H &hprim, const V &v, E &h, R &res, const update_options &opt = {}, const V *b = nullptr)
        {
            constexpr bool ms = !std::is_same<C, sttn_node_data<T, backend>>::value;
            auto &pairs = buffer.flat.pairs;
            const multiset_action_selection *sel = opt.selection;
            if constexpr (ms){build_block_pairs(cinf, res.size(), [sel](std::size_t row, std::size_t col){return sel == nullptr || sel->all_active() || (sel->output_active(row) && sel->input_active(col));}, pairs);}
            else{pairs.assign(1, {{0, 0}});}
            terms_type &s = buffer.terms;
            s.begin(kind == plan_kind::bond ? terms_type::statement::bond : terms_type::statement::action, std::size_t(-1), {b != nullptr});
            CALL_AND_RETHROW(s.template gather<true>(cinf, nullptr, h, b != nullptr ? *b : v, v, pairs, kind != plan_kind::bond && h.is_leaf(), terms_type::ops_of(hprim)));
            // the output of each row the pairs write (a row outside the selection is left alone)
            for (std::size_t row = 0, q = 0; row < (ms ? res.size() : 1); ++row)
            {
                while (q < pairs.size() && pairs[q][0] < row){++q;}
                if (q == pairs.size() || pairs[q][0] != row){s.result_none(); continue;}
                auto &&m = as_matrix_of(env_access<ms>::out(res, row));
                s.result(m, m.shape(0), m.shape(1));
            }
            CALL_AND_HANDLE(s.evaluate(buffer.action_ctx, buffer.plan_of(h, kind, s.variant()), total_worker_count(buffer.buf, opt.nthreads)), "Failed to apply the terms of an action.");
        }

    private:
        template <typename A, typename B>
        static bool same(const A &a, const B &b) { return static_cast<const void *>(&a) == static_cast<const void *>(&b); }
    };

    // The action of a sum of product operator at a node (kind action) or on the bond above it (kind bond), on a vector of the sets of the
    // node (or of the bond matrices; a single set state has one), whose legs set_pointer binds from the node data (bond matrices) the
    // vectors stand for.
    //
    // A multiset action may be restricted to the sets a selection updates (bind_selection): the vectors then hold those sets only, one
    // after the other (active_layout), and nothing of the other sets is written.  A set that is read but not updated does not change
    // during the update, so all such sets contribute one constant vector, the source.  It is evaluated once, and the vectors carry one
    // more element after their sets: the coefficient the source is added with, in units of the norm of the sets it comes from
    // (scale_source), which is the weight those sets have in a solve over every set.
    template <typename T, typename backend>
    class sop_action
    {
    public:
        using core_type = sop_environment_core<T, backend>;
        using in_view = ttn_node_data_view<T, backend>;
        using out_view = ttn_node_data_mutable_view<T, backend>;

        explicit sop_action(plan_kind kind = plan_kind::action, std::size_t nthreads = 1) : m_kind(kind), m_nthreads(nthreads) {}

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
        // Restrict a bond action to the sets the selection updates: the other sets are not read, as a set that is not updated has no
        // bond matrix during a sweep.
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
                // both squared norms in one read back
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
            // the difference loses the other sets to rounding when they are small; the floor keeps the coefficient above their norm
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
            CALL_AND_RETHROW(core_type::action(buffer, m_kind, cinf, hprim, m_in, h, m_out, {false, true, m_nthreads, &m_selection}));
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

        plan_kind m_kind;
        std::size_t m_nthreads;
        mutable std::vector<std::vector<std::size_t>> m_legs;     // the legs of each set (the views point at them)
        mutable std::vector<std::array<std::size_t, 2>> m_shapes;
        mutable block_layout m_layout;
        mutable multiset_action_selection m_selection;
        mutable std::vector<in_view> m_in;
        mutable std::vector<out_view> m_out;
        mutable linalg::vector<T, backend> m_source;
        mutable T m_source_scale = T(1);
        mutable bool m_has_source = false;
        mutable linalg::vector<T, backend> m_source_norms;      // |x|^2 and |updated|^2 for scale_source on a device, read back together
    };

    // The environment of a sum of product operator on a state: the tree of its blocks, the operator, the set selection an environment
    // update is restricted to, and the action.
    template <typename ttn_type>
    struct sop_environment_traits;

    template <typename T, typename backend>
    struct sop_environment_traits<ttn<T, backend>>
    {
        using container_type = tree<sop_env_node_data<T, backend>>;
        using environment_type = sop_operator<T, backend>;
        using action_type = sop_action<T, backend>;
        // a single set state has no selection
        template <typename H>
        static constexpr std::nullptr_t active_selection(const environment_type &, const H &) { return nullptr; }
    };

    template <typename T, typename backend>
    struct sop_environment_traits<ms_ttn<T, backend>>
    {
        using container_type = tree<ms_sop_env_node_data<T, backend>>;
        using environment_type = multiset_sop_operator<T, backend>;
        using action_type = sop_action<T, backend>;
        // that of the step the state is in, unless the operator is time dependent
        template <typename H>
        static const multiset_action_selection *active_selection(const environment_type &op, const H &a) { return !op.is_time_dependent() ? a().active_selection() : nullptr; }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_SOP_ENVIRONMENT_CORE_HPP_
