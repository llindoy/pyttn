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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_SOP_ENVIRONMENT_TRAITS_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_SOP_ENVIRONMENT_TRAITS_HPP_

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>
#include <vector>

#include <linalg/backends/dispatch.hpp>

#include "../../ttn/ttn.hpp"
#include "../../operators/sop_operator.hpp"

#include "../../ttn/ms_ttn.hpp"
#include "../../operators/multiset_sop_operator.hpp"

#include "../../core/matrix_element_buffer.hpp"
#include "../../core/single_particle_operator.hpp"
#include "../../core/sop_env_node.hpp"
#include "../../core/multiset_sop_env_node.hpp"
#include "../../core/block_pair_driver.hpp"
#include "../../core/prepare_inputs.hpp"
#include <common/work_dispatcher.hpp>

namespace ttns
{
    template <typename ttn_type>
    class sop_environment_traits;

    template <typename prototype_type>
    inline block_layout make_block_layout(const prototype_type &prototype)
    {
        using size_type = typename block_layout::size_type;
        block_layout layout;
        layout.blocks.resize(prototype.size());

        size_type offset = 0;
        for (size_type id = 0; id < prototype.size(); ++id)
        {
            const auto &set_data = prototype[id];
            const size_type set_size = set_data.size();
            ASSERT(offset <= std::numeric_limits<size_type>::max() - set_size,
                   "A block layout has overflowing contiguous offsets.");

            auto &block = layout.blocks[id];
            block.key = id;
            block.offset = offset;
            block.size = set_size;
            block.shape = {set_data.shape(0), set_data.shape(1)};

            offset += set_size;
        }
        layout.total_size = offset;
        layout.validate();
        return layout;
    }

    template <typename T, typename backend>
    class flat_const_matrix_view_descriptor
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using view_type = linalg::reinterpreted_tensor<const T, 2, backend>;
        using device_value_type = typename linalg::device_type<T, backend>::type;
        using buffer_type = linalg::buffer_view<const device_value_type, backend>;

    private:
        buffer_type m_buffer;
        size_type m_size = 0;
        size_type m_rows = 0;
        size_type m_cols = 0;

    public:
        void bind_layout(const block_desc &block)
        {
            ASSERT(block.shape.size() == 2, "A flat matrix view requires a rank-2 set shape.");
            m_size = block.size;
            m_rows = block.shape[0];
            m_cols = block.shape[1];
            m_buffer.reset();
        }

        void rebind(buffer_type buffer)
        {
            //a set with no block in the layout (for example a frozen set) leaves the view unbound, so any use of it fails
            if (buffer.size() == 0 && m_size != 0){m_buffer.reset(); return;}
            ASSERT(m_size == 0 || buffer.is_bound(), "A non-empty flat matrix input view requires bound storage.");
            ASSERT(buffer.size() >= m_size, "A flat matrix input view requires storage of at least the size of its block.");
            m_buffer = linalg::subview(buffer, 0, m_size);
        }

        view_type as_matrix() const { return view_type(m_buffer, true, m_rows, m_cols); }
        // make the viewed storage valid on side ahead of concurrent reads there (an unbound view of a set without a block has none)
        void prepare_read(linalg::compute_side side) const { if (m_buffer.is_bound()){CALL_AND_RETHROW(m_buffer.prepare_read(side));} }
    };

    template <typename T, typename backend>
    class flat_mutable_matrix_view_descriptor
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using view_type = linalg::reinterpreted_tensor<T, 2, backend>;
        using device_value_type = typename linalg::device_type<T, backend>::type;
        using buffer_type = linalg::buffer_view<device_value_type, backend>;

    private:
        buffer_type m_buffer;
        size_type m_size = 0;
        size_type m_rows = 0;
        size_type m_cols = 0;

    public:
        void bind_layout(const block_desc &block)
        {
            ASSERT(block.shape.size() == 2, "A flat matrix output view requires a rank-2 set shape.");
            m_size = block.size;
            m_rows = block.shape[0];
            m_cols = block.shape[1];
            m_buffer.reset();
        }

        void rebind(buffer_type buffer)
        {
            //a set with no block in the layout (for example a frozen set) leaves the view unbound, so any use of it fails
            if (buffer.size() == 0 && m_size != 0){m_buffer.reset(); return;}
            ASSERT(m_size == 0 || buffer.is_bound(), "A non-empty flat matrix output view requires bound storage.");
            ASSERT(buffer.size() >= m_size, "A flat matrix output view requires storage of at least the size of its block.");
            m_buffer = linalg::subview(buffer, 0, m_size);
        }

        view_type as_matrix() const { return view_type(m_buffer, true, m_rows, m_cols); }
        // make the viewed storage valid on side ahead of concurrent reads there (an unbound view of a set without a block has none)
        void prepare_read(linalg::compute_side side) const { if (m_buffer.is_bound()){CALL_AND_RETHROW(m_buffer.prepare_read(side));} }
    };

    template <typename input_descriptor_type, typename output_descriptor_type>
    inline void initialise_flat_matrix_view_storage(const block_layout &layout, std::vector<input_descriptor_type> &input_views, std::vector<output_descriptor_type> &output_views)
    {
        layout.validate();
        input_views.resize(layout.nblocks());
        output_views.resize(layout.nblocks());
        for (size_t id = 0; id < layout.nblocks(); ++id)
        {
            input_views[id].bind_layout(layout[id]);
            output_views[id].bind_layout(layout[id]);
        }
    }

    // Point the views at the sets of v.  v holds `extra` elements after its sets.
    template <typename vtype, typename descriptor_type>
    inline void rebind_flat_views(vtype &v, const block_layout &layout, std::vector<descriptor_type> &views, size_t extra = 0)
    {
        ASSERT(v.size() == layout.total_size + extra, "Flat multiset action buffer size does not match its bound layout.");
        ASSERT(views.size() == layout.nblocks(), "Flat multiset view storage does not match its bound layout.");
        for (size_t id = 0; id < layout.nblocks(); ++id)
        {
            const auto &block = layout[id];
            using view_buffer_type = typename descriptor_type::buffer_type;
            views[id].rebind(view_buffer_type(view_buffer_type(v.storage()), block.offset, block.size));
        }
    }

    template <typename T, typename backend, typename prototype_type>
    inline void initialise_flat_node_view_storage(const prototype_type &prototype, const block_layout &layout,
                                                  std::vector<ttn_node_data_view<T, backend>> &input_views,
                                                  std::vector<ttn_node_data_mutable_view<T, backend>> &output_views)
    {
        layout.validate();
        ASSERT(prototype.size() == layout.nblocks(), "Flat node view prototype and layout have different set counts.");
        input_views.resize(layout.nblocks());
        output_views.resize(layout.nblocks());

        for (size_t id = 0; id < layout.nblocks(); ++id)
        {
            const auto &block = layout[id];
            const auto &prototype_set = prototype[id];
            ASSERT(block.size == prototype_set.size(), "A flat node view block does not match its prototype node.");
            input_views[id].bind_metadata(prototype_set.dimen(), prototype_set.hrank(), prototype_set.dims());
            output_views[id].bind_metadata(prototype_set.dimen(), prototype_set.hrank(), prototype_set.dims());
        }
    }

    // What the multiset actions share: the layout of the vectors the action is applied to, views of the sets in them and the
    // selection of the sets it reads and writes.
    //
    // Bound to a node, the action is applied to vectors that hold every set.  restrict() limits it to the sets a selection updates:
    // the vectors then hold those sets only, one after the other (active_layout), and nothing of the other sets is written.  A set
    // that is read but not updated does not change during the update, so all such sets contribute one constant vector, the source.
    // It is evaluated once, and the vectors carry one more element after their sets: the coefficient the source is added with,
    // in units of the norm of the sets it comes from (scale_source), which is the weight those sets have in a solve over every set.
    template <typename T, typename backend, typename input_view_type, typename output_view_type>
    class multiset_action_binding
    {
    protected:
        mutable block_layout m_layout;
        mutable multiset_action_selection m_selection;
        mutable std::vector<input_view_type> m_input_views;
        mutable std::vector<output_view_type> m_output_views;
        mutable linalg::vector<T, backend> m_source;
        mutable T m_source_scale = T(1);
        mutable bool m_has_source = false;
        // |x|^2 and |updated|^2 for scale_source on a device, read back together
        mutable linalg::vector<T, backend> m_source_norms;

        void bind_layout(const block_layout &layout) const
        {
            m_layout = layout;
            m_selection.bind_all_active(m_layout);
            m_has_source = false;
        }

        void unbind() const
        {
            m_selection.clear();
            m_input_views.clear();
            m_output_views.clear();
            m_has_source = false;
        }

        // x holds every set, in the layout the action is bound to; evaluate() applies the action to the views.
        template <typename xtype, typename Eval>
        void restrict(const multiset_action_selection &selection, const xtype &x, Eval &&evaluate) const
        {
            selection.validate(m_layout);
            if (selection.all_active()){return;}
            const block_layout node_layout = m_layout;
            m_layout = active_layout(node_layout, selection);
            auto kept = selection.input_active(), read_only = kept;
            for (size_t id = 0; id < kept.size(); ++id)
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
                rebind_flat_views(x, node_layout, m_input_views);
                rebind_flat_views(m_source, m_layout, m_output_views);
                CALL_AND_HANDLE(m_source.fill_zeros(), "Failed to zero the source of a multiset action.");
                CALL_AND_RETHROW(evaluate());
            }
            m_selection.bind(node_layout, kept, selection.output_active());
        }

        template <typename vtype, typename rtype, typename Eval>
        void apply(const vtype &v, rtype &res, Eval &&evaluate) const
        {
            const size_t n = m_layout.total_size;
            rebind_flat_views(v, m_layout, m_input_views, m_has_source);
            rebind_flat_views(res, m_layout, m_output_views, m_has_source);
            // every item accumulates into its output row; rows without an active block stay zero
            CALL_AND_HANDLE(res.fill_zeros(), "Failed to zero the result of a multiset action.");
            CALL_AND_RETHROW(evaluate());
            if (m_has_source)
            {
                using dv = typename linalg::device_type<T, backend>::type;
                CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.gemv(backend::op_n, n, 1, dv(m_source_scale), m_source.read(), n, v.read() + n, 1, dv(1), res.read_write(), 1); }), "Failed to add the source of a multiset action.");
            }
        }

    public:
        // whether the vectors the action is applied to end in the coefficient of a source
        bool has_source() const { return m_has_source; }

        // Set that coefficient in y, which holds the updated sets of x: the norm of the other sets of x.
        template <typename xtype, typename ytype>
        void scale_source(const xtype &x, ytype &y) const
        {
            using real_type = typename linalg::get_real_type<T>::type;
            const size_t n = m_layout.total_size;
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
                const size_t nx = x.size();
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
    };

    // The block pairs of cinf whose output set the selection updates and whose input set it reads.
    template <typename cinf_type>
    inline void build_action_pairs(const cinf_type &cinf, size_t nrows, const multiset_action_selection &selection, std::vector<std::array<size_t, 2>> &pairs)
    {
        const bool all_active = selection.all_active();
        build_block_pairs(cinf, nrows, [&](size_t row, size_t col){return all_active || (selection.output_active(row) && selection.input_active(col));}, pairs);
    }

    // The worker count an action splits its terms and, for a multiset state, its sets over.
    template <typename size_type>
    class action_thread_counts
    {
    public:
        action_thread_counts() = default;
        action_thread_counts(size_type nthreads) : m_nthreads(nthreads) {}

    protected:
        size_type m_nthreads = 1;
    };

    template <typename T, typename backend>
    class sop_environment_traits<ttn<T, backend>>
    {
    public:
        using container_type = tree<sop_env_node_data<T, backend>>;
        using environment_type = sop_operator<T, backend>;

        using hnode = typename ttn<T, backend>::node_type;
        using hdata = typename hnode::value_type;
        using bond_matrix_type = typename hnode::bond_matrix_type;

        using node_type = typename container_type::node_type;
        using size_type = typename linalg::traits<backend>::size_type;

        // the set selection an environment update is restricted to: a single set state has none
        static PYTTN_FORCE_INLINE constexpr std::nullptr_t active_selection(const environment_type &, const hnode &) { return nullptr; }

        // the one block of a single set node
        static const std::vector<std::array<size_t, 2>> &one_pair(){static const std::vector<std::array<size_t, 2>> one{{{0, 0}}}; return one;}

    public:
        class bond_action : public action_thread_counts<size_type>
        {
        public:
            using action_thread_counts<size_type>::action_thread_counts;
            void set_pointer(bond_matrix_type *) const {}
            void unset_pointer() const {}

        public:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void operator()(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating bond action.");
#endif
                try
                {
                    // every term as one statement, added to zeros
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    CALL_AND_HANDLE(res.fill_zeros(), "Failed to clear the result of the bond action.");
                    CALL_AND_RETHROW(prepare_inputs<backend>(this->m_nthreads, v, h()));
                    buffer.action_ctx.set_nthreads(this->m_nthreads);
                    CALL_AND_RETHROW((apply_action(buffer, h, plan_kind::bond, action_terms<false, term_kind::bond, false>(v, h, cinf, hprim, res, one_pair()))));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the action of the full Hamiltonian at a node.");
                }
            }
        }; // class bond_action

        class site_action_leaf : public action_thread_counts<size_type>
        {
        public:
            using action_thread_counts<size_type>::action_thread_counts;
            void set_pointer(hdata *) const {}
            void unset_pointer() const {}

        public:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void operator()(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating leaf site action.");
#endif
                try
                {
                    // every term as one statement, added to zeros
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    CALL_AND_HANDLE(res.fill_zeros(), "Failed to clear the result of the leaf action.");
                    CALL_AND_RETHROW(prepare_inputs<backend>(this->m_nthreads, v, h(), hprim.mode_operators()));
                    buffer.action_ctx.set_nthreads(this->m_nthreads);
                    CALL_AND_RETHROW((apply_action(buffer, h, plan_kind::action, action_terms<false, term_kind::action, true>(v, h, cinf, hprim, res, one_pair()))));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the leaf coefficient evolution operator at a node.");
                }
            }
        }; // class site_action_leaf

        class site_action_branch : public action_thread_counts<size_type>
        {
        protected:
            mutable hdata *node_inf = nullptr;

        public:
            using action_thread_counts<size_type>::action_thread_counts;
            void set_pointer(hdata *npointer) const { node_inf = npointer; }
            void unset_pointer() const { node_inf = nullptr; }

        public:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void operator()(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating branch site action.");
#endif
                try
                {
                    ASSERT(node_inf != nullptr, "Cannot apply site action branch without first binding a node_type object to this.");
                    (*node_inf).as_matrix() = v;
                    CALL_AND_RETHROW(this->operator()(*node_inf, h, hprim, buffer, res));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the branch coefficient evolution operator at a node.");
                }
            }

            template <typename buffer_type, typename rtype>
            inline void operator()(const hdata &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating branch site action.");
#endif
                try
                {
                    // the dense section and every other term as one program, added to zeros
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    CALL_AND_HANDLE(res.fill_zeros(), "Failed to clear the result of the branch action.");
                    CALL_AND_RETHROW(prepare_inputs<backend>(this->m_nthreads, v));
                    CALL_AND_RETHROW(prepare_environment<backend>(this->m_nthreads, h));
                    buffer.action_ctx.set_nthreads(this->m_nthreads);
                    CALL_AND_RETHROW((apply_action(buffer, h, plan_kind::action, action_terms<false, term_kind::action, false>(v, h, cinf, hprim, res, one_pair()),
                                                   dense_action_terms<false>(v, h, cinf, res, one_pair()))));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the branch coefficient evolution operator at a node.");
                }
            }
        }; // class site_action_branch
    };

    template <typename T, typename backend>
    class sop_environment_traits<ms_ttn<T, backend>>
    {
    public:
        using environment_type = multiset_sop_operator<T, backend>;
        using container_type = tree<ms_sop_env_node_data<T, backend>>;

        using hnode = typename ttn<T, backend>::node_type;
        using hdata = typename hnode::value_type;

        using ms_hnode = typename ms_ttn<T, backend>::node_type;
        using ms_hdata = typename ms_hnode::value_type;

        using bond_matrix_type = typename ms_hnode::bond_matrix_type;

        using node_type = typename container_type::node_type;
        using size_type = typename linalg::traits<backend>::size_type;

        using ttn_type = ms_ttn<T, backend>;

        // the set selection an environment update is restricted to: that of the step the state is in, unless the operator is
        // time dependent
        static PYTTN_FORCE_INLINE const multiset_action_selection *active_selection(const environment_type &op, const ms_hnode &a)
        {
            return !op.is_time_dependent() ? a().active_selection() : nullptr;
        }

    public:
        // The other sets of a restricted bond action are not read: a set that is not updated has no bond matrix during a sweep.
        class bond_action : public multiset_action_binding<T, backend, flat_const_matrix_view_descriptor<T, backend>, flat_mutable_matrix_view_descriptor<T, backend>>, public action_thread_counts<size_type>
        {
        protected:
            mutable bond_matrix_type *node_inf = nullptr;

        public:
            using action_thread_counts<size_type>::action_thread_counts;
            void set_pointer(bond_matrix_type *npointer) const
            {
                node_inf = npointer;
                ASSERT(node_inf != nullptr, "Cannot bind a null multiset bond prototype.");
                this->bind_layout(make_block_layout(*node_inf));
                initialise_flat_matrix_view_storage(this->m_layout, this->m_input_views, this->m_output_views);
            }
            void unset_pointer() const
            {
                node_inf = nullptr;
                this->unbind();
            }

            void bind_selection(const multiset_action_selection &selection) const
            {
                ASSERT(node_inf != nullptr, "Cannot bind a multiset bond selection before set_pointer().");
                multiset_action_selection updated;
                updated.bind(this->m_layout, selection.output_active(), selection.output_active());
                this->restrict(updated, this->m_source, [](){});
            }

        public:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void operator()(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating bond action.");
#endif
                ASSERT(node_inf != nullptr, "Cannot apply branch action without first binding a node_type object to this.");
                this->apply(v, res, [&](){CALL_AND_RETHROW(this->evaluate_views(this->m_input_views, h, hprim, buffer, this->m_output_views));});
            }

        protected:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void evaluate_views(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, std::vector<rtype> &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating multiset bond action.");
#endif
                const auto &cinf = hprim.contraction_info()[h.id()]();
                const size_t nworkers = ttns::total_worker_count(buffer.buf, this->m_nthreads);
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, v, h()));
                build_action_pairs(cinf, v.size(), this->m_selection, buffer.flat.pairs);
                buffer.action_ctx.set_nthreads(nworkers);
                CALL_AND_RETHROW((apply_action(buffer, h, plan_kind::bond, action_terms<true, term_kind::bond, false>(v, h, cinf, hprim, res, buffer.flat.pairs))));
            }
        }; // class bond_action

        class site_action_leaf : public multiset_action_binding<T, backend, flat_const_matrix_view_descriptor<T, backend>, flat_mutable_matrix_view_descriptor<T, backend>>, public action_thread_counts<size_type>
        {
        protected:
            mutable ms_hdata *node_inf = nullptr;

        public:
            using action_thread_counts<size_type>::action_thread_counts;
            void set_pointer(ms_hdata *npointer) const
            {
                node_inf = npointer;
                ASSERT(node_inf != nullptr, "Cannot bind a null multiset leaf prototype.");
                this->bind_layout(node_inf->layout());
                initialise_flat_matrix_view_storage(this->m_layout, this->m_input_views, this->m_output_views);
            }
            void unset_pointer() const
            {
                node_inf = nullptr;
                this->unbind();
            }

            // Restrict the action to the sets the selection updates.  x is the vector of every set of the node.
            template <typename xtype, typename buffer_type>
            void bind_selection(const multiset_action_selection &selection, const xtype &x, const node_type &h, const environment_type &hprim, buffer_type &buffer) const
            {
                ASSERT(node_inf != nullptr, "Cannot bind a multiset leaf selection before set_pointer().");
                this->restrict(selection, x, [&](){CALL_AND_RETHROW(this->evaluate_views(this->m_input_views, h, hprim, buffer, this->m_output_views));});
            }

        public:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void operator()(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating leaf site action.");
#endif
                ASSERT(node_inf != nullptr, "Cannot apply site action leaf without first binding a node_type object to this.");
                ASSERT(std::as_const(*node_inf).layout().generation == this->m_layout.generation, "The sets of a multiset node changed shape or moved while a site action was bound to it.");
                this->apply(v, res, [&](){CALL_AND_RETHROW(this->evaluate_views(this->m_input_views, h, hprim, buffer, this->m_output_views));});
            }

        protected:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void evaluate_views(const vtype &v, const node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating multiset leaf site action.");
#endif
                const auto &cinf = hprim.contraction_info()[h.id()]();
                const size_t nworkers = ttns::total_worker_count(buffer.buf, this->m_nthreads);
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, v, h(), hprim.mode_operators()));
                build_action_pairs(cinf, v.size(), this->m_selection, buffer.flat.pairs);
                buffer.action_ctx.set_nthreads(nworkers);
                CALL_AND_RETHROW((apply_action(buffer, h, plan_kind::action, action_terms<true, term_kind::action, true>(v, h, cinf, hprim, res, buffer.flat.pairs))));
            }
        }; // class site_action_leaf

        class site_action_branch : public multiset_action_binding<T, backend, ttn_node_data_view<T, backend>, ttn_node_data_mutable_view<T, backend>>, public action_thread_counts<size_type>
        {
        protected:
            mutable ms_hdata *node_inf = nullptr;

        public:
            using action_thread_counts<size_type>::action_thread_counts;
            void set_pointer(ms_hdata *npointer) const
            {
                node_inf = npointer;
                ASSERT(node_inf != nullptr, "Cannot bind a null multiset branch prototype.");
                this->bind_layout(node_inf->layout());
                initialise_flat_node_view_storage<T, backend>(*node_inf, this->m_layout, this->m_input_views, this->m_output_views);
            }
            void unset_pointer() const
            {
                node_inf = nullptr;
                this->unbind();
            }

            // Restrict the action to the sets the selection updates.  x is the vector of every set of the node.
            template <typename xtype, typename buffer_type>
            void bind_selection(const multiset_action_selection &selection, const xtype &x, node_type &h, const environment_type &hprim, buffer_type &buffer) const
            {
                ASSERT(node_inf != nullptr, "Cannot bind a multiset branch selection before set_pointer().");
                this->restrict(selection, x, [&](){CALL_AND_RETHROW(this->evaluate_views(this->m_input_views, h, hprim, buffer, this->m_output_views));});
            }

        public:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void operator()(const vtype &v, node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating branch site action.");
#endif
                ASSERT(node_inf != nullptr, "Cannot apply site action branch action without first binding a node_type object to this.");
                ASSERT(std::as_const(*node_inf).layout().generation == this->m_layout.generation, "The sets of a multiset node changed shape or moved while a site action was bound to it.");
                this->apply(v, res, [&](){CALL_AND_RETHROW(this->evaluate_views(this->m_input_views, h, hprim, buffer, this->m_output_views));});
            }

        protected:
            template <typename vtype, typename buffer_type, typename rtype>
            inline void evaluate_views(const vtype &v, node_type &h, const environment_type &hprim, buffer_type &buffer, rtype &res) const
            {
#ifdef TRACE_LOG
                logging::trace("evaluating multiset branch site action.");
#endif
                const auto &cinf = hprim.contraction_info()[h.id()]();
                const size_t nworkers = ttns::total_worker_count(buffer.buf, this->m_nthreads);
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, v));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h));
                // the dense sections and every other term of every pair as one program
                build_action_pairs(cinf, v.size(), this->m_selection, buffer.flat.pairs);
                buffer.action_ctx.set_nthreads(nworkers);
                CALL_AND_RETHROW((apply_action(buffer, h, plan_kind::action, action_terms<true, term_kind::action, false>(v, h, cinf, hprim, res, buffer.flat.pairs),
                                               dense_action_terms<true>(v, h, cinf, res, buffer.flat.pairs))));
            }
        }; // class site_action_branch
    };

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_SOP_ENVIRONMENT_TRAITS_HPP_
