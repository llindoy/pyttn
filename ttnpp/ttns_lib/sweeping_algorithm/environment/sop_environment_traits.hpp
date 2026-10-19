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
#include "../../core/dense_core_engine.hpp"
#include "../../core/single_particle_operator.hpp"
#include "../../core/sop_env_node.hpp"
#include "../../core/multiset_sop_env_node.hpp"
#include "../../core/block_pair_driver.hpp"
#include "../../core/prepare_inputs.hpp"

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

    class bond_action_helper
    {
    protected:
        template <typename T, typename vtype, typename soptype, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item_id(const vtype &v, const soptype &h, const cinftype &cinf, const T &Eshift, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            const bool add_Eshift = Eshift != T(0.0);
            const size_t nadd = add_Eshift ? 1 : 0;

            auto &t1 = buffer.temp[ti];

            if (add_Eshift && indx == 0)
            {
                CALL_AND_HANDLE(axpy_accumulate(Eshift, v, rb), "Failed to apply the Eshift contribution.");
            }
            else
            {
                size_t ind = indx - nadd;
                // a column removed in full by ttn_to_sop's tolerance leaves a sparse term with no single
                // particle factors at all; it contributes nothing, and indexing it reads out of bounds
                if (ind >= cinf.dense_width() && !cinf.is_identity_spf_at(ind) && cinf[ind].nspf_terms() == 0)
                {
                    return;
                }
                if (cinf.is_identity_spf_at(ind))
                {
                    if (cinf.is_identity_mf_at(ind))
                    {
                        CALL_AND_HANDLE(axpy_accumulate(cinf.coeff_at(ind), v, rb), "Failed to apply identity contribution.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(rb += cinf.coeff_at(ind) * v * trans(h.mf(ind)), "Failed to apply the mean field contribution matrix.");
                    }
                }
                else
                {

                    if (cinf.is_identity_mf_at(ind))
                    {
                        CALL_AND_HANDLE(rb += cinf.coeff_at(ind) * h.spf(ind) * v, "Failed to apply the single particle contribution.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(t1 = h.spf(ind) * v, "Failed to apply the single particle contribution.");
                        CALL_AND_HANDLE(rb += cinf.coeff_at(ind) * t1 * trans(h.mf(ind)), "Failed to apply the mean field contribution.");
                    }
                }
            }
        }

        template <typename T, typename vtype, typename soptype, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item_olap(const vtype &v, const soptype &h, const cinftype &cinf, const T &Eshift, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            const bool add_Eshift = Eshift != T(0.0);
            const size_t nadd = add_Eshift ? 1 : 0;

            auto &t1 = buffer.temp[ti];

            if (add_Eshift && indx == 0)
            {
                CALL_AND_HANDLE(t1 = h.spf_id() * v, "Failed to apply the single particle contribution.");
                CALL_AND_HANDLE(rb += Eshift * t1 * trans(h.mf_id()), "Failed to apply the mean field contribution.");
            }
            else
            {
                size_t ind = indx - nadd;
                // a column removed in full by ttn_to_sop's tolerance leaves a sparse term with no single
                // particle factors at all; it contributes nothing, and indexing it reads out of bounds
                if (ind >= cinf.dense_width() && !cinf.is_identity_spf_at(ind) && cinf[ind].nspf_terms() == 0)
                {
                    return;
                }
                if (cinf.is_identity_spf_at(ind))
                {
                    CALL_AND_HANDLE(t1 = h.spf_id() * v, "Failed to apply the single particle contribution.");
                }
                else
                {
                    CALL_AND_HANDLE(t1 = h.spf(ind) * v, "Failed to apply the single particle contribution.");
                }
                if (cinf.is_identity_mf_at(ind))
                {
                    CALL_AND_HANDLE(rb += cinf.coeff_at(ind) * t1 * trans(h.mf_id()), "Failed to apply the mean field contribution.");
                }
                else
                {
                    CALL_AND_HANDLE(rb += cinf.coeff_at(ind) * t1 * trans(h.mf(ind)), "Failed to apply the mean field contribution.");
                }
            }
        }

    public:
        template <typename vtype, typename soptype, typename cinftype, typename rtype>
        static inline std::array<size_t, 2> result_shape(const vtype &v, const soptype &h, const cinftype &cinf, const rtype &res)
        {
            size_t mf_rows = h.has_identity() ? h.mf_id().shape(0) : 0;
            size_t sp_rows = h.has_identity() ? h.spf_id().shape(0) : 0;
            if (cinf.nterms() > 0)
            {
                mf_rows = std::max(mf_rows, h.mf(0).shape(0));
                sp_rows = std::max(sp_rows, h.spf(0).shape(0));
            }
            return std::array<size_t, 2>{{(sp_rows > 0 ? sp_rows : std::max(v.shape(0), res.shape(0))),
                                          (mf_rows > 0 ? mf_rows : std::max(v.shape(1), res.shape(1)))}};
        }

        template <typename T, typename cinftype>
        static inline size_t item_count(const cinftype &cinf, const T &Eshift)
        {
            return cinf.nterms() + (Eshift != T(0.0) ? 1 : 0);
        }

        template <typename buffer_type>
        static inline void reset_scratch(buffer_type &buffer, size_t slot, size_t s1, size_t s2)
        {
            buffer.reset_temp_buffers(slot, 1, s1, s2);
        }

        template <typename buffer_type>
        static inline void reset_slot(buffer_type &buffer, size_t slot, size_t s1, size_t s2)
        {
            buffer.reset_result_buffer(slot, 1, s1, s2);
            reset_scratch(buffer, slot, s1, s2);
        }

        template <typename T, typename vtype, typename soptype, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item(const vtype &v, const soptype &h, const cinftype &cinf, const T &Eshift, bool use_identity, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            if (use_identity)
            {
                CALL_AND_RETHROW(apply_item_id(v, h, cinf, Eshift, buffer, indx, ti, rb));
            }
            else
            {
                CALL_AND_RETHROW(apply_item_olap(v, h, cinf, Eshift, buffer, indx, ti, rb));
            }
        }

        template <typename T, typename vtype, typename soptype, typename cinftype, typename buffer_type, typename rtype>
        static inline void evaluate(const vtype &v, const soptype &h, const cinftype &cinf, const T &Eshift, buffer_type &buffer, rtype &res, bool use_identity = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating action on bond tensor.");
#endif
            const auto shape = result_shape(v, h, cinf, res);
            for (size_t i = 0; i < opsum_nthreads; ++i)
            {
                CALL_AND_RETHROW(reset_slot(buffer, i + tid * opsum_nthreads, shape[0], shape[1]));
            }

            CALL_AND_RETHROW(prepare_inputs<typename vtype::backend_type>(opsum_nthreads, v, h));
            dispatch_work_items<typename vtype::backend_type>(item_count(cinf, Eshift), opsum_nthreads, tid, [&](size_t indx, size_t ti)
                                                              { apply_item(v, h, cinf, Eshift, use_identity, buffer, indx, ti, buffer.res[ti]); });

            // Sum over the result buffers.  The caller no longer pre-zeros
            // res (see bond_action::operator()): the first partial sum is
            // assigned rather than accumulated, which is equivalent to
            // zeroing res first and dropping one fill_zeros launch.
            ASSERT(opsum_nthreads > 0, "evaluate requires at least one result buffer slot.");
            res = buffer.res[tid * opsum_nthreads];
            for (size_t i = 1; i < opsum_nthreads; ++i)
            {
                res += buffer.res[i + tid * opsum_nthreads];
            }
        }
    };

    class site_action_leaf_helper
    {
    protected:
        template <typename T, typename vtype, typename soptype, typename env_type, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item_id(const vtype &v, const soptype &h, const cinftype &cinf, const env_type &hprim, const T &Eshift, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            try
            {
                const bool add_Eshift = Eshift != T(0.0);
                const size_t nadd = add_Eshift ? 1 : 0;

                {
                    auto &t1 = buffer.temp[ti];
                    auto &t2 = buffer.temp2[ti];

                    if (add_Eshift && indx == 0)
                    {
                        CALL_AND_HANDLE(axpy_accumulate(Eshift, v, rb), "Failed to apply the Eshift contribution.");
                    }
                    else
                    {
                        size_t ind = indx - nadd;
                        // a column removed in full by ttn_to_sop's tolerance leaves a sparse term with no single
                        // particle factors at all; it contributes nothing, and indexing it reads out of bounds
                        if (ind >= cinf.dense_width() && !cinf.is_identity_spf_at(ind) && cinf[ind].nspf_terms() == 0)
                        {
                            return;
                        }
                        if (cinf.is_identity_spf_at(ind))
                        {
                            T coeff(0);

                            for (size_t i = 0; i < cinf[ind].spf_coeff().size(); ++i)
                            {
                                coeff += cinf[ind].spf_coeff(i);
                            }
                            coeff *= cinf.coeff_at(ind);
                            if (cinf.is_identity_mf_at(ind))
                            {
                                CALL_AND_HANDLE(axpy_accumulate(coeff, v, rb), "Failed to apply identity contribution.");
                            }
                            else
                            {
                                CALL_AND_HANDLE(rb += coeff * v * trans(h.mf(ind)), "Failed to apply the mean field contribution matrix.");
                            }
                        }
                        else
                        {
                            if (cinf.is_identity_mf_at(ind))
                            {
                                for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                    auto &indices = cinf[ind].spf_indexing()[i][0];
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t2, buffer.op_scratch[ti]), "Failed to apply leaf operator.");
                                    CALL_AND_HANDLE(axpy_accumulate(coeff, t2, rb), "Failed to accumulate a leaf operator term.");
                                }
                            }
                            else
                            {
                                // Each spf term is folded directly into rb via a fused
                                // gemm (alpha = coeff, beta = 1) rather than accumulated
                                // into a temporary that is then multiplied by trans(mf)
                                // once: the site actions here are launch-bound tiny
                                // matrices, so N direct gemms cost one fewer launch than
                                // N-1 elementwise FMAs plus a single closing gemm.
                                for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                    auto &indices = cinf[ind].spf_indexing()[i][0];
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t1, buffer.op_scratch[ti]), "Failed to apply leaf operator.");
                                    CALL_AND_HANDLE(rb += coeff * t1 * trans(h.mf(ind)), "Failed to apply the mean field contribution.");
                                }
                            }
                        }
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply the leaf coefficient evolution operator at a node.");
            }
        }

        template <typename T, typename vtype, typename soptype, typename env_type, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item_olap(const vtype &v, const soptype &h, const cinftype &cinf, const env_type &hprim, const T &Eshift, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            try
            {
                const bool add_Eshift = Eshift != T(0.0);
                const size_t nadd = add_Eshift ? 1 : 0;

                {
                    auto &t1 = buffer.temp[ti];

                    if (add_Eshift && indx == 0)
                    {
                        CALL_AND_HANDLE(rb += Eshift * v * trans(h.mf_id()), "Failed to apply the mean field contribution.");
                    }
                    else
                    {
                        size_t ind = indx - nadd;
                        // a column removed in full by ttn_to_sop's tolerance leaves a sparse term with no single
                        // particle factors at all; it contributes nothing, and indexing it reads out of bounds
                        if (ind >= cinf.dense_width() && !cinf.is_identity_spf_at(ind) && cinf[ind].nspf_terms() == 0)
                        {
                            return;
                        }
                        if (cinf.is_identity_spf_at(ind))
                        {
                            T coeff(0);

                            for (size_t i = 0; i < cinf[ind].spf_coeff().size(); ++i)
                            {
                                coeff += cinf[ind].spf_coeff(i);
                            }
                            coeff *= cinf.coeff_at(ind);
                            if (cinf.is_identity_mf_at(ind))
                            {
                                CALL_AND_HANDLE(rb += coeff * v * trans(h.mf_id()), "Failed to apply identity contribution.");
                            }
                            else
                            {
                                CALL_AND_HANDLE(rb += coeff * v * trans(h.mf(ind)), "Failed to apply the mean field contribution matrix.");
                            }
                        }
                        else
                        {
                            // As in apply_item_id: fold each spf term directly into rb
                            // via a fused gemm (alpha = coeff, beta = 1) instead of
                            // accumulating a temporary before a single closing gemm.
                            if (cinf.is_identity_mf_at(ind))
                            {
                                for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                    auto &indices = cinf[ind].spf_indexing()[i][0];
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t1, buffer.op_scratch[ti]), "Failed to apply leaf operator.");
                                    CALL_AND_HANDLE(rb += coeff * t1 * trans(h.mf_id()), "Failed to apply the mean field contribution.");
                                }
                            }
                            else
                            {
                                for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                    auto &indices = cinf[ind].spf_indexing()[i][0];
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t1, buffer.op_scratch[ti]), "Failed to apply leaf operator.");
                                    CALL_AND_HANDLE(rb += coeff * t1 * trans(h.mf(ind)), "Failed to apply the mean field contribution.");
                                }
                            }
                        }
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply the leaf coefficient evolution operator at a node.");
            }
        }

    public:
        template <typename vtype, typename soptype, typename cinftype, typename rtype>
        static inline std::array<size_t, 2> result_shape(const vtype &v, const soptype &h, const cinftype &cinf, const rtype &res)
        {
            size_t mf_rows = h.has_identity() ? h.mf_id().shape(0) : 0;
            if (cinf.nterms() > 0)
            {
                mf_rows = std::max(mf_rows, h.mf(0).shape(0));
            }
            return std::array<size_t, 2>{{std::max(v.shape(0), res.shape(0)),
                                          (mf_rows > 0 ? mf_rows : std::max(v.shape(1), res.shape(1)))}};
        }

        template <typename T, typename cinftype>
        static inline size_t item_count(const cinftype &cinf, const T &Eshift)
        {
            return cinf.nterms() + (Eshift != T(0.0) ? 1 : 0);
        }

        template <typename buffer_type>
        static inline void reset_scratch(buffer_type &buffer, size_t slot, size_t s1, size_t s2)
        {
            buffer.reset_temp_buffers(slot, 1, s1, s2);
        }

        template <typename buffer_type>
        static inline void reset_slot(buffer_type &buffer, size_t slot, size_t s1, size_t s2, size_t s2t = 0)
        {
            buffer.reset_result_buffer(slot, 1, s1, s2);
            reset_scratch(buffer, slot, s1, s2t == 0 ? s2 : s2t);
        }

        template <typename T, typename vtype, typename soptype, typename env_type, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item(const vtype &v, const soptype &h, const cinftype &cinf, const env_type &hprim, const T &Eshift, bool use_identity, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            if (use_identity)
            {
                CALL_AND_RETHROW(apply_item_id(v, h, cinf, hprim, Eshift, buffer, indx, ti, rb));
            }
            else
            {
                CALL_AND_RETHROW(apply_item_olap(v, h, cinf, hprim, Eshift, buffer, indx, ti, rb));
            }
        }

        template <typename T, typename vtype, typename soptype, typename env_type, typename cinftype, typename buffer_type, typename rtype>
        static inline void evaluate(const vtype &v, const soptype &h, const cinftype &cinf, const env_type &hprim, const T &Eshift, buffer_type &buffer, rtype &res, bool use_identity = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating site action operation on leaf node.");
#endif
            const auto shape = result_shape(v, h, cinf, res);
            for (size_t i = 0; i < opsum_nthreads; ++i)
            {
                CALL_AND_RETHROW(reset_slot(buffer, i + tid * opsum_nthreads, shape[0], shape[1], v.shape(1)));
            }

            CALL_AND_RETHROW(prepare_inputs<typename vtype::backend_type>(opsum_nthreads, v, h, hprim));
            dispatch_work_items<typename vtype::backend_type>(item_count(cinf, Eshift), opsum_nthreads, tid, [&](size_t indx, size_t ti)
                                                              { apply_item(v, h, cinf, hprim, Eshift, use_identity, buffer, indx, ti, buffer.res[ti]); });

            // Sum over the result buffers.  The caller no longer pre-zeros
            // res (see site_action_leaf::operator()): the first partial sum
            // is assigned rather than accumulated, dropping one fill_zeros
            // launch relative to zeroing res then accumulating every slot.
            ASSERT(opsum_nthreads > 0, "evaluate requires at least one result buffer slot.");
            res = buffer.res[tid * opsum_nthreads];
            for (size_t i = 1; i < opsum_nthreads; ++i)
            {
                res += buffer.res[i + tid * opsum_nthreads];
            }
        }
    };

    class site_action_branch_helper
    {
    public:
        template <typename T, typename cinftype>
        static inline size_t item_count(const cinftype &cinf, const T &Eshift)
        {
            return cinf.nterms() - cinf.dense_width() + (Eshift != T(0.0) ? 1 : 0);
        }

        template <typename buffer_type>
        static inline void reset_scratch(buffer_type &buffer, size_t slot, size_t s1, size_t s2)
        {
            buffer.reset_branch_buffers(slot, 1, s1, s2);
        }

        template <typename buffer_type>
        static inline void reset_slot(buffer_type &buffer, size_t slot, size_t s1, size_t s2)
        {
            buffer.reset_result_buffer(slot, 1, s1, s2);
            reset_scratch(buffer, slot, s1, s2);
        }

        template <typename vtype, typename soptype, typename cinftype, typename rtype>
        static inline std::array<size_t, 2> result_shape(const vtype &v, const soptype &h, const cinftype &cinf, const rtype &res)
        {
            size_t mf_rows = h().has_identity() ? h().mf_id().shape(0) : 0;
            if (cinf.nterms() > 0)
            {
                mf_rows = std::max(mf_rows, h().mf(0).shape(0));
            }
            return std::array<size_t, 2>{{std::max(v.shape(0), res.shape(0)),
                                          (mf_rows > 0 ? mf_rows : std::max(v.shape(1), res.shape(1)))}};
        }

        // The action of the dense section, bra == ket (square) or bra != ket.
        template <typename vtype, typename soptype, typename cinftype, typename buffer_type, typename acc_type>
        static inline void dense_step(const vtype &v, const soptype &h, const cinftype &cinf, buffer_type &buffer, size_t slot, acc_type &rb, bool square = true)
        {
            using T = typename vtype::value_type;
            using backend = typename vtype::backend_type;
            if (cinf.dense_width() > 0)
            {
                CALL_AND_HANDLE((dense_core_engine<T, backend>::apply(cinf, v, h, square, rb, buffer.dense[slot])),
                                "Failed to apply the dense section of the Hamiltonian at a branch node.");
            }
        }

        template <typename vtype, typename soptype, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item(const vtype &v, const soptype &h, const cinftype &cinf, const typename vtype::value_type &Eshift, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            using T = typename vtype::value_type;
            using backend = typename vtype::backend_type;
            using spo_core = single_particle_operator_engine<T, backend>;

            const bool add_Eshift = Eshift != T(0.0);
            const size_t nadd = add_Eshift ? 1 : 0;
            const size_t dwidth = cinf.dense_width();

            {
                auto &t1 = buffer.HA[ti];
                auto &t2 = buffer.temp[ti];

                if (add_Eshift && indx == 0)
                {
                    CALL_AND_HANDLE(axpy_accumulate(Eshift, v.as_matrix(), rb), "Failed to apply the Eshift contribution.");
                }
                else
                {
                    size_t ind = indx - nadd + dwidth;
                    // a column removed in full by ttn_to_sop's tolerance leaves a sparse term with no single
                    // particle factors at all; it contributes nothing, and indexing it reads out of bounds
                    if (ind >= cinf.dense_width() && !cinf.is_identity_spf_at(ind) && cinf[ind].nspf_terms() == 0)
                    {
                        return;
                    }
                    if (cinf.is_identity_spf_at(ind))
                    {
                        T coeff(0);
                        for (size_t i = 0; i < cinf[ind].spf_coeff().size(); ++i)
                        {
                            coeff += cinf[ind].spf_coeff(i);
                        }
                        coeff *= cinf.coeff_at(ind);

                        if (cinf.is_identity_mf_at(ind))
                        {
                            CALL_AND_HANDLE(axpy_accumulate(coeff, v.as_matrix(), rb), "Failed to apply identity contribution.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(rb += coeff * v.as_matrix() * trans(h().mf(ind)), "Failed to apply the mean field contribution matrix.");
                        }
                    }
                    else
                    {
                        // Fold each spf term directly into rb via a fused gemm
                        // (alpha = coeff, beta = 1) instead of accumulating a
                        // temporary before a single closing gemm: these are
                        // tiny, launch-bound matrices, so N direct gemms cost
                        // one fewer launch than N-1 elementwise FMAs plus a
                        // closing gemm.
                        if (cinf.is_identity_mf_at(ind))
                        {
                            for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                            {
                                T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                CALL_AND_HANDLE(spo_core::kron_prod(h, cinf, ind, i, v, t1, t2), "Failed to apply kronecker product operator.");
                                CALL_AND_HANDLE(axpy_accumulate(coeff, t2, rb), "Failed to accumulate a kronecker product term.");
                            }
                        }
                        else
                        {
                            for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                            {
                                T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                CALL_AND_HANDLE(spo_core::kron_prod(h, cinf, ind, i, v, t1, t2), "Failed to apply kronecker product operator.");
                                CALL_AND_HANDLE(rb += coeff * t2 * trans(h().mf(ind)), "Failed to apply the mean field contribution.");
                            }
                        }
                    }
                }
            }
        }


        template <typename buffer_type>
        static inline size_t clamp_kron_batch(size_t batch, size_t asize)
        {
            const size_t budget = buffer_type::default_term_batch_budget;
            const size_t per_node_cap = (asize == 0) ? std::numeric_limits<size_t>::max() : std::max<size_t>(size_t(1), budget / asize);
            const size_t b = batch < 1 ? size_t(1) : batch;
            return std::min(b, per_node_cap);
        }

        template <typename vtype, typename soptype, typename cinftype, typename buffer_type>
        static inline void apply_chunk(const vtype &v, const soptype &h, const cinftype &cinf, buffer_type &buffer, const term_chunk &chunk, size_t ti)
        {
            using T = typename vtype::value_type;
            using backend = typename vtype::backend_type;
            using kpo = kronecker_product_operator_mel<T, backend>;

            const auto &sparse = cinf.sparse();
            const size_t dwidth = cinf.dense_width();
            auto &rb = buffer.res[ti];
            const auto vm = v.as_matrix();

            if (chunk.group == sparse.pattern_groups().size())
            {
                const auto &members = sparse.identity_spf_members();
                size_t m = chunk.begin;
                while (m < chunk.end)
                {
                    const size_t ind = members[m][0] + dwidth;
                    T coeff(0);
                    while (m < chunk.end && members[m][0] + dwidth == ind)
                    {
                        coeff += cinf[ind].spf_coeff(members[m][1]);
                        ++m;
                    }
                    coeff *= cinf.coeff_at(ind);
                    if (cinf.is_identity_mf_at(ind))
                    {
                        CALL_AND_HANDLE(axpy_accumulate(coeff, vm, rb), "Failed to apply identity contribution.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(rb += coeff * vm * trans(h().mf(ind)), "Failed to apply the mean field contribution matrix.");
                    }
                }
                return;
            }

            const auto &group = sparse.pattern_groups()[chunk.group];
            const size_t asize = v.shape(0) * v.shape(1);
            auto op = [&h](size_t nu, size_t cri) -> decltype(auto)
            { return h[nu]().spf(cri); };

            CALL_AND_HANDLE(mean_field_workspace::report(chunk.size() * asize, buffer.term_results[ti].capacity(), "sop_environment_traits.hpp: branch krylov kron batch"), "Failed to report workspace usage.");
            CALL_AND_HANDLE(kpo::kron_prod_batched(op, group, chunk.begin, chunk.end, v, buffer.term_results[ti], buffer.term_scratch[ti], buffer.term_stack[ti]),
                            "Failed to apply the batched kronecker product operator for a term chunk.");
            auto &stack = buffer.term_results[ti];

            size_t m = chunk.begin;
            while (m < chunk.end)
            {
                const size_t ind = group.members[m][0] + dwidth;
                const bool mf_identity = cinf.is_identity_mf_at(ind);
                const T term_coeff = cinf.coeff_at(ind);
                // Each member's slice of the batched kron stack is folded
                // directly into rb: mf_identity accumulates via axpy, the
                // general case via a fused gemm (alpha = coeff, beta = 1)
                // rather than building a temporary summed slice and closing
                // with one gemm afterwards.
                while (m < chunk.end && group.members[m][0] + dwidth == ind)
                {
                    const T coeff = cinf[ind].spf_coeff(group.members[m][1]) * term_coeff;
                    linalg::reinterpreted_tensor<T, 2, backend> X(linalg::subview(stack.storage(), (m - chunk.begin) * asize, asize), true, v.shape(0), v.shape(1));
                    if (mf_identity)
                    {
                        CALL_AND_HANDLE(axpy_accumulate(coeff, X, rb), "Failed to accumulate a term chunk member.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(rb += coeff * X * trans(h().mf(ind)), "Failed to accumulate a term chunk member.");
                    }
                    ++m;
                }
            }
        }

        template <typename vtype, typename soptype, typename cinftype, typename buffer_type, typename rtype>
        static inline void evaluate(const vtype &v, const soptype &h, const cinftype &cinf, const typename vtype::value_type &Eshift, buffer_type &buffer, rtype &res, size_t opsum_nthreads = 1, size_t tid = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating site actiont operation on branch node.");
#endif
            using T = typename vtype::value_type;
            using backend = typename vtype::backend_type;

            const auto shape = result_shape(v, h, cinf, res);
            for (size_t i = 0; i < opsum_nthreads; ++i)
            {
                CALL_AND_RETHROW(reset_slot(buffer, i + tid * opsum_nthreads, shape[0], shape[1]));
            }

            CALL_AND_RETHROW(dense_step(v, h, cinf, buffer, tid * opsum_nthreads, buffer.res[tid * opsum_nthreads]));

            CALL_AND_RETHROW(prepare_inputs<backend>(opsum_nthreads, v));
            CALL_AND_RETHROW(prepare_environment<backend>(opsum_nthreads, h));
            const size_t kron_batch = clamp_kron_batch<buffer_type>(buffer.batch, v.shape(0) * v.shape(1));
            if (kron_batch > 1 && cinf.sparse().has_pattern_index())
            {
                const term_partition partition = cinf.sparse().partition(kron_batch);
                const size_t nadd = (Eshift != T(0.0)) ? 1 : 0;
                dispatch_work_items<backend>(partition.chunks.size() + nadd, opsum_nthreads, tid, [&](size_t indx, size_t ti)
                                             {
                                                 if (nadd == 1 && indx == 0)
                                                 {
                                                     CALL_AND_HANDLE(axpy_accumulate(Eshift, v.as_matrix(), buffer.res[ti]), "Failed to apply the Eshift contribution.");
                                                     return;
                                                 }
                                                 apply_chunk(v, h, cinf, buffer, partition.chunks[indx - nadd], ti);
                                             });
            }
            else
            {
                dispatch_work_items<backend>(item_count(cinf, Eshift), opsum_nthreads, tid, [&](size_t indx, size_t ti)
                                             { apply_item(v, h, cinf, Eshift, buffer, indx, ti, buffer.res[ti]); });
            }

            // Sum over the result buffers.  The caller no longer pre-zeros
            // res (see site_action_branch::operator()): the first partial
            // sum is assigned rather than accumulated, dropping one
            // fill_zeros launch relative to zeroing res then accumulating
            // every slot.
            ASSERT(opsum_nthreads > 0, "evaluate requires at least one result buffer slot.");
            res = buffer.res[tid * opsum_nthreads];
            for (size_t i = 1; i < opsum_nthreads; ++i)
            {
                res += buffer.res[i + tid * opsum_nthreads];
            }
        }

    public:
        template <typename vtype, typename soptype, typename cinftype, typename rtype>
        static inline std::array<size_t, 2> result_shape_cross(const vtype &v, const soptype &h, const cinftype &cinf, const rtype &res)
        {
            size_t mf_rows = h().has_identity() ? h().mf_id().shape(0) : 0;
            if (cinf.nterms() > 0)
            {
                mf_rows = std::max(mf_rows, h().mf(0).shape(0));
            }
            size_t sp_rows = h().has_identity() ? 1 : 0;
            if (h().has_identity())
            {
                for (size_t nu = 0; nu < h.size(); ++nu)
                {
                    sp_rows *= h[nu]().spf_id().shape(0);
                }
            }
            return std::array<size_t, 2>{{(sp_rows > 0 ? sp_rows : std::max(v.shape(0), res.shape(0))),
                                          (mf_rows > 0 ? mf_rows : std::max(v.shape(1), res.shape(1)))}};
        }

        template <typename vtype, typename vbtype, typename soptype, typename cinftype, typename buffer_type, typename acc_type>
        static inline void apply_item_cross(const vtype &v, const vbtype &vb, const soptype &h, const cinftype &cinf, const typename vtype::value_type &Eshift, buffer_type &buffer, size_t indx, size_t ti, acc_type &rb)
        {
            using T = typename vtype::value_type;
            using backend = typename vtype::backend_type;
            using kpo = kronecker_product_operator_mel<T, backend>;
            using spo_core = single_particle_operator_engine<T, backend>;

            const bool add_Eshift = Eshift != T(0.0);
            const size_t nadd = add_Eshift ? 1 : 0;
            const size_t dwidth = cinf.dense_width();

            {
                auto &t1 = buffer.HA[ti];
                auto &t2 = buffer.temp[ti];

                if (add_Eshift && indx == 0)
                {
                    CALL_AND_HANDLE(kpo::kpo_id(h, v, t1, t2), "Failed to apply kronecker product operator.");
                    CALL_AND_HANDLE(rb += Eshift * t2 * trans(h().mf_id()), "Failed to apply the mean field contribution.");
                }
                else
                {
                    size_t ind = indx - nadd + dwidth;
                    // a column removed in full by ttn_to_sop's tolerance leaves a sparse term with no single
                    // particle factors at all; it contributes nothing, and indexing it reads out of bounds
                    if (ind >= cinf.dense_width() && !cinf.is_identity_spf_at(ind) && cinf[ind].nspf_terms() == 0)
                    {
                        return;
                    }
                    // Fold each spf term directly into rb via a fused gemm
                    // (alpha = coeff, beta = 1) instead of accumulating a
                    // temporary before a single closing gemm.
                    if (cinf.is_identity_spf_at(ind))
                    {
                        T coeff(0);
                        for (size_t i = 0; i < cinf[ind].spf_coeff().size(); ++i)
                        {
                            coeff += cinf[ind].spf_coeff(i);
                        }
                        coeff *= cinf.coeff_at(ind);
                        CALL_AND_HANDLE(kpo::kpo_id(h, v, t1, t2), "Failed to apply kronecker product operator.");
                        if (cinf.is_identity_mf_at(ind))
                        {
                            CALL_AND_HANDLE(rb += coeff * t2 * trans(h().mf_id()), "Failed to apply the mean field contribution.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(rb += coeff * t2 * trans(h().mf(ind)), "Failed to apply the mean field contribution.");
                        }
                    }
                    else
                    {
                        if (cinf.is_identity_mf_at(ind))
                        {
                            for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                            {
                                T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                CALL_AND_HANDLE(spo_core::kron_prod(h, cinf, ind, i, vb, v, t1, t2), "Failed to apply kronecker product operator.");
                                CALL_AND_HANDLE(rb += coeff * t2 * trans(h().mf_id()), "Failed to apply the mean field contribution.");
                            }
                        }
                        else
                        {
                            for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                            {
                                T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                CALL_AND_HANDLE(spo_core::kron_prod(h, cinf, ind, i, vb, v, t1, t2), "Failed to apply kronecker product operator.");
                                CALL_AND_HANDLE(rb += coeff * t2 * trans(h().mf(ind)), "Failed to apply the mean field contribution.");
                            }
                        }
                    }
                }
            }
        }

        template <typename vtype, typename vbtype, typename soptype, typename cinftype, typename buffer_type, typename rtype>
        static inline void evaluate(const vtype &v, const vbtype &vb, const soptype &h, const cinftype &cinf, const typename vtype::value_type &Eshift, buffer_type &buffer, rtype &res, size_t opsum_nthreads = 1, size_t tid = 0)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating site actiont operation on branch node.");
#endif
            const auto shape = result_shape_cross(v, h, cinf, res);
            for (size_t i = 0; i < opsum_nthreads; ++i)
            {
                CALL_AND_RETHROW(reset_slot(buffer, i + tid * opsum_nthreads, shape[0], shape[1]));
            }

            CALL_AND_RETHROW(dense_step(v, h, cinf, buffer, tid * opsum_nthreads, buffer.res[tid * opsum_nthreads], false));

            CALL_AND_RETHROW(prepare_inputs<typename vtype::backend_type>(opsum_nthreads, v, vb));
            CALL_AND_RETHROW(prepare_environment<typename vtype::backend_type>(opsum_nthreads, h));
            dispatch_work_items<typename vtype::backend_type>(item_count(cinf, Eshift), opsum_nthreads, tid, [&](size_t indx, size_t ti)
                                                              { apply_item_cross(v, vb, h, cinf, Eshift, buffer, indx, ti, buffer.res[ti]); });

            // Sum over the result buffers.  The caller no longer pre-zeros
            // res (see the ttnExpression.hpp als_env_tensor cross-site
            // caller): the first partial sum is assigned rather than
            // accumulated, dropping one fill_zeros launch.
            ASSERT(opsum_nthreads > 0, "evaluate requires at least one result buffer slot.");
            res = buffer.res[tid * opsum_nthreads];
            for (size_t i = 1; i < opsum_nthreads; ++i)
            {
                res += buffer.res[i + tid * opsum_nthreads];
            }
        }
    };

    // The branch site action without its sparse terms, which the batched path evaluates separately.
    struct site_action_branch_dense_helper : public site_action_branch_helper
    {
        template <typename T, typename cinftype>
        static inline size_t item_count(const cinftype &, const T &) { return 0; }
    };

    // What run_block_pairs_accumulate needs for a multiset action.  helper gives the term counts and the scratch of the
    // accumulation; shape, step and item give the result shape of a pair, its dense part and one of its terms.
    template <typename helper, typename acc_type, typename buffer_type, typename rtype, typename cinf_type, typename env_type, typename Shape, typename Step, typename Item>
    struct block_pair_action_ops
    {
        buffer_type &buffer;
        rtype &res;
        const cinf_type &cinf;
        const env_type &hprim;
        Shape shape;
        Step step;
        Item item;

        size_t block_items(size_t row, size_t ci) const { return helper::item_count(cinf[row][ci], hprim.Eshift(row, ci)); }
        std::array<size_t, 2> block_shape(size_t row, size_t ci) const { return shape(row, ci); }
        void reset_scratch(size_t slot, size_t s1, size_t s2) const { helper::reset_scratch(buffer, slot, s1, s2); }
        void reset_slot(size_t slot, size_t s1, size_t s2) const { helper::reset_slot(buffer, slot, s1, s2); }
        acc_type output(size_t row) const { return res[row].as_matrix(); }
        acc_type slot_result(size_t slot) const { return buffer.res[slot].reinterpret_shape(buffer.res[slot].shape(0), buffer.res[slot].shape(1)); }
        PYTTN_FORCE_INLINE void block_step(size_t row, size_t ci, size_t slot, acc_type &acc) const { step(row, ci, slot, acc); }
        PYTTN_FORCE_INLINE void apply_item(size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc) const { item(row, ci, indx, slot, acc); }
        void reduce(size_t row, size_t slot) const
        {
            auto output_view = res[row].as_matrix();
            output_view += buffer.res[slot];
        }
    };

    // The block pairs of cinf whose output set the selection updates and whose input set it reads.
    template <typename cinf_type>
    inline void build_action_pairs(const cinf_type &cinf, size_t nrows, const multiset_action_selection &selection, std::vector<std::array<size_t, 2>> &pairs)
    {
        const bool all_active = selection.all_active();
        build_block_pairs(cinf, nrows, [&](size_t row, size_t col){return all_active || (selection.output_active(row) && selection.input_active(col));}, pairs);
    }

    // Apply a multiset action over the block pairs of build_action_pairs.
    template <typename helper, typename acc_type, typename backend, typename cinf_type, typename env_type, typename buffer_type, typename rtype, typename Shape, typename Step, typename Item>
    inline void run_block_pair_action(const cinf_type &cinf, size_t nrows, const multiset_action_selection &selection, const env_type &hprim, buffer_type &buffer, rtype &res,
                                      size_t nworkers, Shape &&shape, Step &&step, Item &&item)
    {
        try
        {
            build_action_pairs(cinf, nrows, selection, buffer.flat.pairs);
            block_pair_action_ops<helper, acc_type, buffer_type, rtype, cinf_type, env_type, std::decay_t<Shape>, std::decay_t<Step>, std::decay_t<Item>> ops{buffer, res, cinf, hprim, shape, step, item};
            run_block_pairs_accumulate<backend>(buffer.flat, nworkers, ops);
        }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to apply the action of the full Hamiltonian at a node.");
        }
    }

    // The worker counts an action splits its terms, and the sets of a multiset state, over.
    template <typename size_type>
    class action_thread_counts
    {
    public:
        action_thread_counts() = default;
        action_thread_counts(size_type opsum_nthreads, size_type set_var_nthreads = 1) : m_opsum_nthreads(opsum_nthreads), m_set_var_nthreads(set_var_nthreads) {}

    protected:
        size_type m_opsum_nthreads = 1;
        size_type m_set_var_nthreads = 1;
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
                    // bond_action_helper::evaluate assigns res from the first
                    // result-buffer slot rather than accumulating into a
                    // pre-zeroed res, so no fill_zeros is needed here.
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    CALL_AND_RETHROW(bond_action_helper::evaluate(v, h(), cinf, hprim.Eshift(), buffer, res, true, this->m_opsum_nthreads));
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
                    // site_action_leaf_helper::evaluate assigns res from the
                    // first result-buffer slot rather than accumulating into
                    // a pre-zeroed res, so no fill_zeros is needed here.
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    CALL_AND_RETHROW(site_action_leaf_helper::evaluate(v, h(), cinf, hprim.mode_operators(), hprim.Eshift(), buffer, res, true, this->m_opsum_nthreads));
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
                    // site_action_branch_helper::evaluate assigns res from
                    // the first result-buffer slot rather than accumulating
                    // into a pre-zeroed res, so no fill_zeros is needed here.
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    CALL_AND_RETHROW(site_action_branch_helper::evaluate(v, h, cinf, hprim.Eshift(), buffer, res, this->m_opsum_nthreads));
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
        // what an action item accumulates into: an output row, or the result slot of a task
        using acc_type = linalg::reinterpreted_tensor<T, 2, backend>;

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
                if constexpr (batch_multiset_actions<backend>::value)
                {
                    build_action_pairs(cinf, v.size(), this->m_selection, buffer.flat.pairs);
                    CALL_AND_RETHROW(buffer.bond_batch.apply(v, h, cinf, hprim, res, buffer.flat.pairs, static_cast<const void *>(node_inf), this->m_layout.generation));
                }
                else
                {
                    const size_t nworkers = ttns::total_worker_count(buffer.buf, this->m_opsum_nthreads, this->m_set_var_nthreads);
                    CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, v, h()));
                    run_block_pair_action<bond_action_helper, acc_type, backend>(cinf, v.size(), this->m_selection, hprim, buffer, res, nworkers,
                        [&](size_t row, size_t ci){return bond_action_helper::result_shape(v[cinf[row][ci].col()].as_matrix(), h()[row][ci], cinf[row][ci], res[row].as_matrix());},
                        [](size_t, size_t, size_t, acc_type &){},
                        [&](size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc)
                        {
                            const size_t col = cinf[row][ci].col();
                            bond_action_helper::apply_item(v[col].as_matrix(), h()[row][ci], cinf[row][ci], hprim.Eshift(row, ci), row == col, buffer, indx, slot, acc);
                        });
                }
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
                // batched as dense copies of the site operators, up to multiset_leaf_batch_max_dimension
                if constexpr (batch_multiset_actions<backend>::value)
                {
                    // only the sets of the active pairs have storage to view
                    build_action_pairs(cinf, v.size(), this->m_selection, buffer.flat.pairs);
                    size_t d = 0;
                    for (const auto &pr : buffer.flat.pairs){d = std::max(d, size_t(v[cinf[pr[0]][pr[1]].col()].as_matrix().shape(0)));}
                    if (d <= multiset_leaf_batch_max_dimension)
                    {
                        CALL_AND_RETHROW(buffer.leaf_batch.apply(v, h, cinf, hprim, res, buffer.flat.pairs, static_cast<const void *>(node_inf), this->m_layout.generation));
                        return;
                    }
                }
                const size_t nworkers = ttns::total_worker_count(buffer.buf, this->m_opsum_nthreads, this->m_set_var_nthreads);
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, v, h(), hprim.mode_operators()));
                run_block_pair_action<site_action_leaf_helper, acc_type, backend>(cinf, v.size(), this->m_selection, hprim, buffer, res, nworkers,
                    [&](size_t row, size_t ci){return site_action_leaf_helper::result_shape(v[cinf[row][ci].col()].as_matrix(), h()[row][ci], cinf[row][ci], res[row].as_matrix());},
                    [](size_t, size_t, size_t, acc_type &){},
                    [&](size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc)
                    {
                        const size_t col = cinf[row][ci].col();
                        site_action_leaf_helper::apply_item(v[col].as_matrix(), h()[row][ci], cinf[row][ci], hprim.mode_operators(row, ci), hprim.Eshift(row, ci), row == col, buffer, indx, slot, acc);
                    });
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
                auto shape = [&](size_t row, size_t ci)
                {
                    const size_t col = cinf[row][ci].col();
                    ms_sop_env_slice<T, backend> hslice(h, row, ci);
                    if (row == col){return site_action_branch_helper::result_shape(v[col], hslice, cinf[row][ci], res[row]);}
                    return site_action_branch_helper::result_shape_cross(v[col], hslice, cinf[row][ci], res[row]);
                };
                auto step = [&](size_t row, size_t ci, size_t slot, acc_type &acc)
                {
                    const size_t col = cinf[row][ci].col();
                    ms_sop_env_slice<T, backend> hslice(h, row, ci);
                    site_action_branch_helper::dense_step(v[col], hslice, cinf[row][ci], buffer, slot, acc, row == col);
                };
                const size_t nworkers = ttns::total_worker_count(buffer.buf, this->m_opsum_nthreads, this->m_set_var_nthreads);
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, v));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h));
                if constexpr (batch_multiset_actions<backend>::value)
                {
                    // the dense sections pair by pair, then every sparse term of every pair in batched launches
                    run_block_pair_action<site_action_branch_dense_helper, acc_type, backend>(cinf, v.size(), this->m_selection, hprim, buffer, res, nworkers, shape, step,
                                                                                               [](size_t, size_t, size_t, size_t, acc_type &){});
                    CALL_AND_RETHROW(buffer.branch_batch.apply(v, h, cinf, hprim, res, buffer.flat.pairs, static_cast<const void *>(node_inf), this->m_layout.generation));
                }
                else
                {
                    run_block_pair_action<site_action_branch_helper, acc_type, backend>(cinf, v.size(), this->m_selection, hprim, buffer, res, nworkers, shape, step,
                        [&](size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc)
                        {
                            const size_t col = cinf[row][ci].col();
                            ms_sop_env_slice<T, backend> hslice(h, row, ci);
                            if (row == col){site_action_branch_helper::apply_item(v[col], hslice, cinf[row][ci], hprim.Eshift(row, ci), buffer, indx, slot, acc);}
                            else{site_action_branch_helper::apply_item_cross(v[col], v[row], hslice, cinf[row][ci], hprim.Eshift(row, ci), buffer, indx, slot, acc);}
                        });
                }
            }
        }; // class site_action_branch
    };

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_SOP_ENVIRONMENT_TRAITS_HPP_
