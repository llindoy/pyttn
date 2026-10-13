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

#include "../../ttn/ttn.hpp"
#include "../../operators/sop_operator.hpp"

#include "../../ttn/ms_ttn.hpp"
#include "../../operators/multiset_sop_operator.hpp"

#include "../../core/matrix_element_buffer.hpp"
#include "../../core/dense_core_engine.hpp"
#include "../../core/single_particle_operator.hpp"
#include "../../core/sop_env_node.hpp"
#include "../../core/multiset_sop_env_node.hpp"

namespace ttns
{
    template <typename ttn_type>
    class sop_environment_traits;

    template <typename prototype_type>
    inline multiset_flat_layout make_multiset_flat_layout(const prototype_type &prototype)
    {
        using size_type = typename multiset_flat_layout::size_type;
        multiset_flat_layout layout;
        layout.blocks.resize(prototype.size());

        size_type offset = 0;
        for (size_type id = 0; id < prototype.size(); ++id)
        {
            const auto &set_data = prototype[id];
            const size_type set_size = set_data.size();
            ASSERT(offset <= std::numeric_limits<size_type>::max() - set_size,
                   "A multiset flat layout has overflowing contiguous offsets.");

            auto &block = layout.blocks[id];
            block.global_set_id = id;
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
        using buffer_type = const device_value_type *;

    private:
        buffer_type m_buffer = nullptr;
        size_type m_size = 0;
        size_type m_rows = 0;
        size_type m_cols = 0;

    public:
        void bind_layout(const multiset_flat_set_block &block)
        {
            ASSERT(block.shape.size() == 2, "A flat matrix view requires a rank-2 set shape.");
            m_size = block.size;
            m_rows = block.shape[0];
            m_cols = block.shape[1];
            m_buffer = nullptr;
        }

        void rebind(buffer_type buffer)
        {
            ASSERT(m_size == 0 || buffer != nullptr, "A non-empty flat matrix input view requires a non-null buffer.");
            m_buffer = buffer;
        }

        view_type as_matrix() const { return view_type(m_size, true, m_buffer, m_rows, m_cols); }
    };

    template <typename T, typename backend>
    class flat_mutable_matrix_view_descriptor
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using view_type = linalg::reinterpreted_tensor<T, 2, backend>;
        using device_value_type = typename linalg::device_type<T, backend>::type;
        using buffer_type = device_value_type *;

    private:
        buffer_type m_buffer = nullptr;
        size_type m_size = 0;
        size_type m_rows = 0;
        size_type m_cols = 0;

    public:
        void bind_layout(const multiset_flat_set_block &block)
        {
            ASSERT(block.shape.size() == 2, "A flat matrix output view requires a rank-2 set shape.");
            m_size = block.size;
            m_rows = block.shape[0];
            m_cols = block.shape[1];
            m_buffer = nullptr;
        }

        void rebind(buffer_type buffer)
        {
            ASSERT(m_size == 0 || buffer != nullptr, "A non-empty flat matrix output view requires a non-null buffer.");
            m_buffer = buffer;
        }

        view_type as_matrix() const { return view_type(m_size, true, m_buffer, m_rows, m_cols); }
    };

    template <typename input_descriptor_type, typename output_descriptor_type>
    inline void initialise_flat_matrix_view_storage(const multiset_flat_layout &layout, std::vector<input_descriptor_type> &input_views, std::vector<output_descriptor_type> &output_views)
    {
        layout.validate();
        input_views.resize(layout.nset());
        output_views.resize(layout.nset());
        for (size_t id = 0; id < layout.nset(); ++id)
        {
            input_views[id].bind_layout(layout[id]);
            output_views[id].bind_layout(layout[id]);
        }
    }

    // Point the views at the sets of v.  v holds `extra` elements after its sets.
    template <typename vtype, typename descriptor_type>
    inline void rebind_flat_views(vtype &v, const multiset_flat_layout &layout, std::vector<descriptor_type> &views, size_t extra = 0)
    {
        ASSERT(v.size() == layout.total_size + extra, "Flat multiset action buffer size does not match its bound layout.");
        ASSERT(views.size() == layout.nset(), "Flat multiset view storage does not match its bound layout.");
        for (size_t id = 0; id < layout.nset(); ++id)
        {
            const auto &block = layout[id];
            views[id].rebind(v.buffer() + block.offset);
        }
    }

    template <typename T, typename backend, typename prototype_type>
    inline void initialise_flat_node_view_storage(const prototype_type &prototype, const multiset_flat_layout &layout,
                                                  std::vector<ttn_node_data_view<T, backend>> &input_views,
                                                  std::vector<ttn_node_data_mutable_view<T, backend>> &output_views)
    {
        layout.validate();
        ASSERT(prototype.size() == layout.nset(), "Flat node view prototype and layout have different set counts.");
        input_views.resize(layout.nset());
        output_views.resize(layout.nset());

        for (size_t id = 0; id < layout.nset(); ++id)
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
        mutable multiset_flat_layout m_layout;
        mutable multiset_action_selection m_selection;
        mutable std::vector<input_view_type> m_input_views;
        mutable std::vector<output_view_type> m_output_views;
        mutable linalg::vector<T, backend> m_source;
        mutable T m_source_scale = T(1);
        mutable bool m_has_source = false;

        void bind_layout(const multiset_flat_layout &layout) const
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
            const multiset_flat_layout node_layout = m_layout;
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
                linalg::residency::mark_scratch<backend>(m_source);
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
                CALL_AND_HANDLE(linalg::backend_algebra<backend>::gemv(backend::op_n, n, 1, dv(m_source_scale), m_source.buffer(), n, v.buffer() + n, 1, dv(1), res.buffer(), 1), "Failed to add the source of a multiset action.");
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
            const linalg::reinterpreted_tensor<T, 1, backend> updated(n, false, y.buffer(), n);
            linalg::reinterpreted_tensor<T, 1, backend> coefficient(1, false, y.buffer() + n, 1);
            const real_type all = std::real(linalg::dot_product(linalg::conj(x), x));
            // the difference loses the other sets to rounding when they are small; the floor keeps the coefficient above their norm
            real_type rest = std::sqrt(std::max(all - std::real(linalg::dot_product(linalg::conj(updated), updated)), std::numeric_limits<real_type>::epsilon() * all));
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
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t2), "Failed to apply leaf operator.");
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
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t1), "Failed to apply leaf operator.");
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
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t1), "Failed to apply leaf operator.");
                                    CALL_AND_HANDLE(rb += coeff * t1 * trans(h.mf_id()), "Failed to apply the mean field contribution.");
                                }
                            }
                            else
                            {
                                for (size_t i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    T coeff = cinf[ind].spf_coeff(i) * cinf.coeff_at(ind);
                                    auto &indices = cinf[ind].spf_indexing()[i][0];
                                    CALL_AND_HANDLE(hprim[indices[0]][indices[1]].apply(v, t1), "Failed to apply leaf operator.");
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
                    linalg::reinterpreted_tensor<T, 2, backend> X(asize, true, stack.buffer() + (m - chunk.begin) * asize, v.shape(0), v.shape(1));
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

    template <typename cinf_type, typename selection_type>
    inline void build_multiset_block_list(const cinf_type &cinf, size_t nrows, const selection_type &selection,
                                          std::vector<std::array<size_t, 2>> &blocks)
    {
        const bool all_active = selection.all_active();
        blocks.clear();
        for (size_t row = 0; row < nrows; ++row)
        {
            if (!all_active && !selection.output_active(row))
            {
                continue;
            }
            for (size_t ci = 0; ci < cinf[row].size(); ++ci)
            {
                if (!all_active && !selection.input_active(cinf[row][ci].col()))
                {
                    continue;
                }
                blocks.push_back({{row, ci}});
            }
        }
    }

    template <typename backend, typename ops_type>
    inline void dispatch_multiset_flat_action(const std::vector<std::array<size_t, 2>> &blocks, size_t nworkers, ops_type &ops)
    {
        using size_type = typename linalg::traits<backend>::size_type;

        const size_t nblocks = blocks.size();
        if (nblocks == 0)
        {
            return;
        }
        nworkers = std::max<size_t>(size_t(1), nworkers);

        // 1. group the block list by output row.  The list is built row-major by every call site, so each row owns one contiguous stretch.
        std::vector<size_t> row_begin;
        std::vector<size_t> row_id;
        for (size_t b = 0; b < nblocks; ++b)
        {
            if (b == 0 || blocks[b][0] != blocks[b - 1][0])
            {
                row_begin.push_back(b);
                row_id.push_back(blocks[b][0]);
            }
        }
        row_begin.push_back(nblocks);
        const size_t nrows = row_id.size();

        // 2. per row: the item count of each of its blocks (as offsets into
        //    the row's concatenated item list), the row's total item count,
        //    and the accumulator shape
        std::vector<size_t> item_offset(nblocks, 0);
        std::vector<size_t> row_work(nrows, 0);
        std::vector<size_t> row_s1(nrows, 0), row_s2(nrows, 0);
        for (size_t r = 0; r < nrows; ++r)
        {
            size_t off = 0, s1 = 0, s2 = 0;
            for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
            {
                item_offset[b] = off;
                off += ops.block_items(blocks[b][0], blocks[b][1]);
                const auto s = ops.block_shape(blocks[b][0], blocks[b][1]);
                s1 = std::max(s1, s[0]);
                s2 = std::max(s2, s[1]);
            }
            row_work[r] = off;
            row_s1[r] = s1;
            row_s2[r] = s2;
        }

        // 3. hand the worker budget out over the rows, then build the task list.  Task t always owns accumulator slot t.
        std::vector<size_t> nw(nrows, 1), base(nrows, 0);
        std::vector<std::array<size_t, 2>> assign; // (row index, stride offset j)
        std::vector<size_t> task_begin;
        size_t ntasks = 0;

        if (nworkers >= nrows)
        {
            // Greedily give each spare worker to whichever row currently has
            // the most items per worker, so the busiest rows split furthest.
            for (size_t e = nrows; e < nworkers; ++e)
            {
                size_t best = 0;
                for (size_t r = 1; r < nrows; ++r)
                {
                    if (row_work[r] * nw[best] > row_work[best] * nw[r])
                    {
                        best = r;
                    }
                }
                if (row_work[best] <= nw[best])
                {
                    break; // no row has an item left to split off
                }
                ++nw[best];
            }

            size_t slot = 0;
            for (size_t r = 0; r < nrows; ++r)
            {
                base[r] = slot;
                slot += nw[r];
            }
            ntasks = slot;
            task_begin.resize(ntasks + 1);
            assign.reserve(ntasks);
            for (size_t r = 0; r < nrows; ++r)
            {
                for (size_t j = 0; j < nw[r]; ++j)
                {
                    task_begin[base[r] + j] = assign.size();
                    assign.push_back({{r, j}});
                }
            }
            task_begin[ntasks] = assign.size();
        }
        else
        {
            // Fewer workers than rows: one slot per worker
            ntasks = nworkers;
            task_begin.resize(ntasks + 1);
            assign.reserve(nrows);
            for (size_t t = 0; t < ntasks; ++t)
            {
                task_begin[t] = assign.size();
                for (size_t r = t; r < nrows; r += ntasks)
                {
                    base[r] = t;
                    nw[r] = 1;
                    assign.push_back({{r, size_t(0)}});
                }
            }
            task_begin[ntasks] = assign.size();
        }

        // 4. Dispatch.  One task per slot, so a chunk hint of one is exactly right.  The caller has zeroed the outputs.
        dispatch_work_items<backend>(static_cast<size_type>(ntasks), static_cast<size_type>(nworkers), size_type(0), size_type(1), [&](size_type t, size_type)
                                     {
            const size_t slot = t;
            for (size_t a = task_begin[t]; a < task_begin[t + 1]; ++a)
            {
                const size_t r = assign[a][0];
                const size_t j = assign[a][1];

                if (nw[r] == 1)
                {
                    // this task is the only writer of the row: every item accumulates straight into the output
                    auto out = ops.output(row_id[r]);
                    ops.reset_scratch(slot, row_s1[r], row_s2[r]);
                    for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
                    {
                        ops.block_step(blocks[b][0], blocks[b][1], slot, out);
                        const size_t nitems = (b + 1 < row_begin[r + 1] ? item_offset[b + 1] : row_work[r]) - item_offset[b];
                        for (size_t k = 0; k < nitems; ++k)
                        {
                            ops.apply_item(blocks[b][0], blocks[b][1], k, slot, out);
                        }
                    }
                    continue;
                }

                // a row split over several tasks: each accumulates in its own slot, summed into the output in step 5
                ops.reset_slot(slot, row_s1[r], row_s2[r]);
                auto acc = ops.slot_result(slot);

                // the dense-section pass of every block of this row is done once, by the row's first task, into its slot.
                if (j == 0)
                {
                    for (size_t b = row_begin[r]; b < row_begin[r + 1]; ++b)
                    {
                        ops.block_step(blocks[b][0], blocks[b][1], slot, acc);
                    }
                }

                size_t b = row_begin[r];
                for (size_t k = j; k < row_work[r]; k += nw[r])
                {
                    while (b + 1 < row_begin[r + 1] && item_offset[b + 1] <= k)
                    {
                        ++b;
                    }
                    ops.apply_item(blocks[b][0], blocks[b][1], k - item_offset[b], slot, acc);
                }
            } });

        // 5. reduce the rows that were split across several tasks.
        for (size_t r = 0; r < nrows; ++r)
        {
            if (nw[r] > 1)
            {
                for (size_t j = 0; j < nw[r]; ++j)
                {
                    ops.reduce(row_id[r], base[r] + j);
                }
            }
        }
    }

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

    public:
        class bond_action
        {
        public:
            void set_pointer(bond_matrix_type *) const {}
            void unset_pointer() const {}

            bond_action() {}
            bond_action(size_type opsum_nthreads) : m_opsum_nthreads(opsum_nthreads) {}
            bond_action(size_type opsum_nthreads, size_type /*set_var_nthreads*/) : m_opsum_nthreads(opsum_nthreads) {}
            bond_action(const bond_action &) = default;
            bond_action &operator=(const bond_action &) = default;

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
                    CALL_AND_RETHROW(bond_action_helper::evaluate(v, h(), cinf, hprim.Eshift(), buffer, res, true, m_opsum_nthreads));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the action of the full Hamiltonian at a node.");
                }
            }

        protected:
            size_type m_opsum_nthreads = 1;
        }; // class bond_action

        class site_action_leaf
        {
        public:
            void set_pointer(hdata *) const {}
            void unset_pointer() const {}
            site_action_leaf() {}
            site_action_leaf(size_type opsum_nthreads) : m_opsum_nthreads(opsum_nthreads) {}
            site_action_leaf(size_type opsum_nthreads, size_type /*set_var_nthreads*/) : m_opsum_nthreads(opsum_nthreads) {}

            site_action_leaf(const site_action_leaf &) = default;
            site_action_leaf &operator=(const site_action_leaf &) = default;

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
                    CALL_AND_RETHROW(site_action_leaf_helper::evaluate(v, h(), cinf, hprim.mode_operators(), hprim.Eshift(), buffer, res, true, m_opsum_nthreads));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the leaf coefficient evolution operator at a node.");
                }
            }

        protected:
            size_type m_opsum_nthreads = 1;
        }; // class site_action_leaf

        class site_action_branch
        {
        protected:
            mutable hdata *node_inf;

        public:
            void set_pointer(hdata *npointer) const { node_inf = npointer; }
            void unset_pointer() const { node_inf = nullptr; }

            site_action_branch() : node_inf(nullptr) {}
            site_action_branch(size_type opsum_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads) {}
            site_action_branch(size_type opsum_nthreads, size_type /*set_var_nthreads*/) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads) {}
            ~site_action_branch() { node_inf = nullptr; }
            site_action_branch(const site_action_branch &) = default;
            site_action_branch &operator=(const site_action_branch &) = default;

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
                    CALL_AND_RETHROW(site_action_branch_helper::evaluate(v, h, cinf, hprim.Eshift(), buffer, res, m_opsum_nthreads));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the branch coefficient evolution operator at a node.");
                }
            }

        protected:
            size_type m_opsum_nthreads = 1;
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

    public:
        // The other sets of a restricted bond action are not read: a set that is not updated has no bond matrix during a sweep.
        class bond_action : public multiset_action_binding<T, backend, flat_const_matrix_view_descriptor<T, backend>, flat_mutable_matrix_view_descriptor<T, backend>>
        {
        protected:
            mutable bond_matrix_type *node_inf;

        public:
            void set_pointer(bond_matrix_type *npointer) const
            {
                node_inf = npointer;
                ASSERT(node_inf != nullptr, "Cannot bind a null multiset bond prototype.");
                this->bind_layout(make_multiset_flat_layout(*node_inf));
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

            bond_action() : node_inf(nullptr) {}
            bond_action(size_type opsum_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads) {}
            bond_action(size_type opsum_nthreads, size_type set_var_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads), m_set_var_nthreads(set_var_nthreads) {}
            ~bond_action() { node_inf = nullptr; }
            bond_action(const bond_action &) = default;
            bond_action &operator=(const bond_action &) = default;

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
                try
                {
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    using cinf_type = typename std::remove_const<typename std::remove_reference<decltype(cinf)>::type>::type;

                    auto &blocks = buffer.flat_groups;
                    build_multiset_block_list(cinf, v.size(), this->m_selection, blocks);

                    struct flat_ops
                    {
                        const vtype &v;
                        const node_type &h;
                        const environment_type &hprim;
                        buffer_type &buffer;
                        std::vector<rtype> &res;
                        const cinf_type &cinf;

                        size_t block_items(size_t row, size_t ci) const
                        {
                            return bond_action_helper::item_count(cinf[row][ci], hprim.Eshift(row, ci));
                        }
                        std::array<size_t, 2> block_shape(size_t row, size_t ci) const
                        {
                            auto input_view = v[cinf[row][ci].col()].as_matrix();
                            auto output_view = res[row].as_matrix();
                            return bond_action_helper::result_shape(input_view, h()[row][ci], cinf[row][ci], output_view);
                        }
                        void reset_scratch(size_t slot, size_t s1, size_t s2) const { bond_action_helper::reset_scratch(buffer, slot, s1, s2); }
                        void reset_slot(size_t slot, size_t s1, size_t s2) const
                        {
                            bond_action_helper::reset_slot(buffer, slot, s1, s2);
                        }
                        acc_type output(size_t row) const { return res[row].as_matrix(); }
                        acc_type slot_result(size_t slot) const { return buffer.res[slot].reinterpret_shape(buffer.res[slot].shape(0), buffer.res[slot].shape(1)); }
                        void block_step(size_t, size_t, size_t, acc_type &) const {}
                        void apply_item(size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc) const
                        {
                            const size_t col = cinf[row][ci].col();
                            auto input_view = v[col].as_matrix();
                            bond_action_helper::apply_item(input_view, h()[row][ci], cinf[row][ci], hprim.Eshift(row, ci), row == col, buffer, indx, slot, acc);
                        }
                        void reduce(size_t row, size_t slot) const
                        {
                            auto output_view = res[row].as_matrix();
                            output_view += buffer.res[slot];
                        }
                    };

                    flat_ops ops{v, h, hprim, buffer, res, cinf};
                    dispatch_multiset_flat_action<backend>(blocks, ttns::total_worker_count(buffer.buf, m_opsum_nthreads, m_set_var_nthreads), ops);
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the action of the full Hamiltonian at a node.");
                }
            }

        protected:
            size_type m_opsum_nthreads = 1;
            size_type m_set_var_nthreads = 1;
        }; // class bond_action

        class site_action_leaf : public multiset_action_binding<T, backend, flat_const_matrix_view_descriptor<T, backend>, flat_mutable_matrix_view_descriptor<T, backend>>
        {
        protected:
            mutable ms_hdata *node_inf;

        public:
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

            site_action_leaf() : node_inf(nullptr) {}
            site_action_leaf(size_type opsum_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads) {}
            site_action_leaf(size_type opsum_nthreads, size_type set_var_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads), m_set_var_nthreads(set_var_nthreads) {}
            ~site_action_leaf() { node_inf = nullptr; }
            site_action_leaf(const site_action_leaf &) = default;
            site_action_leaf &operator=(const site_action_leaf &) = default;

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
                try
                {
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    using cinf_type = typename std::remove_const<typename std::remove_reference<decltype(cinf)>::type>::type;

                    auto &blocks = buffer.flat_groups;
                    build_multiset_block_list(cinf, v.size(), this->m_selection, blocks);

                    struct flat_ops
                    {
                        const vtype &v;
                        const node_type &h;
                        const environment_type &hprim;
                        buffer_type &buffer;
                        rtype &res;
                        const cinf_type &cinf;

                        size_t block_items(size_t row, size_t ci) const
                        {
                            return site_action_leaf_helper::item_count(cinf[row][ci], hprim.Eshift(row, ci));
                        }
                        std::array<size_t, 2> block_shape(size_t row, size_t ci) const
                        {
                            auto input_view = v[cinf[row][ci].col()].as_matrix();
                            auto output_view = res[row].as_matrix();
                            return site_action_leaf_helper::result_shape(input_view, h()[row][ci], cinf[row][ci], output_view);
                        }
                        void reset_scratch(size_t slot, size_t s1, size_t s2) const { site_action_leaf_helper::reset_scratch(buffer, slot, s1, s2); }
                        void reset_slot(size_t slot, size_t s1, size_t s2) const
                        {
                            site_action_leaf_helper::reset_slot(buffer, slot, s1, s2);
                        }
                        acc_type output(size_t row) const { return res[row].as_matrix(); }
                        acc_type slot_result(size_t slot) const { return buffer.res[slot].reinterpret_shape(buffer.res[slot].shape(0), buffer.res[slot].shape(1)); }
                        void block_step(size_t, size_t, size_t, acc_type &) const {}
                        void apply_item(size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc) const
                        {
                            const size_t col = cinf[row][ci].col();
                            auto input_view = v[col].as_matrix();
                            site_action_leaf_helper::apply_item(input_view, h()[row][ci], cinf[row][ci], hprim.mode_operators(row, ci), hprim.Eshift(row, ci), row == col, buffer, indx, slot, acc);
                        }
                        void reduce(size_t row, size_t slot) const
                        {
                            auto output_view = res[row].as_matrix();
                            output_view += buffer.res[slot];
                        }
                    };

                    flat_ops ops{v, h, hprim, buffer, res, cinf};
                    dispatch_multiset_flat_action<backend>(blocks, ttns::total_worker_count(buffer.buf, m_opsum_nthreads, m_set_var_nthreads), ops);
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the action of the full Hamiltonian at a node.");
                }
            }

        protected:
            size_type m_opsum_nthreads = 1;
            size_type m_set_var_nthreads = 1;
        }; // class site_action_leaf

        class site_action_branch : public multiset_action_binding<T, backend, ttn_node_data_view<T, backend>, ttn_node_data_mutable_view<T, backend>>
        {
        protected:
            mutable ms_hdata *node_inf;

        public:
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

            site_action_branch() : node_inf(nullptr) {}
            site_action_branch(size_type opsum_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads) {}
            site_action_branch(size_type opsum_nthreads, size_type set_var_nthreads) : node_inf(nullptr), m_opsum_nthreads(opsum_nthreads), m_set_var_nthreads(set_var_nthreads) {}
            ~site_action_branch() { node_inf = nullptr; }
            site_action_branch(const site_action_branch &) = default;
            site_action_branch &operator=(const site_action_branch &) = default;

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
                try
                {
                    const auto &cinf = hprim.contraction_info()[h.id()]();
                    using cinf_type = typename std::remove_const<typename std::remove_reference<decltype(cinf)>::type>::type;

                    auto &blocks = buffer.flat_groups;
                    build_multiset_block_list(cinf, v.size(), this->m_selection, blocks);

                    struct flat_ops
                    {
                        const vtype &v;
                        node_type &h;
                        const environment_type &hprim;
                        buffer_type &buffer;
                        rtype &res;
                        const cinf_type &cinf;

                        size_t block_items(size_t row, size_t ci) const
                        {
                            return site_action_branch_helper::item_count(cinf[row][ci], hprim.Eshift(row, ci));
                        }
                        std::array<size_t, 2> block_shape(size_t row, size_t ci) const
                        {
                            const size_t col = cinf[row][ci].col();
                            ms_sop_env_slice<T, backend> hslice(h, row, ci);
                            if (row == col)
                            {
                                return site_action_branch_helper::result_shape(v[col], hslice, cinf[row][ci], res[row]);
                            }
                            return site_action_branch_helper::result_shape_cross(v[col], hslice, cinf[row][ci], res[row]);
                        }
                        void reset_scratch(size_t slot, size_t s1, size_t s2) const { site_action_branch_helper::reset_scratch(buffer, slot, s1, s2); }
                        void reset_slot(size_t slot, size_t s1, size_t s2) const
                        {
                            site_action_branch_helper::reset_slot(buffer, slot, s1, s2);
                        }
                        acc_type output(size_t row) const { return res[row].as_matrix(); }
                        acc_type slot_result(size_t slot) const { return buffer.res[slot].reinterpret_shape(buffer.res[slot].shape(0), buffer.res[slot].shape(1)); }
                        void block_step(size_t row, size_t ci, size_t slot, acc_type &acc) const
                        {
                            const size_t col = cinf[row][ci].col();
                            ms_sop_env_slice<T, backend> hslice(h, row, ci);
                            site_action_branch_helper::dense_step(v[col], hslice, cinf[row][ci], buffer, slot, acc, row == col);
                        }
                        void apply_item(size_t row, size_t ci, size_t indx, size_t slot, acc_type &acc) const
                        {
                            const size_t col = cinf[row][ci].col();
                            ms_sop_env_slice<T, backend> hslice(h, row, ci);
                            if (row == col)
                            {
                                site_action_branch_helper::apply_item(v[col], hslice, cinf[row][ci], hprim.Eshift(row, ci), buffer, indx, slot, acc);
                            }
                            else
                            {
                                site_action_branch_helper::apply_item_cross(v[col], v[row], hslice, cinf[row][ci], hprim.Eshift(row, ci), buffer, indx, slot, acc);
                            }
                        }
                        void reduce(size_t row, size_t slot) const
                        {
                            res[row] += buffer.res[slot];
                        }
                    };

                    flat_ops ops{v, h, hprim, buffer, res, cinf};
                    dispatch_multiset_flat_action<backend>(blocks, ttns::total_worker_count(buffer.buf, m_opsum_nthreads, m_set_var_nthreads), ops);
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the action of the full Hamiltonian at a node.");
                }
            }

        protected:
            size_type m_opsum_nthreads = 1;
            size_type m_set_var_nthreads = 1;
        }; // class site_action_branch
    };

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_SOP_ENVIRONMENT_TRAITS_HPP_
