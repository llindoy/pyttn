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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_ALS_ENV_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_ALS_ENV_HPP_

#include "../../ttn/ttn.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include "../../core/als_env_node.hpp"
#include "../../core/capacity_basis.hpp"

#include <optional>

namespace ttns
{
    // forward declarations only 
    template <typename T, typename backend>
    class ttnExpression;

    template <typename T, typename backend>
    class ttnExpressionTermBase;

    // The ALS analogue of sop_environment
    template <typename T, typename backend = linalg::blas_backend, template <typename, typename> class ttn_class = ttn>
    class als_environment
    {
    public:
        using ttn_type = ttn_class<T, backend>;
        using container_type = tree<als_env_node_data<T, backend>>;
        using environment_type = ttnExpression<T, backend>;

        using node_type = typename container_type::node_type;
        using data_type = typename container_type::value_type;

        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        using hnode = typename ttn_type::node_type;
        using hdata = typename hnode::value_type;

        using buffer_type = matrix_element_buffer<T, backend>;

        static constexpr std::string_view class_info{"alsenv:"};

        struct parameter_list
        {
            parameter_list() : opsum_nthreads(1) {}
            parameter_list(size_t nop) : opsum_nthreads(nop) {}
            // threaded from the owning algorithm's own trailing allocate_full
            // ctor/initialise argument - see sweeping_algorithm/als.hpp,
            // parameter_list{opsum_nthreads, allocate_full}.
            parameter_list(size_t nop, std::optional<bool> full) : opsum_nthreads(nop), allocate_full(full) {}
            parameter_list(size_t nop, std::optional<bool> full, size_t batch) : opsum_nthreads(nop), allocate_full(full), term_batch_size(batch) {}
            parameter_list(const parameter_list &o) = default;
            parameter_list(parameter_list &&o) = default;
            parameter_list &operator=(const parameter_list &o) = default;
            parameter_list &operator=(parameter_list &&o) = default;

            size_type opsum_nthreads;

            std::optional<bool> allocate_full{};

            size_type term_batch_size = 1;
        };

    public:
        buffer_type m_buf;
        size_type m_opsum_nthreads = 1;
        size_type m_set_var_nthreads = 1;
        size_type m_maxcapacity = 0;
        size_type m_maxsize = 0;

        bool m_sizing_full = true;

        size_type m_term_batch_size = 1;
        size_type m_max_term = 0;
        // Logical (allocate_full-invariant) capacity basis passed through to
        // matrix_element_buffer::reallocate for sizing the batched term-buffer
        // reserve - always the node's fixed capacity ceiling, regardless of
        // m_sizing_full. See matrix_element_buffer.hpp: reallocate.
        size_type m_maxcapacity_batch = 0;

    public:
        als_environment() {}
        als_environment(const als_environment &o) = default;
        als_environment(als_environment &&o) = default;

        als_environment &operator=(const als_environment &o) = default;
        als_environment &operator=(als_environment &&o) = default;

        inline void initialise(const ttn_type &A, const environment_type &expr, container_type &env, size_type set_var_nthreads = 1)
        {
            parameter_list params;
            CALL_AND_RETHROW(initialise(A, expr, env, params, set_var_nthreads));
        }

        void initialise(const ttn_type &A, const environment_type &expr, container_type &env, const parameter_list &params, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            logging::trace("initialising als environment.");
#endif
            using common::zip;
            try
            {
                size_type maxsize = matrix_element_buffer<T, backend>::get_maximum_size(A);

                size_type os_nt = params.opsum_nthreads < 1 ? 1 : params.opsum_nthreads;
                size_type sv_nt = set_var_nthreads < 1 ? 1 : set_var_nthreads;

                m_opsum_nthreads = os_nt;
                m_set_var_nthreads = sv_nt;
                m_sizing_full = params.allocate_full.value_or(A.allocate_full());
                size_type maxcapacity = 0;
                size_type maxcapacity_batch = 0;
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::node_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                    // The batch reserve always uses the full (lazy/full-invariant)
                    // capacity ceiling so lazy and full runs allocate identically.
                    size_type capacity_batch = capacity_basis::node_capacity(a, true);
                    if (capacity_batch > maxcapacity_batch)
                    {
                        maxcapacity_batch = capacity_batch;
                    }
                }

                m_term_batch_size = params.term_batch_size < 1 ? 1 : params.term_batch_size;
                m_max_term = buffer_type::summarise(A).max_term;

                m_maxcapacity = maxcapacity;
                m_maxcapacity_batch = maxcapacity_batch;
                m_maxsize = maxsize;

                try
                {
                    m_buf.reallocate(maxcapacity, os_nt * sv_nt, m_term_batch_size, m_max_term, maxcapacity_batch);
                    m_buf.resize(1, maxsize);
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to reallocate internal buffers required for the ALS environment");
                }

                CALL_AND_HANDLE(env.construct_topology(A), "Failed to construct the topology of the ALS environment tree.");

                for (auto z : zip(env, A))
                {
                    auto &envnode = std::get<0>(z);
                    const auto &a = std::get<1>(z);
                    size_type node_index = a.id();

                    size_type nt = expr.als_nterms();
                    envnode().resize(nt);

                    size_type ti = 0;
                    expr.als_for_each_term([&](const ttnExpressionTermBase<T, backend> &term)
                                            {
                        size_type real_nterms = term.als_nterms(node_index);
                        size_type ket_hrank = term.als_ket_hrank(node_index);
                        auto &blk = envnode()[ti];
                        CALL_AND_RETHROW(blk.resize(real_nterms));

                        CALL_AND_RETHROW(blk.set_reserve_ceiling(a.maxhrank(true) * ket_hrank));
                        CALL_AND_RETHROW(blk.reallocate_matrices(a().hrank_reserve() * ket_hrank));
                        CALL_AND_RETHROW(blk.resize_matrices(a.hrank(), ket_hrank));
                        CALL_AND_RETHROW(blk.store_identity());
                        ++ti; });
                }
                env.root()().initialise_root();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the ALS environment");
            }
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing als environment.");
#endif
            CALL_AND_HANDLE(m_buf.clear(), "Failed to clear als environment object.");
            m_maxsize = 0;
            m_maxcapacity = 0;
        }

        inline void update_env_down(const environment_type &expr, const hnode &_a1, node_type &_h)
        {
#ifdef TRACE_LOG
            logging::trace("updating all mean field terms in the als environment.");
#endif
            size_type node_index = _h.id();
            size_type ti = 0;
            expr.als_for_each_term([&](ttnExpressionTermBase<T, backend> &term)
                                    {
                als_env_slice<T, backend> slice(_h, ti);
                CALL_AND_HANDLE(term.als_update_env_down(node_index, _a1, slice, m_buf), "Failed to evaluate ALS environment mean field update.");
                ++ti; });
        }

        inline void update_env_up(const environment_type &expr, const hnode &_a1, node_type &_h, bool /*force_update*/ = true)
        {
#ifdef TRACE_LOG
            logging::trace("updating all single particle terms in the als environment.");
#endif
            size_type node_index = _h.id();
            size_type ti = 0;
            expr.als_for_each_term([&](ttnExpressionTermBase<T, backend> &term)
                                    {
                als_env_slice<T, backend> slice(_h, ti);
                CALL_AND_HANDLE(term.als_update_env_up(node_index, _a1, slice, m_buf), "Failed to evaluate ALS environment single particle update.");
                ++ti; });
        }

        // Re-size the environment's working buffers for a state whose nodes have
        // grown since initialise().  See sop_environment::grow_to_fit.
        void grow_to_fit(const ttn_type &A, const typename buffer_type::capacity_summary &s)
        {
            (void)A;
            bool grown = false;
            if (s.maxcapacity > m_maxcapacity || s.max_term > m_max_term)
            {
                if (s.maxcapacity > m_maxcapacity)
                {
                    m_maxcapacity = s.maxcapacity;
                }
                if (s.max_term > m_max_term)
                {
                    m_max_term = s.max_term;
                }
                CALL_AND_HANDLE(m_buf.reallocate(m_maxcapacity, m_opsum_nthreads * m_set_var_nthreads, m_term_batch_size, m_max_term, m_maxcapacity_batch), "Failed to grow the internal buffers of the ALS environment.");
                grown = true;
            }
            if (s.maxsize > m_maxsize)
            {
                m_maxsize = s.maxsize;
                grown = true;
            }
            if (grown)
            {
                CALL_AND_HANDLE(m_buf.resize(1, m_maxsize), "Failed to reshape the internal buffers of the ALS environment.");
            }
        }

        // the sizing basis resolved by the last initialise().  See m_sizing_full.
        bool sizing_full() const { return m_sizing_full; }

        // As sum_of_product_operator_env::term_batch_size()/set_term_batch_size():
        // the setter takes effect immediately (a synchronous buffer reallocate
        // when the environment is already initialised) rather than being
        // deferred to the next grow_to_fit poll.
        size_type term_batch_size() const { return m_term_batch_size; }

        void set_term_batch_size(size_type batch)
        {
            m_term_batch_size = batch < 1 ? 1 : batch;
            if (m_maxcapacity > 0 || m_maxsize > 0)
            {
                CALL_AND_HANDLE(m_buf.reallocate(m_maxcapacity, m_opsum_nthreads * m_set_var_nthreads, m_term_batch_size, m_max_term, m_maxcapacity_batch), "Failed to reallocate the term-batch buffers to the new term_batch_size.");
            }
        }

        const buffer_type &buffer() const { return m_buf; }
        buffer_type &buffer() { return m_buf; }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("opsum_nthreads", m_opsum_nthreads)), "Failed to serialise ALS environment.  Failed to serialise opsum nthreads.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("setvar_nthreads", m_set_var_nthreads)), "Failed to serialise ALS environment.  Failed to serialise set var nthreads.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxcapacity", m_maxcapacity)), "Failed to serialise ALS environment.  Failed to serialise max capacity.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxsize", m_maxsize)), "Failed to serialise ALS environment.  Failed to serialise max size.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("opsum_nthreads", m_opsum_nthreads)), "Failed to serialise ALS environment.  Failed to serialise opsum nthreads.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("setvar_nthreads", m_set_var_nthreads)), "Failed to serialise ALS environment.  Failed to serialise set var nthreads.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxcapacity", m_maxcapacity)), "Failed to serialise ALS environment.  Failed to serialise max capacity.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxsize", m_maxsize)), "Failed to serialise ALS environment.  Failed to serialise max size.");
            // No format change for the lazy allocation feature, and the sizing basis
            // is deliberately not archived - the first prepare_environment after a
            // load reconciles the buffers through sweeping_algorithm::grow_to_fit.
            // See sop_environment::load.
        }
#endif
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_ENVIRONMENT_ALS_ENV_HPP_
