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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_BACKEND_HPP_
#define PYTTN_LINALG_BACKENDS_CUDA_BACKEND_HPP_

#include "../../linalg_forward_decl.hpp"
#include "../../utils/linalg_utils.hpp"
#include "../../../common/exception_handling.hpp"
#include "../../../common/omp.hpp"
#include "../backend.hpp"
#include "../compute_scope.hpp"
#include "../blas/blas_backend.hpp"
#include "cuda_environment.hpp"

#include <array>
#include <atomic>
#include <exception>
#include <iostream>
#include <vector>
#include <tuple>
#include <utility>
#include <type_traits>
#include <string>
#include <algorithm>
#include <functional>

namespace linalg
{
    enum class cuda_transform_type : uint8_t {n, t, h, c};
    enum class eig_mode : uint8_t {no_vectors, vectors};
    enum class fill_mode : uint8_t {upper, lower};


    class cuda_backend : public backend_base
    {
    public:
        using size_type = typename cuda_environment::size_type;
        using index_type = typename cuda_environment::index_type;
        using int_type = index_type;
        using transform_type = cuda_transform_type;
        static constexpr transform_type op_n = cuda_transform_type::n;
        static constexpr transform_type op_t = cuda_transform_type::t;
        static constexpr transform_type op_h = cuda_transform_type::h;
        static constexpr transform_type op_c = cuda_transform_type::c;

    protected:
        static void clean_up_ones();
        static void initialise_empty_ones_buffers();
        
    public:
        /*
         * Functions for handling environment properties of the backend
         */
        static cuda_environment &environment();
        static bool is_initialised();
        // Whether the environment exists and is initialised, without creating or initialising it: safe from thread local destructors
        // that may run at process exit after the environment has been destroyed.
        static bool is_live() noexcept;

        // the initialisation routines for the cuda_backend are not thread safe.
        static void initialise(cuda_environment &&env);
        static void initialise(size_type device_id = 0, size_type nstreams = 1, bool non_blocking_streams = false);
        static void destroy();
        static void synchronise();
        static void set_cublas_stream();
        static bool non_blocking_streams();

        static size_type nstreams();

        static constexpr size_type default_internal_dispatch_nthreads = 1;
        static size_type &internal_dispatch_nthreads()
        {
            static size_type _internal_dispatch_nthreads = default_internal_dispatch_nthreads;
            return _internal_dispatch_nthreads;
        }
        static void set_internal_dispatch_num_threads(size_type _nthreads)
        {
            internal_dispatch_nthreads() = (_nthreads < size_type(1) ? size_type(1) : _nthreads);
        }
        static size_type get_internal_dispatch_num_threads() { return internal_dispatch_nthreads(); }

        static size_type stream_id();
        static void set_stream_id(size_type id);
        static void reset_stream_id();

        class stream_scope
        {
        public:
            explicit stream_scope(size_type id) : m_previous(cuda_backend::stream_id())
            {
                cuda_backend::set_stream_id(id);
            }
            stream_scope(const stream_scope &) = delete;
            stream_scope &operator=(const stream_scope &) = delete;
            ~stream_scope() { cuda_backend::set_stream_id(m_previous); }

        private:
            size_type m_previous;
        };

        static std::ostream &device_properties(std::ostream &out);

        // Bind independent work items to different streams.  
        template <typename Function>
        static void parallel_for(size_type nitems, size_type requested_nthreads, size_type worker_group, Function &&function)
        {
            parallel_for(nitems, requested_nthreads, worker_group, size_type(0), std::forward<Function>(function));
        }

        template <typename Function>
        static void parallel_for(size_type nitems, size_type requested_nthreads, size_type worker_group, size_type chunk_hint, Function &&function)
        {
            //worker threads run on the side of the caller's computeScope
            const compute_side side = computeScope::active_compute_side();
            if (side == compute_side::host)
            {
                blas_backend::parallel_for(nitems, requested_nthreads, worker_group, chunk_hint,
                    [&](size_type i, size_type worker)
                    {
                        cuda_backend::environment().ensure_worker_device();
                        computeScope inherited(side);
                        std::invoke(function, i, worker);
                    });
                return;
            }
            const size_type requested = std::max<size_type>(size_type(1), requested_nthreads);
            const size_type effective_streams = std::min({requested, nstreams(), nitems});

            if (effective_streams <= size_type(1) || nitems <= size_type(1))
            {
                const size_type worker = worker_group * requested;
                for (size_type i = 0; i < nitems; ++i)
                {
                    std::invoke(function, i, worker);
                }
                return;
            }

#ifdef USE_OPENMP
            std::exception_ptr first_exception;
            std::atomic<bool> failed(false);
            auto &&f = function;

#pragma omp parallel num_threads(effective_streams) default(shared)
            {
                const size_type tid = static_cast<size_type>(omp_get_thread_num());
                const size_type worker = worker_group * requested + tid;
                cuda_backend::environment().set_device();
                stream_scope scope(worker);
                computeScope inherited(side);
                PYTTN_PARALLEL_BODY();

#pragma omp for schedule(dynamic)
                for (size_type i = 0; i < nitems; ++i)
                {
                    if (failed.load(std::memory_order_acquire))
                    {
                        continue;
                    }
                    try
                    {
                        std::invoke(f, i, worker);
                    }
                    catch (...)
                    {
#pragma omp critical(pyttn_cuda_backend_parallel_for_exception)
                        {
                            if (!first_exception)
                            {
                                first_exception = std::current_exception();
                            }
                            failed.store(true, std::memory_order_release);
                        }
                    }
                }
            }
            synchronise();
            if (first_exception)
            {
                std::rethrow_exception(first_exception);
            }
            return;
#else
            for (size_type i = 0; i < nitems; ++i)
            {
                const size_type worker = worker_group * requested + (i % effective_streams);
                stream_scope scope(worker);
                std::invoke(function, i, worker);
            }
            synchronise();
            return;
#endif
        }

        // f(slot) for every slot in [0, nslots), the slots scheduled dynamically onto at most nthreads threads.  On the device slot s
        // runs on stream s % nstreams() with at most one thread per stream, and the streams are synchronised at the end.
        template <typename Function>
        static void parallel_slots(size_type nslots, size_type nthreads, Function &&f)
        {
            const compute_side side = computeScope::active_compute_side();
            const bool device = side == compute_side::device;
            const size_type streams = device ? nstreams() : size_type(1);
            const size_type nthr = std::min(std::max<size_type>(nthreads, 1), device ? streams : nthreads);
            blas_backend::parallel_for(nslots, nthr, size_type(0), size_type(1), [&](size_type s, size_type)
            {
                cuda_backend::environment().ensure_worker_device();
                computeScope inherited(side);
                stream_scope scope(device ? s % streams : stream_id());
                std::invoke(f, s);
            });
            if (device && streams > 1 && nslots > 1){synchronise();}
        }
    }; // cuda_backend

    template <>
    struct traits<cuda_backend>
    {
        using size_type = typename cuda_environment::size_type;
        using index_type = typename cuda_environment::index_type;
        using int_type = index_type;
        using transform_type = cuda_transform_type;
        static inline std::string label() { return std::string("cuda"); }
    };

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_BACKEND_HPP_//
