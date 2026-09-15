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
#include "../residency_types.hpp"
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

        // Bind independent work items to different streams.  Mirrors
        // blas_backend::parallel_for: when OpenMP is available and more than one
        // stream/item is in play, N host threads issue on N distinct streams
        // concurrently (each host thread setting its own thread-local stream via
        // stream_scope).  This is what lets the ~6.9us/launch host cost be paid
        // by several threads at once rather than a single round-robin issuer.
        template <typename Function>
        static void parallel_for(size_type nitems, size_type requested_nthreads, size_type worker_group, Function &&function)
        {
            parallel_for(nitems, requested_nthreads, worker_group, size_type(0), std::forward<Function>(function));
        }

        template <typename Function>
        static void parallel_for(size_type nitems, size_type requested_nthreads, size_type worker_group, size_type chunk_hint, Function &&function)
        {
            const auto node_scope = residency::scope_storage<cuda_backend>();
            if (node_scope.side == residency::preference::host)
            {
                // CPU work uses the same worker mapping and BLAS thread guard
                // as the native host backend, independently of GPU stream count.
                blas_backend::parallel_for(nitems, requested_nthreads, worker_group, chunk_hint,
                    [&](size_type i, size_type worker)
                    {
                        // Cold accesses and temporary allocations may still use
                        // CUDA. Bind each environment-owned worker when needed.
                        cuda_backend::environment().ensure_worker_device();
                        residency::inherited_side_scope<cuda_backend> inherited(node_scope);
                        std::invoke(function, i, worker);
                    });
                return;
            }
            const size_type requested = std::max<size_type>(size_type(1), requested_nthreads);
            // A worker may only run concurrently with another worker if it owns a
            // distinct stream, and hence a distinct cuBLAS / cuSOLVER / cuSPARSE
            // handle: those handles are per-stream and are NOT safe to share
            // between host threads.  So the number of concurrent host threads is
            // capped by the number of streams the environment owns.  With one
            // stream this collapses to the single-threaded fast path below.
            const size_type effective_streams = std::min({requested, nstreams(), nitems});

            if (effective_streams <= size_type(1) || nitems <= size_type(1))
            {
                // Single-worker / single-stream fast path: byte-identical to the
                // historical behaviour.  Work runs on the caller's current stream
                // and every item is tagged with the same worker id.  No implicit
                // synchronisation is added here (matching the prior fast path).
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
                // Deterministic worker -> (stream, engine, scratch) mapping:
                //   worker = worker_group * requested + omp_get_thread_num()
                // The worker id is BOTH the stream index issued on (via
                // stream_scope, which sets this host thread's thread-local current
                // stream) and the index a caller uses to select its per-worker
                // decomposition engine / scratch.  It is identical to
                // blas_backend's mapping, so a dispatched lambda sees the same
                // worker semantics on either backend.  Since
                // effective_streams <= nstreams(), for worker_group == 0 every
                // concurrent thread's worker id is a distinct valid stream index;
                // a caller using worker_group > 0 must keep
                // worker_group*requested + effective_streams <= nstreams().
                const size_type tid = static_cast<size_type>(omp_get_thread_num());
                const size_type worker = worker_group * requested + tid;
                // A freshly spawned OpenMP host thread defaults to device 0; make
                // sure it targets the environment's device before issuing work.
                cuda_backend::environment().set_device();
                stream_scope scope(worker);
                residency::inherited_side_scope<cuda_backend> inherited(node_scope);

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
            // No OpenMP: preserve the historical single-host-thread round robin
            // over streams so behaviour is unchanged when threading is disabled.
            for (size_type i = 0; i < nitems; ++i)
            {
                const size_type sid = worker_group + (i % effective_streams);
                stream_scope scope(sid);
                std::invoke(function, i, sid);
            }
            synchronise();
            return;
#endif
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
