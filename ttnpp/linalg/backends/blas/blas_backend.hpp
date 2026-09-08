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

#ifndef PYTTN_LINALG_BACKENDS_BLAS_BACKEND_HPP_
#define PYTTN_LINALG_BACKENDS_BLAS_BACKEND_HPP_

#include "../../linalg_forward_decl.hpp"
#include "../../utils/linalg_utils.hpp"
#include "../backend.hpp"

#ifdef USE_LIBXSMM
#include <libxsmm.h>
#endif

#include "extended_blas_functions.hpp"
#include "blas_wrapper.hpp"
#include "mkl_wrapper.hpp"
#include "lapack_wrapper.hpp"
#include <common/omp.hpp>
#include <random>
#include <vector>
#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>

// Functions for accessing blas thread numbers
#if defined(__GNUC__) && !defined(_WIN32)
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
extern "C" void goto_set_num_threads(int) __attribute__((weak));
extern "C" void bli_thread_set_num_threads(long) __attribute__((weak));
#define PYTTN_WEAK_OPENBLAS_thread_CONTROL 1
#define PYTTN_WEAK_BLIS_thread_CONTROL 1
#endif

// fix up the const correctness here
namespace linalg
{
    namespace detail
    {
        // Set the thread count of whichever BLAS implementation is actually linked
        inline void vendor_set_num_threads(int n)
        {
            if (n < 1){n = 1;}
#ifdef USE_MKL
            mkl_set_num_threads(n);
#endif
#ifdef PYTTN_WEAK_OPENBLAS_thread_CONTROL
            if (openblas_set_num_threads){openblas_set_num_threads(n);}
            else if (goto_set_num_threads){goto_set_num_threads(n);}
#endif
#ifdef PYTTN_WEAK_BLIS_thread_CONTROL
            if (bli_thread_set_num_threads){bli_thread_set_num_threads(static_cast<long>(n));}
#endif
            (void)n;
        }
    } // namespace detail

    class blas_backend : public backend_base
    {
    public:
        using size_type = std::size_t;
        using blas_int_type = blas::blas_int_type;
        using int_type = blas_int_type;
        using index_type = blas_int_type;
#ifndef USE_MKL
        using select_type = bool;
#else
        using select_type = blas_int_type;
#endif

        static inline std::string label() { return std::string("blas"); }

        // The thread count BLAS itself is asked to use
        static constexpr size_type default_nthreads = 1;

        static constexpr size_type default_internal_dispatch_nthreads = 1;

    protected:
        static constexpr bool default_batchpar = false;

        static void synchronise(){}

        static size_type &nthreads()
        {
            static size_type _nthreads = default_nthreads;
            return _nthreads;
        }

        static size_type &internal_dispatch_nthreads()
        {
            static size_type _internal_dispatch_nthreads = default_internal_dispatch_nthreads;
            return _internal_dispatch_nthreads;
        }

        static bool &batchpar()
        {
            static bool _batchpar;
            return _batchpar;
        }

    public:
        static void initialise()
        {
            initialise(default_nthreads, default_batchpar);

        }
        static void initialise(size_type _nthreads, bool _batchpar)
        {
#ifdef USE_LIBXSMM
            libxsmm_init(void);
#endif
            set_num_threads(_nthreads);
            batchpar() = _batchpar;
        }

        // Blas thread counter
        static void set_num_threads(size_type _nthreads)
        {
            nthreads() = _nthreads;
            detail::vendor_set_num_threads(static_cast<int>(_nthreads));
        }
        static size_type get_num_threads() { return nthreads(); }

        static void set_blas_num_threads(size_type _nthreads)
        {
            set_num_threads(_nthreads < size_type(1) ? size_type(1) : _nthreads);
        }
        static size_type get_blas_num_threads() { return get_num_threads(); }

        // OpenMP width usde by parallel dispatch here
        static void set_internal_dispatch_num_threads(size_type _nthreads)
        {
            internal_dispatch_nthreads() = (_nthreads < size_type(1) ? size_type(1) : _nthreads);
        }
        static size_type get_internal_dispatch_num_threads() { return internal_dispatch_nthreads(); }

        // Collapse blas to single thread in this region
        class scoped_single_thread
        {
        public:
            scoped_single_thread() : m_prev(blas_backend::get_blas_num_threads()), m_engaged(m_prev > size_type(1))
            {
                if (m_engaged)
                {
                    blas_backend::set_blas_num_threads(size_type(1));
                }
            }
            ~scoped_single_thread()
            {
                if (m_engaged)
                {
                    blas_backend::set_blas_num_threads(m_prev);
                }
            }
            scoped_single_thread(const scoped_single_thread &) = delete;
            scoped_single_thread &operator=(const scoped_single_thread &) = delete;

        private:
            size_type m_prev;
            bool m_engaged;
        };

        static bool is_initialised() { return true; }

        static void destroy()
        {
#ifdef USE_LIBXSMM
            libxsmm_finalize(void);
#endif
        }

        template <typename Function>
        static void parallel_for(size_type nitems, size_type requested_nthreads, size_type worker_group, Function &&function)
        {
            parallel_for(nitems, requested_nthreads, worker_group, size_type(0), std::forward<Function>(function));
        }

        // parallel for but with chunking
        template <typename Function>
        static void parallel_for(size_type nitems, size_type requested_nthreads, size_type worker_group, size_type chunk_hint, Function &&function)
        {
            const size_type requested = std::max<size_type>(size_type(1), requested_nthreads);
            // consumed by the schedule clause below; unused in the serial fallback.
            const size_type chunk = std::max<size_type>(size_type(1), chunk_hint);
            (void)chunk;

#ifdef USE_OPENMP
            const size_type effective_nthreads = std::min(requested, nitems);
            if (effective_nthreads > size_type(1) && nitems > size_type(1))
            {
                std::exception_ptr first_exception;
                std::atomic<bool> failed(false);
                auto &&f = function;

                scoped_single_thread blas_guard;

#pragma omp parallel for num_threads(effective_nthreads) default(shared) schedule(dynamic, chunk)
                for (size_type i = 0; i < nitems; ++i)
                {
                    if (failed.load(std::memory_order_acquire))
                    {
                        continue;
                    }
                    try
                    {
                        f(i, static_cast<size_type>(omp_get_thread_num()) + worker_group * requested);
                    }
                    catch (...)
                    {
#pragma omp critical(pyttn_blas_backend_parallel_for_exception)
                        {
                            if (!first_exception)
                            {
                                first_exception = std::current_exception();
                            }
                            failed.store(true, std::memory_order_release);
                        }
                    }
                }
                if (first_exception)
                {
                    std::rethrow_exception(first_exception);
                }
                return;
            }
#endif
            const size_type worker = worker_group * requested;
            for (size_type i = 0; i < nitems; ++i)
            {
                std::invoke(function, i, worker);
            }
        }

    public:
        using transform_type = char;
        static constexpr transform_type op_n = 'N';
        static constexpr transform_type op_t = 'T';
        static constexpr transform_type op_h = 'C';
        static constexpr transform_type op_c = 'I';

    };

    template <>
    struct traits<blas_backend>
    {
        using size_type = std::size_t;
        using int_type = blas::blas_int_type;
        using index_type = int_type;
        using transform_type = char;
        static inline std::string label() { return std::string("blas"); }
    };

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_BLAS_BACKEND_HPP_
