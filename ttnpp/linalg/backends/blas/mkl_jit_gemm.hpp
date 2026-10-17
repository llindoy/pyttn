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

#ifndef PYTTN_LINALG_BACKENDS_BLAS_MKL_JIT_GEMM_HPP_
#define PYTTN_LINALG_BACKENDS_BLAS_MKL_JIT_GEMM_HPP_

// Small matrix fast path of the blas backend's gemm
#include <algorithm>
#include <atomic>
#include <common/force_inline.hpp>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef USE_MKL
#ifndef MKL_Complex8
#define MKL_Complex8 std::complex<float>
#endif
#ifndef MKL_Complex16
#define MKL_Complex16 std::complex<double>
#endif
#include "mkl_types.h"
#include "mkl.h"
#endif

//TODO: Simplify this file significantly. Remove the environment variable based configuration of small gemm, it should be on by default. 

namespace linalg
{
    namespace small_gemm
    {
        // Default size for using MKL jit
        static constexpr std::size_t default_max_work = 32768;

        namespace detail
        {
            struct global_state
            {
                std::atomic<std::size_t> gate{0}; // max_work when enabled, else 0
                std::atomic<bool> enabled{false};
                std::atomic<std::size_t> max_work{default_max_work};

                global_state()
                {
#ifdef USE_MKL
                    bool on = true;
                    if (const char *e = std::getenv("PYTTN_SMALL_GEMM"))
                    {
                        on = !(e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F');
                    }
                    if (const char *e = std::getenv("PYTTN_SMALL_GEMM_MAX_WORK"))
                    {
                        max_work.store(static_cast<std::size_t>(std::strtoull(e, nullptr, 10)));
                    }
                    enabled.store(on);
                    update_gate();
#endif
                }
                void update_gate() { gate.store(enabled.load() ? max_work.load() : std::size_t(0)); }
            };

            inline global_state &state()
            {
                static global_state *s = new global_state();
                return *s;
            }
        } // namespace detail

        // Whether this build has the fast path at all.
        inline bool available()
        {
#ifdef USE_MKL
            return true;
#else
            return false;
#endif
        }

        inline bool enabled() { return available() && detail::state().enabled.load(); }
        inline void set_enabled(bool on)
        {
            auto &s = detail::state();
            s.enabled.store(on && available());
            s.update_gate();
        }

        // The largest M*N*K the fast path serves.
        inline std::size_t max_work() { return detail::state().max_work.load(); }

        // Whether a product of this M*N*K is served by the fast path (enabled and inside the gate).
        inline bool serves(std::size_t work) { return work != 0 && work <= detail::state().gate.load(std::memory_order_relaxed); }
        inline void set_max_work(std::size_t work)
        {
            auto &s = detail::state();
            s.max_work.store(work);
            s.update_gate();
        }

#ifdef USE_MKL
        namespace detail
        {
            template <typename T>
            struct jit_traits;
            // alpha and beta go to the real kernels by value and to the complex ones by address (REF)
#define PYTTN_JIT_TRAITS(T, x, cplx, REF)                                                                                                                                                 \
    template <>                                                                                                                                                                           \
    struct jit_traits<T>                                                                                                                                                                  \
    {                                                                                                                                                                                     \
        static constexpr bool is_complex = cplx;                                                                                                                                          \
        using kernel_type = x##gemm_jit_kernel_t;                                                                                                                                         \
        static mkl_jit_status_t create(void **j, MKL_TRANSPOSE ta, MKL_TRANSPOSE tb, MKL_INT m, MKL_INT n, MKL_INT k, const T &alpha, MKL_INT lda, MKL_INT ldb, const T &beta, MKL_INT ldc) \
        {                                                                                                                                                                                 \
            return mkl_jit_create_##x##gemm(j, MKL_COL_MAJOR, ta, tb, m, n, k, REF alpha, lda, ldb, REF beta, ldc);                                                                       \
        }                                                                                                                                                                                 \
        static kernel_type get(void *j) { return mkl_jit_get_##x##gemm_ptr(j); }                                                                                                          \
    };
            PYTTN_JIT_TRAITS(float, s, false, )
            PYTTN_JIT_TRAITS(double, d, false, )
            PYTTN_JIT_TRAITS(std::complex<float>, c, true, &)
            PYTTN_JIT_TRAITS(std::complex<double>, z, true, &)
#undef PYTTN_JIT_TRAITS

            // 0, 1, 2 for N, T, C and 3 for anything the kernels do not serve.
            inline unsigned op_code(char op)
            {
                switch (op)
                {
                case 'N':
                case 'n':
                    return 0;
                case 'T':
                case 't':
                    return 1;
                case 'C':
                case 'c':
                    return 2;
                default:
                    return 3;
                }
            }

            // The JIT kernels of one thread for one value type: an open addressing table keyed by
            // the shape, the two ops, beta in {0, 1}, the three leading dimensions and the bits of
            // alpha, all of which MKL bakes into a kernel.  A kernel takes tens of microseconds to
            // create and tens of kilobytes to hold, against well under a microsecond saved per
            // product, so:
            //  - a key earns its kernel on its admit-th sighting, counted approximately in a small
            //    array of saturating counters indexed by the hash of the key;
            //  - a key MKL declines stays in the table with a null kernel, so it is asked for once;
            //  - keys with alpha != 1 are confined to half of the table, so that a stream of
            //    distinct coefficients cannot crowd out the unit alpha kernels;
            //  - a full table is emptied and refilled with the keys then in use (the shapes of an
            //    adaptive calculation drift), but only once its kernels have served hits_per_kernel
            //    products each on average; until then new keys go to the standard call.
            template <typename T>
            class kernel_cache
            {
            public:
                using kernel_type = typename jit_traits<T>::kernel_type;
                static constexpr std::size_t nslots = 8192;     // power of two
                static constexpr std::size_t max_entries = 4096;
                static constexpr std::size_t max_scaled = 2048; // entries with alpha != 1
                static constexpr std::uint64_t hits_per_kernel = 1024;
                static constexpr std::size_t nsightings = 16384; // power of two
                static constexpr std::uint8_t admit = 32;

                static PYTTN_FORCE_INLINE kernel_cache &local()
                {
                    static thread_local kernel_cache cache;
                    return cache;
                }

                kernel_cache() = default;
                ~kernel_cache() { clear(); }
                kernel_cache(const kernel_cache &) = delete;
                kernel_cache &operator=(const kernel_cache &) = delete;

                // Returns false, with C untouched, when the product is left to the standard gemm.
                PYTTN_FORCE_INLINE bool run(char TRANSA, char TRANSB, MKL_INT M, MKL_INT N, MKL_INT K, const T &ALPHA, const T *A, MKL_INT LDA, const T *B, MKL_INT LDB, const T &BETA, T *C, MKL_INT LDC)
                {
                    unsigned opa = op_code(TRANSA), opb = op_code(TRANSB);
                    if (!jit_traits<T>::is_complex)
                    {
                        // the real kernels are only offered as N and T
                        opa = (opa == 2 ? 1 : opa);
                        opb = (opb == 2 ? 1 : opb);
                    }
                    const bool beta_one = (BETA == T(1));
                    if (!(beta_one || BETA == T(0)))
                    {
                        return false;
                    }
                    // anything MKL would reject is left to the standard call, which reports it as before
                    if (opa == 3 || opb == 3 || ((M | N | K) >> 16) != 0 || ((LDA | LDB | LDC) >> 21) != 0 ||
                        LDA < (opa == 0 ? M : K) || LDB < (opb == 0 ? K : N) || LDC < M)
                    {
                        return false;
                    }
                    key_type key;
                    key.a = static_cast<std::uint64_t>(M) | (static_cast<std::uint64_t>(N) << 16) | (static_cast<std::uint64_t>(K) << 32) |
                            (static_cast<std::uint64_t>(opa) << 48) | (static_cast<std::uint64_t>(opb) << 50) | (static_cast<std::uint64_t>(beta_one) << 52);
                    key.b = static_cast<std::uint64_t>(LDA) | (static_cast<std::uint64_t>(LDB) << 21) | (static_cast<std::uint64_t>(LDC) << 42);
                    std::memcpy(key.alpha, &ALPHA, sizeof(T));

                    entry *e = m_last;
                    if (e == nullptr || !(e->key == key))
                    {
                        e = find(key, ALPHA, BETA, opa, opb, M, N, K, LDA, LDB, LDC);
                        if (e == nullptr)
                        {
                            return false;
                        }
                        m_last = e;
                    }
                    if (e->kernel == nullptr)
                    {
                        return false;
                    }
                    e->kernel(e->jitter, const_cast<T *>(A), const_cast<T *>(B), C);
                    ++m_hits;
                    return true;
                }

            private:
                struct key_type
                {
                    std::uint64_t a = 0, b = 0;
                    std::uint64_t alpha[2] = {0, 0};
                    bool operator==(const key_type &o) const { return a == o.a && b == o.b && alpha[0] == o.alpha[0] && alpha[1] == o.alpha[1]; }
                };
                struct entry
                {
                    key_type key; // key.a == 0 marks an empty slot
                    void *jitter = nullptr;
                    kernel_type kernel = nullptr;
                };

                void clear()
                {
                    for (auto &e : m_table)
                    {
                        if (e.jitter != nullptr)
                        {
                            mkl_jit_destroy(e.jitter);
                        }
                        e = entry();
                    }
                    std::fill(m_sightings.begin(), m_sightings.end(), std::uint8_t(0));
                    m_last = nullptr;
                    m_entries = m_scaled = 0;
                    m_hits = 0;
                }

                // The entry of a key, created once the key is admitted; null while it is not.
                entry *find(const key_type &key, const T &ALPHA, const T &BETA, unsigned opa, unsigned opb, MKL_INT M, MKL_INT N, MKL_INT K, MKL_INT LDA, MKL_INT LDB, MKL_INT LDC)
                {
                    if (m_table.empty())
                    {
                        m_table.resize(nslots);
                        m_sightings.resize(nsightings);
                    }
                    std::uint64_t h = key.a * 0x9E3779B97F4A7C15ull;
                    h = (h ^ key.b) * 0xC2B2AE3D27D4EB4Full;
                    h = (h ^ key.alpha[0]) * 0x9E3779B97F4A7C15ull;
                    h = (h ^ key.alpha[1]) * 0xC2B2AE3D27D4EB4Full;
                    std::size_t i = static_cast<std::size_t>(h >> 40) & (nslots - 1);
                    for (;; i = (i + 1) & (nslots - 1))
                    {
                        entry &e = m_table[i];
                        if (e.key == key)
                        {
                            return &e;
                        }
                        if (e.key.a == 0)
                        {
                            std::uint8_t &seen = m_sightings[static_cast<std::size_t>(h >> 20) & (nsightings - 1)];
                            if (seen + 1 < admit)
                            {
                                ++seen;
                                return nullptr;
                            }
                            const bool scaled = !(ALPHA == T(1));
                            if (m_entries >= max_entries || (scaled && m_scaled >= max_scaled))
                            {
                                if (m_hits < hits_per_kernel * m_entries)
                                {
                                    return nullptr;
                                }
                                clear();
                                return find(key, ALPHA, BETA, opa, opb, M, N, K, LDA, LDB, LDC);
                            }
                            static constexpr MKL_TRANSPOSE ops[3] = {MKL_NOTRANS, MKL_TRANS, MKL_CONJTRANS};
                            void *jitter = nullptr;
                            const mkl_jit_status_t status = jit_traits<T>::create(&jitter, ops[opa], ops[opb], M, N, K, ALPHA, LDA, LDB, BETA, LDC);
                            e.key = key;
                            ++m_entries;
                            m_scaled += (scaled ? 1 : 0);
                            if (status == MKL_JIT_SUCCESS && jitter != nullptr)
                            {
                                e.jitter = jitter;
                                e.kernel = jit_traits<T>::get(jitter);
                            }
                            else
                            {
                                // MKL_NO_JIT hands back a jitter wrapping the standard gemm, which is released
                                if (status == MKL_NO_JIT && jitter != nullptr)
                                {
                                    mkl_jit_destroy(jitter);
                                }
                            }
                            return &e;
                        }
                    }
                }

                std::vector<entry> m_table;
                std::vector<std::uint8_t> m_sightings;
                entry *m_last = nullptr;
                std::size_t m_entries = 0, m_scaled = 0;
                std::uint64_t m_hits = 0; // since the table was last emptied
            };
        } // namespace detail

        // Evaluate C = ALPHA op(A) op(B) + BETA C with a JIT kernel when the product is inside the
        // gate.  Returns false, with C untouched, when the caller must make the standard call.
        template <typename T>
        PYTTN_FORCE_INLINE bool try_gemm(char TRANSA, char TRANSB, MKL_INT M, MKL_INT N, MKL_INT K, const T &ALPHA, const T *A, MKL_INT LDA, const T *B, MKL_INT LDB, const T &BETA, T *C, MKL_INT LDC)
        {
            // an empty product wraps to the largest value, a closed gate is zero: both go to the standard call
            const std::size_t work = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
            if (work - 1 >= detail::state().gate.load(std::memory_order_relaxed))
            {
                return false;
            }
            return detail::kernel_cache<T>::local().run(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC);
        }

        // A strided batch of products of the same shape.  The gate is checked and the per thread cache is looked up once
        // for the batch; each product is then offered to the cache exactly as try_gemm would, and fallback(i) evaluates the
        // products it declines.  Returns false, touching nothing, when the batch is outside the gate.
        template <typename T, typename F>
        PYTTN_FORCE_INLINE bool try_gemm_batched(char TRANSA, char TRANSB, MKL_INT M, MKL_INT N, MKL_INT K, const T &ALPHA, const T *A, MKL_INT LDA, std::size_t strideA,
                                                 const T *B, MKL_INT LDB, std::size_t strideB, const T &BETA, T *C, MKL_INT LDC, std::size_t strideC, std::size_t count, F &&fallback)
        {
            const std::size_t work = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
            if (work - 1 >= detail::state().gate.load(std::memory_order_relaxed))
            {
                return false;
            }
            auto &cache = detail::kernel_cache<T>::local();
            for (std::size_t i = 0; i < count; ++i)
            {
                if (!cache.run(TRANSA, TRANSB, M, N, K, ALPHA, A + i * strideA, LDA, B + i * strideB, LDB, BETA, C + i * strideC, LDC)){fallback(i);}
            }
            return true;
        }
#endif // USE_MKL

    } // namespace small_gemm
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_BLAS_MKL_JIT_GEMM_HPP_
