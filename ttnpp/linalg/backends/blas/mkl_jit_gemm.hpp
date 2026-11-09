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

// Small matrix fast path of the blas backend's gemm: MKL JIT kernels for products with M*N*K <= max_work
#ifdef USE_MKL
#include <algorithm>
#include <common/force_inline.hpp>
#include <common/hash.hpp>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <cstring>
#include <vector>

#ifndef MKL_Complex8
#define MKL_Complex8 std::complex<float>
#endif
#ifndef MKL_Complex16
#define MKL_Complex16 std::complex<double>
#endif
#include "mkl_types.h"
#include "mkl.h"

namespace linalg
{
    namespace small_gemm
    {
        // The largest M*N*K served by the JIT kernels
        static constexpr std::size_t max_work = 32768;

        // Whether a product of this M*N*K is served by the fast path
        constexpr bool serves(std::size_t work) { return work != 0 && work <= max_work; }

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

            // The JIT kernels alive in the process.  Each holds about two memory maps and the caches are per thread, so without a bound over
            // all threads 32 threads exhaust the process's memory maps (vm.max_map_count, 65530 by default) and MKL crashes making the next
            // kernel; past the bound a product without a kernel is left to the standard gemm.
            inline std::atomic<std::size_t> &live_kernels() { static std::atomic<std::size_t> n{0}; return n; }
            static constexpr std::size_t max_live_kernels = 16384;

            // A kernel cache for storing MKL JIT kernels for small matrix multiplication, in two generations: a full current generation
            // becomes the previous one, whose kernels a later product moves back to the current generation and which is otherwise
            // released at the next turnover, so the kernels in use survive and only those of products no longer made are made again.
            template <typename T>
            class kernel_cache
            {
            public:
                using kernel_type = typename jit_traits<T>::kernel_type;
                static constexpr std::size_t nslots = 16384;    // power of two
                static constexpr std::size_t max_entries = 8192;
                static constexpr std::size_t max_scaled = 4096; // entries with alpha != 1
                static constexpr MKL_INT max_extent = MKL_INT(1) << 16;  // the largest m, n and k this cache takes (exclusive)
                static constexpr MKL_INT max_leading = MKL_INT(1) << 21; // the largest leading dimension it takes (exclusive)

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
                    if (!(beta_one || BETA == T(0))){return false;}

                    // anything MKL would reject is left to the standard call, which reports it as before
                    if (opa == 3 || opb == 3 || (M | N | K) < 0 || (LDA | LDB | LDC) < 0 || (M | N | K) >= max_extent || (LDA | LDB | LDC) >= max_leading || LDA < (opa == 0 ? M : K) || LDB < (opb == 0 ? K : N) || LDC < M){return false;}

                    key_type key{M, N, K, LDA, LDB, LDC, opa, opb, beta_one, {0, 0}};
                    std::memcpy(key.alpha, &ALPHA, sizeof(T));

                    entry *e = m_last;
                    if (e == nullptr || !(e->key == key))
                    {
                        e = find(key, ALPHA, BETA, opa, opb, M, N, K, LDA, LDB, LDC);
                        if (e == nullptr){return false;}
                        m_last = e;
                    }
                    if (e->kernel == nullptr){return false;}
                    e->kernel(e->jitter, const_cast<T *>(A), const_cast<T *>(B), C);
                    return true;
                }

            private:
                // a product's shape, transforms and coefficients, alpha by its bits
                struct key_type
                {
                    MKL_INT M = 0, N = 0, K = 0, LDA = 0, LDB = 0, LDC = 0;
                    unsigned opa = 0, opb = 0;
                    bool beta_one = false;
                    std::uint64_t alpha[2] = {0, 0};
                    bool operator==(const key_type &o) const
                    {
                        return M == o.M && N == o.N && K == o.K && LDA == o.LDA && LDB == o.LDB && LDC == o.LDC && opa == o.opa && opb == o.opb && beta_one == o.beta_one && alpha[0] == o.alpha[0] && alpha[1] == o.alpha[1];
                    }
                    std::uint64_t hash() const
                    {
                        std::uint64_t h = 0;
                        for (std::uint64_t v : {std::uint64_t(M), std::uint64_t(N), std::uint64_t(K), std::uint64_t(LDA), std::uint64_t(LDB), std::uint64_t(LDC), std::uint64_t(opa), std::uint64_t(opb), std::uint64_t(beta_one), alpha[0], alpha[1]}){h = common::hash_combine(h, v);}
                        return h;
                    }
                };
                struct entry
                {
                    key_type key;
                    bool used = false;
                    void *jitter = nullptr;
                    kernel_type kernel = nullptr;
                };

                // the entries of one generation, open addressed by key
                struct generation
                {
                    std::vector<entry> slots;
                    std::size_t entries = 0, scaled = 0;

                    entry *lookup(const key_type &key)
                    {
                        if (slots.empty()){return nullptr;}
                        for (std::size_t i = static_cast<std::size_t>(key.hash()) & (nslots - 1);; i = (i + 1) & (nslots - 1))
                        {
                            entry &e = slots[i];
                            if (!e.used){return nullptr;}
                            if (e.key == key){return &e;}
                        }
                    }
                    entry &slot(const key_type &key)
                    {
                        if (slots.empty()){slots.resize(nslots);}
                        std::size_t i = static_cast<std::size_t>(key.hash()) & (nslots - 1);
                        while (slots[i].used){i = (i + 1) & (nslots - 1);}
                        return slots[i];
                    }
                    void release()
                    {
                        for (auto &e : slots)
                        {
                            if (e.jitter != nullptr){mkl_jit_destroy(e.jitter); live_kernels().fetch_sub(1, std::memory_order_relaxed);}
                            e = entry();
                        }
                        entries = scaled = 0;
                    }
                };

                void clear()
                {
                    m_gen[0].release();
                    m_gen[1].release();
                    m_last = nullptr;
                }

                // The entry of a key in the current generation: the previous generation's, moved, or one created on its first sighting.
                entry *find(const key_type &key, const T &ALPHA, const T &BETA, unsigned opa, unsigned opb, MKL_INT M, MKL_INT N, MKL_INT K, MKL_INT LDA, MKL_INT LDB, MKL_INT LDC)
                {
                    generation &cur = m_gen[m_cur];
                    if (entry *e = cur.lookup(key)){return e;}
                    const bool scaled = !(ALPHA == T(1));
                    if (cur.entries >= max_entries || (scaled && cur.scaled >= max_scaled))
                    {
                        // the previous generation's kernels not used since its turnover are released, and the current one takes its place
                        m_gen[1 - m_cur].release();
                        m_cur = 1 - m_cur;
                        m_last = nullptr;
                        return find(key, ALPHA, BETA, opa, opb, M, N, K, LDA, LDB, LDC);
                    }
                    entry *old = m_gen[1 - m_cur].lookup(key);
                    entry &e = cur.slot(key);
                    e.key = key;
                    e.used = true;
                    ++cur.entries;
                    cur.scaled += (scaled ? 1 : 0);
                    if (old != nullptr)
                    {
                        // the kernel moves, leaving the old entry in place (without a kernel) so that the probes past it still find theirs
                        e.jitter = old->jitter;
                        e.kernel = old->kernel;
                        old->jitter = nullptr;
                        old->kernel = nullptr;
                        return &e;
                    }
                    if (live_kernels().load(std::memory_order_relaxed) >= max_live_kernels){return &e;}
                    static constexpr MKL_TRANSPOSE ops[3] = {MKL_NOTRANS, MKL_TRANS, MKL_CONJTRANS};
                    void *jitter = nullptr;
                    const mkl_jit_status_t status = jit_traits<T>::create(&jitter, ops[opa], ops[opb], M, N, K, ALPHA, LDA, LDB, BETA, LDC);
                    if (status == MKL_JIT_SUCCESS && jitter != nullptr)
                    {
                        e.jitter = jitter;
                        e.kernel = jit_traits<T>::get(jitter);
                        live_kernels().fetch_add(1, std::memory_order_relaxed);
                    }
                    else
                    {
                        // MKL_NO_JIT hands back a jitter wrapping the standard gemm, which is released
                        if (status == MKL_NO_JIT && jitter != nullptr){mkl_jit_destroy(jitter);}
                    }
                    return &e;
                }

                generation m_gen[2];
                std::size_t m_cur = 0;
                entry *m_last = nullptr;
            };
        } // namespace detail

        // Evaluate C = ALPHA op(A) op(B) + BETA C with a JIT kernel 
        template <typename T>
        PYTTN_FORCE_INLINE bool try_gemm(char TRANSA, char TRANSB, MKL_INT M, MKL_INT N, MKL_INT K, const T &ALPHA, const T *A, MKL_INT LDA, const T *B, MKL_INT LDB, const T &BETA, T *C, MKL_INT LDC)
        {
            const std::size_t work = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
            if (!serves(work))
            {
                return false;
            }
            return detail::kernel_cache<T>::local().run(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC);
        }

        // A strided batch of products of the same shape.  
        template <typename T, typename F>
        PYTTN_FORCE_INLINE bool try_gemm_batched(char TRANSA, char TRANSB, MKL_INT M, MKL_INT N, MKL_INT K, const T &ALPHA, const T *A, MKL_INT LDA, std::size_t strideA,
                                                 const T *B, MKL_INT LDB, std::size_t strideB, const T &BETA, T *C, MKL_INT LDC, std::size_t strideC, std::size_t count, F &&fallback)
        {
            const std::size_t work = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
            if (!serves(work))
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
    } // namespace small_gemm
} // namespace linalg
#endif // USE_MKL

#endif // PYTTN_LINALG_BACKENDS_BLAS_MKL_JIT_GEMM_HPP_
