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

#ifndef PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_
#define PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "../gemm_ptr_batch.hpp"

#include "cuda_backend.hpp"
#include "cuda_backend.cuh"
#include "cuda_algebra.cuh"
#include "cuda_dispatch.cuh"

//cuda specialisation of gemm_ptr_batch
//other cublas call requires three pointer arrays in device memory so this call costs a
//host to device copy

namespace linalg
{

    namespace cublas_ptr
    {
        //wrappers for cublas batched gemm 
        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const float *ALPHA, const float *const *A, int LDA, const float *const *B, int LDB,
                                        const float *BETA, float *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasSgemmBatched(handle, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC, batchCount)));
        }

        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const double *ALPHA, const double *const *A, int LDA, const double *const *B, int LDB,
                                        const double *BETA, double *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasDgemmBatched(handle, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC, batchCount)));
        }

        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const cuda::std::complex<float> *ALPHA, const cuda::std::complex<float> *const *A, int LDA,
                                        const cuda::std::complex<float> *const *B, int LDB, const cuda::std::complex<float> *BETA,
                                        cuda::std::complex<float> *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasCgemmBatched(handle, TRANSA, TRANSB, M, N, K, (const cuComplex *)ALPHA,
                                                                 (const cuComplex *const *)A, LDA, (const cuComplex *const *)B, LDB,
                                                                 (const cuComplex *)BETA, (cuComplex *const *)C, LDC, batchCount)));
        }

        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const cuda::std::complex<double> *ALPHA, const cuda::std::complex<double> *const *A, int LDA,
                                        const cuda::std::complex<double> *const *B, int LDB, const cuda::std::complex<double> *BETA,
                                        cuda::std::complex<double> *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasZgemmBatched(handle, TRANSA, TRANSB, M, N, K, (const cuDoubleComplex *)ALPHA,
                                                                 (const cuDoubleComplex *const *)A, LDA, (const cuDoubleComplex *const *)B, LDB,
                                                                 (const cuDoubleComplex *)BETA, (cuDoubleComplex *const *)C, LDC, batchCount)));
        }

    } // namespace cublas_ptr

    namespace ptr_batch_detail
    {
        //storage (for each thread) of ptrs needed for gemm_ptr_batch call.
        class ptr_batch_scratch
        {
        public:
            // enough slots that the host can run well ahead of the device before a slot comes round again and has to be waited on
            static constexpr std::size_t nslots = 64;

            ptr_batch_scratch() = default;
            ptr_batch_scratch(const ptr_batch_scratch &) = delete;
            ptr_batch_scratch &operator=(const ptr_batch_scratch &) = delete;

            ~ptr_batch_scratch()
            {
                // as for the staging ring: may run at exit after the environment is gone
                if (cuda_backend::is_live())
                {
                    for (std::size_t i = 0; i < nslots; ++i)
                    {
                        if (m_host[i] != nullptr){cudaFreeHost(static_cast<void *>(m_host[i]));}
                        if (m_event[i] != nullptr){cudaEventDestroy(m_event[i]);}
                    }
                    if (m_device != nullptr){cudaFree(m_device);}
                }
                m_device = nullptr;
                m_capacity = 0;
            }

            //Rotate to the next slot and make sure it can store enough pointers
            const void **acquire(std::size_t n)
            {
                m_slot = (m_slot + 1) % nslots;
                if (n > m_capacity)
                {
                    // an even capacity keeps every slot of the device buffer 16 byte aligned, as the grouped gemm records need
                    const std::size_t target = (std::max(n, 2 * m_capacity) + 1) & ~std::size_t(1);
                    for (std::size_t i = 0; i < nslots; ++i)
                    {
                        if (m_event[i] != nullptr){CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[i])), "Failed to sync a gemm_ptr_batch slot before growing it.");}
                        if (m_host[i] != nullptr)
                        {
                            CALL_AND_HANDLE(cuda_safe_call(cudaFreeHost(static_cast<void *>(m_host[i]))), "Failed to free a gemm_ptr_batch pinned staging buffer.");
                            m_host[i] = nullptr;
                        }
                        void *hraw = nullptr;
                        CALL_AND_HANDLE(cuda_safe_call(cudaMallocHost(&hraw, target * sizeof(void *))), "Failed to allocate a gemm_ptr_batch pinned staging buffer.");
                        m_host[i] = static_cast<void **>(hraw);
                    }
                    if (m_device != nullptr)
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaFree(m_device)), "Failed to free the gemm_ptr_batch device staging buffer.");
                        m_device = nullptr;
                    }
                    void *raw = nullptr;
                    CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&raw, nslots * target * sizeof(void *))), "Failed to allocate the gemm_ptr_batch device staging buffer.");
                    m_device = static_cast<void **>(raw);
                    m_capacity = target;
                }
                else if (m_event[m_slot] != nullptr)
                {
                    //wait for the last copy on this slot
                    CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[m_slot])), "Failed to sync a gemm_ptr_batch staging slot before filling it.");
                }
                return const_cast<const void **>(m_host[m_slot]);
            }

            // The device array associated with the slot
            void **device() const { return m_device + m_slot * m_capacity; }

            // The slot the last acquire() returned
            std::size_t slot() const { return m_slot; }

            /// Record that the copy for the current slot has been issued.
            void released(){released(m_slot);}

            /// Record that the work reading slot s has been issued: its next reuse waits for it.
            void released(std::size_t s)
            {
                if (m_event[s] == nullptr){CALL_AND_HANDLE(cuda_safe_call(cudaEventCreateWithFlags(&m_event[s], cudaEventDisableTiming)), "Failed to create a gemm_ptr_batch staging event.");}
                CALL_AND_HANDLE(cuda_safe_call(cudaEventRecord(m_event[s], hCuda())), "Failed to record a gemm_ptr_batch staging event.");
            }

        private:
            void **m_device = nullptr;
            std::size_t m_capacity = 0;
            std::size_t m_slot = 0;
            void **m_host[nslots] = {};
            cudaEvent_t m_event[nslots] = {};
        };

        // inline, not static: one staging scratch per thread for the whole library, rather than one per translation unit
        inline ptr_batch_scratch &scratch()
        {
            static thread_local ptr_batch_scratch s;
            return s;
        }

        // the output of a grouped gemm launch that block b belongs to: a binary search of the outputs' first blocks
        __device__ inline int grouped_output(const grouped_gemm_detail::output_record *__restrict__ outs, int nout, int b)
        {
            int lo = 0, hi = nout - 1;
            while (lo < hi)
            {
                const int mid = (lo + hi + 1) >> 1;
                if (outs[mid].tbegin <= b){lo = mid;}
                else{hi = mid - 1;}
            }
            return lo;
        }

        // The small-problem kernels of a grouped gemm run one block of 256 threads per TS x TS tile of an output and chunk of its k
        // (all of it unless the group has few tiles: grouped_gemm_detail::tile_layout), found by a binary search of the outputs'
        // first blocks.  The block walks the products of its output's chunk in turn, a KS wide slice of k at a time
        // through shared memory with the next slices read while one is multiplied, its threads (or warps) each summing a
        // micro-tile of C over every KG-th part of each slice; the KG partial sums are then added in a fixed order
        // (grouped_tile_finish).  Every element is so summed in a fixed order, deterministic and without atomics.  Double and
        // complex double run on fp64 tensor cores (grouped_dmma_kernel), other types on the cuda cores (grouped_gemm_kernel).

        // The output of block b of a launch of tile side TS, the first row and column of its tile, and the terms [lo, hi) of its
        // chunk of k (counted over the output's products in turn): an output's blocks are its tiles, column of tiles after column
        // of tiles, for each of its chunks of chunk terms in turn (all its terms when it has one).
        template <int TS>
        __device__ inline grouped_gemm_detail::output_record grouped_tile(const grouped_gemm_detail::output_record *__restrict__ outs, int nout, int b, int chunk,
                                                                          int &i0, int &j0, int &c, int &lo, int &hi)
        {
            const grouped_gemm_detail::output_record o = outs[grouped_output(outs, nout, b)];
            const int tiles_m = (o.m + TS - 1) / TS, tiles = tiles_m * ((o.n + TS - 1) / TS), local = b - o.tbegin;
            i0 = (local % tiles % tiles_m) * TS;
            j0 = (local % tiles / tiles_m) * TS;
            c = local / tiles;
            lo = o.chunks > 1 ? c * chunk : 0;
            hi = o.chunks > 1 ? lo + chunk : std::numeric_limits<int>::max();
            return o;
        }

        // The slices of a chunk of an output, its terms [lo, hi) counted over its products in turn, KS of k at a time: product p (of
        // record q) from l0, below end (its k, or the chunk's end); p is pend past the last.
        template <int KS>
        struct grouped_slices
        {
            grouped_gemm_detail::product_record q{};
            int p = 0, pend = 0, l0 = 0, end = 0, base = 0, hi = 0; // base: the terms of the products before p

            __device__ void start(const grouped_gemm_detail::product_record *__restrict__ prods, const grouped_gemm_detail::output_record &o, int lo, int chunk_hi)
            {
                p = o.pbegin; pend = o.pend; base = 0; hi = chunk_hi;
                // the products wholly before the chunk, and any empty ones
                while (p < pend && base + prods[p].k <= lo){base += prods[p].k; ++p;}
                l0 = lo - base;
                enter(prods);
            }
            __device__ void advance(const grouped_gemm_detail::product_record *__restrict__ prods)
            {
                l0 += KS;
                if (l0 < end){return;}
                base += q.k;
                l0 = 0;
                for (++p; p < pend && prods[p].k == 0; ++p){}
                enter(prods);
            }
            // the k of this slice
            __device__ int kk() const {return end - l0 < KS ? end - l0 : KS;}

        private:
            __device__ void enter(const grouped_gemm_detail::product_record *__restrict__ prods)
            {
                if (p < pend && base < hi){q = prods[p]; end = hi - base < q.k ? hi - base : q.k;}
                else{p = pend;}
            }
        };

        // The slices of the tile at (i0, j0) of output o in its chunk [lo, hi) in order (grouped_slices), through two shared
        // memory buffers: each thread reads its NL elements of each operand of the next slice into registers while mult(buf, kk)
        // multiplies the kk <= KS of k of this slice in buffer buf, then put(buf ^ 1, va, ia, vb, ib) stores them (va[u] = op(A)
        // [i0 + r, l0 + l] to index ia[u] = l LD + r, vb[u] = op(B)[l0 + l, j0 + c] to ib[u] = l LD + c), one barrier a slice.
        // Elements outside the output or past k are zero.  The operands are read so that consecutive threads read consecutive
        // elements whatever the transform.  The walk ends on a barrier, so the buffers are then free.
        template <typename T, int TS, int KS, int LD, int NT, typename Put, typename Mult>
        __device__ inline void grouped_tile_walk(void *const *__restrict__ table, const grouped_gemm_detail::output_record &o, const grouped_gemm_detail::product_record *__restrict__ prods,
                                                 int i0, int j0, int lo, int hi, Put &&put, Mult &&mult)
        {
            constexpr int NL = TS * KS / NT;
            static_assert(NL * NT == TS * KS, "A grouped gemm slice must be a whole number of elements a thread.");
            const int tid = static_cast<int>(threadIdx.x);
            T va[NL], vb[NL];
            int ia[NL], ib[NL];
            auto load = [&](const grouped_gemm_detail::product_record &q, int l0, int end)
            {
                const T *A = static_cast<const T *>(table[q.a]);
                const T *B = static_cast<const T *>(table[q.b]);
                const int opA = q.ops & 3, opB = (q.ops >> 2) & 3;
#pragma unroll
                for (int u = 0; u < NL; ++u)
                {
                    const int e = tid + u * NT;
                    // op(A)[r, l]: N reads A[r + l lda], so e walks r; T and H read A[l + r lda], so e walks l
                    const int r = opA == grouped_gemm_detail::gop_n ? e % TS : e / KS;
                    const int l = opA == grouped_gemm_detail::gop_n ? e / TS : e % KS;
                    const int gr = i0 + r, gl = l0 + l;
                    T v = T(0);
                    if (gr < o.m && gl < end)
                    {
                        v = opA == grouped_gemm_detail::gop_n ? A[gr + static_cast<std::size_t>(gl) * q.lda] : A[gl + static_cast<std::size_t>(gr) * q.lda];
                        if (opA == grouped_gemm_detail::gop_h){v = cuda_conj<T>::eval(v);}
                    }
                    va[u] = v;
                    ia[u] = l * LD + r;
                }
#pragma unroll
                for (int u = 0; u < NL; ++u)
                {
                    const int e = tid + u * NT;
                    // op(B)[l, c]: N reads B[l + c ldb], so e walks l; T and H read B[c + l ldb], so e walks c
                    const int l = opB == grouped_gemm_detail::gop_n ? e % KS : e / TS;
                    const int c = opB == grouped_gemm_detail::gop_n ? e / KS : e % TS;
                    const int gl = l0 + l, gc = j0 + c;
                    T v = T(0);
                    if (gc < o.n && gl < end)
                    {
                        v = opB == grouped_gemm_detail::gop_n ? B[gl + static_cast<std::size_t>(gc) * q.ldb] : B[gc + static_cast<std::size_t>(gl) * q.ldb];
                        if (opB == grouped_gemm_detail::gop_h){v = cuda_conj<T>::eval(v);}
                    }
                    vb[u] = v;
                    ib[u] = l * LD + c;
                }
            };
            // the slice multiplied (s, in buffer buf) and the next, read meanwhile (n)
            grouped_slices<KS> s, n;
            s.start(prods, o, lo, hi);
            int buf = 0;
            if (s.p < s.pend){load(s.q, s.l0, s.end); put(0, va, ia, vb, ib);}
            __syncthreads();
            while (s.p < s.pend)
            {
                n = s;
                n.advance(prods);
                if (n.p < n.pend){load(n.q, n.l0, n.end);}
                mult(buf, s.kk());
                if (n.p < n.pend){put(buf ^ 1, va, ia, vb, ib);}
                __syncthreads();
                s = n;
                buf ^= 1;
            }
        }

        // Add the partial sums v[e] (of tile element (er[e], ec[e])) of the KG groups into group 0's in group order, through red (at
        // least TS TS elements of shared memory, free on entry), and write them: C = alpha v + beta C, C not read when beta is zero;
        // or, for an output of several chunks, the sums of chunk c to its partial sums in scratch (grouped_chunk_reduce).
        template <typename T, int TS, int KG, int E>
        __device__ inline void grouped_tile_finish(void *const *__restrict__ table, const grouped_gemm_detail::output_record &o, const T *__restrict__ coefs, int i0, int j0,
                                                   int c, T *__restrict__ scratch, T *red, int g, T (&v)[E], const int (&er)[E], const int (&ec)[E])
        {
            for (int h = 1; h < KG; ++h)
            {
                if (g == h)
                {
#pragma unroll
                    for (int e = 0; e < E; ++e){red[er[e] + ec[e] * TS] = v[e];}
                }
                __syncthreads();
                if (g == 0)
                {
#pragma unroll
                    for (int e = 0; e < E; ++e){v[e] += red[er[e] + ec[e] * TS];}
                }
                __syncthreads();
            }
            if (g != 0){return;}
            if (o.chunks > 1)
            {
                T *P = scratch + o.scratch + static_cast<std::size_t>(c) * o.m * o.n;
#pragma unroll
                for (int e = 0; e < E; ++e)
                {
                    const int i = i0 + er[e], j = j0 + ec[e];
                    if (i < o.m && j < o.n){P[i + static_cast<std::size_t>(j) * o.m] = v[e];}
                }
                return;
            }
            T *C = static_cast<T *>(table[o.c]);
            const T alpha = coefs[2 * o.coef], beta = coefs[2 * o.coef + 1];
#pragma unroll
            for (int e = 0; e < E; ++e)
            {
                const int i = i0 + er[e], j = j0 + ec[e];
                if (i < o.m && j < o.n)
                {
                    T *Cij = C + i + static_cast<std::size_t>(j) * o.ldc;
                    // C is not read when beta is zero, as in blas, so that an output that was never set is never read
                    *Cij = beta == T(0) ? alpha * v[e] : alpha * v[e] + beta * (*Cij);
                }
            }
        }

        // The small-problem kernel for any T: the threads form KG groups of (TS / MT)^2, each thread owning an MT x MT micro-tile
        // (rows and columns TS / MT apart, so that a warp's shared memory reads are conflict free or broadcast) and each group
        // summing every KG-th k of a slice.
        template <typename T, int TS>
        __global__ void __launch_bounds__(256) grouped_gemm_kernel(void *const *__restrict__ table, const grouped_gemm_detail::output_record *__restrict__ outs,
                                                                   const T *__restrict__ coefs, const grouped_gemm_detail::product_record *__restrict__ prods, int nout,
                                                                   int chunk, T *__restrict__ scratch)
        {
            constexpr int NT = 256, MT = TS == 16 ? 2 : 4, R = TS / MT, P = R * R, KG = NT / P;
            constexpr int KS = 2 * NT / TS, LD = TS + 1;
            static_assert(NT % P == 0 && KS % KG == 0 && (KG == 1 || TS * TS <= 2 * 2 * KS * LD), "Bad grouped gemm tile shape.");
            // raw storage: a __shared__ array of a type with a constructor (cuda::std::complex) is not allowed.  Buffer b holds
            // sA[l LD + r] = op(A)[i0 + r, l0 + l] at 2 b KS LD and sB[l LD + c] = op(B)[l0 + l, j0 + c] KS LD after it.
            __shared__ __align__(16) unsigned char smem[2 * 2 * KS * LD * sizeof(T)];
            T *const sbuf = reinterpret_cast<T *>(smem);

            int i0, j0, ch, lo, hi;
            const grouped_gemm_detail::output_record o = grouped_tile<TS>(outs, nout, static_cast<int>(blockIdx.x), chunk, i0, j0, ch, lo, hi);
            const int tid = static_cast<int>(threadIdx.x);
            const int g = tid / P, tr = (tid % P) % R, tc = (tid % P) / R;

            T acc[MT * MT];
#pragma unroll
            for (int e = 0; e < MT * MT; ++e){acc[e] = T(0);}

            auto put = [&](int buf, const auto &va, const auto &ia, const auto &vb, const auto &ib)
            {
                T *sA = sbuf + buf * 2 * KS * LD, *sB = sA + KS * LD;
#pragma unroll
                for (int u = 0; u < TS * KS / NT; ++u){sA[ia[u]] = va[u]; sB[ib[u]] = vb[u];}
            };
            auto mult = [&](int buf, int kk)
            {
                const T *sA = sbuf + buf * 2 * KS * LD, *sB = sA + KS * LD;
                // the multiply-adds of k = l of the slice into the micro-tile
                auto step = [&](int l)
                {
                    T a[MT], b[MT];
#pragma unroll
                    for (int r = 0; r < MT; ++r){a[r] = sA[l * LD + tr + r * R];}
#pragma unroll
                    for (int c = 0; c < MT; ++c){b[c] = sB[l * LD + tc + c * R];}
#pragma unroll
                    for (int r = 0; r < MT; ++r)
                    {
#pragma unroll
                        for (int c = 0; c < MT; ++c){cuda_fma<T>::eval(acc[r + c * MT], a[r], b[c]);}
                    }
                };
                // a whole slice unrolled without branches (so that the shared memory reads run ahead of the multiply-adds), a
                // last short one only over its k
                if (kk == KS)
                {
#pragma unroll
                    for (int t = 0; t < KS / KG; ++t){step(g + KG * t);}
                }
                else{for (int l = g; l < kk; l += KG){step(l);}}
            };
            grouped_tile_walk<T, TS, KS, LD, NT>(table, o, prods, i0, j0, lo, hi, put, mult);

            int er[MT * MT], ec[MT * MT];
#pragma unroll
            for (int e = 0; e < MT * MT; ++e){er[e] = tr + (e % MT) * R; ec[e] = tc + (e / MT) * R;}
            grouped_tile_finish<T, TS, KG>(table, o, coefs, i0, j0, ch, scratch, sbuf, g, acc, er, ec);
        }

        // the real and imaginary parts of a double or complex double, as the tensor core kernel reads them
        template <typename T> struct dmma_parts;
        template <> struct dmma_parts<double>
        {
            static constexpr int n = 1;
            static __device__ double part(const double &v, int){return v;}
            static __device__ double make(double re, double){return re;}
        };
        template <> struct dmma_parts<cuda::std::complex<double>>
        {
            static constexpr int n = 2;
            static __device__ double part(const cuda::std::complex<double> &v, int i){return i == 0 ? v.real() : v.imag();}
            static __device__ cuda::std::complex<double> make(double re, double im){return cuda::std::complex<double>(re, im);}
        };

        // d += a b for one 8 x 8 x 4 fp64 tensor core product of a warp: lane holds a = A[lane / 4, lane % 4], b = B[lane % 4, lane / 4]
        // and d = D[lane / 4, 2 (lane % 4) + {0, 1}]
        __device__ inline void dmma_884(double (&d)[2], double a, double b)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};\n" : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
#else
            __trap();
#endif
        }

        // an asynchronous copy of one T (8 or 16 bytes) from global to shared memory, or zeros where !valid (src is then not read)
        template <typename T>
        __device__ inline void cp_async(T *dst, const T *src, bool valid)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const unsigned int s = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n" :: "r"(s), "l"(src), "n"(static_cast<int>(sizeof(T))), "r"(valid ? static_cast<int>(sizeof(T)) : 0));
#else
            __trap();
#endif
        }
        __device__ inline void cp_async_commit()
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n" ::);
#endif
        }
        // wait until at most N of this thread's committed groups of copies are still in flight
        template <int N>
        __device__ inline void cp_async_wait()
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
        }

        // The small-problem kernel for double and complex double on fp64 tensor cores (sm_80 on).  The slices of k are copied
        // straight to shared memory (cp.async) NS - 1 slices ahead of the one multiplied, through NS stages with one barrier a
        // slice, as sA[l LD + r] = A[i0 + r, l0 + l] and sB[l LD + c] = B[l0 + l, j0 + c] before the transform's conjugate, which
        // is applied as the fragments are read; LD is 2 mod 8 (in units of 16 bytes) or 4 mod 16 (8 bytes) so that a warp's
        // fragment reads are conflict free.  The 8 warps form KG groups that each own an (8 FM) x (8 FN) part of the tile, each
        // group summing every KG-th 4 of k of a slice, and a complex product is four real ones.
        template <typename T, int TS>
        __global__ void __launch_bounds__(256) grouped_dmma_kernel(void *const *__restrict__ table, const grouped_gemm_detail::output_record *__restrict__ outs,
                                                                   const T *__restrict__ coefs, const grouped_gemm_detail::product_record *__restrict__ prods, int nout,
                                                                   int chunk, T *__restrict__ scratch)
        {
            using parts = dmma_parts<T>;
            constexpr int NP = parts::n, NT = 256, NS = 4, KS = NT / TS, LD = TS + (sizeof(T) == 16 ? 2 : 4);
            constexpr int FM = TS == 64 ? 4 : TS / 16, FN = TS == 16 ? 1 : 2;
            constexpr int WR = TS / (8 * FM), WG = WR * (TS / (8 * FN)), KG = NT / 32 / WG;
            static_assert(WG * KG * 32 == NT && KS % (4 * KG) == 0 && (KG == 1 || TS * TS <= NS * 2 * KS * LD), "Bad grouped gemm tensor core tile shape.");
            // stage s holds sA at 2 s KS LD and sB KS LD after it; raw storage, as cuda::std::complex has a constructor
            __shared__ __align__(16) unsigned char smem[NS * 2 * KS * LD * sizeof(T)];
            T *const sbuf = reinterpret_cast<T *>(smem);

            int i0, j0, ch, lo, hi;
            const grouped_gemm_detail::output_record o = grouped_tile<TS>(outs, nout, static_cast<int>(blockIdx.x), chunk, i0, j0, ch, lo, hi);
            const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
            const int g = warp / WG, wm0 = (warp % WG) % WR * 8 * FM, wn0 = (warp % WG) / WR * 8 * FN;
            const int fr = lane / 4, fk = lane % 4; // the fragment row (or column) and k of the lane

            // the slices of the chunk in order (grouped_slices): the next to copy (c) and the next to multiply (m)
            grouped_slices<KS> c, m;

            // A slice is copied one element of each operand a thread, read so that consecutive threads read consecutive elements
            // whatever the transform: op(A)[r, l] is A[r + l lda] for N (tid walks r) and A[l + r lda] for T and H (tid walks l);
            // op(B)[l, c] is B[l + c ldb] for N (tid walks l) and B[c + l ldb] for T and H (tid walks c).  As a product starts,
            // each operand's element is set up: its address in this slice (from l0) and step to the next, its l, whether its row
            // (column) is in the output, and its place in a stage.
            struct operand { const T *base, *at; std::size_t step; int l, put; bool in; };
            operand oa{}, ob{};
            auto setup = [&](const grouped_slices<KS> &s)
            {
                if (s.p >= s.pend){return;}
                const bool na = (s.q.ops & 3) == grouped_gemm_detail::gop_n, nb = ((s.q.ops >> 2) & 3) == grouped_gemm_detail::gop_n;
                const int r = i0 + (na ? tid % TS : tid / KS), c = j0 + (nb ? tid / KS : tid % TS);
                oa.l = na ? tid / TS : tid % KS;
                ob.l = nb ? tid % KS : tid / TS;
                oa.in = r < o.m;
                ob.in = c < o.n;
                oa.base = static_cast<const T *>(table[s.q.a]);
                ob.base = static_cast<const T *>(table[s.q.b]);
                const int la = s.l0 + oa.l, lb = s.l0 + ob.l;
                oa.at = oa.base + (na ? r + static_cast<std::size_t>(la) * s.q.lda : la + static_cast<std::size_t>(r) * s.q.lda);
                ob.at = ob.base + (nb ? lb + static_cast<std::size_t>(c) * s.q.ldb : c + static_cast<std::size_t>(lb) * s.q.ldb);
                oa.step = na ? static_cast<std::size_t>(KS) * s.q.lda : KS;
                ob.step = nb ? KS : static_cast<std::size_t>(KS) * s.q.ldb;
                oa.put = oa.l * LD + (r - i0);
                ob.put = ob.l * LD + (c - j0);
            };
            // copy the slice of the copy cursor to stage st (zeros outside the output or past its end) and move the cursor on
            auto copy = [&](int st)
            {
                T *sA = sbuf + st * 2 * KS * LD, *sB = sA + KS * LD;
                const bool ia = oa.in && c.l0 + oa.l < c.end, ib = ob.in && c.l0 + ob.l < c.end;
                cp_async(sA + oa.put, ia ? oa.at : oa.base, ia);
                cp_async(sB + ob.put, ib ? ob.at : ob.base, ib);
                const int p = c.p;
                c.advance(prods);
                if (c.p != p){setup(c);}
                else{oa.at += oa.step; ob.at += ob.step;}
            };

            double acc[NP][FM][FN][2];
#pragma unroll
            for (int i = 0; i < NP; ++i)
            {
#pragma unroll
                for (int x = 0; x < FM; ++x)
                {
#pragma unroll
                    for (int y = 0; y < FN; ++y){acc[i][x][y][0] = 0; acc[i][x][y][1] = 0;}
                }
            }

            // multiply the slice of cursor s in stage st into the warp's part of the tile
            auto mult = [&](const grouped_slices<KS> &s, int st)
            {
                const T *sA = sbuf + st * 2 * KS * LD, *sB = sA + KS * LD;
                // the sign of the imaginary parts: conjugated for op h
                const double ca = (s.q.ops & 3) == grouped_gemm_detail::gop_h ? -1.0 : 1.0, cb = ((s.q.ops >> 2) & 3) == grouped_gemm_detail::gop_h ? -1.0 : 1.0;
                // the tensor core products of k = l, ..., l + 3 of the slice
                auto step = [&](int l)
                {
                    double a[NP][FM], b[NP][FN];
#pragma unroll
                    for (int x = 0; x < FM; ++x)
                    {
                        const T v = sA[(l + fk) * LD + wm0 + 8 * x + fr];
                        a[0][x] = parts::part(v, 0);
                        a[NP - 1][x] = NP == 2 ? ca * parts::part(v, NP - 1) : a[0][x];
                    }
#pragma unroll
                    for (int y = 0; y < FN; ++y)
                    {
                        const T v = sB[(l + fk) * LD + wn0 + 8 * y + fr];
                        b[0][y] = parts::part(v, 0);
                        b[NP - 1][y] = NP == 2 ? cb * parts::part(v, NP - 1) : b[0][y];
                    }
#pragma unroll
                    for (int x = 0; x < FM; ++x)
                    {
#pragma unroll
                        for (int y = 0; y < FN; ++y)
                        {
                            dmma_884(acc[0][x][y], a[0][x], b[0][y]);
                            if (NP == 2)
                            {
                                // (ar + i ai)(br + i bi) = ar br - ai bi + i (ar bi + ai br)
                                dmma_884(acc[0][x][y], -a[NP - 1][x], b[NP - 1][y]);
                                dmma_884(acc[NP - 1][x][y], a[0][x], b[NP - 1][y]);
                                dmma_884(acc[NP - 1][x][y], a[NP - 1][x], b[0][y]);
                            }
                        }
                    }
                };
                // a whole slice unrolled without branches, a last short one only over its k (zero past it up to a multiple of 4)
                const int kk = s.kk();
                if (kk >= KS)
                {
#pragma unroll
                    for (int t = 0; t < KS / (4 * KG); ++t){step(4 * (g + KG * t));}
                }
                else{for (int l = 4 * g; l < kk; l += 4 * KG){step(l);}}
            };

            // NS - 1 slices in flight: a group of copies (perhaps empty) is committed for every slice, so that waiting for all but
            // the last NS - 2 groups waits for the slice to multiply; the barrier then also frees the stage multiplied before
            c.start(prods, o, lo, hi);
            setup(c);
            m = c;
#pragma unroll
            for (int st = 0; st < NS - 1; ++st){if (c.p < c.pend){copy(st);} cp_async_commit();}
            for (int st = 0; m.p < m.pend; st = (st + 1) % NS)
            {
                cp_async_wait<NS - 2>();
                __syncthreads();
                if (c.p < c.pend){copy((st + NS - 1) % NS);}
                cp_async_commit();
                mult(m, st);
                m.advance(prods);
            }
            cp_async_wait<0>();
            __syncthreads();

            constexpr int E = FM * FN * 2;
            T v[E];
            int er[E], ec[E];
#pragma unroll
            for (int x = 0; x < FM; ++x)
            {
#pragma unroll
                for (int y = 0; y < FN; ++y)
                {
#pragma unroll
                    for (int z = 0; z < 2; ++z)
                    {
                        const int e = (x * FN + y) * 2 + z;
                        v[e] = parts::make(acc[0][x][y][z], acc[NP - 1][x][y][z]);
                        er[e] = wm0 + 8 * x + fr;
                        ec[e] = wn0 + 8 * y + 2 * fk + z;
                    }
                }
            }
            grouped_tile_finish<T, TS, KG>(table, o, coefs, i0, j0, ch, scratch, sbuf, g, v, er, ec);
        }

        template <typename T> struct dmma_type : std::false_type {};
        template <> struct dmma_type<double> : std::true_type {};
        template <> struct dmma_type<cuda::std::complex<double>> : std::true_type {};

        // Add the S slots of each of the 256 / S rows of part (row i at part[i S, (i + 1) S)) into its first, by halves: a fixed
        // order.  Called by all 256 threads, thread t taking slot t.
        template <typename T>
        __device__ inline void grouped_slot_sum(T *part, int S)
        {
            const int t = static_cast<int>(threadIdx.x);
            for (int w = S / 2; w > 0; w /= 2)
            {
                if (t % S < w){part[t] += part[t + w];}
                __syncthreads();
            }
        }

        // The kernel of a vector group of a grouped gemm, whose outputs are all single columns: one block of 256 threads per R
        // rows of an output and chunk of its k (R = grouped_gemm_detail::vector_rows(m), the chunks per grouped_gemm_detail::
        // vector_layout, of per_thread S terms, S = 256 / R), the terms of a chunk counted over the products in turn.  Each thread
        // sums every S-th term of each product for one row, as one of S slots of the row: by row (consecutive threads take
        // consecutive rows) where op(A) is A, by k (consecutive threads take consecutive terms) where it is a transpose, so that
        // the reads are coalesced either way.  The slots are added in a fixed tree, and the sum is written to C, or, for an output
        // of several chunks, to its chunk's partial sums in scratch, which grouped_chunk_reduce adds in a fixed order.  So the
        // result is deterministic and needs no atomics.
        template <typename T>
        __global__ void __launch_bounds__(256) grouped_gemv_kernel(void *const *__restrict__ table, const grouped_gemm_detail::output_record *__restrict__ outs,
                                                                   const T *__restrict__ coefs, const grouped_gemm_detail::product_record *__restrict__ prods, int nout,
                                                                   int per_thread, T *__restrict__ scratch)
        {
            constexpr int NT = 256;
            // the slots of the threads by row (part[i S + s]) and by k (part[NT + i S + s]); raw storage as in the tile kernels
            __shared__ __align__(16) unsigned char smem[2 * NT * sizeof(T)];
            T *part = reinterpret_cast<T *>(smem);

            const int b = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
            const grouped_gemm_detail::output_record o = outs[grouped_output(outs, nout, b)];
            const int R = o.m == 1 ? 1 : (o.m <= 8 ? 8 : 32), S = NT / R; // as grouped_gemm_detail::vector_rows
            const int nrb = (o.m + R - 1) / R, local = b - o.tbegin, i0 = (local % nrb) * R, c = local / nrb;
            const int lo = c * per_thread * S, hi = lo + per_thread * S;

            T byrow = T(0), byk = T(0);
            for (int p = o.pbegin, base = 0; p < o.pend && base < hi; ++p)
            {
                const grouped_gemm_detail::product_record q = prods[p];
                // the terms [lb, le) of this product in the chunk
                const int lb = lo > base ? lo - base : 0, le = hi - base < q.k ? hi - base : q.k;
                base += q.k;
                if (lb >= le){continue;}
                const int opA = q.ops & 3, opB = (q.ops >> 2) & 3;
                const bool bk = opA != grouped_gemm_detail::gop_n;
                const int i = i0 + (bk ? t / S : t % R), s = bk ? t % S : t / R;
                if (i >= o.m){continue;}
                const T *A = static_cast<const T *>(table[q.a]);
                const T *B = static_cast<const T *>(table[q.b]);
                T acc = T(0);
#pragma unroll 4
                for (int l = lb + s; l < le; l += S)
                {
                    // op(A)[i, l] is A[i + l lda] or A[l + i lda]; op(B)[l, 0] is B[l] or B[l ldb]
                    T a = bk ? A[l + static_cast<std::size_t>(i) * q.lda] : A[i + static_cast<std::size_t>(l) * q.lda];
                    if (opA == grouped_gemm_detail::gop_h){a = cuda_conj<T>::eval(a);}
                    T v = opB == grouped_gemm_detail::gop_n ? B[l] : B[static_cast<std::size_t>(l) * q.ldb];
                    if (opB == grouped_gemm_detail::gop_h){v = cuda_conj<T>::eval(v);}
                    cuda_fma<T>::eval(acc, a, v);
                }
                if (bk){byk += acc;}
                else{byrow += acc;}
            }
            part[(t % R) * S + t / R] = byrow;
            part[NT + t] = byk;
            __syncthreads();
            // thread t is now slot t % S of row t / S
            part[t] += part[NT + t];
            __syncthreads();
            grouped_slot_sum(part, S);

            const int i = i0 + t / S;
            if (t % S != 0 || i >= o.m){return;}
            if (o.chunks > 1){scratch[o.scratch + static_cast<std::size_t>(c) * o.m + i] = part[t]; return;}
            T *C = static_cast<T *>(table[o.c]) + i;
            const T alpha = coefs[2 * o.coef], beta = coefs[2 * o.coef + 1];
            // C is not read when beta is zero, as in blas, so that an output that was never set is never read
            *C = beta == T(0) ? alpha * part[t] : alpha * part[t] + beta * (*C);
        }

        // The second launch of a group with outputs of several chunks, over the blocks of the first: the blocks of an output's
        // first chunk add its partial sums in a fixed order, each block those of its own part of the output, and write C (alpha
        // times the sum, plus beta C when beta is not zero); the others return.  In a vector group (ts 0) a block takes R =
        // vector_rows(m) rows, S = 256 / R threads a row each summing every S-th chunk in turn, then the threads of a row added in
        // a fixed tree; in a tile group a block takes a ts x ts tile, each thread summing all the chunks of its elements in turn.
        template <typename T>
        __global__ void __launch_bounds__(256) grouped_chunk_reduce(void *const *__restrict__ table, const grouped_gemm_detail::output_record *__restrict__ outs,
                                                                    const T *__restrict__ coefs, int nout, int ts, const T *__restrict__ scratch)
        {
            constexpr int NT = 256;
            __shared__ __align__(16) unsigned char smem[NT * sizeof(T)];
            T *part = reinterpret_cast<T *>(smem);
            const int b = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
            const grouped_gemm_detail::output_record o = outs[grouped_output(outs, nout, b)];
            const int local = b - o.tbegin, M = o.m * o.n;
            const T alpha = coefs[2 * o.coef], beta = coefs[2 * o.coef + 1];
            const T *P = scratch + o.scratch;
            auto write = [&](int i, int j, const T &v)
            {
                T *C = static_cast<T *>(table[o.c]) + i + static_cast<std::size_t>(j) * o.ldc;
                *C = beta == T(0) ? alpha * v : alpha * v + beta * (*C);
            };
            if (o.chunks <= 1){return;}
            if (ts == 0)
            {
                const int R = o.m == 1 ? 1 : (o.m <= 8 ? 8 : 32), S = NT / R; // as grouped_gemm_detail::vector_rows
                if (local >= (o.m + R - 1) / R){return;}
                const int i = local * R + t / S;
                T v = T(0);
                if (i < o.m)
                {
                    for (int c = t % S; c < o.chunks; c += S){v += P[static_cast<std::size_t>(c) * M + i];}
                }
                part[t] = v;
                __syncthreads();
                grouped_slot_sum(part, S);
                if (t % S == 0 && i < o.m){write(i, 0, part[t]);}
                return;
            }
            const int tiles_m = (o.m + ts - 1) / ts;
            if (local >= tiles_m * ((o.n + ts - 1) / ts)){return;}
            const int i0 = (local % tiles_m) * ts, j0 = (local / tiles_m) * ts;
            for (int e = t; e < ts * ts; e += NT)
            {
                const int i = i0 + e % ts, j = j0 + e / ts;
                if (i >= o.m || j >= o.n){continue;}
                T v = T(0);
                for (int c = 0; c < o.chunks; ++c){v += P[static_cast<std::size_t>(c) * M + i + static_cast<std::size_t>(j) * o.m];}
                write(i, j, v);
            }
        }

        // launch a vector group of per_thread terms a thread a chunk on blocks blocks, then its reduction if it has outputs of
        // several chunks (whose partial sums take scratch)
        template <typename T>
        inline void launch_grouped_gemv(std::size_t blocks, std::size_t per_thread, bool chunked, void *const *table, const grouped_gemm_detail::output_record *outs,
                                        const T *coefs, const grouped_gemm_detail::product_record *prods, int nout, T *scratch, cudaStream_t stream)
        {
            grouped_gemv_kernel<T><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(table, outs, coefs, prods, nout, static_cast<int>(per_thread), scratch);
            if (chunked)
            {
                if (scratch == nullptr){RAISE_EXCEPTION("A grouped gemm vector group of several chunks was run without scratch.");}
                grouped_chunk_reduce<T><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(table, outs, coefs, nout, 0, scratch);
            }
        }

        // launch the small-problem kernel of tile side ts on blocks blocks (with chunk terms of k a chunk): on tensor cores for double
        // and complex double; then the reduction of its partial sums, in scratch, if it has outputs of several chunks
        template <typename T>
        inline void launch_grouped_gemm(std::size_t ts, std::size_t blocks, std::size_t chunk, bool chunked, void *const *table, const grouped_gemm_detail::output_record *outs,
                                        const T *coefs, const grouped_gemm_detail::product_record *prods, int nout, T *scratch, cudaStream_t stream)
        {
            const unsigned int nb = static_cast<unsigned int>(blocks);
            const int ch = static_cast<int>(chunk);
            if (chunked && scratch == nullptr){RAISE_EXCEPTION("A grouped gemm group of several chunks was run without scratch.");}
            if (ts != 16 && ts != 32 && ts != 64){RAISE_EXCEPTION("A grouped gemm group has a tile side the small-problem kernel is not built for.");}
            if constexpr (dmma_type<T>::value)
            {
                if (ts == 16){grouped_dmma_kernel<T, 16><<<nb, 256, 0, stream>>>(table, outs, coefs, prods, nout, ch, scratch);}
                else if (ts == 32){grouped_dmma_kernel<T, 32><<<nb, 256, 0, stream>>>(table, outs, coefs, prods, nout, ch, scratch);}
                else{grouped_dmma_kernel<T, 64><<<nb, 256, 0, stream>>>(table, outs, coefs, prods, nout, ch, scratch);}
            }
            else
            {
                if (ts == 16){grouped_gemm_kernel<T, 16><<<nb, 256, 0, stream>>>(table, outs, coefs, prods, nout, ch, scratch);}
                else if (ts == 32){grouped_gemm_kernel<T, 32><<<nb, 256, 0, stream>>>(table, outs, coefs, prods, nout, ch, scratch);}
                else{grouped_gemm_kernel<T, 64><<<nb, 256, 0, stream>>>(table, outs, coefs, prods, nout, ch, scratch);}
            }
            if (chunked){grouped_chunk_reduce<T><<<nb, 256, 0, stream>>>(table, outs, coefs, nout, static_cast<int>(ts), scratch);}
        }

        // the diagonals of a group, one thread an element: record of element e by a binary search of the records' first elements
        template <typename T>
        __global__ void __launch_bounds__(256) grouped_diagonal_kernel(void *const *__restrict__ table, const grouped_gemm_detail::diagonal_record *__restrict__ recs,
                                                                       const T *__restrict__ coefs, int nrec, std::int64_t nelem)
        {
            for (std::int64_t e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < nelem; e += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
            {
                int lo = 0, hi = nrec - 1;
                while (lo < hi){const int mid = (lo + hi + 1) / 2; if (recs[mid].begin <= e){lo = mid;} else{hi = mid - 1;}}
                const grouped_gemm_detail::diagonal_record x = recs[lo];
                const std::int64_t l = e - x.begin;
                const std::int64_t j = (l / x.npost) % x.d;
                const T v = coefs[2 * x.coef] * static_cast<const T *>(table[x.diag])[j] * static_cast<const T *>(table[x.in])[l];
                static_cast<T *>(table[x.out])[x.rotate ? (l % x.npost) * x.d + j : l] = v;
            }
        }

    } // namespace ptr_batch_detail

    template <>
    class ptr_batch_algebra<cuda_backend>
    {
    public:
        using transform_type = typename cuda_backend::transform_type;
        using int_type = typename traits<cuda_backend>::int_type;

        template <typename T>
        static inline void
        gemm_ptr_batch(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, const T *const *A,
                       int_type lda, const T *const *B, int_type ldb, T beta, T *const *C, int_type ldc, std::size_t count,
                       const gemm_ptr_batch_extents &extents = gemm_ptr_batch_extents{})
        {
            ASSERT(opA != cuda_backend::op_c && opB != cuda_backend::op_c, "gemm_ptr_batch does not implement the conjugate-without-transpose pseudo transform.");
            if (count == 0){return;}
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemm_ptr_batch call failed.  The cuda environment has not yet been initialised.");

            //the pointers are on the side the active computeScope selects, so on the host each element is a host gemm
            if (computeScope::on_host())
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    CALL_AND_HANDLE(cuda_host_ops::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc), "Host gemm_ptr_batch element failed.");
                }
                return;
            }

            //for small batches we just do the individual gemms
            if (count < ptr_batch_min_count)
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    CALL_AND_HANDLE(backend_algebra<cuda_backend>::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc),
                                    "Failed to compute a small pointer batch as a loop of gemms.");
                }
                return;
            }

            ASSERT(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "gemm_ptr_batch: the batch count exceeds what cublas accepts.");

            auto &sc = ptr_batch_detail::scratch();
            const void **host = sc.acquire(3 * count);
            for (std::size_t i = 0; i < count; ++i)
            {
                host[i] = static_cast<const void *>(A[i]);
                host[count + i] = static_cast<const void *>(B[i]);
                host[2 * count + i] = static_cast<const void *>(C[i]);
            }
            void **device = sc.device();
            CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(device, host, 3 * count * sizeof(void *), cudaMemcpyHostToDevice, hCuda())), "Failed to stage the gemm_ptr_batch pointer arrays onto the device.");
            sc.released();

            const T *const *dA = reinterpret_cast<const T *const *>(device);
            const T *const *dB = reinterpret_cast<const T *const *>(device + count);
            T *const *dC = reinterpret_cast<T *const *>(device + 2 * count);

            CALL_AND_HANDLE(cublas_ptr::gemm_batched(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc, static_cast<int>(count)), "Failed to compute a cublas pointer array batched gemm.");
            // record again behind the gemm, so that reusing the slot also waits for the gemm that reads its device copy (which matters
            // when the slot is next used from another stream)
            sc.released();
        }
    };

    // On the device the table lives in a pinned staging slot and is copied over in one transfer; on the host side it is used in place.
    template <>
    class ptr_batch_table<cuda_backend>
    {
    public:
        using transform_type = typename cuda_backend::transform_type;
        using int_type = typename traits<cuda_backend>::int_type;

        void **host(std::size_t n)
        {
            m_on_host = computeScope::on_host();
            if (m_on_host)
            {
                if (m_ptrs.size() < n){m_ptrs.resize(n);}
                m_host = m_ptrs.data();
            }
            else
            {
                m_scratch = &ptr_batch_detail::scratch();
                m_host = n == 0 ? nullptr : const_cast<void **>(m_scratch->acquire(n));
            }
            m_ring = (m_on_host || n == 0) ? nullptr : m_scratch;
            m_slot = m_ring != nullptr ? m_ring->slot() : 0;
            m_device = m_host;
            m_size = n;
            return m_host;
        }

        // stages the slot host() acquired, from the same scratch
        void stage(std::size_t n)
        {
            ASSERT(n <= m_size, "A gemm pointer table was staged with more pointers than host() made room for.");
            if (m_on_host || n == 0){return;}
            ASSERT(m_scratch != nullptr && m_host != nullptr, "A gemm pointer table was staged without a host() call.");
            m_device = m_scratch->device();
            ASSERT(m_device != nullptr, "A gemm pointer table has no device staging buffer.");
            CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(m_device, m_host, n * sizeof(void *), cudaMemcpyHostToDevice, hCuda())), "Failed to stage a gemm pointer table onto the device.");
            m_scratch->released();
            m_scratch = nullptr;
        }

        template <typename T>
        void gemm(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, int_type lda, int_type ldb, T beta, int_type ldc, std::size_t offset, std::size_t count)
        {
            ASSERT(opA != cuda_backend::op_c && opB != cuda_backend::op_c, "A gemm pointer table does not implement the conjugate-without-transpose pseudo transform.");
            if (count == 0 || m == 0 || n == 0){return;}
            ASSERT(k > 0, "A gemm pointer table call has an empty contraction.");
            ASSERT(offset + 3 * count <= m_size, "A gemm pointer table call reads past the table.");
            const T *const *A = reinterpret_cast<const T *const *>(m_host + offset);
            const T *const *B = reinterpret_cast<const T *const *>(m_host + offset + count);
            T *const *C = reinterpret_cast<T *const *>(m_host + offset + 2 * count);
            if (m_on_host)
            {
                for (std::size_t i = 0; i < count; ++i){CALL_AND_HANDLE(cuda_host_ops::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc), "Host gemm pointer table element failed.");}
                return;
            }
            if (count < ptr_batch_min_count)
            {
                for (std::size_t i = 0; i < count; ++i){CALL_AND_HANDLE(backend_algebra<cuda_backend>::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc), "Failed to compute a small gemm pointer table call.");}
                return;
            }
            ASSERT(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "A gemm pointer table call exceeds the batch count cublas accepts.");
            void **d = m_device + offset;
            CALL_AND_HANDLE(cublas_ptr::gemm_batched(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, reinterpret_cast<const T *const *>(d), lda,
                                                     reinterpret_cast<const T *const *>(d + count), ldb, &beta, reinterpret_cast<T *const *>(d + 2 * count), ldc, static_cast<int>(count)),
                            "Failed to compute a gemm pointer table call.");
        }

        // Stage the first n pointers, which plan was finalised for, with the plan's kernel records copied in behind them, in one copy.
        template <typename T>
        void stage(std::size_t n, const grouped_gemm_plan<T, cuda_backend> &plan)
        {
            if (!plan.built() || n != plan.nptr()){RAISE_EXCEPTION("A grouped gemm plan was staged with a pointer table it was not finalised for.");}
            if (m_on_host || plan.record_bytes() == 0){CALL_AND_RETHROW(stage(n)); return;}
            const std::size_t words = plan.table_words();
            if (words > m_size || m_host == nullptr){RAISE_EXCEPTION("A grouped gemm pointer table has no room for the plan's kernel records.");}
            std::memcpy(static_cast<void *>(m_host + plan.record_offset()), static_cast<const void *>(plan.records()), plan.record_bytes());
            CALL_AND_RETHROW(stage(words));
        }

        // Group g of plan.  On the host side every item is a loop of host gemms.  On the device, the items too large for the
        // kernel go to cuBLAS (a batch as one pointer-array call, an output as a gemm per product) and every small output of the
        // group is computed by one launch of the small-problem kernel, or of the vector kernel when they are all single columns.
        template <typename T>
        void grouped(const grouped_gemm_plan<T, cuda_backend> &plan, std::size_t g)
        {
            const auto &gr = plan.group(g);
            if (m_on_host)
            {
                for (std::size_t i = plan.group_batch_begin(g); i < gr.batch_end; ++i)
                {
                    const auto &x = plan.batch(i);
                    CALL_AND_RETHROW(gemm<T>(x.opA, x.opB, x.m, x.n, x.k, x.alpha, x.lda, x.ldb, x.beta, x.ldc, x.offset, x.count));
                }
                for (std::size_t o = plan.group_output_begin(g); o < gr.output_end; ++o)
                {
                    CALL_AND_RETHROW(plan.loop_output(o, m_host, [](auto &&...a){cuda_host_ops::gemm(a...);}));
                }
                for (std::size_t i = plan.group_diagonal_begin(g); i < gr.diagonal_end; ++i){plan.loop_diagonal(i, m_host);}
                return;
            }

            for (std::size_t l = gr.large_begin; l < gr.large_end; ++l)
            {
                const auto &item = plan.large(l);
                if (item.batch)
                {
                    const auto &x = plan.batch(item.index);
                    CALL_AND_RETHROW(gemm<T>(x.opA, x.opB, x.m, x.n, x.k, x.alpha, x.lda, x.ldb, x.beta, x.ldc, x.offset, x.count));
                }
                else
                {
                    CALL_AND_RETHROW(plan.loop_output(item.index, m_host, [](auto &&...a){backend_algebra<cuda_backend>::gemm(a...);}));
                }
            }

            if (gr.tiles == 0 && gr.elements == 0){return;}
            if (m_device == nullptr || m_device == m_host){RAISE_EXCEPTION("A grouped gemm group was run before its pointer table was staged.");}
            using output_record = grouped_gemm_detail::output_record;
            using product_record = grouped_gemm_detail::product_record;
            const unsigned char *rec = reinterpret_cast<const unsigned char *>(m_device + plan.record_offset());
            if (gr.elements != 0)
            {
                const auto *diags = reinterpret_cast<const grouped_gemm_detail::diagonal_record *>(rec + plan.diagonal_offset()) + plan.group_diagonal_begin(g);
                const int nrec = static_cast<int>(gr.diagonal_end - plan.group_diagonal_begin(g));
                const std::int64_t nelem = static_cast<std::int64_t>(gr.elements);
                const unsigned int blocks = static_cast<unsigned int>(std::min<std::int64_t>((nelem + 255) / 256, 65535));
                ptr_batch_detail::grouped_diagonal_kernel<T><<<blocks, 256, 0, hCuda()>>>(m_device, diags, reinterpret_cast<const T *>(rec + plan.coef_offset()), nrec, nelem);
                CALL_AND_HANDLE(cuda_safe_call(cudaPeekAtLastError()), "Failed to launch the grouped diagonal kernel.");
            }
            if (gr.tiles == 0){return;}
            const output_record *outs = reinterpret_cast<const output_record *>(rec) + gr.small_begin;
            const T *coefs = reinterpret_cast<const T *>(rec + plan.coef_offset());
            const product_record *prods = reinterpret_cast<const product_record *>(rec + plan.product_offset());
            const int nout = static_cast<int>(gr.small_end - gr.small_begin);
            if (gr.vector)
            {
                T *scratch = static_cast<T *>(m_host[plan.scratch_slot()]);
                CALL_AND_RETHROW(ptr_batch_detail::launch_grouped_gemv<T>(gr.tiles, gr.chunk, gr.scratch != 0, m_device, outs, coefs, prods, nout, scratch, hCuda()));
            }
            else
            {
                T *scratch = static_cast<T *>(m_host[plan.scratch_slot()]);
                CALL_AND_RETHROW(ptr_batch_detail::launch_grouped_gemm<T>(gr.tile, gr.tiles, gr.chunk, gr.scratch != 0, m_device, outs, coefs, prods, nout, scratch, hCuda()));
            }
            CALL_AND_HANDLE(cuda_safe_call(cudaPeekAtLastError()), "Failed to launch the grouped gemm kernel.");
        }

        // Record the staged slot's event again behind the work issued from it, so that its reuse (from any stream) waits for the
        // launches that read its device copy and not only for the copy.  Called after the last group or call of a table.
        void finish()
        {
            if (m_ring == nullptr){return;}
            CALL_AND_RETHROW(m_ring->released(m_slot));
            m_ring = nullptr;
        }

    private:
        std::vector<void *> m_ptrs;
        ptr_batch_detail::ptr_batch_scratch *m_scratch = nullptr;
        ptr_batch_detail::ptr_batch_scratch *m_ring = nullptr; // the ring and slot host() acquired, for finish()
        std::size_t m_slot = 0;
        void **m_host = nullptr;
        void **m_device = nullptr;
        std::size_t m_size = 0;
        bool m_on_host = false;
    };

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_
