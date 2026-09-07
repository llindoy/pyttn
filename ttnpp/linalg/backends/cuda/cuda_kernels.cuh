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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_KERNELS_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_KERNELS_CUH_

#include <cuda_runtime.h>
#include <cuda/std/complex>


// a file containing the kernels used for the linear algebra routines.
// TODO: add kernel for setting a block of a tensor

namespace linalg
{
    namespace cuda_kernels
    {
        struct andOp
        {
            __device__ bool operator()(const bool& a, const bool& b) const{return a && b;}
        };

        template <typename T>
        struct mulOp
        {
            __device__ T operator()(const T& a, const T& b) const{return a*b;}
        };

        template <typename T>
        __device__ inline void atomic_add_helper(T* addr, const T& val)
        {
            atomicAdd(addr, val);
        }

        template <typename T>
        __device__ inline void atomic_add_helper(cuda::std::complex<T>* addr, const cuda::std::complex<T>& val)
        {
            T* real_ptr = reinterpret_cast<T*>(addr);
            atomicAdd(real_ptr, val.real());
            atomicAdd(real_ptr + 1, val.imag());
        }

        template <typename T>
        __global__ void trace_grid_atomic(const T* __restrict__ A, size_t n, size_t incx, T* __restrict__ out)
        {
            T local = 0;
            for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x)
            {
                // A[i*incx], matching eblas_kernels::trace - the caller passes the
                // stride BETWEEN diagonal elements, not the row length
                local += A[i*incx];
            }

            // extern __shared__ arrays share one symbol across every instantiation of
            // every kernel in this translation unit regardless of element type, so a
            // dynamic-shared-memory array must always be declared with the same
            // (byte) type here and reinterpret_cast to whatever T this instantiation
            // actually needs - otherwise mixing e.g. T=complex<float> and
            // T=complex<double> kernels in one build is a hard compile error.
            extern __shared__ unsigned char sdata_raw[];
            T *sdata = reinterpret_cast<T *>(sdata_raw);
            int tid = threadIdx.x;
            sdata[tid] = local;
            __syncthreads();
            
            for(size_t s = blockDim.x >> 1; s > 0; s >>=1)
            {
                if(tid < s) sdata[tid] += sdata[tid +s];
                __syncthreads();
            }

            if(tid == 0)
            {
                // atomic_add_helper rather than atomicAdd: there is no atomicAdd for
                // cuda::std::complex, and the helper does the two component adds
                atomic_add_helper(out, sdata[0]);
            }
        }

        template <typename T>
        __global__ void copy_tensor3_strided(const T* __restrict__ src, T* __restrict dst, size_t D, size_t H, size_t W, size_t Hout)
        {
            size_t w = blockIdx.x * blockDim.x + threadIdx.x;   //fastest index
            size_t h = blockIdx.y * blockDim.y + threadIdx.y;
            size_t d = blockIdx.z * blockDim.z + threadIdx.z;

            if(w < W && h < H && d < D)
            {
                dst[ (d*Hout + h)*W+w] = src[ (d*H + h)*W + w];
            }
        }

        template <typename T>
        __global__ void copy_tensor3_append(const T* __restrict__ src, T* __restrict dst, size_t D, size_t H, size_t W, size_t iadd, size_t Hout)
        {
            size_t w = blockIdx.x * blockDim.x + threadIdx.x;   //fastest index
            size_t h = blockIdx.y * blockDim.y + threadIdx.y;
            size_t d = blockIdx.z * blockDim.z + threadIdx.z;

            if(w < W && h < iadd && d < D)
            {
                // The padding buffer is candidate-major: row h holds one padding
                // vector of length D*W, so the source index is (h*D + d)*W + w --
                // matching the blas reference pad[(j*n1 + i)*n3 + k].  The previous
                // (d*H + h)*W + w read scrambled slices of the candidate matrix
                // (and used the old bond dimension H as a stride into a buffer
                // whose layout does not involve H at all), silently appending
                // garbage vectors on the cuda backend.
                dst[ (d*Hout + (h + H))*W+w] = src[ (h*D + d)*W + w];
            }
        }

        // ---------------------------------------------------------------------------------
        // Kernel metadata parameter structs.
        //
        // The index metadata these kernels need (dims/strides/offsets) is a handful of
        // arrays of at most MAX_D words, rebuilt on the host for every single call.  Passing
        // it through device pointers forced each launch site to cudaMalloc + a *blocking*
        // cudaMemcpy + cudaFree per array - profiling a half-second circuit run measured
        // ~10k cudaMalloc/cudaFree pairs and ~11k H2D copies averaging 44 bytes, roughly a
        // third of the wall time, and every blocking copy is an implicit stream sync that
        // also blocks any attempt at stream parallelism.
        //
        // Instead the metadata is bundled into a POD struct passed to the kernel BY VALUE,
        // which the driver places in the kernel's constant parameter space.  That space is
        // 4 kB; the largest struct below is 1032 bytes (four MAX_D=32 size_t arrays plus the
        // rank) giving ~1056 bytes of total parameters for copy_tensor_subblock_nd, so a
        // single MAX_D = 32 instantiation covers the whole supported rank range with no need
        // for a narrower fast path.  The device-side index algebra is unchanged: `dims[d]`
        // simply became `meta.dims[d]`.
        // ---------------------------------------------------------------------------------

        // Metadata for copy_tensor_subblock_nd: the source strides/dims, the destination
        // strides, and the per-axis destination offset ("skip"), all length D, plus the rank.
        template <size_t MAX_D = 32>
        struct subblock_meta
        {
            static constexpr size_t max_rank = MAX_D;

            size_t src_strides[MAX_D];
            size_t src_dims[MAX_D];
            size_t dst_strides[MAX_D];
            size_t dst_offset[MAX_D];
            size_t D;
        };

        template <typename T, size_t MAX_D=32>
        __global__ void copy_tensor_subblock_nd(const T* __restrict__ src, T* __restrict dst,
            subblock_meta<MAX_D> meta, size_t nelem)
        {
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if(idx >= nelem){return;}

            const size_t D = meta.D;

            //now we go ahead and unravel the linear 1d coordinate into the D-d coordinate space
            size_t coord[MAX_D];
            size_t tmp = idx;
            for(size_t id = 0; id < D; ++id)
            {
                // peel off axes fastest-varying first (row-major unravelling, matching
                // set_tensor_block's stride convention where the last axis has stride 1):
                // id=0 -> d=D-1, id=D-1 -> d=0.  The previous "id-(D+1)" formula underflowed
                // (size_t is unsigned and id < D+1), reading/writing far out of bounds.
                size_t d = D-1-id;
                coord[d] = tmp % meta.src_dims[d];
                tmp /= meta.src_dims[d];
            }

            //now compute the offsets
            size_t src_off = 0;
            size_t dst_off = 0;
            for(size_t d = 0; d < D; ++d)
            {
                src_off += coord[d] * meta.src_strides[d];
                dst_off += (coord[d]+meta.dst_offset[d]) * meta.dst_strides[d];
            }

            dst[dst_off] = src[src_off];
        }

        // CUDA's native atomicAdd has no overload for cuda::std::complex<T> - decompose into two
        // real atomicAdd calls against the real/imaginary parts, relying on the same
        // guaranteed-contiguous two-scalars layout std::complex itself guarantees.  Real T
        // (the non-complex overload) just forwards straight to the native atomicAdd.

        // Exact zero test, mirroring the host-side `wv == T(0)` skips in
        // sop_ttn_contraction.hpp - cuda::std::complex has no operator== against a scalar
        // literal usable in device code here, so test the components.
        template <typename T>
        __device__ inline bool is_zero_helper(const T& val)
        {
            return val == T(0);
        }

        template <typename T>
        __device__ inline bool is_zero_helper(const cuda::std::complex<T>& val)
        {
            return val.real() == T(0) && val.imag() == T(0);
        }

        // Metadata for scatter_accumulate_block.  dest_stride carries N+1 entries (the trailing
        // one is the stride of Ai's column index), hence the MAX_D+1 array bound.  Passed by
        // value for the reasons documented on subblock_meta above; 528 bytes at MAX_D = 32.
        template <size_t MAX_D = 32>
        struct scatter_block_meta
        {
            static constexpr size_t max_rank = MAX_D;

            size_t Adims[MAX_D];
            size_t dest_stride[MAX_D + 1];
            size_t N;
        };

        // GPU port of sop_ttn_contraction.hpp's add_block: scatter-accumulates lcoeff*Ai(ad,ah) into
        // dest[coeff_index + matrix_index] for every (ad, ah) in Ai (shape Ai_rows x Ai_cols), where
        // matrix_index is computed from Ai's row index `ad` unravelled into Aind[0..N-1] (odometer
        // over Adims[0..N-1], same row-major/last-axis-fastest convention as copy_tensor_subblock_nd
        // above - reused verbatim) plus Aind[N]=ah, dotted against dest_stride.  Different calls (one
        // per (ind,ri) sparse operator term, from the host-side loop in sop_ttn_contraction_branch)
        // can legitimately target the same dest index, so this must accumulate atomically, not just
        // scatter-place - see sop_ttn_contraction.hpp's own comment on why add_block's `+=` is a real
        // accumulation.
        template <typename T, size_t MAX_D = 32>
        __global__ void scatter_accumulate_block(const T* __restrict__ Ai, size_t Ai_rows, size_t Ai_cols,
            scatter_block_meta<MAX_D> meta,
            T lcoeff, size_t coeff_index, T* __restrict__ dest)
        {
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            size_t nelem = Ai_rows * Ai_cols;
            if (idx >= nelem) { return; }

            const size_t N = meta.N;

            size_t ah = idx % Ai_cols;
            size_t ad = idx / Ai_cols;

            size_t coord[MAX_D];
            size_t tmp = ad;
            for (size_t id = 0; id < N; ++id)
            {
                size_t d = N - 1 - id;
                coord[d] = tmp % meta.Adims[d];
                tmp /= meta.Adims[d];
            }

            size_t matrix_index = ah * meta.dest_stride[N];
            for (size_t d = 0; d < N; ++d)
            {
                matrix_index += coord[d] * meta.dest_stride[d];
            }

            atomic_add_helper(dest + (coeff_index + matrix_index), lcoeff * Ai[ad * Ai_cols + ah]);
        }

        // Metadata for scatter_accumulate_dense_block: scatter_block_meta plus the dense
        // section's own child dimensions.  784 bytes at MAX_D = 32, passed by value.
        template <size_t MAX_D = 32>
        struct scatter_dense_block_meta
        {
            static constexpr size_t max_rank = MAX_D;

            size_t Adims[MAX_D];
            size_t dense_dims[MAX_D];
            size_t dest_stride[MAX_D + 1];
            size_t N;
        };

        // GPU port of sop_ttn_contraction.hpp's add_dense_block.  Where scatter_accumulate_block
        // above places one sparse term, this places a node's whole dense section in a single
        // launch: the destination index for (flat, o, ad, ah) is
        //     base0 + cbase(flat) + adoff(ad) + o*Ai_cols + ah
        // with cbase unravelling `flat` over the dense child dims and adoff unravelling `ad` over
        // Adims, both last-axis-fastest exactly as scatter_accumulate_block does, and the value
        // added is rcoeff * w[flat*dw + o] * Ai(ad, ah).  Distinct (flat, o) pairs can land on the
        // same destination, so this accumulates atomically for the same reason add_block does.
        template <typename T, size_t MAX_D = 32>
        __global__ void scatter_accumulate_dense_block(const T* __restrict__ Ai, size_t Ai_rows, size_t Ai_cols,
            const T* __restrict__ w, size_t nrows, size_t dw,
            scatter_dense_block_meta<MAX_D> meta,
            T rcoeff, size_t base0, T* __restrict__ dest)
        {
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            size_t nelem = nrows * dw * Ai_rows * Ai_cols;
            if (idx >= nelem) { return; }

            const size_t N = meta.N;

            size_t ah = idx % Ai_cols;
            size_t rest = idx / Ai_cols;
            size_t ad = rest % Ai_rows;
            rest /= Ai_rows;
            size_t o = rest % dw;
            size_t flat = rest / dw;

            T wv = rcoeff * w[flat * dw + o];
            if (is_zero_helper(wv)) { return; }

            size_t cbase = 0;
            size_t tmp = flat;
            for (size_t id = 0; id < N; ++id)
            {
                size_t d = N - 1 - id;
                size_t ci = tmp % meta.dense_dims[d];
                tmp /= meta.dense_dims[d];
                cbase += ci * meta.Adims[d] * meta.dest_stride[d];
            }

            size_t adoff = 0;
            tmp = ad;
            for (size_t id = 0; id < N; ++id)
            {
                size_t d = N - 1 - id;
                size_t ai = tmp % meta.Adims[d];
                tmp /= meta.Adims[d];
                adoff += ai * meta.dest_stride[d];
            }

            atomic_add_helper(dest + (base0 + cbase + adoff + o * Ai_cols + ah), wv * Ai[ad * Ai_cols + ah]);
        }

        template <typename T>
        __global__ void compare(const T *a, const T* b, const size_t n, bool *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            if(tidx < n)
            {
                out[tidx] = (a[tidx] == b[tidx]);
            }
        }

        template <typename T>
        __global__ void addition_assign_array(const T *in, const size_t n, T *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] += in[tidx];
            }
        }

        template <typename T>
        __global__ void subtraction_assign_array(const T *in, const size_t n, T *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] -= in[tidx];
            }
        }
    
        template <typename T>
        __global__ void copy_real_to_complex_array(const T *in, const size_t n, cuda::std::complex<T> *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] = cuda::std::complex<T>(in[tidx], 0.0);
            }
        }

        template <typename T>
        static __global__ void addition_assign_real_to_complex_array(const T *in, const size_t n, cuda::std::complex<T> *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] += cuda::std::complex<T>(in[tidx], 0.0);
            }
        }

        template <typename T>
        static __global__ void subtraction_assign_real_to_complex_array(const T *in, const size_t n, cuda::std::complex<T> *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] -= cuda::std::complex<T>(in[tidx], 0.0);
            }
        }

        template <typename T>
        static __global__ void fill_matrix_block(const T *src, size_t m1, size_t n1, T *dest, size_t m2, size_t n2)
        {
            unsigned int tidx, tidy;
            unsigned int stridex = blockDim.x * gridDim.x;
            unsigned int stridey = blockDim.y * gridDim.y;

#pragma unroll
            for (tidx = threadIdx.x + blockDim.x * blockIdx.x; tidx < m2; tidx += stridex)
            {
                if (tidx < m1)
                {
                    for (tidy = threadIdx.y + blockDim.y * blockIdx.y; tidy < n2; tidy += stridey)
                    {
                        if (tidy < n1)
                        {
                            dest[tidx * n2 + tidy] = src[tidx * n1 + tidy];
                        }
                        else
                        {
                            dest[tidx * n2 + tidy] = T(0);
                        }
                    }
                }
                else
                {
                    for (tidy = threadIdx.y + blockDim.y * blockIdx.y; tidy < n2; tidy += stridey)
                    {
                        dest[tidx * n2 + tidy] = T(0);
                    }
                }
            }
        }

        template <typename T>
        static __global__ void complex_conjugate(const cuda::std::complex<T> *const in, const size_t n, cuda::std::complex<T> *const out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] = conj(in[tidx]);
            }
        }

        template <typename T>
        static __global__ void vector_scalar_product(int N, T A, const T *X, int INCX, T *Y, int INCY)
        {

            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

            if (A == T(1.0))
            {
#pragma unroll
                for (; tidx < N; tidx += stride)
                {
                    Y[tidx * INCY] = X[tidx * INCX];
                }
            }
            else
            {
#pragma unroll
                for (; tidx < N; tidx += stride)
                {
                    Y[tidx * INCY] = A * X[tidx * INCX];
                }
            }
        }

        template <typename T>
        static __global__ void axpy_conj(const cuda::std::complex<T> *in, const size_t n, cuda::std::complex<T> *out)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                out[tidx] = conj(in[tidx]);
            }
        }


        template <typename T, typename expr>
        static __global__ void eval_expression_strided_kernel(T *res, size_t n, size_t resstride, expr op)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                res[tidx * resstride] = op[tidx];
            }
        }

        template <typename T, typename expr>
        static __global__ void eval_add_expression_strided_kernel(T *res, size_t n, size_t resstride, expr op)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                res[tidx * resstride] -= op[tidx];
            }
        }

        template <typename T, typename expr>
        static __global__ void eval_sub_expression_strided_kernel(T *res, size_t n, size_t resstride, expr op)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                res[tidx * resstride] += op[tidx];
            }
        }

        template <typename T, typename expr>
        static __global__ void eval_expression_kernel(T *res, size_t n, expr op)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                res[tidx] = op[tidx];
            }
        }

        template <typename T, typename expr>
        static __global__ void eval_add_expression_kernel(T *res, size_t n, expr op)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                res[tidx] += op[tidx];
            }
        }

        template <typename T, typename expr>
        static __global__ void eval_sub_expression_kernel(T *res, size_t n, expr op)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < n; tidx += stride)
            {
                res[tidx] -= op[tidx];
            }
        }

        // kernel for filling an array with a value
        template <typename T>
        __global__ void fill_n(T *devPtr, const size_t m, const T val)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < m; tidx += stride)
            {
                devPtr[tidx] = val;
            }
        }

        template <typename T>
        __global__ void fill_n_strided(T *devPtr, const size_t m, const size_t inc, const T val)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < m; tidx += stride)
            {
                devPtr[tidx * inc] = val;
            }
        }


        template <typename T, typename Func, typename... Args>
        __global__ void fill_func_1(T *devPtr, const size_t m, Func f, Args... args)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

#pragma unroll
            for (; tidx < m; tidx += stride)
            {
                devPtr[tidx] = f(tidx, args...);
            }
        }

        template <typename T, typename Func, typename... Args>
        __global__ void fill_func_2(T *devPtr, const size_t m, const size_t n, Func f, Args... args)
        {
            unsigned int tidx, tidy;
            unsigned int stridex = blockDim.x * gridDim.x;
            unsigned int stridey = blockDim.y * gridDim.y;

#pragma unroll
            for (tidx = threadIdx.x + blockDim.x * blockIdx.x; tidx < m; tidx += stridex)
            {
                for (tidy = threadIdx.y + blockDim.y * blockIdx.y; tidy < n; tidy += stridey)
                {
                    devPtr[tidx * n + tidy] = f(tidx, tidy, args...);
                }
            }
        }

        template <typename T, typename Func, typename... Args>
        __global__ void fill_func_3(T *devPtr, const size_t m, const size_t n, const size_t o, Func f, Args... args)
        {
            unsigned int tidx, tidy, tidz;
            unsigned int stridex = blockDim.x * gridDim.x;
            unsigned int stridey = blockDim.y * gridDim.y;
            unsigned int stridez = blockDim.z * gridDim.z;

#pragma unroll
            for (tidx = threadIdx.x + blockDim.x * blockIdx.x; tidx < m; tidx += stridex)
            {
                for (tidy = threadIdx.y + blockDim.y * blockIdx.y; tidy < n; tidy += stridey)
                {
                    for (tidz = threadIdx.z + blockDim.z * blockIdx.z; tidz < o; tidz += stridez)
                    {
                        devPtr[(tidx * n + tidy) * o + tidz] = f(tidx, tidy, tidz, args...);
                    }
                }
            }
        }

        template <typename OPA, typename OPB, typename T1, typename T2, typename T3, typename T4, typename T5>
        __global__ void elementwise_multiplication(const size_t m, const size_t n, T1 alpha, const T2 *A, const T3 *B, T4 beta, T5 *C, OPA opa, OPB opb)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

            if (beta != T4(0.0))
            {
                if (alpha != T1(1.0))
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx] = alpha * opa(A[tidx]) * opb(B[tidx]) + beta * C[tidx];
                        }
                        else
                        {
                            C[tidx] = T5(0.0);
                        }
                    }
                }
                else
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx] = opa(A[tidx]) * opb(B[tidx]) + beta * C[tidx];
                        }
                        else
                        {
                            C[tidx] = T5(0.0);
                        }
                    }
                }
            }
            else
            {
                if (alpha != T1(1.0))
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx] = alpha * opa(A[tidx]) * opb(B[tidx]);
                        }
                        else
                        {
                            C[tidx] = T5(0.0);
                        }
                    }
                }
                else
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx] = opa(A[tidx]) * opb(B[tidx]);
                        }
                        else
                        {
                            C[tidx] = T5(0.0);
                        }
                    }
                }
            }
        }

        template <typename OPA, typename OPB, typename T1, typename T2, typename T3, typename T4, typename T5>
        __global__ void elementwise_multiplication_strided(const size_t m, const size_t n, T1 alpha, const T2 *A, const size_t inca, const T3 *B, const size_t incb, T4 beta, T5 *C, const size_t incc, OPA opa, OPB opb)
        {
            unsigned int tidx = threadIdx.x + blockDim.x * blockIdx.x;
            unsigned int stride = blockDim.x * gridDim.x;

            if (beta != T4(0.0))
            {
                if (alpha != T1(1.0))
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx * incc] = alpha * opa(A[tidx * inca]) * opb(B[tidx * incb]) + beta * C[tidx * incc];
                        }
                        else
                        {
                            C[tidx * incc] = T5(0.0);
                        }
                    }
                }
                else
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx * incc] = opa(A[tidx * inca]) * opb(B[tidx * incb]) + beta * C[tidx * incc];
                        }
                        else
                        {
                            C[tidx * incc] = T5(0.0);
                        }
                    }
                }
            }
            else
            {
                if (alpha != T1(1.0))
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx * incc] = alpha * opa(A[tidx * inca]) * opb(B[tidx * incb]);
                        }
                        else
                        {
                            C[tidx * incc] = T5(0.0);
                        }
                    }
                }
                else
                {
#pragma unroll
                    for (; tidx < n; tidx += stride)
                    {
                        if (tidx < m)
                        {
                            C[tidx * incc] = opa(A[tidx * inca]) * opb(B[tidx * incb]);
                        }
                        else
                        {
                            C[tidx * incc] = T5(0.0);
                        }
                    }
                }
            }
        }

        // diagonal matrix * dense matrix
        template <size_t TILE_DIM, size_t BLOCK_ROWS, typename OPA, typename OPB, typename T1, typename T2, typename T3, typename T4, typename T5>
        __global__ void dgm_dm_m(const size_t m, const size_t n, const size_t k, T1 alpha, const T2 *  __restrict__ A, const size_t inca, const T3 *  __restrict__ B, const size_t ldb, T4 beta, T5 *  __restrict__ C, const size_t ldc, OPA opa, OPB opb)
        {
            size_t min_km = m > k ? k : m;
            size_t x = blockIdx.x * TILE_DIM + threadIdx.x; // col
            size_t y = blockIdx.y * TILE_DIM + threadIdx.y; // row

            size_t sstr = TILE_DIM;
            size_t bskip = TILE_DIM * sstr;
            // see sdata_raw comment above re: extern __shared__ symbol sharing
            extern __shared__ unsigned char sdata_raw[];
            T5 *local_buffer = reinterpret_cast<T5 *>(sdata_raw);
            T3 *blocal = reinterpret_cast<T3 *>(local_buffer);
            decltype(T1() * T2()) *alocal = reinterpret_cast<decltype(T1() * T2()) *>(local_buffer + bskip);

//__shared__ T2 alocal[TILE_DIM];
//__shared__ T3 blocal[TILE_DIM*TILE_DIM];

// read the B array to shared memory
#pragma unroll
            for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
            {
                if (y + j < min_km && x < n)
                {
                    blocal[(threadIdx.y + j) * sstr + threadIdx.x] = B[(y + j) * ldb + x];
                }
            }
            // read the A array to shared memory
            if (threadIdx.x == 0)
            {
                if (alpha != T1(1.0))
                {
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_km)
                        {
                            alocal[threadIdx.y + j] = alpha * opa(A[(y + j) * inca]);
                        }
                    }
                }
                else
                {
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_km)
                        {
                            alocal[threadIdx.y + j] = opa(A[(y + j) * inca]);
                        }
                    }
                }
            }

            __syncthreads();

            if (beta != T4(0.0))
            {
                if (x < n)
                {
#pragma unroll
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_km)
                        {
                            C[(y + j) * ldc + x] = alocal[threadIdx.y + j] * opb(blocal[(threadIdx.y + j) * sstr + threadIdx.x]) + beta * C[(y + j) * ldc + x];
                        }
                        else if (y + j < m)
                        {
                            C[(y + j) * ldc + x] *= beta;
                        }
                    }
                }
            }
            else
            {
                if (x < n)
                {
#pragma unroll
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_km)
                        {
                            C[(y + j) * ldc + x] = alocal[threadIdx.y + j] * opb(blocal[(threadIdx.y + j) * sstr + threadIdx.x]);
                        }
                        else if (y + j < m)
                        {
                            C[(y + j) * ldc + x] = T5(0.0);
                        }
                    }
                }
            }
        }

        // diagonal matrix * transpose(dense matrix)
        template <size_t TILE_DIM, size_t BLOCK_ROWS, typename OPA, typename OPB, typename T1, typename T2, typename T3, typename T4, typename T5>
        __global__ void dgm_dm_mt(const size_t m, const size_t n, const size_t k, T1 alpha, const T2 *  __restrict__ A, const size_t inca, const T3 *  __restrict__ B, const size_t ldb, T4 beta, T5 *  __restrict__ C, const size_t ldc, OPA opa, OPB opb)
        {
            size_t min_km = m > k ? k : m;

            size_t x = blockIdx.x * TILE_DIM + threadIdx.x; // col
            size_t y = blockIdx.y * TILE_DIM + threadIdx.y; // row

            size_t sstr = TILE_DIM + 1;
            size_t bskip = TILE_DIM * sstr;
            // see sdata_raw comment above re: extern __shared__ symbol sharing
            extern __shared__ unsigned char sdata_raw[];
            T5 *local_buffer = reinterpret_cast<T5 *>(sdata_raw);
            T3 *blocal = reinterpret_cast<T3 *>(local_buffer);
            decltype(T1() * T2()) *alocal = reinterpret_cast<decltype(T1() * T2()) *>(local_buffer + bskip);

//__shared__ T2 alocal[TILE_DIM];
//__shared__ T3 blocal[TILE_DIM*(TILE_DIM+1)];

// read the B array to shared memory
#pragma unroll
            for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
            {
                if (y + j < n && x < k)
                {
                    blocal[(threadIdx.y + j) * sstr + threadIdx.x] = B[(y + j) * ldb + x];
                }
            }
            // read the A array to shared memory
            if (threadIdx.y == 0)
            {
                if (alpha != T1(1.0))
                {
                    if (x < min_km)
                    {
                        alocal[threadIdx.x] = alpha * opa(A[x * inca]);
                    }
                }
                else
                {
                    if (x < min_km)
                    {
                        alocal[threadIdx.x] = opa(A[x * inca]);
                    }
                }
            }

            __syncthreads();
            x = blockIdx.y * TILE_DIM + threadIdx.x; // col
            y = blockIdx.x * TILE_DIM + threadIdx.y; // row
            if (beta != T4(0.0))
            {
                if (x < n)
                {
#pragma unroll
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_km)
                        {
                            C[(y + j) * ldc + x] = alocal[threadIdx.y + j] * opb(blocal[threadIdx.x * sstr + threadIdx.y + j]) + beta * C[(y + j) * ldc + x];
                        }
                        else if (y + j < m)
                        {
                            C[(y + j) * ldc + x] *= beta;
                        }
                    }
                }
            }
            else
            {
                if (x < n)
                {
#pragma unroll
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_km)
                        {
                            C[(y + j) * ldc + x] = alocal[threadIdx.y + j] * opb(blocal[threadIdx.x * sstr + threadIdx.y + j]);
                        }
                        else if (y + j < m)
                        {
                            C[(y + j) * ldc + x] = T5(0.0);
                        }
                    }
                }
            }
        }
        
        // dense matrix * diagonal matrix
        template <size_t TILE_DIM, size_t BLOCK_ROWS, typename OPA, typename OPB, typename T1, typename T2, typename T3, typename T4, typename T5>
        __global__ void dm_dgm_m(const size_t m, const size_t n, const size_t k, T1 alpha, const T2 *  __restrict__ A, const size_t lda, const T3 *  __restrict__ B, const size_t incb, T4 beta, T5 *  __restrict__ C, const size_t ldc, OPA opa, OPB opb)
        {
            size_t min_kn = n > k ? k : n;
            size_t x = blockIdx.x * TILE_DIM + threadIdx.x; // col
            size_t y = blockIdx.y * TILE_DIM + threadIdx.y; // row

            size_t sstr = TILE_DIM;
            size_t askip = TILE_DIM * sstr;
            // see sdata_raw comment above re: extern __shared__ symbol sharing
            extern __shared__ unsigned char sdata_raw[];
            T5 *local_buffer = reinterpret_cast<T5 *>(sdata_raw);
            T2 *alocal = reinterpret_cast<T2 *>(local_buffer);
            decltype(T3() * T1()) *blocal = reinterpret_cast<decltype(T3() * T1()) *>(local_buffer + askip);

//__shared__ T2 alocal[TILE_DIM*TILE_DIM];
//__shared__ T3 blocal[TILE_DIM];

// read the A array to shared memory
#pragma unroll
            for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
            {
                if (y + j < m && x < min_kn)
                {
                    alocal[(threadIdx.y + j) * sstr + threadIdx.x] = A[(y + j) * lda + x];
                }
            }

            // read the B array to shared memory
            if (threadIdx.y == 0)
            {
                if (alpha != T1(1.0))
                {
                    if (x < min_kn)
                    {
                        blocal[threadIdx.x] = alpha * opb(B[x * incb]);
                    }
                }
                else
                {
                    if (x < min_kn)
                    {
                        blocal[threadIdx.x] = opb(B[x * incb]);
                    }
                }
            }

            __syncthreads();

            if (beta != T4(0.0))
            {
#pragma unroll
                for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                {
                    if (y + j < m)
                    {
                        if (x < min_kn)
                        {
                            C[(y + j) * ldc + x] = blocal[threadIdx.x] * opa(alocal[(threadIdx.y + j) * sstr + threadIdx.x]) + beta * C[(y + j) * ldc + x];
                        }
                        else if (x < n)
                        {
                            C[(y + j) * ldc + x] *= beta;
                        }
                    }
                }
            }
            else
            {
#pragma unroll
                for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                {
                    if (y + j < m)
                    {
                        if (x < min_kn)
                        {
                            C[(y + j) * ldc + x] = blocal[threadIdx.x] * opa(alocal[(threadIdx.y + j) * sstr + threadIdx.x]);
                        }
                        else if (x < n)
                        {
                            C[(y + j) * ldc + x] = T5(0.0);
                        }
                    }
                }
            }
        }
        // transpose(dense matrix) * diagonal matrix
        template <size_t TILE_DIM, size_t BLOCK_ROWS, typename OPA, typename OPB, typename T1, typename T2, typename T3, typename T4, typename T5>
        __global__ void dm_dgm_mt(const size_t m, const size_t n, const size_t k, T1 alpha, const T2 *  __restrict__ A, const size_t lda, const T3 *  __restrict__ B, const size_t incb, T4 beta, T5 *  __restrict__ C, const size_t ldc, OPA opa, OPB opb)
        {
            size_t min_kn = n > k ? k : n;
            size_t x = blockIdx.x * TILE_DIM + threadIdx.x; // col
            size_t y = blockIdx.y * TILE_DIM + threadIdx.y; // row

            size_t sstr = TILE_DIM + 1;
            size_t askip = TILE_DIM * sstr;
            // see sdata_raw comment above re: extern __shared__ symbol sharing
            extern __shared__ unsigned char sdata_raw[];
            T5 *local_buffer = reinterpret_cast<T5 *>(sdata_raw);
            T2 *alocal = reinterpret_cast<T2 *>(local_buffer);
            decltype(T3() * T1()) *blocal = reinterpret_cast<decltype(T3() * T1()) *>(local_buffer + askip);

//__shared__ T2 alocal[TILE_DIM*(TILE_DIM+1)];
//__shared__ T3 blocal[TILE_DIM];

// read the A array to shared memory
#pragma unroll
            for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
            {
                if (y + j < min_kn && x < m)
                {
                    alocal[(threadIdx.y + j) * sstr + threadIdx.x] = A[(y + j) * lda + x];
                }
            }

            if (threadIdx.x == 0)
            {
                if (alpha != T1(1.0))
                {
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_kn)
                        {
                            blocal[threadIdx.y + j] = alpha * opb(B[(y + j) * incb]);
                        }
                    }
                }
                else
                {
                    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                    {
                        if (y + j < min_kn)
                        {
                            blocal[threadIdx.y + j] = opb(B[(y + j) * incb]);
                        }
                    }
                }
            }
            // read the B array to shared memory

            __syncthreads();
            x = blockIdx.y * TILE_DIM + threadIdx.x; // col
            y = blockIdx.x * TILE_DIM + threadIdx.y; // row

            if (beta != T4(0.0))
            {
#pragma unroll
                for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                {
                    if (y + j < m)
                    {
                        if (x < min_kn)
                        {
                            C[(y + j) * ldc + x] = blocal[threadIdx.x] * opa(alocal[threadIdx.x * sstr + threadIdx.y + j]) + beta * C[(y + j) * ldc + x];
                        }
                        else if (x < n)
                        {
                            C[(y + j) * ldc + x] *= beta;
                        }
                    }
                }
            }
            else
            {
#pragma unroll
                for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS)
                {
                    if (y + j < m)
                    {
                        if (x < min_kn)
                        {
                            C[(y + j) * ldc + x] = blocal[threadIdx.x] * opa(alocal[threadIdx.x * sstr + threadIdx.y + j]);
                        }
                        else if (x < n)
                        {
                            C[(y + j) * ldc + x] = T5(0.0);
                        }
                    }
                }
            }
        }    

        // Zero the strictly lower triangle of the leading n x n block of a
        // COLUMN major matrix with leading dimension ldr.  Used by the QR-first
        // SVD to turn the geqrf output (R on and above the diagonal, the
        // Householder reflectors below it) into a clean upper triangular R.
        template <typename T>
        __global__ void zero_strict_lower_col_major(const size_t n, T *R, const size_t ldr)
        {
            size_t tidx = threadIdx.x + static_cast<size_t>(blockDim.x) * blockIdx.x;
            const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
            const size_t total = n * n;
            for (; tidx < total; tidx += stride)
            {
                const size_t i = tidx % n;
                const size_t j = tidx / n;
                if (i > j)
                {
                    R[i + j * ldr] = T(0.0);
                }
            }
        }
    } // namespace cuda_kernels

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_KERNELS_CUH_//
