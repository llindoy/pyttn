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

#ifndef PYTTN_LINALG_BACKENDS_CUTENSOR_WRAPPER_CUH_
#define PYTTN_LINALG_BACKENDS_CUTENSOR_WRAPPER_CUH_

#include "cuda_utils.cuh"
// for cuda_backend::environment(), which owns the cutensor handle and, since
// unit D1, the cuTENSOR plan cache these wrappers acquire their plans from.
#include "cuda_backend.hpp"

#include <cuda_runtime.h>
#include <cutensor.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

static inline void cutensor_safe_call(cutensorStatus_t err)
{
    if (err != CUTENSOR_STATUS_SUCCESS)
    {
        RAISE_EXCEPTION_STR(cutensorGetErrorString(err));
    }
}

namespace linalg
{
    namespace cutensor
    {

        using size_type = std::size_t;
        using index_type = int32_t;

        // Function for getting cutensor type from the template type
        template <typename T>
        class cutensor_type;

        template <>
        class cutensor_type<float>
        {
        public:
            static inline cutensorDataType_t type() { return CUTENSOR_R_32F; }
            static inline cutensorComputeDescriptor_t compute_type() { return CUTENSOR_COMPUTE_DESC_32F; }
            static constexpr int type_id() { return 0; }
            static constexpr int compute_id() { return 0; }
        };

        template <>
        class cutensor_type<double>
        {
        public:
            static inline cutensorDataType_t type() { return CUTENSOR_R_64F; }
            static inline cutensorComputeDescriptor_t compute_type() { return CUTENSOR_COMPUTE_DESC_64F; }
            static constexpr int type_id() { return 1; }
            static constexpr int compute_id() { return 1; }
        };

        template <>
        class cutensor_type<cuda::std::complex<float>>
        {
        public:
            static inline cutensorDataType_t type() { return CUTENSOR_C_32F; }
            static inline cutensorComputeDescriptor_t compute_type() { return CUTENSOR_COMPUTE_DESC_32F; }
            static constexpr int type_id() { return 2; }
            static constexpr int compute_id() { return 0; }
        };

        template <>
        class cutensor_type<cuda::std::complex<double>>
        {
        public:
            static inline cutensorDataType_t type() { return CUTENSOR_C_64F; }
            static inline cutensorComputeDescriptor_t compute_type() { return CUTENSOR_COMPUTE_DESC_64F; }
            static constexpr int type_id() { return 3; }
            static constexpr int compute_id() { return 1; }
        };

        // Standalone descriptor construction.  The operations in this file no
        // longer use it - they acquire a whole cached plan, descriptors
        // included, from cuda_environment::acquire_plan - but it is kept for
        // one-off / diagnostic use.  Note that the alignment is now an explicit
        // argument: see pointer_alignment below for why 256 is not a safe
        // blanket assumption.
        template <typename T>
        inline cutensorTensorDescriptor_t create_tensor_descriptor(cutensorHandle_t handle, size_t N, const int64_t *extent, const int64_t *stride, uint32_t alignment = 256)
        {
            cutensorTensorDescriptor_t desc;

            using ctt = cutensor_type<T>;

            CALL_AND_HANDLE(cutensor_safe_call(cutensorCreateTensorDescriptor(handle, &desc, N, extent, stride, ctt::type(), alignment)), "failed to create tensor descriptor");

            return desc;
        }

        inline void destroy_tensor_descriptor(cutensorTensorDescriptor_t desc)
        {
            CALL_AND_HANDLE(cutensor_safe_call(cutensorDestroyTensorDescriptor(desc)), "Failed to destroy cutensor descriptor");
        }

        /**
         * @brief The actual byte alignment of a pointer, capped at 256.
         *
         * cuTENSOR bakes an alignment guarantee into every tensor descriptor and
         * is entitled to emit vectorised loads/stores on the strength of it.  A
         * base allocation from cudaMalloc / cudaMallocAsync is 256 byte aligned,
         * but this library routinely hands cuTENSOR an OFFSET pointer - the mean
         * field code passes buffer() + r * msize - for which 256 is simply not
         * true.  Reporting the real alignment is therefore a correctness fix as
         * well as the thing that makes the alignment safe to put in the plan
         * cache key.
         *
         * @param p The pointer whose alignment is wanted.
         * @param cap The largest alignment worth reporting (cuTENSOR gains
         *     nothing beyond the 256 byte base allocation guarantee).
         * @return min(cap, the largest power of two dividing the address).
         */
        inline uint32_t pointer_alignment(const void *p, uint32_t cap = 256)
        {
            const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
            if (a == 0)
            {
                return cap;
            }
            // a & (-a) isolates the lowest set bit, i.e. the largest power of
            // two dividing the address.
            const std::uintptr_t low = a & (~a + std::uintptr_t(1));
            return low >= static_cast<std::uintptr_t>(cap) ? cap : static_cast<uint32_t>(low);
        }

        /**
         * @brief Out of place tensor permutation, B = A with its modes relabelled.
         *
         * The plan (and the descriptors it owns) comes from the cuda_environment's
         * cuTENSOR plan cache rather than being built and torn down per call, which
         * is what the five create/destroy pairs this used to issue amounted to.  The
         * arithmetic is unchanged: same algorithm (CUTENSOR_ALGO_DEFAULT), same JIT
         * mode (none) and, with the environment's default workspace limit of 0, the
         * same workspaceSizeLimit the plan was previously created with.
         *
         * @param handle The cutensor handle.  Must be the environment's own handle,
         *     which is what the cuda_backend call sites pass.
         * @param stream The stream to launch on.
         */
        template <typename T>
        inline void transpose(cutensorHandle_t handle, cudaStream_t stream, const T *A, const std::vector<int64_t> &extentA, const std::vector<int64_t> &strideA, T *B, const std::vector<int64_t> &extentB, const std::vector<int64_t> &strideB, const std::vector<size_type> &inds)
        {
            try
            {
                using ctt = cutensor_type<T>;

                ASSERT(inds.size() < 26, "The cutensor wrapper currently only supports tensors with 26 or fewer modes.");

                // get the modes of A (the tensor we are not permuting
                std::vector<int32_t> modesA(inds.size());
                for (size_t i = 0; i < inds.size(); ++i)
                {
                    modesA[i] = static_cast<int32_t>(i) + 97;
                }

                // set up the modes of B
                std::vector<int32_t> modesB(inds.size());
                for (size_t i = 0; i < inds.size(); ++i)
                {
                    modesB[i] = static_cast<int32_t>(inds[i]) + 97;
                }

                // A permutation has no C operand, so the C half of the key is
                // empty and its alignment is 0.
                const std::vector<int64_t> no_extent;
                const std::vector<int32_t> no_modes;

                std::size_t workspace = 0;
                void *cached = nullptr;
                CALL_AND_HANDLE(cached = cuda_backend::environment().acquire_plan(
                                    0, ctt::type_id(), ctt::compute_id(),
                                    extentA, strideA, modesA,
                                    extentB, strideB, modesB,
                                    no_extent, no_extent, no_modes,
                                    pointer_alignment(A), pointer_alignment(B), 0,
                                    &workspace),
                                "Failed to acquire the cached permutation plan.");
                cutensorPlan_t plan = reinterpret_cast<cutensorPlan_t>(cached);
                (void)workspace; // a permutation plan reports (and needs) none

                T alpha(1.0);
                // now perform the permutation.  The plan stays owned by the
                // cache; a permutation needs no workspace (workspace is 0 here)
                // and cutensorPermute takes none.
                CALL_AND_HANDLE(cutensor_safe_call(cutensorPermute(handle, plan, reinterpret_cast<const void *>(&alpha), reinterpret_cast<const void *>(A), reinterpret_cast<void *>(B), stream)), "Failed to perform the permutation.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to transpose tensor.");
            }
        }

    } // namespace cusparse
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUTENSOR_WRAPPER_CUH_//
