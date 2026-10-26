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
#include <algorithm>
#include <utility>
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

        // Standalone descriptor construction.
        template <typename T>
        inline cutensorTensorDescriptor_t create_tensor_descriptor(cutensorHandle_t handle, size_t N, const int64_t *extent, const int64_t *stride, uint32_t alignment = 256)
        {
            cutensorTensorDescriptor_t desc;
            using ctt = cutensor_type<T>;
            CALL_AND_HANDLE(cutensor_safe_call(cutensorCreateTensorDescriptor(handle, &desc, N, extent, stride, ctt::type(), alignment)), "failed to create tensor descriptor");
            return desc;
        }

        inline void destroy_tensor_descriptor(cutensorTensorDescriptor_t desc){CALL_AND_HANDLE(cutensor_safe_call(cutensorDestroyTensorDescriptor(desc)), "Failed to destroy cutensor descriptor");}

        // The alignment a plan of p is keyed on: cap where p has it, otherwise at most 16 bytes (the widest load), so that the views
        // at the many offsets into one buffer share a plan rather than one for each power of two they happen to be aligned to.
        inline uint32_t pointer_alignment(const void *p, uint32_t cap = 256)
        {
            const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
            if (a == 0){return cap;}

            const std::uintptr_t low = a & (~a + std::uintptr_t(1));
            return low >= static_cast<std::uintptr_t>(cap) ? cap : static_cast<uint32_t>(low < 16 ? low : 16);
        }

        // The number of elements of a permutation of A into B (B's mode i A's mode inds[i]) that only moves legs of extent one, so
        // that both have the same dense layout and it is a copy; zero otherwise.
        inline std::size_t permutation_copy_size(const std::vector<int64_t> &extentB, const std::vector<int64_t> &strideA, const std::vector<int64_t> &strideB, const std::vector<size_type> &inds)
        {
            std::vector<std::pair<int64_t, int64_t>> legs;
            for (std::size_t i = 0; i < inds.size(); ++i)
            {
                if (extentB[i] == 1){continue;}
                if (strideB[i] != strideA[inds[i]]){return 0;}
                legs.push_back({strideB[i], extentB[i]});
            }
            std::sort(legs.begin(), legs.end());
            int64_t n = 1;
            for (const auto &l : legs){if (l.first != n){return 0;} n *= l.second;}
            return static_cast<std::size_t>(n);
        }

        //Out of place tensor permutation, B = A 
        template <typename T>
        inline void transpose(cutensorHandle_t handle, cudaStream_t stream, const T *A, const std::vector<int64_t> &extentA, const std::vector<int64_t> &strideA, T *B, const std::vector<int64_t> &extentB, const std::vector<int64_t> &strideB, const std::vector<size_type> &inds)
        {
            try
            {
                using ctt = cutensor_type<T>;

                ASSERT(inds.size() < 26, "The cutensor wrapper currently only supports tensors with 26 or fewer modes.");

                // a permutation of legs of extent one is a copy, with no plan
                if (const std::size_t n = permutation_copy_size(extentB, strideA, strideB, inds); n != 0)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(B, A, n * sizeof(T), cudaMemcpyDeviceToDevice, stream)), "Failed to copy a permutation of legs of extent one.");
                    return;
                }

                // get the modes of A (the tensor we are not permuting
                std::vector<int32_t> modesA(inds.size());
                for (size_t i = 0; i < inds.size(); ++i){modesA[i] = static_cast<int32_t>(i) + 97;}

                // set up the modes of B
                std::vector<int32_t> modesB(inds.size());
                for (size_t i = 0; i < inds.size(); ++i){modesB[i] = static_cast<int32_t>(inds[i]) + 97;}

                // A permutation has no C
                const std::vector<int64_t> no_extent;
                const std::vector<int32_t> no_modes;

                std::size_t workspace = 0;
                void *cached = nullptr;
                CALL_AND_HANDLE(cached = cuda_backend::environment().acquire_plan(0, ctt::type_id(), ctt::compute_id(), extentA, strideA, modesA, extentB, strideB, modesB, no_extent, no_extent, no_modes, pointer_alignment(A), pointer_alignment(B), 0, &workspace),
                                "Failed to acquire the cached permutation plan.");
                cutensorPlan_t plan = reinterpret_cast<cutensorPlan_t>(cached);
                (void)workspace; 

                T alpha(1.0);
                // now perform the permutation.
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
