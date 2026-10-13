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

#ifndef PYTTN_LINALG_UTILS_GENRANDOM_CUH_
#define PYTTN_LINALG_UTILS_GENRANDOM_CUH_

#include "../linalg_forward_decl.hpp"
#include "genrandom.hpp"

#include <common/exception_handling.hpp>
#include <curand.h>
#include "../backends/cuda/curand_wrapper.cuh"
#include "../backends/cuda/cuda_backend.hpp"
#include "../backends/cuda/residency.cuh"


namespace linalg
{
    template <typename T>
    struct generate_norm_vec;

    template <typename R>
    inline R *odd_tail_scratch()
    {
        static R *scratch = nullptr;
        if (scratch == nullptr)
        {
            cuda_safe_call(cudaMalloc(reinterpret_cast<void **>(&scratch), 2 * sizeof(R)));
        }
        return scratch;
    }

    template <>
    struct generate_norm_vec<float>
    {
        static inline uint64_t generate(curandGenerator_t gen, float *buffer, size_t n)
        {
            float mean = 0;
            float stdev = 1;
            if (n % 2 == 0)
            {
                curand_safe_call(curandGenerateNormal(gen, buffer, n, mean, stdev));
                cuda_backend::synchronise();
                return n;
            }
            if (n > 1)
            {
                curand_safe_call(curandGenerateNormal(gen, buffer, n - 1, mean, stdev));
            }
            float *scratch = odd_tail_scratch<float>();
            curand_safe_call(curandGenerateNormal(gen, scratch, 2, mean, stdev));
            cuda_safe_call(cudaMemcpy(buffer + (n - 1), scratch, sizeof(float), cudaMemcpyDeviceToDevice));
            cuda_backend::synchronise();
            return n + 1;
        }
    };

    template <>
    struct generate_norm_vec<double>
    {
        static inline uint64_t generate(curandGenerator_t gen, double *buffer, size_t n)
        {
            double mean = 0;
            double stdev = 1;
            if (n % 2 == 0)
            {
                curand_safe_call(curandGenerateNormalDouble(gen, buffer, n, mean, stdev));
                cuda_backend::synchronise();
                return n;
            }
            if (n > 1)
            {
                curand_safe_call(curandGenerateNormalDouble(gen, buffer, n - 1, mean, stdev));
            }
            double *scratch = odd_tail_scratch<double>();
            curand_safe_call(curandGenerateNormalDouble(gen, scratch, 2, mean, stdev));
            cuda_safe_call(cudaMemcpy(buffer + (n - 1), scratch, sizeof(double), cudaMemcpyDeviceToDevice));
            cuda_backend::synchronise();
            return n + 1;
        }
    };

    template <>
    struct generate_norm_vec<cuda::std::complex<float>>
    {
        static inline uint64_t generate(curandGenerator_t gen, cuda::std::complex<float> *buffer, size_t n)
        {
            float mean = 0;
            float stdev = 1 / std::sqrt(2.0);
            curand_safe_call(curandGenerateNormal(gen, reinterpret_cast<float *>(buffer), 2 * n, mean, stdev));
            cuda_backend::synchronise();
            return 2 * n;
        }
    };

    template <>
    struct generate_norm_vec<cuda::std::complex<double>>
    {
        static inline uint64_t generate(curandGenerator_t gen, cuda::std::complex<double> *buffer, size_t n)
        {
            double mean = 0;
            double stdev = 1 / std::sqrt(2.0);
            curand_safe_call(curandGenerateNormalDouble(gen, reinterpret_cast<double *>(buffer), 2 * n, mean, stdev));
            cuda_backend::synchronise();
            return 2 * n;
        }
    };

    template <>
    class random_engine<cuda_backend>
    {
    public:
        random_engine() {}
        template <typename I>
        random_engine(I seed) { set_seed(seed); }

        random_engine(const random_engine &o) { assign_from(o); }
        random_engine(random_engine &&o)
        {
            assign_from(o);
            o.clear();
        }
        ~random_engine() { clear(); }
        random_engine &operator=(const random_engine &o)
        {
            if (this != &o)
            {
                clear();
                assign_from(o);
            }
            return *this;
        }
        random_engine &operator=(random_engine &&o)
        {
            if (this != &o)
            {
                clear();
                assign_from(o);
                o.clear();
            }
            return *this;
        }

        bool active() const { return m_active; }
        std::uint64_t ngenerated() const { return m_ngenerated; }
        unsigned long long seed() const { return m_seed; }

        template <typename I>
        void set_seed(I seed)
        {
            m_seed = static_cast<unsigned long long>(seed);
            m_ngenerated = 0;
            if (m_active)
            {
                curand_safe_call(curandSetPseudoRandomGeneratorSeed(m_gen, m_seed));
            }
            m_host.set_seed(seed);
        }

        // An independent engine determined entirely by this engine's seed and index
        random_engine derive(unsigned long long index) const
        {
            unsigned long long z = m_seed + 0x9E3779B97F4A7C15ull * (index + 1ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z = z ^ (z >> 31);
            random_engine child;
            // records the seed only
            child.m_seed = z;
            child.m_ngenerated = 0;
            child.m_host = m_host.derive(index);
            return child;
        }

        // out[i] = derive(first + i) for i < count, with the host side children derived together
        void derive_range(unsigned long long first, std::size_t count, random_engine *out) const
        {
            if (count == 0){return;}
            std::vector<linalg::random_engine<blas_backend>> hosts(count);
            m_host.derive_range(first, count, hosts.data());
            for (std::size_t i = 0; i < count; ++i)
            {
                const unsigned long long index = first + i;
                unsigned long long z = m_seed + 0x9E3779B97F4A7C15ull * (index + 1ull);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                z = z ^ (z >> 31);
                random_engine child;
                child.m_seed = z;
                child.m_ngenerated = 0;
                child.m_host = std::move(hosts[i]);
                out[i] = std::move(child);
            }
        }

        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, cuda_backend>::value, void>::type>
        void fill_normal(ArrType &array)
        {
            CALL_AND_RETHROW(fill_normal_impl(array));
        }

        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, cuda_backend>::value, void>::type>
        void fill_normal(ArrType &&array)
        {
            CALL_AND_RETHROW(fill_normal_impl(array));
        }

        const linalg::random_engine<blas_backend> &host_engine() const { return m_host; }
        linalg::random_engine<blas_backend> &host_engine() { return m_host; }
        void restore_position()
        {
            if (m_active && m_ngenerated != 0)
            {
                curand_safe_call(curandSetGeneratorOffset(m_gen, m_ngenerated));
            }
        }

    protected:
        template <typename ArrType>
        void fill_normal_impl(ArrType &array)
        {
            using T = typename traits<ArrType>::device_value_type;
            using HT = typename traits<ArrType>::value_type;
            static_assert(sizeof(HT) == sizeof(T), "Host and device value types of a dense tensor must be layout compatible.");

            const std::size_t nbytes = array.size() * sizeof(T);
            if (residency::current_side() == residency::side::host)
            {
                void *hptr = nullptr;
                CALL_AND_RETHROW(hptr = residency::acquire(array.buffer(), nbytes, residency::side::host, residency::access::write));
                ASSERT(hptr != nullptr || array.size() == 0, "Failed to generate normal valued terms.  Unable to acquire the host mirror of the array.");
                CALL_AND_HANDLE(m_host.fill_normal(static_cast<HT *>(hptr), array.size()), "Failed to generate normal valued terms");
                return;
            }

            initialise();
            CALL_AND_RETHROW(residency::acquire(array.buffer(), nbytes, residency::side::device, residency::access::write));
            CALL_AND_HANDLE(m_ngenerated += generate_norm_vec<T>::generate(m_gen, array.buffer(), array.size()), "Failed to generate normal valued terms");
            CALL_AND_RETHROW(residency::registry::publish_device_write(array.buffer(), nbytes));
        }

        void assign_from(const random_engine &o)
        {
            m_active = false;
            m_seed = o.m_seed;
            m_ngenerated = o.m_ngenerated;
            m_host = o.m_host;
            if (o.m_active)
            {
                initialise();
            }
        }

        void initialise()
        {
            if (!m_active)
            {
                m_active = true;
                curand_safe_call(curandCreateGenerator(&m_gen, CURAND_RNG_PSEUDO_DEFAULT));
                curand_safe_call(curandSetPseudoRandomGeneratorSeed(m_gen, m_seed));
                restore_position();
            }
        }

        void clear()
        {
            if (m_active)
            {
                curand_safe_call(curandDestroyGenerator(m_gen));
            }
            m_active = false;
            m_ngenerated = 0;
            m_seed = 0;
            m_host = linalg::random_engine<blas_backend>();
        }

    protected:
        curandGenerator_t m_gen;
        bool m_active = false;
        std::uint64_t m_ngenerated = 0;
        unsigned long long m_seed = 0;
        linalg::random_engine<blas_backend> m_host;
    };

    // Copy the state of a random engine across backends: the host generator is the part the two have in common, so a device engine made
    // from a host one is a fresh device engine holding that host generator, and a host engine made from a device one is its host generator.
    inline void copy_random_engine(random_engine<cuda_backend> &dst, const random_engine<blas_backend> &src)
    {
        dst = random_engine<cuda_backend>();
        dst.host_engine() = src;
    }
    inline void copy_random_engine(random_engine<blas_backend> &dst, const random_engine<cuda_backend> &src) { dst = src.host_engine(); }

} // namespace linalg

#endif // PYTTN_LINALG_UTILS_GENRANDOM_CUH_
