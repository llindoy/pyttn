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

    // curand's normal generators produce Box-Muller pairs and REJECT odd
    // counts (CURAND_STATUS_LENGTH_NOT_MULTIPLE), so a real array of odd
    // length cannot be filled directly -- the case real-valued ttns hit
    // whenever a padding vector's length n1*n3 is odd.  The odd tail is
    // handled by generating one extra pair into a persistent device scratch
    // and copying a single value across; the RAW draw count (n+1 for odd n)
    // is returned so sequence-offset accounting stays exact.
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

    // in order to generate normal distributed complex numbers we generate 2 times as many real numbers
    // with a standard deviation that is sqrt(2) smaller.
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
        // constructors for random number generation
        random_engine() : m_active(false) { initialise(); }
        template <typename I>
        random_engine(I seed) : m_active(false)
        {
            initialise();
            set_seed(seed);
        }

        random_engine(const random_engine &o)
        {
            if (o.active())
            {
                m_active = false;
                initialise();
            }
            set_seed(o.seed());
            m_ngenerated = o.ngenerated();
            m_active = o.active();
            restore_position();
        }
        random_engine(random_engine &&o)
        {
            if (o.active())
            {
                m_active = false;
                initialise();
            }
            set_seed(o.seed());
            m_ngenerated = o.ngenerated();
            m_active = o.active();
            restore_position();

            o.clear();
        }
        ~random_engine() { clear(); }
        random_engine &operator=(const random_engine &o)
        {
            clear();
            if (o.active())
            {
                m_active = false;
                initialise();
            }
            set_seed(o.seed());
            m_ngenerated = o.ngenerated();
            m_active = o.active();
            restore_position();
            return *this;
        }
        random_engine &operator=(random_engine &&o)
        {
            clear();
            if (o.active())
            {
                m_active = false;
                initialise();
            }
            set_seed(o.seed());
            m_ngenerated = o.ngenerated();
            m_active = o.active();
            restore_position();

            o.clear();
            return *this;
        }

        bool active() const { return m_active; }
        std::uint64_t ngenerated() const { return m_ngenerated; }
        unsigned long long seed() const { return m_seed; }

        template <typename I>
        void set_seed(I seed)
        {
            ASSERT(m_active, "Cannot set seed of inactive pseudo random number generator.");
            m_seed = seed;
            curand_safe_call(curandSetPseudoRandomGeneratorSeed(m_gen, m_seed));
        }

        // An independent engine determined entirely by this engine's seed and index.  Used
        // to give each parallel work item its own stream without the stream depending on
        // how the work happened to be partitioned.  Does not modify *this.
        random_engine derive(unsigned long long index) const
        {
            // splitmix64 finalisation - decorrelates neighbouring (seed, index) pairs, which
            // curand's sequence selection would otherwise map onto related streams.
            unsigned long long z = m_seed + 0x9E3779B97F4A7C15ull * (index + 1ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z = z ^ (z >> 31);
            random_engine child;
            child.set_seed(z);
            return child;
        }

        // curand writes straight into the array's device buffer, so the fill has
        // to be declared to the residency registry: whatever the allocation's
        // host mirror held is now stale.
        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, cuda_backend>::value, void>::type>
        void fill_normal(ArrType &array)
        {
            using T = typename traits<ArrType>::device_value_type;
            CALL_AND_RETHROW(residency::registry::acquire_write(array.buffer(), array.size() * sizeof(T), residency::side::device));
            CALL_AND_HANDLE(m_ngenerated += generate_norm_vec<T>::generate(m_gen, array.buffer(), array.size()), "Failed to generate normal valued terms");
        }

        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, cuda_backend>::value, void>::type>
        void fill_normal(ArrType &&array)
        {
            initialise();
            using T = typename traits<ArrType>::device_value_type;
            CALL_AND_RETHROW(residency::registry::acquire_write(array.buffer(), array.size() * sizeof(T), residency::side::device));
            CALL_AND_HANDLE(m_ngenerated += generate_norm_vec<T>::generate(m_gen, array.buffer(), array.size()), "Failed to generate normal valued terms");
        }


        // Restore the generator's position in its sequence.  set_seed resets
        // curand to the start of the stream, so a copied/moved engine must
        // skip ahead by the number of raw values the source had already
        // generated (m_ngenerated counts RAW draws: the complex fills return
        // 2*n) or every copy silently restarts the "random" sequence.
        void restore_position()
        {
            if (m_active && m_ngenerated != 0)
            {
                curand_safe_call(curandSetGeneratorOffset(m_gen, m_ngenerated));
            }
        }

    protected:
        void initialise()
        {
            if (!m_active)
            {
                m_ngenerated = 0;
                m_active = true;
                curand_safe_call(curandCreateGenerator(&m_gen, CURAND_RNG_PSEUDO_DEFAULT));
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
        }

    protected:
        curandGenerator_t m_gen;
        bool m_active;
        std::uint64_t m_ngenerated;
        unsigned long long m_seed;
    };

} // namespace linalg

#endif // PYTTN_LINALG_UTILS_GENRANDOM_CUH_
