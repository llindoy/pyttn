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
        // The device generator is created lazily: constructing an engine (and in
        // particular derive()ing thousands of them per sweep) must not pay for a
        // curandCreateGenerator + curandSetPseudoRandomGeneratorSeed, the latter of
        // which launches a ~200us seeding kernel.  The generator is created the
        // first time a fill actually runs on the device, at which point m_seed and
        // the recorded stream position are applied.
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

        // Seeding is legal on an inactive (not yet created) generator - the seed is
        // simply recorded and applied when the device generator is created.
        template <typename I>
        void set_seed(I seed)
        {
            m_seed = static_cast<unsigned long long>(seed);
            m_ngenerated = 0;
            if (m_active)
            {
                curand_safe_call(curandSetPseudoRandomGeneratorSeed(m_gen, m_seed));
            }
            // keep the host stream in lock step with the device stream so that a run
            // executed entirely on the host draws what a blas_backend run with the
            // same seed draws
            m_host.set_seed(seed);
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
            // records the seed only - no curand generator is created here
            child.m_seed = z;
            child.m_ngenerated = 0;
            // the host side child is derived with the blas engine's own rule (which
            // probes the mt19937 state rather than a seed value) so that the derived
            // host stream is identical to the one a blas_backend engine with the same
            // seed would hand to the same work item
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

        // When the surrounding node update is host placed the random vector is drawn
        // from the host mt19937 engine straight into the host mirror: the placed run
        // then consumes exactly the stream a blas_backend run would, and no curand
        // generator (nor its seeding kernel) is ever created for these engines.
        // Otherwise curand writes straight into the array's device buffer.  The fill
        // is declared to the residency registry as a device write and then, when the
        // update is host scoped, the generated window is published to the host mirror
        // so that the host reads which follow do not page the whole allocation in
        // (see registry::publish_device_write).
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
        template <typename ArrType>
        void fill_normal_impl(ArrType &array)
        {
            using T = typename traits<ArrType>::device_value_type;
            // the host mirror holds the same values in the host representation of the
            // device value type (cuda::std::complex<U> -> std::complex<U>), which the
            // tensor already exposes as its value_type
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

        // copy the state of another engine.  The device generator is only created if
        // the source actually had one; otherwise the seed and position are carried and
        // the generator is created on first device use.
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
                // pin the generator to m_seed so that seed() and derive() describe the
                // stream a default constructed engine actually produces
                curand_safe_call(curandSetPseudoRandomGeneratorSeed(m_gen, m_seed));
                // a lazily created generator may already owe a stream offset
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
        //host engine used whenever the surrounding node update is host placed
        linalg::random_engine<blas_backend> m_host;
    };

} // namespace linalg

#endif // PYTTN_LINALG_UTILS_GENRANDOM_CUH_
