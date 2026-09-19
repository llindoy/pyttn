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

#ifndef PYTTN_LINALG_UTILS_GENRANDOM_HPP_
#define PYTTN_LINALG_UTILS_GENRANDOM_HPP_

#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>
#include "../linalg_forward_decl.hpp"
#include "../linalg_type_traits.hpp"

namespace linalg
{
    template <typename backend>
    class random_engine
    {
    public:

        // constructors for random number generation
        random_engine();
        template <typename I>
        random_engine(I seed);
        random_engine(const random_engine &o);
        random_engine(random_engine &&o);
        ~random_engine();
        random_engine &operator=(const random_engine &o);
        random_engine &operator=(random_engine &&o);

        bool active() const;
        std::uint64_t ngenerated() const ;
        unsigned long long seed() const ;

        template <typename I>
        void set_seed(I seed);

        random_engine derive(unsigned long long index) const;

        // out[i] = derive(first + i) for i < count, without the per-call cost of deriving each separately
        void derive_range(unsigned long long first, std::size_t count, random_engine *out) const;

        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, backend>::value, void>::type>
        void fill_normal(ArrType &array);

        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, backend>::value, void>::type>
        void fill_normal(ArrType &&array);

    };

    template <>
    class random_engine<blas_backend>
    {
    protected:
        template <typename T, typename = void>
        class random_normal;

        template <typename T>
        class random_normal<T, typename std::enable_if<not is_complex<T>::value, void>::type>
        {
        public:
            using real_type = T;

        public:
            static inline T generate(std::mt19937 &rng, std::normal_distribution<T> &dist)
            {
                return dist(rng);
            }
        };

        template <typename T>
        class random_normal<T, typename std::enable_if<is_complex<T>::value, void>::type>
        {
        public:
            using real_type = typename get_real_type<T>::type;

        public:
            static inline T generate(std::mt19937 &rng, std::normal_distribution<real_type> &dist)
            {
                real_type div = 1.0 / std::sqrt(2.0);
                real_type a = dist(rng) / div;
                real_type b = dist(rng) / div;
                return T(a, b);
            }
        };

    public:
        // constructors for random number generation
        random_engine() {}
        // The enable_if excludes random_engine itself from matching this
        // constructor - without it, a non-const random_engine& binds here
        // exactly (no qualification conversion needed) and beats the copy
        // constructor (which needs to add const), so any context that
        // copy-constructs from a mutable random_engine lvalue (e.g. a
        // std::vector<random_engine> growing via resize()) would pick this
        // seed-sequence constructor instead and fail inside m_rng.seed(...).
        template <typename sseq, typename = typename std::enable_if<!std::is_same<typename std::decay<sseq>::type, random_engine>::value>::type>
        random_engine(sseq &seed) { m_rng.seed(seed); }
        random_engine(const random_engine &o) = default;
        random_engine(random_engine &&o) = default;
        random_engine &operator=(const random_engine &o) = default;
        random_engine &operator=(random_engine &&o) = default;

        template <typename sseq>
        void set_seed(sseq &seed) { m_rng.seed(seed); }

        // An independent engine determined entirely by this engine's current state and
        // index.  Used to give each parallel work item its own stream without the stream
        // depending on how the work happened to be partitioned.  Does not advance *this.
        random_engine derive(unsigned long long index) const
        {
            std::mt19937 probe = m_rng;
            probe.discard(static_cast<unsigned long long>(index % 1024u) + 1u);
            std::seed_seq sq{static_cast<std::uint32_t>(probe()),
                             static_cast<std::uint32_t>(probe()),
                             static_cast<std::uint32_t>(index & 0xFFFFFFFFull),
                             static_cast<std::uint32_t>(index >> 32)};
            random_engine child;
            child.m_rng.seed(sq);
            return child;
        }

        // out[i] = derive(first + i) for i < count, bit for bit, generating the one stretch of this
        // engine's sequence that the whole run needs instead of re-discarding per index.
        void derive_range(unsigned long long first, std::size_t count, random_engine *out) const
        {
            if (count == 0){return;}
            std::size_t need = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                const std::size_t pos = static_cast<std::size_t>((first + i) % 1024u) + 1u;
                if (pos + 2 > need){need = pos + 2;}
            }
            std::vector<std::uint32_t> seq(need);
            std::mt19937 probe = m_rng;
            for (std::size_t k = 0; k < need; ++k){seq[k] = static_cast<std::uint32_t>(probe());}
            for (std::size_t i = 0; i < count; ++i)
            {
                const unsigned long long index = first + i;
                const std::size_t pos = static_cast<std::size_t>(index % 1024u) + 1u;
                std::seed_seq sq{seq[pos], seq[pos + 1],
                                 static_cast<std::uint32_t>(index & 0xFFFFFFFFull),
                                 static_cast<std::uint32_t>(index >> 32)};
                out[i].m_rng.seed(sq);
            }
        }

        template <typename T>
        T generate_normal()
        {
            using real_type = typename get_real_type<T>::type;
            std::normal_distribution<real_type> dist(0, 1);

            return random_normal<T>::generate(m_rng, dist);
        }

        // The single point at which normally distributed values are drawn.  Every
        // other fill_normal overload funnels through here so that a raw host
        // buffer, a std::vector and a dense tensor of the same length all consume
        // exactly the same values in exactly the same order.  This is what lets
        // the cuda engine's host mirrored path (see genrandom.cuh) reproduce a
        // blas run's stream element for element.
        template <typename T>
        void fill_normal(T *ptr, std::size_t n)
        {
            using real_type = typename get_real_type<T>::type;
            std::normal_distribution<real_type> dist(0, 1);

            for (std::size_t i = 0; i < n; ++i)
            {
                ptr[i] = random_normal<T>::generate(m_rng, dist);
            }
        }

        template <typename T>
        void fill_normal(std::vector<T> &arr)
        {
            fill_normal(arr.data(), arr.size());
        }

        // dense blas tensors and slices index their buffer flatly (operator()(i)
        // is m_buffer[i]), so filling through the raw pointer visits exactly the
        // same elements in the same order as the element loop used to.
        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, blas_backend>::value, void>::type>
        void fill_normal(ArrType &arr)
        {
            fill_normal(arr.buffer(), arr.size());
        }

        template <typename ArrType, typename = typename std::enable_if<is_dense_tensor<ArrType>::value && has_backend<ArrType, blas_backend>::value, void>::type>
        void fill_normal(ArrType &&arr)
        {
            fill_normal(arr.buffer(), arr.size());
        }

        const std::mt19937 &rng() const { return m_rng; }
        std::mt19937 &rng() { return m_rng; }

    protected:
        std::mt19937 m_rng;
    };
} // namespace linalg

#endif // PYTTN_LINALG_UTILS_GENRANDOM_HPP_
