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

#ifndef PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_BLAS_HPP_
#define PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_BLAS_HPP_

#include "../../../../backends/blas/blas_backend.hpp"
#include "../dyntensor.hpp"
#include "../../utils.hpp"

#include <random>

namespace linalg
{
    // Blas implementation of the dynamic rank tensor 
    template <typename T>
    class dynTensor<T, blas_backend> : public dynTensorBase<dynTensor<T, blas_backend>>
    {
    public:
        using self_type = dynTensor<T, blas_backend>;
        using size_type = typename traits<self_type>::size_type;
        using base_type = dynTensorBase<self_type>;

        using value_type = T;
        using device_value_type = T;
        using reference = typename std::add_lvalue_reference<T>::type;
        using const_reference = typename std::add_lvalue_reference<typename std::add_const<T>::type>::type;

        using shape_type = typename base_type::shape_type;

        friend class internal::tensor_buffer_swap;

    protected:
        using base_type::m_shape;
        using base_type::m_stride;
        using base_type::m_totsize;

    public:
        template <typename... Args>
        dynTensor(Args &&...args)
        try : base_type(std::forward<Args>(args)...) {}
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct dynamic rank tensor object.");
        }
        template <typename... Args>
        self_type &operator=(Args &&...args)
        {
            CALL_AND_RETHROW(base_type::operator=(std::forward<Args>(args)...));
            return *this;
        }

        void from_host() const {}
        void clear_host() const {}

        // accessor which accesses the tensor as a 1d array
        inline reference operator()(size_type index) { return this->host_elements()[index]; }
        inline const_reference operator()(size_type index) const { return this->host_elements()[index]; }
        inline reference operator[](size_type index) { return this->host_elements()[index]; }
        inline const_reference operator[](size_type index) const { return this->host_elements()[index]; }
        inline reference at(size_type i)
        {
            ASSERT(internal::compare_bounds(i, m_totsize), "Unable to access tensor element using at.  Index out of bounds.");
            return this->host_elements()[i];
        }
        inline const_reference at(size_type i) const
        {
            ASSERT(internal::compare_bounds(i, m_totsize), "Unable to access tensor element using at.  Index out of bounds.");
            return this->host_elements()[i];
        }

        // general accessor functions taking a multi index
        inline reference operator()(const shape_type &ind)
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            return this->host_elements()[base_type::flatten_index(ind, m_stride)];
        }

        inline const_reference operator()(const shape_type &ind) const
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            return this->host_elements()[base_type::flatten_index(ind, m_stride)];
        }

        inline reference operator[](const shape_type &ind)
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            return this->host_elements()[base_type::flatten_index(ind, m_stride)];
        }

        inline const_reference operator[](const shape_type &ind) const
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            return this->host_elements()[base_type::flatten_index(ind, m_stride)];
        }

        inline reference at(const shape_type &ind)
        {
            CALL_AND_RETHROW(validate_index(ind));
            return this->host_elements()[base_type::flatten_index(ind, m_stride)];
        }

        inline const_reference at(const shape_type &ind) const
        {
            CALL_AND_RETHROW(validate_index(ind));
            return this->host_elements()[base_type::flatten_index(ind, m_stride)];
        }

        // fill the tensor from a random number generator
        template <typename dist_type>
        inline self_type &fill_random(std::mt19937 &rng, dist_type &dist)
        {
            auto *ptr = this->host_elements();
            for (size_type i = 0; i < m_totsize; ++i){ptr[i] = random_value_generator<T>::generate(rng, dist);}
            return *this;
        }

    protected:
        inline void validate_index(const shape_type &ind) const
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            for (size_type i = 0; i < m_shape.size(); ++i)
            {
                ASSERT(ind[i] < m_shape[i], "Failed to access element of tensor object.  Index out of bounds.");
            }
        }

        template <typename U, typename = void>
        struct random_value_generator;

        template <typename U>
        struct random_value_generator<U, typename std::enable_if<!is_complex<U>::value, void>::type>
        {
            template <typename dist_type>
            static inline U generate(std::mt19937 &rng, dist_type &dist) { return static_cast<U>(dist(rng)); }
        };

        template <typename U>
        struct random_value_generator<U, typename std::enable_if<is_complex<U>::value, void>::type>
        {
            using real_type = typename get_real_type<U>::type;
            template <typename dist_type>
            static inline U generate(std::mt19937 &rng, dist_type &dist)
            {
                real_type re = static_cast<real_type>(dist(rng));
                real_type im = static_cast<real_type>(dist(rng));
                return U(re, im);
            }
        };
    }; // class dynTensor

} // namespace linalg

namespace linalg
{
    ///////////////////////////////////////////////////////////////////////////////////////
    //          ostream operator for the dynamic rank blas tensor objects                //
    ///////////////////////////////////////////////////////////////////////////////////////
    namespace internal
    {
        struct dynamic_output_formatter
        {
            template <typename T>
            static inline typename std::enable_if<is_complex<T>::value, std::ostream &>::type print(const T &t, std::ostream &os)
            {
                using std::abs;
                os << t.real() << (t.imag() < 0.0 ? "-" : "+") << abs(t.imag()) << "i";
                return os;
            }

            template <typename T>
            static inline typename std::enable_if<!is_complex<T>::value, std::ostream &>::type print(const T &t, std::ostream &os)
            {
                os << t;
                return os;
            }
        };
    } // namespace internal

    template <typename T>
    std::ostream &operator<<(std::ostream &os, const dynTensor<T, blas_backend> &t)
    {
        os << "shape: [";
        for (size_t i = 0; i < t.tensor_rank(); ++i)
        {
            os << t.shape(i) << (i + 1 == t.tensor_rank() ? "]" : ", ");
        }
        if (t.tensor_rank() == 0)
        {
            os << "]";
        }
        os << std::endl
           << "data : [";
        for (size_t i = 0; i < t.size(); ++i)
        {
            internal::dynamic_output_formatter::print(t(i), os) << (i + 1 == t.size() ? "" : ", ");
        }
        os << "]";
        return os;
    }
} // namespace linalg

#endif // PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_BLAS_HPP_//
