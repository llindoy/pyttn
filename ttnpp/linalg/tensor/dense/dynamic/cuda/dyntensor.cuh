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

#ifndef PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_CUH_
#define PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_CUH_

#include "../../../../backends/cuda/cuda_backend.hpp"
#include "../../../../backends/cuda/host_access.cuh"
#include "../../../../utils/serialisation.cuh"
#include "../dyntensor.hpp"
#include "../../utils.hpp"

namespace linalg
{
    // Implementation of the dynamic rank tensor object for use with the cuda backend.  
    template <typename T>
    class dynTensor<T, cuda_backend> : public dynTensorBase<dynTensor<T, cuda_backend>>, public host_access<T>
    {
    public:
        using self_type = dynTensor<T, cuda_backend>;
        using size_type = typename traits<self_type>::size_type;
        using base_type = dynTensorBase<self_type>;

        using value_type = T;
        using device_value_type = typename traits<self_type>::device_value_type;
        using const_reference = typename std::add_lvalue_reference<typename std::add_const<T>::type>::type;

        using shape_type = typename base_type::shape_type;

        using pointer = typename base_type::pointer;
        using const_pointer = typename base_type::const_pointer;

        friend class internal::tensor_buffer_swap;

    protected:
        using base_type::m_buffer;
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

        void from_host() const{this->pull_from_device(this->m_buffer, this->m_totsize);}

        // the element mirror describes the storage this tensor had, so it is dropped when the tensor is pointed at a borrowed block
        void borrow(typename base_type::device_pointer p, size_type capacity)
        {
            CALL_AND_RETHROW(base_type::borrow(p, capacity));
            this->clear_host();
        }

        // accessors which access the tensor as a 1d array
        inline const_reference operator()(size_type index) const
        {
            if (!this->m_copied_from_host){this->from_host();}
            return this->m_host_buffer[index];
        }

        inline const_reference operator[](size_type index) const { return this->operator()(index); }

        inline const_reference at(size_type i) const
        {
            ASSERT(internal::compare_bounds(i, m_totsize), "Unable to access tensor element using at.  Index out of bounds.");
            return this->operator()(i);
        }

        // general accessor functions taking a multi index
        inline const_reference operator()(const shape_type &ind) const
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            if (!this->m_copied_from_host){this->from_host();}
            return this->m_host_buffer[base_type::flatten_index(ind, m_stride)];
        }

        inline const_reference operator[](const shape_type &ind) const { return this->operator()(ind); }

        inline const_reference at(const shape_type &ind) const
        {
            CALL_AND_RETHROW(validate_index(ind));
            return this->operator()(ind);
        }

    protected:
        inline void validate_index(const shape_type &ind) const
        {
            ASSERT(ind.size() == m_shape.size(), "Failed to access element of tensor object.  The input index list does not have the correct size.");
            for (size_type i = 0; i < m_shape.size(); ++i){ASSERT(ind[i] < m_shape[i], "Failed to access element of tensor object.  Index out of bounds.");}
        }
    }; // class dynTensor

} // namespace linalg

namespace linalg
{
    
    //ostream operator for the dynamic rank cuda tensor objects     
    template <typename T>
    std::ostream &operator<<(std::ostream &os, const dynTensor<T, cuda_backend> &t)
    {
        dynTensor<T, blas_backend> _t(t);
        os << _t;
        return os;
    }
} // namespace linalg

#endif // PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_CUH_//
