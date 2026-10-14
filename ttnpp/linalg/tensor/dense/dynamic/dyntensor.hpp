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

#ifndef PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_HPP_
#define PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_HPP_

#include "../../../linalg_forward_decl.hpp"
#include "../../../linalg_type_traits.hpp"
#include "../../../backends/backend.hpp"

#include "../tensor.hpp"

#include "../../../utils/serialisation.hpp"
#include "../../../backends/blas/memory_helper.hpp"

#include <vector>

namespace linalg
{

    //////////////////////////////////////////////////////////////////////////////////////////
    // CRTP base class for the dynamic rank, dynamically sized tensor object.
    // excludes them from all of the fixed rank tensor predicates.                           //
    //////////////////////////////////////////////////////////////////////////////////////////
    template <typename tensor_impl>
    class dynTensorBase : public dynamic_dense_tensor_type
    {
    public:
        using backend_type = typename traits<tensor_impl>::backend_type;
        using value_type = typename traits<tensor_impl>::value_type;
        using device_value_type = typename traits<tensor_impl>::device_value_type;
        using size_type = typename traits<backend_type>::size_type;

        static constexpr size_type rank = traits<tensor_impl>::rank;

        using pointer = typename std::add_pointer<value_type>::type;
        using const_pointer = typename std::add_pointer<typename std::add_const<value_type>::type>::type;
        using device_pointer = typename std::add_pointer<device_value_type>::type;
        using const_device_pointer = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;

        using shape_type = std::vector<size_type>;
        using self_type = dynTensorBase<tensor_impl>;

        // the classes used for memory allocation and transfer
        using allocator = memory::allocator<device_value_type, backend_type>;
        using memfill = memory::filler<device_value_type, backend_type>;
        template <typename srcbck>
        using memtransfer = memory::transfer<srcbck, backend_type>;

        friend class internal::tensor_buffer_swap;

    protected:
        device_pointer m_buffer; ///< The 1-dimensional array used to store the tensor
        shape_type m_shape;      ///< A vector of length tensor_rank() storing the shape of the tensor
        shape_type m_stride;     ///< A vector of length tensor_rank() storing the strides of the tensor
        size_type m_totsize;     ///< The total size of the array
        size_type m_totcapacity; ///< The total capacity of the array
        bool m_borrowed = false; ///< Whether m_buffer is a block of storage owned elsewhere (see borrow)

        // Drop the buffer, freeing it unless it is borrowed.
        void release_buffer()
        {
            if (m_buffer != nullptr && !m_borrowed){CALL_AND_HANDLE(allocator::deallocate(m_buffer), "Failed to deallocate the buffer of a dynamic rank tensor object.");}
            m_buffer = nullptr;
            m_borrowed = false;
        }

    public:
        dynTensorBase() : m_buffer(nullptr), m_shape(), m_stride(), m_totsize{0}, m_totcapacity{0} {}

        //Constructors setting tensor size and optionally values 
        explicit dynTensorBase(const shape_type &_shape) : dynTensorBase() { CALL_AND_HANDLE(resize(_shape), "Failed to construct dynamic rank tensor object.  Buffer allocation failed."); }

        template <size_t D>
        explicit dynTensorBase(const std::array<size_type, D> &_shape) : dynTensorBase() { CALL_AND_HANDLE(resize(_shape), "Failed to construct dynamic rank tensor object.  Buffer allocation failed."); }

        dynTensorBase(const shape_type &_shape, const value_type &val) : dynTensorBase()
        {
            CALL_AND_HANDLE(resize(_shape), "Failed to construct dynamic rank tensor object.  Buffer allocation failed.");
            CALL_AND_HANDLE(fill_impl(val), "Failed to construct dynamic rank tensor object.  Error when filling the buffer.");
        }

        template <size_t D>
        dynTensorBase(const std::array<size_type, D> &_shape, const value_type &val) : dynTensorBase()
        {
            CALL_AND_HANDLE(resize(_shape), "Failed to construct dynamic rank tensor object.  Buffer allocation failed.");
            CALL_AND_HANDLE(fill_impl(val), "Failed to construct dynamic rank tensor object.  Error when filling the buffer.");
        }

        //Copy constructor from generic tensor base types                    
        template <typename Container, typename = other_copy_constructable_type<Container, self_type>>
        dynTensorBase(const Container &src) : dynTensorBase() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct dynamic rank tensor object."); }
        dynTensorBase(const self_type &src) : dynTensorBase() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct dynamic rank tensor object."); }

        dynTensorBase(self_type &&src) noexcept : m_buffer{src.m_buffer}, m_shape(std::move(src.m_shape)), m_stride(std::move(src.m_stride)), m_totsize{src.m_totsize}, m_totcapacity{src.m_totcapacity}, m_borrowed{src.m_borrowed}
        {
            src.m_buffer = nullptr;
            src.m_borrowed = false;
            src.m_totsize = 0;
            src.m_totcapacity = 0;
            src.m_shape.clear();
            src.m_stride.clear();
        }

        template <typename Container, typename = other_move_constructable_type<Container, self_type>>
        dynTensorBase(Container &&src) : dynTensorBase() { CALL_AND_HANDLE(move_assign_impl(std::forward<Container>(src)), "Failed to move construct dynamic rank tensor object from expression."); }

        ~dynTensorBase()
        {
            try
            {
                release_buffer();
            }
            catch (...)
            {
            }
        }

        //Copy assignment from valid value types.
        template <typename U>
        inline typename std::enable_if<std::is_convertible<U, device_value_type>::value, self_type &>::type operator=(const U &_val)
        {
            ASSERT(m_buffer != nullptr, "Unable to fill dynamic rank tensor object.  The buffer has not been allocated");
            CALL_AND_HANDLE(fill_impl(_val), "Failed to value assign each element of the array.  Failed to fill the buffer.");
            return *this;
        }

        //  Copy assignment from generic tensor base types
        inline self_type &operator=(const self_type &src)
        {
            if (this != &src){CALL_AND_RETHROW(copy_assign_impl(src));}
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator=(const Container &src) { CALL_AND_RETHROW(return copy_assign_impl(src)); }

        // move assignment
        inline self_type &operator=(self_type &&src)
        {
            if (this != &src)
            {
                CALL_AND_HANDLE(release_buffer(), "Move assignment operator failed.  Error when deallocating the current arrays buffer.");
                m_buffer = src.m_buffer;
                m_borrowed = src.m_borrowed;
                src.m_buffer = nullptr;
                src.m_borrowed = false;
                m_totsize = src.m_totsize;
                src.m_totsize = 0;
                m_totcapacity = src.m_totcapacity;
                src.m_totcapacity = 0;

                m_shape = std::move(src.m_shape);
                m_stride = std::move(src.m_stride);
                src.m_shape.clear();
                src.m_stride.clear();
            }
            return *this;
        }

        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator=(Container &&src) { CALL_AND_RETHROW(return move_assign_impl(std::forward<Container>(src))); }

        inline self_type &swap(self_type &src) noexcept
        {
            using std::swap;
            if (this != &src)
            {
                swap(m_totsize, src.m_totsize);
                swap(m_totcapacity, src.m_totcapacity);
                swap(m_borrowed, src.m_borrowed);
                swap(m_shape, src.m_shape);
                swap(m_stride, src.m_stride);
                device_pointer temp = src.m_buffer;
                src.m_buffer = m_buffer;
                m_buffer = temp;
            }
            return *this;
        }

        inline self_type &swap_buffer(dynTensor<value_type, backend_type> &src)
        {
            if (m_borrowed || src.borrowed()){RAISE_EXCEPTION("Unable to swap the buffers of dynamic rank tensor objects.  A borrowed buffer cannot be swapped.");}
            CALL_AND_RETHROW(internal::tensor_buffer_swap::swap_buffers(*this, src));
            return *this;
        }

        // View capacity elements of storage owned elsewhere instead of owning a buffer.  A borrowed tensor keeps its shape if it
        // still fits, never frees the storage and cannot outgrow it: the owner of the storage is responsible for growing it.
        inline void borrow(device_pointer p, size_type capacity)
        {
            CALL_AND_HANDLE(release_buffer(), "Failed to borrow storage for a dynamic rank tensor object.");
            m_buffer = p;
            m_borrowed = true;
            m_totcapacity = capacity;
            if (m_totsize > capacity)
            {
                m_totsize = 0;
                m_shape.clear();
                m_stride.clear();
            }
        }
        inline bool borrowed() const { return m_borrowed; }

        // deallocate the memory allocated and zero the array
        inline void deallocate()
        {
            CALL_AND_HANDLE(release_buffer(), "Deallocate failed.  Error when deallocating buffer object.");
            m_totsize = 0;
            m_totcapacity = 0;
            m_shape.clear();
            m_stride.clear();
        }

        inline void allocate(size_type capacity)
        {
            ASSERT(m_buffer == nullptr, "Unable to allocate dynamic rank tensor object.  It has already been allocated.");
            m_totsize = 0;
            m_totcapacity = capacity;
            CALL_AND_HANDLE(m_buffer = allocator::allocate(m_totcapacity), "Failed to allocate dynamic rank tensor object.  Error when allocating the buffer.");
        }

    public:
        inline void reallocate(size_type capacity)
        {
            CALL_AND_HANDLE(deallocate(), "Failed to reallocate dynamic rank tensor object.  Error when deallocating the previously allocated buffer.");
            CALL_AND_HANDLE(allocate(capacity), "Failed to reallocate dynamic rank tensor object.  Error when allocating the new buffer.");
        }

        inline void reserve(size_type capacity)
        {
            if (capacity > m_totcapacity)
            {
                if (m_borrowed){RAISE_EXCEPTION("Failed to reserve storage for the dynamic rank tensor object.  A borrowed buffer cannot grow.");}
                device_pointer temp = nullptr;
                CALL_AND_HANDLE(temp = allocator::allocate(capacity), "Failed to reserve storage for the dynamic rank tensor object.  Error when allocating the new storage buffer.");
                if (m_buffer != nullptr)
                {
                    CALL_AND_HANDLE(memtransfer<backend_type>::copy(m_buffer, m_totsize, temp), "Failed to reserve storage for the dynamic rank tensor object.  Failed when copying the current buffer into the new storage buffer.");
                    CALL_AND_HANDLE(allocator::deallocate(m_buffer), "Failed to reserve storage for the dynamic rank tensor object.  Failed to deallocate the previous buffer object.");
                }
                m_buffer = temp;
                temp = nullptr;
                m_totcapacity = capacity;
            }
        }

        inline void shrink_to_fit()
        {
            if (m_totsize < m_totcapacity && !m_borrowed)
            {
                device_pointer temp = nullptr;
                CALL_AND_HANDLE(temp = allocator::allocate(m_totsize), "Failed to shrink the buffer object.  Error when allocating the new storage buffer.");
                CALL_AND_HANDLE(memtransfer<backend_type>::copy(m_buffer, m_totsize, temp), "Failed to shrink the buffer object.  Failed when copying the current buffer into the new storage buffer.");
                CALL_AND_HANDLE(allocator::deallocate(m_buffer), "Failed to shrink the buffer object.  Failed to deallocate the previous buffer object.");
                m_buffer = temp;
                temp = nullptr;
                m_totcapacity = m_totsize;
            }
        }

        inline void clear() { CALL_AND_HANDLE(deallocate(), "Failed to clear dynamic rank tensor object."); }

        inline void resize(const shape_type &_shape)
        {
            if (m_shape != _shape)
            {
                size_type mtotsize = tot_size(_shape);
                m_shape = _shape;
                init_stride();
                if (m_totcapacity < mtotsize)
                {
                    if (m_borrowed){RAISE_EXCEPTION("Failed to resize dynamic rank tensor object.  A borrowed buffer cannot grow.");}
                    if (m_buffer != nullptr)
                    {
                        CALL_AND_HANDLE(allocator::deallocate(m_buffer), "Failed to resize dynamic rank tensor object.  Error when deallocating previous buffer.");
                    }
                    CALL_AND_HANDLE(m_buffer = allocator::allocate(mtotsize), "Failed to resize dynamic rank tensor object.  Error when allocating the buffer.");
                    m_totcapacity = mtotsize;
                }
                m_totsize = mtotsize;
            }
        }

        inline void resize(size_type length)
        {
            shape_type _shape(1);
            _shape[0] = length;
            CALL_AND_RETHROW(resize(_shape));
        }

        template <size_t D>
        inline void resize(const std::array<size_type, D> &_shape)
        {
            shape_type __shape(D);
            std::copy(_shape.begin(), _shape.end(), __shape.begin());
            CALL_AND_RETHROW(resize(__shape));
        }

        inline void set_shape(const shape_type &_shape)
        {
            ASSERT(tot_size(_shape) == m_totsize, "Failed to set the shape of the dynamic rank tensor object.  The requested shape is not compatible with the size of the tensor.");
            m_shape = _shape;
            init_stride();
        }

        template <size_t D>
        inline void set_shape(const std::array<size_type, D> &_shape)
        {
            shape_type __shape(D);
            std::copy(_shape.begin(), _shape.end(), __shape.begin());
            CALL_AND_RETHROW(set_shape(__shape));
        }

        inline size_type tensor_rank() const { return m_shape.size(); }
        inline bool is_vector() const { return m_shape.size() == 1; }
        inline bool is_matrix() const { return m_shape.size() == 2; }

        inline const size_type &capacity() const { return m_totcapacity; }
        inline const size_type &max_size() const { return m_totcapacity; }
        inline const size_type &size() const { return m_totsize; }
        inline const size_type &nelems() const { return m_totsize; }
        inline const shape_type &shape() const { return m_shape; }
        inline const shape_type &stride() const { return m_stride; }
        inline size_type incx() const { return 1; }

        inline const size_type &size(size_type i) const
        {
            ASSERT(i < m_shape.size(), "Unable to access tensor size element.  Index out of bounds.");
            return m_shape[i];
        }
        inline const size_type &dims(size_type i) const
        {
            ASSERT(i < m_shape.size(), "Unable to access tensor size element.  Index out of bounds.");
            return m_shape[i];
        }
        inline const size_type &shape(size_type i) const
        {
            ASSERT(i < m_shape.size(), "Unable to access tensor size element.  Index out of bounds.");
            return m_shape[i];
        }
        inline const size_type &stride(size_type i) const
        {
            ASSERT(i < m_stride.size(), "Unable to access tensor stride element.  Index out of bounds.");
            return m_stride[i];
        }

        inline bool same_shape(const shape_type &_shape) const { return m_shape == _shape; }

        inline device_pointer buffer() { return m_buffer; }
        inline const_device_pointer buffer() const { return m_buffer; }
        inline device_pointer data() { return m_buffer; }
        inline const_device_pointer data() const { return m_buffer; }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        using buffer_reader_type = internal::buffer_reader_wrapper<device_value_type, backend_type>;
        using buffer_writer_type = internal::buffer_writer_wrapper<device_value_type, backend_type>;

        template <typename archive>
        void save(archive &ar) const
        {
            auto bwriter = buffer_writer_type{m_buffer, m_totsize, m_totcapacity};
            CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", bwriter)), "Failed to serialise dynamic rank tensor object.  Error when serialising the data buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shape", m_shape)), "Failed to serialise dynamic rank tensor object.  Failed to serialise the tensor shape.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            size_type totsize;
            auto breader = buffer_reader_type{&m_buffer, &totsize, &m_totcapacity};
            CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", breader)), "Failed to deserialise dynamic rank tensor object.  Error when deserialising the data buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shape", m_shape)), "Failed to deserialise dynamic rank tensor object.  Failed to deserialise the tensor shape.");
            m_totsize = tot_size(m_shape);
            ASSERT(m_totsize <= m_totcapacity, "Failed to deserialise dynamic rank tensor object. The total size of the tensor is incompatible with the storage buffer size.");
            ASSERT(m_totsize == totsize, "Failed to deserialise dynamic rank tensor object. The total size of the tensor is incompatible with the shape.");
            init_stride();
        }
#endif

    public:
        //Static rank views
        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>>::type reinterpret_shape(const Itype &i, Args &&...args) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totsize, true, m_buffer, i, std::forward<Args>(args)...), "Failed to reinterpret the shape of the tensor object.");
        }

        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>>::type reinterpret_shape(const Itype &i, Args &&...args)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totsize, true, m_buffer, i, std::forward<Args>(args)...), "Failed to reinterpret the shape of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type> reinterpret_shape(const std::array<size_type, vD> &_size) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totsize, true, m_buffer, _size), "Failed to reinterpret the shape of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<value_type, vD, backend_type> reinterpret_shape(const std::array<size_type, vD> &_size)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totsize, true, m_buffer, _size), "Failed to reinterpret the shape of the tensor object.");
        }

        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>>::type reinterpret_capacity(const Itype &i, Args &&...args) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totcapacity, false, m_buffer, i, std::forward<Args>(args)...), "Failed to reinterpret the capacity of the tensor object.");
        }

        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>>::type reinterpret_capacity(const Itype &i, Args &&...args)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totcapacity, false, m_buffer, i, std::forward<Args>(args)...), "Failed to reinterpret the capacity of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type> reinterpret_capacity(const std::array<size_type, vD> &_capacity) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totcapacity, false, m_buffer, _capacity), "Failed to reinterpret the capacity of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<value_type, vD, backend_type> reinterpret_capacity(const std::array<size_type, vD> &_capacity)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_totcapacity, false, m_buffer, _capacity), "Failed to reinterpret the capacity of the tensor object.");
        }

    public:
        template <typename U>
        inline typename std::enable_if<std::is_convertible<U, value_type>::value, self_type &>::type fill_value(const U &u)
        {
            CALL_AND_HANDLE(fill_impl(u), "Failed to fill buffer with value.  Error when calling fill impl.");
            return *this;
        }
        inline self_type &fill_zeros()
        {
            CALL_AND_HANDLE(fill_impl(device_value_type(0.0)), "Failed to fill buffer to zero.");
            return *this;
        }
        inline self_type &fill_ones()
        {
            CALL_AND_HANDLE(fill_impl(device_value_type(1.0)), "Failed to fill buffer to one.");
            return *this;
        }

    private:
        template <bool _mutable = traits<self_type>::is_mutable, typename U = value_type>
        typename std::enable_if<_mutable && std::is_convertible<U, value_type>::value, void>::type
        fill_impl(const U &v) { CALL_AND_HANDLE(memfill::fill(m_buffer, size(), device_value_type(v)), "Failed to set buffer to value.  Error when calling the memfill object fill function."); }

    public:
        // Inplace scalar multiplication/division functions
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator*=(const Vt &v)
        {
            CALL_AND_HANDLE(backend_algebra<backend_type>::scal(m_totsize, device_value_type(v), m_buffer, 1), "Failed to perform operator*= on tensor object.  scal call failed.");
            return *this;
        }
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator/=(const Vt &v)
        {
            CALL_AND_HANDLE(backend_algebra<backend_type>::scal(m_totsize, device_value_type(1.0 / v), m_buffer, 1), "Failed to perform operator/= on tensor object.  scal call failed.");
            return *this;
        }

        inline self_type &operator+=(const self_type &src)
        {
            if (this != &src){CALL_AND_RETHROW(addition_assign_impl(src));}
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator+=(const Container &src) { CALL_AND_RETHROW(return addition_assign_impl(src)); }
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator+=(Container &&src) { CALL_AND_RETHROW(return addition_assign_impl(std::forward<Container>(src))); }

        inline self_type &operator-=(const self_type &src)
        {
            if (this != &src){CALL_AND_RETHROW(subtraction_assign_impl(src));}
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator-=(const Container &src) { CALL_AND_RETHROW(return subtraction_assign_impl(src)); }
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator-=(Container &&src) { CALL_AND_RETHROW(return subtraction_assign_impl(std::forward<Container>(src))); }

    protected:
        static size_type tot_size(const shape_type &_shape)
        {
            if (_shape.empty()){return 0;}
            size_type res = 1;
            for (size_type i = 0; i < _shape.size(); ++i){res *= _shape[i];}
            return res;
        }

        // initialize the stride array storing how far we need to skip through the array
        void init_stride()
        {
            const size_type rank = m_shape.size();
            m_stride.resize(rank);
            if(rank != 0)
            {
                m_stride[rank - 1] = 1;
                for (size_type i = 1; i < rank; ++i)
                {
                    m_stride[rank - i - 1] = m_shape[rank - i] * m_stride[rank - i];
                }
            }
        }

        static size_type flatten_index(const shape_type &ind, const shape_type &_stride)
        {
            size_type res = 0;
            for (size_type i = 0; i < ind.size(); ++i){res += ind[i] * _stride[i];}
            return res;
        }

        inline void assign_shape(const shape_type &_shape) { m_shape = _shape; }
        template <size_t D>
        inline void assign_shape(const std::array<size_type, D> &_shape)
        {
            m_shape.resize(D);
            std::copy(_shape.begin(), _shape.end(), m_shape.begin());
        }

        static bool shapes_equal(const shape_type &a, const shape_type &b) { return a == b; }
        template <size_t D>
        static bool shapes_equal(const shape_type &a, const std::array<size_type, D> &b)
        {
            if (a.size() != D){return false;}
            return std::equal(a.begin(), a.end(), b.begin());
        }

    private:
        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            if (m_totcapacity < src.size())
            {
                if (m_borrowed){RAISE_EXCEPTION("Copy assignment failed.  A borrowed buffer cannot grow.");}
                if (m_buffer != nullptr){CALL_AND_HANDLE(allocator::deallocate(m_buffer), "Copy assignment failed.  Error when deallocating the buffer.");}
                CALL_AND_HANDLE(m_buffer = allocator::allocate(src.size()), "Copy assignment failed.  Error when allocating the buffer.")
                m_totcapacity = src.size();
            }
            using srcbck = typename traits<Container>::backend_type;
            CALL_AND_HANDLE(memtransfer<srcbck>::copy(reinterpret_cast<const_device_pointer>(src.buffer()), src.size(), m_buffer), "Copy operator failed.  Error when copying the buffer.");
            assign_shape(src.shape());
            m_totsize = src.size();
            init_stride();
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate copy_assign_impl.");
            if (m_totcapacity < src.size())
            {
                if (m_borrowed){RAISE_EXCEPTION("Copy assignment failed.  A borrowed buffer cannot grow.");}
                if (m_buffer != nullptr){CALL_AND_HANDLE(allocator::deallocate(m_buffer), "Copy assignment failed.  Error when deallocating the buffer.");}
                CALL_AND_HANDLE(m_buffer = allocator::allocate(src.size()), "Copy assignment failed.  Error when allocating the buffer.")
                m_totcapacity = src.size();
            }
            CALL_AND_HANDLE(backend_algebra<backend_type>::copy_real_to_complex(src.buffer(), src.size(), m_buffer), "Copy operator failed.  Error when copying the buffer.");
            assign_shape(src.shape());
            m_totsize = src.size();
            init_stride();
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &expr)
        {
            bool requires_resize;
            CALL_AND_HANDLE(requires_resize = !shapes_equal(m_shape, expr.shape()), "Copy assignment failed. Failed to determine whether the tensor requires resizing before evaluation of the input expression.");
            if (requires_resize){CALL_AND_HANDLE(resize(expr.shape()), "Copy assignment failed.  Failed to resize the tensor object.");}
            CALL_AND_HANDLE(expr(*this), "Copy assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type move_assign_impl(Container &&expr)
        {
            bool requires_resize;
            CALL_AND_HANDLE(requires_resize = !shapes_equal(m_shape, expr.shape()), "Move assignment failed. Failed to determine whether the tensor requires resizing before evaluation of the input expression.");
            if (requires_resize){CALL_AND_HANDLE(resize(expr.shape()), "Move assignment failed.  Failed to resize the tensor object.");}
            CALL_AND_HANDLE(expr(*this), "Move assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            ASSERT(shapes_equal(m_shape, src.shape()), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(backend_algebra<backend_type>::addition_assign(reinterpret_cast<const_device_pointer>(src.buffer()), src.size(), m_buffer), "Addition assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            ASSERT(shapes_equal(m_shape, src.shape()), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(backend_algebra<backend_type>::addition_assign_real_to_complex(src.buffer(), src.size(), m_buffer), "Addition assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &expr)
        {
            ASSERT(shapes_equal(m_shape, expr.shape()), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.add_assignment(*this), "Addition assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type addition_assign_impl(Container &&expr)
        {
            ASSERT(shapes_equal(m_shape, expr.shape()), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.add_assignment(*this), "Addition assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        template <typename Container>
        inline typename std::enable_if<!is_expression<Container>::value && is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate subtraction_assign_impl.");
            ASSERT(shapes_equal(m_shape, src.shape()), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(backend_algebra<backend_type>::subtraction_assign(reinterpret_cast<const_device_pointer>(src.buffer()), src.size(), m_buffer), "Subtraction assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate subtraction_assign_impl.");
            ASSERT(shapes_equal(m_shape, src.shape()), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(backend_algebra<backend_type>::subtraction_assign_real_to_complex(src.buffer(), src.size(), m_buffer), "Subtraction assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &expr)
        {
            ASSERT(shapes_equal(m_shape, expr.shape()), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.subtract_assignment(*this), "Subtraction assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type subtraction_assign_impl(Container &&expr)
        {
            ASSERT(shapes_equal(m_shape, expr.shape()), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.subtract_assignment(*this), "Subtraction assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }
    }; // class dynTensorBase

} // namespace linalg

#endif // PYTTN_LINALG_TENSOR_DENSE_DYNAMIC_DYNTENSOR_HPP_//
