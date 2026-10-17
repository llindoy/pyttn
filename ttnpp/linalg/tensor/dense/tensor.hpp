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

#ifndef PYTTN_LINALG_TENSOR_DENSE_TENSOR_BASE_HPP_
#define PYTTN_LINALG_TENSOR_DENSE_TENSOR_BASE_HPP_

#include "../../linalg_forward_decl.hpp"
#include "../../linalg_type_traits.hpp"

#include "tensor_view.hpp"
#include "tensor_details.hpp"
#include "tensor_slice_traits.hpp"

#include "../../utils/serialisation.hpp"
#include "../../backends/blas/memory_helper.hpp"
#include "../../backends/blas/buffer.hpp"
#include "../../backends/buffer_view.hpp"
#include "../../backends/buffer_transfer.hpp"
#include "../../backends/dispatch.hpp"


// TODO: Implement stl allocators (and potentially an aligned allocator) to handle memory rather than the hacky approach I have currently taken.
namespace linalg
{

    namespace internal
    {
        class tensor_buffer_swap
        {
        public:
            template <typename T1, typename T2>
            static void swap_buffers(T1 &t1, T2 &t2)
            {
                static_assert(is_dense_tensor<T1>::value && is_dense_tensor<T2>::value, "Unable to swap buffers of objects.  The two input types are not dense tensors.");
                static_assert(is_same_value<T1, T2>::value, "Unable to swap buffers of tensor objects.  They do not have the same value type.");
                static_assert(is_same_backend<T1, T2>::value, "Unable to swap buffers of tensor objects.  They do not have the same backend type.");

                ASSERT(t1.size() <= t2.capacity() && t2.size() <= t1.capacity(), "Unable to swap the two buffers they do not both have sizes less than the capacity of the other.");

                t1.owned_buffer().swap(t2.owned_buffer());
                t1.owned_buffer().resize(t1.size());
                t2.owned_buffer().resize(t2.size());
            }
        };
    }

    //////////////////////////////////////////////////////////////////////////////////////////
    // CRTP base class for the arbitrary rank, dynamically sized tensor object.  This provide//
    // the majority of the functionality required for the implementations.                   //
    //////////////////////////////////////////////////////////////////////////////////////////
    template <typename tensor_impl>
    class tensor_base : public tensor_details<tensor_impl>, public dense_tensor_type<traits<tensor_impl>::rank>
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

        using shape_type = std::array<size_type, rank>;
        using self_type = tensor_base<tensor_impl>;

        // the classes used for memory storage and transfer
        using buffer_type = ::linalg::buffer<device_value_type, backend_type>;
        using storage_type = ::linalg::buffer_view<device_value_type, backend_type>;
        using const_storage_type = ::linalg::buffer_view<const device_value_type, backend_type>;
        using memfill = memory::filler<device_value_type, backend_type>;
        template <typename srcbck>
        using memtransfer = memory::transfer<srcbck, backend_type>;

        using detail_type = tensor_details<tensor_impl>;

        friend class internal::tensor_buffer_swap;

    protected:
        //The storage buffer.  Its size is the size of the tensor, except that views of the capacity grow it up to the
        //capacity.  It is mutable so that const capacity views can grow the size, which never changes the contents.
        mutable buffer_type m_buffer;
        shape_type m_shape;      ///< A static array of size D that stores the shape of the tensor
        shape_type m_stride;     ///< A D-dimensional static array storing
        size_type m_totsize;     ///< The total size of the array

    public:
        tensor_base() : m_buffer(), m_shape{0}, m_stride{0}, m_totsize{0} {}

        ///////////////////////////////////////////////////////////////////////////////////////////
        //                Constructors setting tensor size and optionally values                 //
        ///////////////////////////////////////////////////////////////////////////////////////////
        template <typename... Args>
        tensor_base(size_type i, Args &&...args) : tensor_base() { CALL_AND_HANDLE(init<0>(i, std::forward<Args>(args)...), "Failed to construct tensor object.  Array buffer initialisation failed."); }

        tensor_base(const shape_type &_size) : m_buffer(), m_shape(_size), m_stride{}, m_totsize{1}
        {
            for (size_type i = 0; i < rank; ++i)
            {
                m_totsize *= _size[i];
            }
            init_stride();
            CALL_AND_HANDLE(m_buffer.resize_discard(m_totsize), "Failed to construct tensor object.  Buffer allocation failed.");
        }

        template <typename int_type>
        tensor_base(const strict_array<int_type, rank> &_size) : m_buffer(), m_shape(_size), m_stride{}, m_totsize{1}
        {
            for (size_type i = 0; i < rank; ++i)
            {
                m_totsize *= _size[i];
            }
            init_stride();
            CALL_AND_HANDLE(m_buffer.resize_discard(m_totsize), "Failed to construct tensor object.  Buffer allocation failed.");
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //                   Copy constructor from generic tensor base types                     //
        ///////////////////////////////////////////////////////////////////////////////////////////
        template <typename Container, typename = other_copy_constructable_type<Container, self_type>>
        tensor_base(const Container &src) : tensor_base() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct tensor object."); }
        tensor_base(const self_type &src) : tensor_base() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct tensor object."); }

        tensor_base(self_type &&src) noexcept : m_buffer(std::move(src.m_buffer)), m_shape(std::move(src.m_shape)), m_stride(std::move(src.m_stride)), m_totsize{src.m_totsize}
        {
            src.m_totsize = 0;
            for (size_type i = 0; i < rank; ++i)
            {
                src.m_shape[i] = 0;
                src.m_stride[i] = 0;
            }
        }

        template <typename Container, typename = other_move_constructable_type<Container, self_type>>
        tensor_base(Container &&src) : tensor_base() { CALL_AND_HANDLE(move_assign_impl(std::forward<Container>(src)), "Failed to move construct tensor object from expression."); }
        ~tensor_base() = default;

        ///////////////////////////////////////////////////////////////////////////////////////////
        //            Copy assignment from valid value types.  This fills the buffer             //
        ///////////////////////////////////////////////////////////////////////////////////////////
        template <typename U>
        inline typename std::enable_if<std::is_convertible<U, device_value_type>::value, self_type &>::type operator=(const U &_val)
        {
            ASSERT(m_buffer.is_allocated(), "Unable to fill tensor object.  The buffer has not been allocated");
            CALL_AND_HANDLE(fill_impl(_val), "Failed to value assign each element of the array.  Failed to fill the buffer.");
            return *this;
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //                   Copy assignment from generic tensor base types                      //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline self_type &operator=(const self_type &src)
        {
            if (this != &src)
            {
                CALL_AND_RETHROW(copy_assign_impl(src));
            }
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator=(const Container &src) { CALL_AND_RETHROW(return copy_assign_impl(src)); }

        // move assignment
        inline self_type &operator=(self_type &&src)
        {
            if (this != &src)
            {
                m_buffer = std::move(src.m_buffer);
                m_totsize = src.m_totsize;
                src.m_totsize = 0;

                m_shape = std::move(src.m_shape);
                m_stride = std::move(src.m_stride);
                CALL_AND_HANDLE(std::fill_n(&src.m_shape[0], rank, 0), "Move assignment operations failed.  Error when zeroing input tensors size array.");
                CALL_AND_HANDLE(std::fill_n(&src.m_stride[0], rank, 0), "Move assignment operations failed.  Error when zeroing input tensors stride array.");
            }
            return *this;
        }

        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator=(Container &&src) { CALL_AND_RETHROW(return move_assign_impl(std::forward<Container>(src))); }

        template <typename Container>
        inline typename std::enable_if<is_buffer_copyable_dense<Container, self_type>::value, self_type &>::type set_buffer(const Container &src)
        {
            ASSERT(m_totsize == src.size(), "Failed to copy buffer from input container.  The two objects do not have the same size.");
            CALL_AND_HANDLE(copy_storage(storage(), src.storage(), src.size()), "Copy assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename U>
        inline self_type &set_buffer(const U *src, size_type size)
        {
            ASSERT(m_totsize == size, "Failed to copy buffer from input buffer.  The two objects do not have the same size.");
            CALL_AND_HANDLE(copy_from_host_pointer(storage(), src, size), "Copy assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename U>
        inline self_type &set_buffer(const U *src, const std::array<size_type, rank> &size, const std::array<size_type, rank> &strides)
        {
            ASSERT(m_shape == size, "Failed to copy buffer from input buffer.  The two objects do not have the same shape.");
            bool strides_equal = true;
            for (size_t i = 0; i < rank; ++i)
            {
                if (strides[i] != m_stride[i])
                {
                    strides_equal = false;
                    break;
                }
            }
            if (strides_equal)
            {
                CALL_AND_HANDLE(copy_from_host_pointer(storage(), src, m_totsize), "Copy assignment operator failed.  Error when copying the buffer.");
            }
            else
            {
                CALL_AND_HANDLE(copy_from_host_pointer_noncontiguous(storage(), src, m_shape, strides, m_stride), "Copy assignment operator failed.  Error when copying the buffer.");
            }
            return *this;
        }

        inline self_type &swap(self_type &src) noexcept
        {
            using std::swap;
            if (this != &src)
            {
                swap(m_totsize, src.m_totsize);
                swap(m_shape, src.m_shape);
                swap(m_stride, src.m_stride);
                m_buffer.swap(src.m_buffer);
            }
            return *this;
        }

        template <size_t DD>
        inline self_type &swap_buffer(tensor<value_type, DD, backend_type> &src)
        {
            CALL_AND_RETHROW(internal::tensor_buffer_swap::swap_buffers(*this, src));
            return *this;
        }

        // deallocate the memory allocated and zero the array
        inline void deallocate()
        {
            m_buffer.deallocate();
            m_totsize = 0;
            CALL_AND_HANDLE(std::fill_n(&m_shape[0], rank, 0), "Deallocate failed.  Error when zeroing input tensors size array.");
            CALL_AND_HANDLE(std::fill_n(&m_stride[0], rank, 0), "Deallocate failed.  Error when zeroing input tensors size array.");
        }

        template <typename... Args>
        inline void allocate(Args &&...args)
        {
            static_assert(sizeof...(args) == rank || sizeof...(args) == 1, "Incorrect number of arguments passed to tensor allocator");
            ASSERT(!m_buffer.is_allocated(), "Unable to allocate tensor object.  It has already been allocated.");
            m_totsize = 0;
            size_type capacity = 1;
            CALL_AND_HANDLE(init_alloc<0>(capacity, args...), "Failed to allocate tensor object.  Error when initialising the buffer.");
        }

        inline void allocate_buffer(size_type capacity)
        {
            ASSERT(!m_buffer.is_allocated(), "Unable to allocate tensor object.  It has already been allocated.");
            CALL_AND_HANDLE(m_buffer.reserve(capacity), "Allocate buffer failed.");
        }

    public:
        template <typename... Args>
        inline void reallocate(Args &&...args)
        {
            static_assert(sizeof...(args) == rank || sizeof...(args) == 1, "Incorrect number of arguments passed to tensor allocator");
            CALL_AND_HANDLE(deallocate(), "Failed to reallocate tensor object.  Error when deallocating previously allocated tensor object.");
            CALL_AND_HANDLE(allocate(std::forward<Args>(args)...), "Failed to reallocate tensor object.  Error when allocate new buffers.");
        }

        inline void clear() { CALL_AND_HANDLE(deallocate(), "Failed to clear tensor object."); }

        // reallocate will decrease the size of the array if it is not the correct size
        template <typename... Args>
        inline void resize(const Args &...args)
        {
            static_assert(sizeof...(args) == rank, "The reallocate function requires all sizes to be specified");

            // we only reallocate if the size of the system will be changed.
            size_type size_prod = expand_sizes(args...);
            expand_size_to_array(m_shape, args...);
            init_stride();
            CALL_AND_HANDLE(set_size(size_prod), "Failed to reallocate tensor object.  Error when allocating the buffer.");
        }

        inline void resize(const shape_type &_size)
        {
            if (m_shape != _size)
            {
                m_shape = _size;
                size_type mtotsize = 1;
                for (size_type i = 0; i < rank; ++i)
                {
                    mtotsize *= _size[i];
                }
                init_stride();
                CALL_AND_HANDLE(set_size(mtotsize), "Failed to reallocate tensor object.  Error when allocating the buffer.");
            }
        }

        // shrink the array so that its total capacity is the same as its total size.  This additionally should keep all values presently in the array
        inline void shrink_to_fit()
        {
            m_buffer.resize(m_totsize);
            CALL_AND_HANDLE(m_buffer.shrink_to_fit(), "Failed to shrink the buffer object.");
        }

        // methods for accessing the size of the tensor object.
        static constexpr size_type tensor_rank() { return rank; }
        inline size_type capacity() const { return m_buffer.capacity(); }
        inline size_type max_size() const { return m_buffer.capacity(); }
        inline const size_type &size() const { return m_totsize; }
        inline const size_type &nelems() const { return m_totsize; }
        inline const shape_type &shape() const { return m_shape; }
        inline const shape_type &stride() const { return m_stride; }

        inline const size_type &size(size_type i) const
        {
            ASSERT(i < rank, "Unable to access tensor size element.  Index out of bounds.");
            return m_shape[i];
        }
        inline const size_type &dims(size_type i) const
        {
            ASSERT(i < rank, "Unable to access tensor size element.  Index out of bounds.");
            return m_shape[i];
        }
        inline const size_type &shape(size_type i) const
        {
            ASSERT(i < rank, "Unable to access tensor size element.  Index out of bounds.");
            return m_shape[i];
        }
        inline const size_type &stride(size_type i) const
        {
            ASSERT(i < rank, "Unable to access tensor size element.  Index out of bounds.");
            return m_stride[i];
        }

        inline bool same_shape(const shape_type &_shape) const { return m_shape == _shape; }
#ifdef CEREAL_LIBRARY_FOUND
    public:
        using buffer_reader_type = internal::buffer_reader_wrapper<device_value_type, backend_type>;
        using buffer_writer_type = internal::buffer_writer_wrapper<device_value_type, backend_type>;

        template <typename archive>
        void save(archive &ar) const
        {
            auto bwriter = buffer_writer_type{storage(), capacity()};
            CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", bwriter)), "Failed to serialise tensor object.  Error when serialising the data buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shape", m_shape)), "Failed to serialise tensor object.  Failed to serialise the tensor shape.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            auto breader = buffer_reader_type{&m_buffer};
            CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", breader)), "Failed to deserialise tensor object.  Error when deserialising the data buffer.");
            const size_type totsize = m_buffer.size();
            CALL_AND_HANDLE(ar(cereal::make_nvp("shape", m_shape)), "Failed to deserialise tensor object.  Failed to deserialise the tensor shape.");
            m_totsize = 1;
            for (size_type i = 0; i < rank; ++i)
            {
                m_totsize *= m_shape[i];
            }
            ASSERT(m_totsize <= m_buffer.capacity(), "Failed to deserialise tensor object. The total size of the tensor is incompatible with the storage buffer size.");
            ASSERT(m_totsize == totsize, "Failed to deserialise tensor object. The total size of the tensor is incompatible with the shape.");
            init_stride();
        }
#endif

    public:
        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>>::type reinterpret_shape(const Itype &i, Args &&...args) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(storage(), true, i, std::forward<Args>(args)...), "Failed to reinterpret the shape of the tensor object.");
        }

        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>>::type reinterpret_shape(const Itype &i, Args &&...args)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(storage(), true, i, std::forward<Args>(args)...), "Failed to reinterpret the shape of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type> reinterpret_shape(const std::array<size_type, vD> &size) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(storage(), true, size), "Failed to reinterpret the shape of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<value_type, vD, backend_type> reinterpret_shape(const std::array<size_type, vD> &size)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(storage(), true, size), "Failed to reinterpret the shape of the tensor object.");
        }

        // functions for reinterpret the capacity of the tensor object
        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>>::type reinterpret_capacity(const Itype &i, Args &&...args) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(capacity_storage(), false, i, std::forward<Args>(args)...), "Failed to reinterpret the capacity of the tensor object.");
        }

        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>>::type reinterpret_capacity(const Itype &i, Args &&...args)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(capacity_storage(), false, i, std::forward<Args>(args)...), "Failed to reinterpret the capacity of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type> reinterpret_capacity(const std::array<size_type, vD> &capacity) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(capacity_storage(), false, capacity), "Failed to reinterpret the capacity of the tensor object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<value_type, vD, backend_type> reinterpret_capacity(const std::array<size_type, vD> &capacity)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(capacity_storage(), false, capacity), "Failed to reinterpret the capacity of the tensor object.");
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
        fill_impl(const U &v) { CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.fill_n(m_buffer.write(), size(), device_value_type(v)); }), "Failed to set buffer to value.  Error when calling the memfill object fill function."); }

    public:
        // Inplace scalar multiplication/division functions
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator*=(const Vt &v)
        {
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.scal(m_totsize, device_value_type(v), m_buffer.read_write(), 1); }), "Failed to perform operator*= on tensor object.  scal call failed.");
            return *this;
        }
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator/=(const Vt &v)
        {
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.scal(m_totsize, device_value_type(1.0 / v), m_buffer.read_write(), 1); }), "Failed to perform operator/= on tensor object.  scal call failed.");
            return *this;
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //                   Addition assignment from generic tensor base types                  //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline self_type &operator+=(const self_type &src)
        {
            if (this != &src)
            {
                CALL_AND_RETHROW(addition_assign_impl(src));
            }
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator+=(const Container &src) { CALL_AND_RETHROW(return addition_assign_impl(src)); }
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator+=(Container &&src) { CALL_AND_RETHROW(return addition_assign_impl(std::forward<Container>(src))); }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //                 Subtraction assignment from generic tensor base types                 //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline self_type &operator-=(const self_type &src)
        {
            if (this != &src){CALL_AND_RETHROW(subtraction_assign_impl(src));}
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator-=(const Container &src) { CALL_AND_RETHROW(return subtraction_assign_impl(src)); }
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator-=(Container &&src) { CALL_AND_RETHROW(return subtraction_assign_impl(std::forward<Container>(src))); }

    public:
        //views of the storage holding the elements of the tensor
        inline storage_type storage() { return storage_type(m_buffer, 0, m_totsize); }
        inline const_storage_type storage() const { return const_storage_type(m_buffer, 0, m_totsize); }

        //views of the storage holding the full capacity of the tensor
        inline storage_type capacity_storage() { grow_to_capacity(); return storage_type(m_buffer, 0, m_buffer.capacity()); }
        inline const_storage_type capacity_storage() const { grow_to_capacity(); return const_storage_type(m_buffer, 0, m_buffer.capacity()); }

        //pointers to the elements on the side selected by the active computeScope
        inline const_device_pointer read() const { return m_buffer.read(); }
        inline device_pointer write() { return m_buffer.write(); }
        inline device_pointer read_write() { return m_buffer.read_write(); }

        inline bool valid_on(compute_side side) const { return m_buffer.valid_on(side); }

        //scratch tensors are only ever valid on the side they were last written on
        inline void set_scratch() const { m_buffer.set_scratch(); }
        inline const buffer_type &storage_buffer() const { return m_buffer; }
        inline buffer_type &storage_buffer() { return m_buffer; }

    protected:
        inline buffer_type &owned_buffer() { return m_buffer; }

        //host side element access used by the element accessors of the derived classes
        inline device_pointer host_elements() { return m_buffer.read_write(compute_side::host); }
        inline const_device_pointer host_elements() const { return m_buffer.read(compute_side::host); }

        //set the size of the tensor, keeping the contents if the capacity is sufficient as resize always has
        inline void set_size(size_type n)
        {
            if (n <= m_buffer.capacity()){m_buffer.resize(n);}
            else{CALL_AND_RETHROW(m_buffer.resize_discard(n));}
            m_totsize = n;
        }

        inline void grow_to_capacity() const
        {
            if (m_buffer.size() < m_buffer.capacity()){m_buffer.resize(m_buffer.capacity());}
        }

        /** These two functions can and should probably be changed to ensure no additional runtime overhead*/
        // initialise the remaining dimensions of the array if required.
        template <size_type d>
        inline void init_size()
        {
            m_totsize = 1;
            if (d != rank)
            {
                for (size_type i = d; i < rank; ++i){m_shape[i] = m_shape[d - 1];}
            }
            for (size_type i = 0; i < rank; ++i){m_totsize *= m_shape[i];}
        }

        // initialize the stride array storing how far we need to skip through the array
        inline void init_stride()
        {
            m_stride[rank - 1] = 1;
            for (size_type i = 1; i < rank; ++i){m_stride[rank - i - 1] = m_shape[rank - i] * m_stride[rank - i];}
        }

    private:
        // functions for copy assigning object
        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            if (src.storage().overlaps(storage_type(m_buffer)))
            {
                //the source is a view of this tensor, so copy through a temporary buffer
                buffer_type temp;
                CALL_AND_HANDLE(temp.resize_discard(src.size()), "Copy assignment failed.  Error when allocating the buffer.");
                CALL_AND_HANDLE(copy_storage(storage_type(temp), src.storage(), src.size()), "Copy operator failed.  Error when copying the buffer.");
                m_buffer = std::move(temp);
            }
            else
            {
                CALL_AND_HANDLE(m_buffer.resize_discard(src.size()), "Copy assignment failed.  Error when allocating the buffer.");
                CALL_AND_HANDLE(copy_storage(storage_type(m_buffer, 0, src.size()), src.storage(), src.size()), "Copy operator failed.  Error when copying the buffer.");
            }
            m_shape = src.shape();
            m_totsize = src.size();
            init_stride();
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate copy_assign_impl.");
            CALL_AND_HANDLE(m_buffer.resize_discard(src.size()), "Copy assignment failed.  Error when allocating the buffer.");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.copy_real_to_complex(src.read(), src.size(), m_buffer.write()); }), "Copy operator failed.  Error when copying the buffer.");
            m_shape = src.shape();
            m_totsize = src.size();
            init_stride();
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &expr)
        {
            bool requires_resize;
            CALL_AND_HANDLE(requires_resize = !(expr.shape() == m_shape), "Copy assignment failed. Failed to determine whether the tensor requires resizing before evaluation of the input expression.");
            if (requires_resize)
            {
                CALL_AND_HANDLE(resize(expr.shape()), "Copy assignment failed.  Failed to resize the tensor object.");
            }
            CALL_AND_HANDLE(expr(*this), "Copy assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type move_assign_impl(Container &&expr)
        {
            bool requires_resize;
            CALL_AND_HANDLE(requires_resize = !(expr.shape() == m_shape), "Copy assignment failed. Failed to determine whether the tensor requires resizing before evaluation of the input expression.");
            if (requires_resize)
            {
                CALL_AND_HANDLE(resize(expr.shape()), "Copy assignment failed.  Failed to resize the tensor object.");
            }
            CALL_AND_HANDLE(expr(*this), "Copy assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            ASSERT(m_shape == src.shape(), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.addition_assign(reinterpret_cast<const_device_pointer>(src.read()), src.size(), m_buffer.read_write()); }), "Addition assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            ASSERT(m_shape == src.shape(), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.addition_assign_real_to_complex(src.read(), src.size(), m_buffer.read_write()); }), "Addition assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &expr)
        {
            ASSERT(m_shape == expr.shape(), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.add_assignment(*this), "Addition assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type addition_assign_impl(Container &&expr)
        {
            ASSERT(m_shape == expr.shape(), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.add_assignment(*this), "Addition assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        template <typename Container>
        inline typename std::enable_if<!is_expression<Container>::value && is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            ASSERT(m_shape == src.shape(), "Addition assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.subtraction_assign(reinterpret_cast<const_device_pointer>(src.read()), src.size(), m_buffer.read_write()); }), "Addition assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate subtraction_assign_impl.");
            ASSERT(m_shape == src.shape(), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.subtraction_assign_real_to_complex(src.read(), src.size(), m_buffer.read_write()); }), "Subtraction assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &expr)
        {
            ASSERT(m_shape == expr.shape(), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.subtract_assignment(*this), "Subtraction assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type subtraction_assign_impl(Container &&expr)
        {
            ASSERT(m_shape == expr.shape(), "Subtraction assignment failed.  The two objects are not the same size");
            CALL_AND_HANDLE(expr.subtract_assignment(*this), "Subtraction assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        // Function for initialising the array
        template <size_type d, typename U, typename... Args>
                typename std::enable_if < std::is_integral<U>::value and
            !std::is_pointer<U>::value and d<rank, void>::type init(U i, Args &&...args)
        {
            m_shape[d] = i;
            CALL_AND_RETHROW(init<d + 1>(std::forward<Args>(args)...));
        }

        // if we get a value_type in the initialiser we set the value to contain buffer size.
        template <size_type d>
        void init()
        {
            init_size<d>();
            init_stride();
            CALL_AND_HANDLE(m_buffer.resize_discard(m_totsize), "Failed to initialise tensor object.  Error when allocating the buffer.");
        }

        // if we get a value_type in the initialiser we set the value to contain buffer size.
        template <size_type d>
        typename std::enable_if<!std::is_integral<value_type>::value || d == rank, void>::type init(const value_type &v)
        {
            init_size<d>();
            init_stride();
            CALL_AND_HANDLE(m_buffer.resize_discard(m_totsize), "Failed to initialise tensor object.  Error when allocating the buffer.");
            CALL_AND_HANDLE(fill_impl(v), "Failed to initialise tensor object.  Error when filling buffer.");
        }

        // initialise the array using a functor that defines the elements.
        template <int d, typename U, typename... Args>
        typename std::enable_if<!std::is_pointer<U>::value and !std::is_integral<U>::value and !std::is_convertible<U, value_type>::value, void>::type init(U t, Args &&...args)
        {
            init_size<d>();
            init_stride();
            CALL_AND_HANDLE(m_buffer.resize_discard(m_totsize), "Failed to initialise tensor object.  Error when allocating the buffer.");
            CALL_AND_HANDLE(detail_type::fill(std::forward<U>(t), std::forward<Args>(args)...), "Failed to initialise tensor object.  Error when filling elements from a functor.");
        }

        template <size_type d, typename U, typename... Args>
                typename std::enable_if < std::is_integral<U>::value and
            !std::is_pointer<U>::value and d<rank, void>::type init_alloc(size_type &capacity, U i, Args &&...args)
        {
            capacity *= i;
            CALL_AND_RETHROW(init_alloc<d + 1>(capacity, std::forward<Args>(args)...))
        }

        template <size_type d>
        void init_alloc(size_type &capacity) { CALL_AND_HANDLE(m_buffer.reserve(capacity), "Failed to initialise tensor object.  Error when allocating the buffer."); }

        ///////////////////////////////////////////////////////////////////////////////////////////////////
        //   Functions for determining whether we need to reallocate the array to get the correct size   //
        ///////////////////////////////////////////////////////////////////////////////////////////////////
        template <typename A, typename... Args>
        size_type expand_sizes(const A &a, Args &&...args) { return a * expand_sizes(std::forward<Args>(args)...); }
        size_type expand_sizes() { return 1; }
        template <typename A, typename... Args>
        void expand_size_to_array(shape_type &_size, const A &a, Args &&...args)
        {
            _size[rank - (sizeof...(args) + 1)] = a;
            expand_size_to_array(_size, std::forward<Args>(args)...);
        }
        template <typename A>
        void expand_size_to_array(shape_type &_size, const A &a) { _size[rank - 1] = a; }

        // initialise the array using a functor that defines the elements.
        template <int d, typename U, typename... Args>
        typename std::enable_if<!std::is_pointer<U>::value and !std::is_integral<U>::value, void>::type requires_reallocate(bool &_reallocate, U &&t, Args &&...args)
        {
            CALL_AND_HANDLE(detail_type::fill(std::forward<U>(t), std::forward<Args>(args)...), "Failed to reallocate tensor object.  Error when filling elements from a functor.");
            _reallocate = false;
        }
    }; // class tensor


    ///////////////////////////////////////////////////////////////////////////////////////
    // D dimensional interfaces of the general tensor object for use with the general    //
    //                                     backend                                       //
    ///////////////////////////////////////////////////////////////////////////////////////
    template <typename T, size_t D, typename backend>
    class tensor : public tensor_base<tensor<T, D, backend>>
    {
    public:
        using self_type = tensor<T, D, backend>;
        using value_type = typename traits<self_type>::value_type;
        using device_value_type = typename traits<self_type>::device_value_type;
        using size_type = typename traits<self_type>::size_type;
        using base_type = tensor_base<self_type>;
        using const_slice_traits = tensor_slice_traits<self_type, const T, D>;
        using slice_traits = tensor_slice_traits<self_type, T, D>;

        using pointer = typename base_type::pointer;
        using const_pointer = typename base_type::const_pointer;
        using reference = T&;
        using const_reference = const value_type&;

    public:
        template <typename... Args>
        tensor(Args &&...args);

        template <typename... Args>
        self_type &operator=(Args &&...args);
        template <typename... Inds> const_reference operator()(Inds... indices) const;
        template <typename... Inds> reference operator()(Inds... indices);
        template <typename... Inds> const_reference at(Inds... indices) const;
        template <typename... Inds> reference at(Inds... indices);

        // slice accessor operator[]
        typename slice_traits::slice_type operator[](size_type i);
        typename const_slice_traits::slice_type operator[](size_type i) const;

        typename slice_traits::slice_type slice(size_type i);
        typename const_slice_traits::slice_type slice(size_type i) const;
    }; // class tensor

    ///////////////////////////////////////////////////////////////////////////////////////
    // 1 dimensional interface of the general tensor object for use with the general     //
    //                                     backend                                       //
    ///////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename backend>
    class tensor<T, 1, backend> : public tensor_base<tensor<T, 1, backend>>
    {
    public:
        using self_type = tensor<T, 1, backend>;
        using size_type = typename traits<backend>::size_type;
        using base_type = tensor_base<self_type>;
        using reference = T&;
        using const_reference = const T&;

        using pointer = typename base_type::pointer;
        using const_pointer = typename base_type::const_pointer;
        friend class internal::tensor_buffer_swap;

    public:
        template <typename... Args>
        tensor(Args &&...args);
        template <typename... Args>
        self_type &operator=(Args &&...args);
    
        void from_host() const;
        template <typename... Inds> inline const_reference operator()(Inds... indices) const;
        template <typename... Inds> inline reference operator()(Inds... indices);
        template <typename... Inds> inline const_reference at(Inds... indices) const;
        template <typename... Inds> inline reference at(Inds... indices);        
        inline const_reference operator[](size_t i) const;
        inline reference operator[](size_t i);
    };

    ///////////////////////////////////////////////////////
    //            ostream operators interface            //
    ///////////////////////////////////////////////////////
    //template <typename T, size_t D, typename backend>
    //std::ostream& operator<<(std::ostream &os, const tensor<T,D,backend> &t);
}

#endif // PYTTN_LINALG_TENSOR_DENSE_TENSOR_HPP_//
