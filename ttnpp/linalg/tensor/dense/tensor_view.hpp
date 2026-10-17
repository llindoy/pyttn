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

#ifndef PYTTN_LINALG_TENSOR_DENSE_TENSOR_VIEW_BASE_HPP_
#define PYTTN_LINALG_TENSOR_DENSE_TENSOR_VIEW_BASE_HPP_

#include "../../linalg_forward_decl.hpp"
#include "../../linalg_type_traits.hpp"
#include "tensor_details.hpp"
#include "../../backends/buffer_view.hpp"
#include "../../backends/buffer_transfer.hpp"
#include "../../backends/dispatch.hpp"

namespace linalg
{
    ///////////////////////////////////////////////////////////////////////////////////////
    //                  The CRTP base class of the tensor view object                    //
    ///////////////////////////////////////////////////////////////////////////////////////
    template <typename ViewRef>
    class tensor_view_base : public view_type, public dense_tensor_type<traits<ViewRef>::rank>, public tensor_details<ViewRef>
    {
    public:
        using value_type = typename traits<ViewRef>::value_type;
        using device_value_type = typename traits<ViewRef>::device_value_type;

        using pointer = typename std::add_pointer<value_type>::type;
        using const_pointer = typename std::add_pointer<typename std::add_const<value_type>::type>::type;
        using device_pointer = typename std::add_pointer<device_value_type>::type;
        using const_device_pointer = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;
        
        using backend_type = typename traits<ViewRef>::backend_type;
        using size_type = typename traits<backend_type>::size_type;

        static constexpr size_type rank = traits<ViewRef>::rank; ///< Returns the rank (dimensionality) of the tensor

        using shape_type = std::array<size_type, rank>;
        using self_type = tensor_view_base<ViewRef>;

        // the classes used for memory storage and transfer
        using storage_type = ::linalg::buffer_view<device_value_type, backend_type>;
        using const_storage_type = ::linalg::buffer_view<const std::remove_const_t<device_value_type>, backend_type>;
        using memfill = memory::filler<std::remove_const_t<device_value_type>, backend_type>;
        template <typename srcbck>
        using memtransfer = memory::transfer<srcbck, backend_type>;

        using detail_type = tensor_details<ViewRef>;

    protected:
        storage_type m_storage; ///< The view of the storage holding the tensor
        shape_type m_shape;  ///< A static array of size D that stores the shape of the tensor
        shape_type m_stride; ///< A D-dimensional static array storing
        size_type m_totsize;

    public:
        //Views are constructed from a view of the storage followed by the shape.  By default the shape must cover the
        //whole storage view.  Passing check_size = false allows the shape to cover only the start of the storage.
        template <typename... Dims, typename = std::enable_if_t<sizeof...(Dims) == rank>>
        tensor_view_base(storage_type storage, Dims &&...args) : m_storage(storage), m_shape{0}, m_stride{0}
        {
            CALL_AND_HANDLE(init_shape<0>(std::forward<Dims>(args)...), "Failed to construct tensor object.  Array buffer initialisation failed.");
            ASSERT(m_totsize == m_storage.size(), "Failed to construct tensor_view_base_object.  The input size is not compatible with the input tensor object.");
        }

        tensor_view_base(storage_type storage, const shape_type &shape) : m_storage(storage), m_shape(shape), m_stride{0}, m_totsize{1}
        {
            for (size_t i = 0; i < rank; ++i)
            {
                m_totsize *= m_shape[i];
            }
            init_stride();
            ASSERT(m_totsize == m_storage.size(), "Failed to construct tensor_view_base_object.  The input size is not compatible with the input tensor object.");
        }

        template <typename... Dims, typename = std::enable_if_t<sizeof...(Dims) == rank>>
        tensor_view_base(storage_type storage, bool check_size, Dims &&...args) : m_storage(storage), m_shape{0}, m_stride{0}
        {
            CALL_AND_HANDLE(init_shape<0>(std::forward<Dims>(args)...), "Failed to construct tensor object.  Array buffer initialisation failed.");
            const size_type mcapacity = m_storage.size();
            if (check_size)
            {
                ASSERT(m_totsize == mcapacity, "Failed to construct tensor_view_base_object.  The input size is not compatible with the input tensor object.");
            }
            else
            {
                ASSERT(m_totsize <= mcapacity, "Failed to construct tensor_view_base_object.  The input size is not compatible with the input tensor object.");
            }
            m_storage = storage_type(m_storage, 0, m_totsize);
        }

        tensor_view_base(storage_type storage, bool check_size, const shape_type &shape) : m_storage(storage), m_shape(shape), m_stride{0}, m_totsize{1}
        {
            for (size_t i = 0; i < rank; ++i)
            {
                m_totsize *= m_shape[i];
            }
            init_stride();
            const size_type mcapacity = m_storage.size();
            if (check_size)
            {
                ASSERT(m_totsize == mcapacity, "Failed to construct tensor_view_base_object.  The input size is not compatible with the input tensor object.");
            }
            else
            {
                ASSERT(m_totsize <= mcapacity, "Failed to construct tensor_view_base_object.  The input size is not compatible with the input tensor object.");
            }
            m_storage = storage_type(m_storage, 0, m_totsize);
        }

        tensor_view_base(const tensor_view_base &o) = default;
        tensor_view_base(tensor_view_base &&o) = default;

        template <typename U>
        inline typename std::enable_if<std::is_convertible<U, value_type>::value, self_type &>::type operator=(const U &_val)
        {
            ASSERT(m_storage.is_bound(), "Unable to fill tensor object.  The buffer has not been allocated");
            CALL_AND_HANDLE(fill_impl(_val), "Failed to value assign each element of the array.  Failed to fill the buffer.");
            return *this;
        }

        // copy assignment operator.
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
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator=(Container &&src) { CALL_AND_RETHROW(return move_assign_impl(std::forward<Container>(src))); }

        template <typename Container>
        inline typename std::enable_if<is_buffer_copyable_dense<Container, self_type>::value, self_type &>::type set_buffer(const Container &src)
        {
            ASSERT(size() == src.size(), "Failed to copy buffer from input container.  The two objects do not have the same size.");
            CALL_AND_HANDLE(copy_storage(m_storage, src.storage(), src.size()), "Copy assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

    public:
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

        inline self_type &operator-=(const self_type &src)
        {
            if (this != &src)
            {
                CALL_AND_RETHROW(subtraction_assign_impl(src));
            }
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator-=(const Container &src) { CALL_AND_RETHROW(return subtraction_assign_impl(src)); }
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator-=(Container &&src) { CALL_AND_RETHROW(return subtraction_assign_impl(std::forward<Container>(src))); }

    private:
        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for tensor_view object.  The specified tensor view is not mutable.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == src.shape(i), "Failed to copy assign tensor_view object.  The two tensor objects do not have the same shape.");
            }
            CALL_AND_HANDLE(copy_storage(m_storage, src.storage(), size()), "Failed to copy assign tensor_view_base object.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate copy_assign_impl.");
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for tensor_view object.  The specified tensor view is not mutable.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == src.shape(i), "Failed to copy assign tensor_view object.  The two tensor objects do not have the same shape.");
            }
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.copy_real_to_complex(src.read(), size(), m_storage.write()); }), "Copy operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for tensor_view object.  The specified tensor view is not mutable.");
            shape_type _shape;
            CALL_AND_HANDLE(_shape = expr.shape(), "Failed to copy assign tensor_view object.  Failed to get the shape of the expression object.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == _shape[i], "Failed to copy assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(expr(*this), "Failed to copy assign tensor_view object.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type move_assign_impl(Container &&expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for tensor_view object.  The specified tensor view is not mutable.");
            shape_type _shape;
            CALL_AND_HANDLE(_shape = expr.shape(), "Failed to copy assign tensor_view object.  Failed to get the shape of the expression object.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == _shape[i], "Failed to copy assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(expr(*this), "Failed to copy assign tensor_view object.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        template <typename Container>
        inline typename std::enable_if<!is_expression<Container>::value && is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise addition assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == src.shape(i), "Failed to addition assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.addition_assign(reinterpret_cast<const_device_pointer>(src.read()), src.size(), m_storage.read_write()); }), "Addition assignment operator failed.  Error when additioning the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise addition assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == src.shape(i), "Failed to addition assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.addition_assign_real_to_complex(src.read(), src.size(), m_storage.read_write()); }), "Addition assignment operator failed.  Error when copying the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type
        addition_assign_impl(const Container &expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise addition assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            shape_type _shape;
            CALL_AND_HANDLE(_shape = expr.shape(), "Failed to addition assign tensor_view object.  Failed to get the shape of the expression object.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == _shape[i], "Failed to addition assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(expr.add_assignment(*this), "Addition assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type addition_assign_impl(Container &&expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise addition assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            shape_type _shape;
            CALL_AND_HANDLE(_shape = expr.shape(), "Failed to addition assign tensor_view object.  Failed to get the shape of the expression object.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == _shape[i], "Failed to addition assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(expr.add_assignment(*this), "Failed to addition assign tensor_view object.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    private:
        template <typename Container>
        inline typename std::enable_if<!is_expression<Container>::value && is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise subtraction assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate addition_assign_impl.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == src.shape(i), "Failed to subtraction assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.subtraction_assign(reinterpret_cast<const_device_pointer>(src.read()), src.size(), m_storage.read_write()); }), "Subtraction assignment operator failed.  Error when subtractioning the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise subtraction assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate subtraction_assign_impl.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == src.shape(i), "Failed to subtraction assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.subtraction_assign_real_to_complex(src.read(), src.size(), m_storage.read_write()); }), "Subtraction assignment operator failed.  Error when subtractioning the buffer.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type
        subtraction_assign_impl(const Container &expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise subtraction assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            shape_type _shape;
            CALL_AND_HANDLE(_shape = expr.shape(), "Failed to subtraction assign tensor_view object.  Failed to get the shape of the expression object.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == _shape[i], "Failed to subtraction assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(expr.subtract_assignment(*this), "Subtraction assignment failed.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type subtraction_assign_impl(Container &&expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise subtract assignment operator for tensor_view object.  The specified tensor slice is not mutable.");
            shape_type _shape;
            CALL_AND_HANDLE(_shape = expr.shape(), "Failed to subtract assign tensor_view object.  Failed to get the shape of the expression object.");
            for (size_type i = 0; i < rank; ++i)
            {
                ASSERT(shape(i) == _shape[i], "Failed to subtract assign tensor_view object.  The two slice object do not have the same shape.");
            }
            CALL_AND_HANDLE(expr.subtract_assignment(*this), "Failed to subtract assign tensor_view object.  Failed to evaluate the expression into the tensor object.");
            return *this;
        }

    public:
        // methods for accessing the size of the tensor object.
        static constexpr size_type tensor_rank() { return rank; }
        inline const size_type &capacity() const { return m_totsize; }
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

        inline bool same_shape(const shape_type &_shape) const { return _shape == m_shape; }

    public:
        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>>::type reinterpret_shape(const Itype &i, Args &&...args) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_storage, true, i, std::forward<Args>(args)...), "Failed to reinterpret the shape of the tensor_view object.");
        }

        template <typename Itype, typename... Args>
        inline typename std::enable_if<std::is_integral<Itype>::value, reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>>::type reinterpret_shape(const Itype &i, Args &&...args)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, sizeof...(Args) + 1, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_storage, true, i, std::forward<Args>(args)...), "Failed to reinterpret the shape of the tensor_view object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type> reinterpret_shape(const std::array<size_type, vD> &_size) const
        {
            using reinterpreted_type = reinterpreted_tensor<typename std::add_const<value_type>::type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_storage, true, _size), "Failed to reinterpret the shape of the tensor_view object.");
        }

        template <size_t vD>
        inline reinterpreted_tensor<value_type, vD, backend_type> reinterpret_shape(const std::array<size_type, vD> &_size)
        {
            using reinterpreted_type = reinterpreted_tensor<value_type, vD, backend_type>;
            CALL_AND_HANDLE(return reinterpreted_type(m_storage, true, _size), "Failed to reinterpret the shape of the tensor_view object.");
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
        fill_impl(const U &v) { CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.fill_n(m_storage.write(), size(), std::remove_const_t<device_value_type>(v)); }), "Failed to set buffer to value.  Error when calling the memfill object fill function."); }

    public:
        // Inplace scalar multiplication/division functions
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator*=(const Vt &v)
        {
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.scal(size(), device_value_type(v), m_storage.read_write(), 1); }), "Failed to perform operator*= on tensor view object.  scal call failed.");
            return *this;
        }
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator/=(const Vt &v)
        {
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.scal(size(), device_value_type(1.0 / v), m_storage.read_write(), 1); }), "Failed to perform operator/= on reinterpreted object.  scal call failed.");
            return *this;
        }

        //views of the storage holding the elements of the tensor
        inline storage_type storage() { return m_storage; }
        inline const_storage_type storage() const { return const_storage_type(m_storage); }

        //pointers to the elements on the side selected by the active computeScope
        inline const_device_pointer read() const { return m_storage.read(); }
        template <bool M = traits<self_type>::is_mutable, typename = std::enable_if_t<M>>
        inline device_pointer write() { return m_storage.write(); }
        template <bool M = traits<self_type>::is_mutable, typename = std::enable_if_t<M>>
        inline device_pointer read_write() { return m_storage.read_write(); }

        inline bool valid_on(compute_side side) const { return m_storage.valid_on(side); }

    protected:
        //host side element access used by the element accessors of the derived classes
        inline const_device_pointer host_elements() const { return m_storage.read(compute_side::host); }
        template <bool M = traits<self_type>::is_mutable>
        inline std::enable_if_t<M, device_pointer> host_elements() { return m_storage.read_write(compute_side::host); }
        template <bool M = traits<self_type>::is_mutable>
        inline std::enable_if_t<!M, const_device_pointer> host_elements() { return m_storage.read(compute_side::host); }

    private:
        /** These two functions can and should probably be changed to ensure no additional runtime overhead*/
        // initialise the remaining dimensions of the array if required.
        template <size_type d>
        inline void init_size()
        {
            m_totsize = 1;
            if (d != rank)
            {
                for (size_type i = d; i < rank; ++i)
                {
                    m_shape[i] = m_shape[d - 1];
                }
            }
            for (size_type i = 0; i < rank; ++i)
            {
                m_totsize *= m_shape[i];
            }
        }

        // initialize the stride array storing how far we need to skip through the array
        inline void init_stride()
        {
            size_type D = rank;
            m_stride[D - 1] = 1;
            for (size_type i = 1; i < D; ++i)
            {
                m_stride[D - i - 1] = m_shape[D - i] * m_stride[D - i];
            }
        }

        // Function for initialising the array
        template <size_type d, typename U, typename... Args>
        typename std::enable_if<std::is_integral<U>::value, void>::type init_shape(U i, Args &&...args)
        {
            m_shape[d] = i;
            CALL_AND_HANDLE(init_shape<d + 1>(std::forward<Args>(args)...), "Failed to evaluate intermediate init call.");
        }

        // if we get a value_type in the initialiser we set the value to contain buffer size.
        template <size_type d>
        void init_shape()
        {
            init_size<d>();
            init_stride();
        }

    }; // class tensor






    ///////////////////////////////////////////////////////////////////////////////////////
    // D dimensional implementation of the tensor view object for use with the generic //
    //                                     backend                                   //
    ///////////////////////////////////////////////////////////////////////////////////////
    template <typename T, size_t D, typename backend>
    class tensor_view : public tensor_view_base<tensor_view<T, D, backend>>
    {
    public:
        using self_type = tensor_view<T, D, backend>;
        using base_type = tensor_view_base<self_type>;
        using size_type = typename base_type::size_type;

        using value_type = T;
        using reference = typename std::add_lvalue_reference<T>::type;
        using const_reference = typename std::add_lvalue_reference<typename std::add_const<T>::type>::type;

        using const_slice_traits = tensor_slice_traits<self_type, typename std::add_const<T>::type, D>;
        using slice_traits = tensor_slice_traits<self_type, T, D>;

    public:
        template <typename... Args>
        tensor_view(Args &&...args);
        template <typename... Args>
        self_type &operator=(Args &&...args);

    public:
        // accessor operator[] for returning slices
        inline typename slice_traits::slice_type operator[](size_type i) ;
        inline typename const_slice_traits::slice_type operator[](size_type i) const ;
        inline typename slice_traits::slice_type slice(size_type i);
        inline typename const_slice_traits::slice_type slice(size_type i) const;

        // accessor which accesses the tensor as a 1d array
        inline reference operator()(size_type index);
        inline const_reference operator()(size_type index) const;
        inline reference at(size_type i);
        inline const_reference at(size_type i) const;

        // general accessor functions
        template <typename... Inds>
        inline reference operator()(Inds... indices);

        template <typename... Inds>
        inline const_reference operator()(Inds... indices) const;

        template <typename... Inds>
        inline reference at(Inds... indices);

        template <typename... Inds>
        inline const_reference at(Inds... indices) const;
    };

    ///////////////////////////////////////////////////////////////////////////////////////
    // 1 dimensional implementation of the tensor view object for use with the generic //
    //                                     backend                                   //
    ///////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename backend>
    class tensor_view<T, 1, backend> : public tensor_view_base<tensor_view<T, 1, backend>>
    {
    public:
        using self_type = tensor_view<T, 1, backend>;
        using base_type = tensor_view_base<self_type>;
        using size_type = typename base_type::size_type;

        using value_type = T;
        using reference = typename std::add_lvalue_reference<T>::type;
        using const_reference = typename std::add_lvalue_reference<typename std::add_const<T>::type>::type;

    public:
        template <typename... Args>
        tensor_view(Args &&...args);
        template <typename... Args>
        self_type &operator=(Args &&...args);

        inline const_reference operator[](size_type i) const;
        inline reference operator[](size_t i);

        inline const_reference operator()(size_type i) const;
        inline reference operator()(size_t i);

        inline const_reference slice(size_type i) const;
        inline reference slice(size_t i);

        inline const_reference at(size_type i) const;
        inline reference at(size_t i);

    };

    ///////////////////////////////////////////////////////////////////////////////////////
    //                      SPECIAL TENSOR VIEW IMPLEMENTATIONS                          //
    ///////////////////////////////////////////////////////////////////////////////////////
    // classes for interpreting a tensor object as an arbitrary rank tensor object.
    template <typename T, size_t D, typename backend>
    class reinterpreted_tensor : public tensor_view<T, D, backend>
    {
    public:
        using value_type = T;
        using backend_type = backend;
        using base_type = tensor_view<T, D, backend>;
        using self_type = reinterpreted_tensor<T, D, backend>;
        template <typename... Args>
        reinterpreted_tensor(Args &&...args)
        try : base_type(std::forward<Args>(args)...) {}
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct reinterpreted tensor object.");
        }
        template <typename... Args>
        self_type &operator=(Args &&...args)
        {
            CALL_AND_RETHROW(base_type::operator=(std::forward<Args>(args)...));
            return *this;
        }
    };

    // classes for interpreting a matrix object as a hermitian matrix object.  This does not actually restrict the buffer to store hermitian matrices but functions which
    // can will interpret it as if it was a hermitian matrix.
    template <typename T, typename backend>
    class hermitian_matrix : public tensor_view<T, 2, backend>, public hermitian_type
    {
    public:
        using value_type = T;
        using backend_type = backend;
        using base_type = tensor_view<T, 2, backend>;
        using self_type = hermitian_matrix<T, backend>;
        template <typename... Args>
        hermitian_matrix(Args &&...args)
        try : base_type(std::forward<Args>(args)...) {}
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct hermitian matrix object.");
        }
        template <typename... Args>
        self_type &operator=(Args &&...args)
        {
            CALL_AND_RETHROW(base_type::operator=(std::forward<Args>(args)...));
            return *this;
        }
    };

    // classes for interpreting a matrix object as a hermitian matrix object.  This does not actually restrict the buffer to store hermitian matrices but functions which
    // can will interpret it as if it was an upper hessenberg matrix.  Not that for this to work it will treat the matrix in column major format (as otherwise it is a lower
    // hessenberg matrix).
    template <typename T, typename backend>
    class upper_hessenberg_matrix : public tensor_view<T, 2, backend>, public upper_hessenberg_type
    {
    public:
        using value_type = T;
        using backend_type = backend;
        using base_type = tensor_view<T, 2, backend>;
        using self_type = upper_hessenberg_matrix<T, backend>;

        template <typename... Args>
        upper_hessenberg_matrix(Args &&...args)
        try : base_type(std::forward<Args>(args)...), m_ordering(MATRIX_ORDERING::ROW_MAJOR) {}
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct upper hessenberg matrix object.");
        }

        template <typename... Args>
        upper_hessenberg_matrix(MATRIX_ORDERING morder, Args &&...args)
        try : base_type(std::forward<Args>(args)...), m_ordering(morder) {}
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct upper hessenberg matrix object.");
        }

        template <typename... Args>
        self_type &operator=(Args &&...args)
        {
            CALL_AND_RETHROW(base_type::operator=(std::forward<Args>(args)...));
            return *this;
        }

        MATRIX_ORDERING &order() { return m_ordering; }
        const MATRIX_ORDERING &order() const { return m_ordering; }

    protected:
        MATRIX_ORDERING m_ordering;
    };

    ///////////////////////////////////////////////////////////////////////////////////////
    //           FUNCTIONS FOR REINTERPRETING TENSORS AS THESE SPECIAL VIEWS             //
    ///////////////////////////////////////////////////////////////////////////////////////
    // hermitian matrix view
    template <typename array_type>
    typename std::enable_if<is_dense_matrix<array_type>::value, hermitian_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>>::type
    hermitian_view(const array_type &array)
    {
        using result_type = hermitian_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>;
        ASSERT(array.size(0) == array.size(1), "Failed to construct hermitian view of dense tensor.  The tensor must be a square matrix.");
        CALL_AND_HANDLE(return result_type(array.storage(), array.size(0), array.size(1)), "Failed to return hermitian view of dense tensor.");
    }

    template <typename array_type>
    typename std::enable_if<is_dense_matrix<array_type>::value && !traits<array_type>::is_mutable, hermitian_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>>::type
    hermitian_view(array_type &array)
    {
        using result_type = hermitian_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>;
        ASSERT(array.size(0) == array.size(1), "Failed to construct hermitian view of dense tensor.  The tensor must be a square matrix.");
        CALL_AND_HANDLE(return result_type(array.storage(), array.size(0), array.size(1)), "Failed to return hermitian view of dense tensor.");
    }

    template <typename array_type>
    typename std::enable_if<is_dense_matrix<array_type>::value && traits<array_type>::is_mutable, hermitian_matrix<typename traits<array_type>::value_type, typename traits<array_type>::backend_type>>::type
    hermitian_view(array_type &array)
    {
        using result_type = hermitian_matrix<typename traits<array_type>::value_type, typename traits<array_type>::backend_type>;
        ASSERT(array.size(0) == array.size(1), "Failed to construct hermitian view of dense tensor.  The tensor must be a square matrix.");
        CALL_AND_HANDLE(return result_type(array.storage(), array.size(0), array.size(1)), "Failed to return hermitian view of dense tensor.");
    }

    // upper hessenberg matrix view
    template <typename array_type>
    typename std::enable_if<is_dense_matrix<array_type>::value, upper_hessenberg_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>>::type
    upper_hessenberg_view(const array_type &array, MATRIX_ORDERING morder = MATRIX_ORDERING::ROW_MAJOR)
    {
        using result_type = upper_hessenberg_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>;
        ASSERT(array.size(0) == array.size(1), "Failed to construct upper hessenberg view of dense tensor.  The tensor must be a square matrix.");
        CALL_AND_HANDLE(return result_type(morder, array.storage(), array.size(0), array.size(1)), "Failed to return upper_hessenberg view of dense tensor.");
    }

    template <typename array_type>
    typename std::enable_if<is_dense_matrix<array_type>::value && !traits<array_type>::is_mutable, upper_hessenberg_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>>::type
    upper_hessenberg_view(array_type &array, MATRIX_ORDERING morder = MATRIX_ORDERING::ROW_MAJOR)
    {
        using result_type = upper_hessenberg_matrix<typename std::add_const<typename traits<array_type>::value_type>::type, typename traits<array_type>::backend_type>;
        ASSERT(array.size(0) == array.size(1), "Failed to construct upper hessenberg view of dense tensor.  The tensor must be a square matrix.");
        CALL_AND_HANDLE(return result_type(morder, array.storage(), array.size(0), array.size(1)), "Failed to return upper_hessenberg view of dense tensor.");
    }

    template <typename array_type>
    typename std::enable_if<is_dense_matrix<array_type>::value && traits<array_type>::is_mutable, upper_hessenberg_matrix<typename traits<array_type>::value_type, typename traits<array_type>::backend_type>>::type
    upper_hessenberg_view(array_type &array, MATRIX_ORDERING morder = MATRIX_ORDERING::ROW_MAJOR)
    {
        using result_type = upper_hessenberg_matrix<typename traits<array_type>::value_type, typename traits<array_type>::backend_type>;
        ASSERT(array.size(0) == array.size(1), "Failed to construct upper hessenberg view of dense tensor.  The tensor must be a square matrix.");
        CALL_AND_HANDLE(return result_type(morder, array.storage(), array.size(0), array.size(1)), "Failed to return upper_hessenberg view of dense tensor.");
    }

    // reinterpreted tensor shape view
    template <typename array_type, typename... Args>
    typename std::enable_if<is_dense_tensor<array_type>::value, reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>>::type
    reinterpret_shape(const array_type &array, Args &&...args)
    {
        using result_type = reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>;
        CALL_AND_HANDLE(return result_type(array.storage(), true, std::forward<Args>(args)...), "Failed to return reinterpreted tensor view of dense tensor.");
    }

    template <typename array_type, typename... Args>
    typename std::enable_if<is_dense_tensor<array_type>::value && !traits<array_type>::is_mutable, reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>>::type
    reinterpret_shape(array_type &array, Args &&...args)
    {
        using result_type = reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>;
        CALL_AND_HANDLE(return result_type(array.storage(), true, std::forward<Args>(args)...), "Failed to return reinterpreted tensor view of dense tensor.");
    }

    template <typename array_type, typename... Args>
    typename std::enable_if<is_dense_tensor<array_type>::value && traits<array_type>::is_mutable, reinterpreted_tensor<typename traits<array_type>::value_type, sizeof...(Args), typename traits<array_type>::backend_type>>::type
    reinterpret_shape(array_type &array, Args &&...args)
    {
        using result_type = reinterpreted_tensor<typename traits<array_type>::value_type, sizeof...(Args), typename traits<array_type>::backend_type>;
        CALL_AND_HANDLE(return result_type(array.storage(), true, std::forward<Args>(args)...), "Failed to return reinterpreted tensor view of dense tensor.");
    }

    // reinterpreted tensor capacity view
    template <typename array_type, typename... Args>
    typename std::enable_if<is_dense_tensor<array_type>::value, reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>>::type
    reinterpret_capacity(const array_type &array, Args &&...args)
    {
        using result_type = reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>;
        CALL_AND_HANDLE(return result_type(array.capacity_storage(), false, std::forward<Args>(args)...), "Failed to return reinterpreted tensor view of dense tensor.");
    }

    template <typename array_type, typename... Args>
    typename std::enable_if<is_dense_tensor<array_type>::value && !traits<array_type>::is_mutable, reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>>::type
    reinterpret_capacity(array_type &array, Args &&...args)
    {
        using result_type = reinterpreted_tensor<typename std::add_const<typename traits<array_type>::value_type>::type, sizeof...(Args), typename traits<array_type>::backend_type>;
        CALL_AND_HANDLE(return result_type(array.capacity_storage(), false, std::forward<Args>(args)...), "Failed to return reinterpreted tensor view of dense tensor.");
    }

    template <typename array_type, typename... Args>
    typename std::enable_if<is_dense_tensor<array_type>::value && traits<array_type>::is_mutable, reinterpreted_tensor<typename traits<array_type>::value_type, sizeof...(Args), typename traits<array_type>::backend_type>>::type
    reinterpret_capacity(array_type &array, Args &&...args)
    {
        using result_type = reinterpreted_tensor<typename traits<array_type>::value_type, sizeof...(Args), typename traits<array_type>::backend_type>;
        CALL_AND_HANDLE(return result_type(array.capacity_storage(), false, std::forward<Args>(args)...), "Failed to return reinterpreted tensor view of dense tensor.");
    }




} // namespace linalg

#endif // PYTTN_LINALG_TENSOR_DENSE_TENSOR_VIEW_HPP_
